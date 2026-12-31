package hsa

import (
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"
)

// DispatchHook receives optional profiling callbacks during PM4 command recording.
// When Context.Hook == nil, recording has zero hook overhead.
type DispatchHook interface {
	OnBeginCmd(rec *PM4Recorder)
	OnEndCmd(rec *PM4Recorder)
	OnPreDispatch(rec *PM4Recorder, k *Kernel, gx, gy, gz uint32)
	OnPostDispatch(rec *PM4Recorder, k *Kernel, gx, gy, gz uint32)
	OnBarrier(rec *PM4Recorder)
	OnCopyBuffer(rec *PM4Recorder, size uint64)
}

// SetIndirectGate temporarily redirects RecordDispatch calls to RecordDispatchIndirect
// using buf and the byte offset returned by alloc(gx, gy, gz). Pass nil to restore direct dispatch.
func (c *Context) SetIndirectGate(buf *Buffer, alloc func(gx, gy, gz uint32) uint64) {
	c.indirectGateBuf = buf
	c.indirectGateAlloc = alloc
}

// Queue returns (creating lazily) the hardware AQL queue for logical index qIdx (0..7).
func (c *Context) Queue(qIdx uint32) (*Queue, error) {
	if qIdx >= uint32(len(c.queues)) {
		qIdx %= uint32(len(c.queues))
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, fmt.Errorf("hsa.Context.Queue(%d): context closed", qIdx)
	}
	if c.queues[qIdx] != nil {
		return c.queues[qIdx], nil
	}
	q, err := c.CreateQueue(1024, false)
	if err != nil {
		return nil, fmt.Errorf("hsa.Context.Queue(%d): %w", qIdx, err)
	}
	c.queues[qIdx] = q
	return q, nil
}

// WaitIdle drains all active hardware AQL queues on this Context.
func (c *Context) WaitIdle() error {
	for i := range c.queues {
		c.mu.Lock()
		q := c.queues[i]
		c.mu.Unlock()
		if q == nil {
			continue
		}
		sig, err := c.CreateSignal(1)
		if err != nil {
			return err
		}
		c.queueMu[i].Lock()
		err = q.EnqueueBarrierAND(nil, sig)
		c.queueMu[i].Unlock()
		if err == nil {
			err = sig.WaitZero(c.TimeoutTicks(30), true)
		}
		sig.Destroy()
		if err != nil {
			return err
		}
	}
	return nil
}

// BeginCmd resets rec and notifies Context.Hook (if attached).
func (c *Context) BeginCmd(rec *PM4Recorder) {
	rec.Reset()
	if c.Hook != nil {
		c.Hook.OnBeginCmd(rec)
	}
}

// EndCmd finalizes rec (uploading its PM4 IB to executable VRAM) and notifies Context.Hook.
func (c *Context) EndCmd(rec *PM4Recorder) error {
	if c.Hook != nil {
		c.Hook.OnEndCmd(rec)
	}
	if rec.Dwords() == 0 {
		// Empty CB (e.g. skipped barrier-only step): emit a single CS_PARTIAL_FLUSH so IB is valid.
		rec.CSPartialFlush()
	}
	return rec.Upload()
}

// RecordDispatch records a direct compute dispatch (or indirect-gated dispatch when SetIndirectGate is active).
func (c *Context) RecordDispatch(rec *PM4Recorder, k *Kernel, argsPtr unsafe.Pointer, argsSize uint64, grid Dim3) error {
	if c.indirectGateBuf != nil && c.indirectGateAlloc != nil {
		off := c.indirectGateAlloc(grid.X, grid.Y, grid.Z)
		return c.RecordDispatchIndirect(rec, k, argsPtr, argsSize, IndirectTarget{Buf: c.indirectGateBuf, Off: off}, grid)
	}
	if c.Hook != nil {
		c.Hook.OnPreDispatch(rec, k, grid.X, grid.Y, grid.Z)
	}
	lx := k.LocalX
	if lx == 0 {
		lx = 256
	}
	if err := rec.DispatchDirectArgs(k, D3(lx, 1, 1), grid, argsPtr, argsSize); err != nil {
		return err
	}
	if c.Hook != nil {
		c.Hook.OnPostDispatch(rec, k, grid.X, grid.Y, grid.Z)
	}
	return nil
}

// RecordDispatchIndirect records a GPU-driven PACKET3_DISPATCH_INDIRECT reading {gx, gy, gz} from ind.Buf+ind.Off.
func (c *Context) RecordDispatchIndirect(rec *PM4Recorder, k *Kernel, argsPtr unsafe.Pointer, argsSize uint64, ind IndirectTarget, estGrid Dim3) error {
	if c.Hook != nil {
		c.Hook.OnPreDispatch(rec, k, estGrid.X, estGrid.Y, estGrid.Z)
	}
	lx := k.LocalX
	if lx == 0 {
		lx = 256
	}
	if err := rec.DispatchIndirectArgs(k, D3(lx, 1, 1), ind.Buf.Addr+ind.Off, argsPtr, argsSize); err != nil {
		return err
	}
	if c.Hook != nil {
		c.Hook.OnPostDispatch(rec, k, estGrid.X, estGrid.Y, estGrid.Z)
	}
	return nil
}

// RecordBarrierCompute drains compute waves and invalidates L1/K/V caches.
func (c *Context) RecordBarrierCompute(rec *PM4Recorder) {
	rec.BarrierCompute(false)
	if c.Hook != nil {
		c.Hook.OnBarrier(rec)
	}
}

// RecordBarrierIndirect flushes L2 so CP PACKET3_DISPATCH_INDIRECT sees GPU-written {gx, gy, gz}.
func (c *Context) RecordBarrierIndirect(rec *PM4Recorder) {
	rec.BarrierCompute(true)
	if c.Hook != nil {
		c.Hook.OnBarrier(rec)
	}
}

// RecordBarrierHostToCompute invalidates GL2/L1 so GPU sees recent CPU writes.
func (c *Context) RecordBarrierHostToCompute(rec *PM4Recorder) {
	rec.BarrierCompute(true)
	if c.Hook != nil {
		c.Hook.OnBarrier(rec)
	}
}

// SubmitAndWait submits rec on logical queue qIdx and waits for hardware completion.
func (c *Context) SubmitAndWait(qIdx uint32, rec *PM4Recorder) error {
	if err := rec.Upload(); err != nil {
		return err
	}
	q, err := c.Queue(qIdx)
	if err != nil {
		return err
	}
	sig, err := c.CreateSignal(1)
	if err != nil {
		return err
	}
	defer sig.Destroy()

	slot := qIdx % uint32(len(c.queues))
	c.queueMu[slot].Lock()
	err = q.DispatchPM4IBAsync(rec.ibBuf.Ptr, uint32(len(rec.dw)), true, FenceSystem, FenceSystem, sig)
	c.queueMu[slot].Unlock()
	if err != nil {
		return err
	}
	return sig.WaitZero(c.TimeoutTicks(60), true)
}

// SubmitPairAndWait submits rec1 followed immediately by rec2 on queue qIdx in one hardware chain and waits.
func (c *Context) SubmitPairAndWait(qIdx uint32, rec1, rec2 *PM4Recorder) error {
	if err := rec1.Upload(); err != nil {
		return err
	}
	if err := rec2.Upload(); err != nil {
		return err
	}
	q, err := c.Queue(qIdx)
	if err != nil {
		return err
	}
	sig, err := c.CreateSignal(1)
	if err != nil {
		return err
	}
	defer sig.Destroy()

	slot := qIdx % uint32(len(c.queues))
	c.queueMu[slot].Lock()
	err = q.DispatchPM4IBAsync(rec1.ibBuf.Ptr, uint32(len(rec1.dw)), true, FenceSystem, FenceSystem, nil)
	if err == nil {
		err = q.DispatchPM4IBAsync(rec2.ibBuf.Ptr, uint32(len(rec2.dw)), true, FenceSystem, FenceSystem, sig)
	}
	c.queueMu[slot].Unlock()
	if err != nil {
		return err
	}
	return sig.WaitZero(c.TimeoutTicks(60), true)
}

// =========================================================================
// Timeline (Cross-Queue GPU Hardware Sync via HSA Signals + Barrier-AND)
// =========================================================================

type timelineEntry struct {
	sig     *Signal
	qIdx    uint32
	waitTL  *Timeline
	waitSig *Signal
}

type retiredSignal struct {
	sig         *Signal
	retireAfter uint64
}

type orphanBarrier struct {
	compSig *Signal
	waitSig *Signal
}

// Timeline provides monotonic uint64 timeline semantics backed by pooled HSA hardware Signals.
type Timeline struct {
	ctx        *Context
	mu         sync.Mutex
	completed  uint64
	maxIssued  uint64
	pending    map[uint64]timelineEntry
	waitRefs   map[*Signal]int // signals referenced by in-flight cross-queue BARRIER_AND packets until dependent completion
	orphans    []orphanBarrier // fire-and-forget cross-queue barrier completions (sigTL==nil, waitTL!=nil)
	quarantine []retiredSignal
	pool       []*Signal
}

func (c *Context) NewTimeline() *Timeline {
	return &Timeline{
		ctx:      c,
		pending:  make(map[uint64]timelineEntry, 16),
		waitRefs: make(map[*Signal]int, 16),
	}
}

// checkRecycleSafeLocked enforces the signal lifetime invariant: a hardware Signal may only be
// recycled or destroyed when its value is 0 (GPU completed), it is not in pending, and no
// cross-queue BARRIER_AND holds an active wait reference on it.
func (t *Timeline) checkRecycleSafeLocked(s *Signal) error {
	if s == nil {
		return fmt.Errorf("hsa.Timeline: nil signal")
	}
	if v := s.LoadAcquire(); v != 0 {
		return fmt.Errorf("hsa.Timeline: attempted reuse/destroy of incomplete signal (val=%d != 0)", v)
	}
	for k, e := range t.pending {
		if e.sig == s {
			return fmt.Errorf("hsa.Timeline: attempted reuse/destroy of signal still pending at timeline val=%d", k)
		}
	}
	if refs := t.waitRefs[s]; refs > 0 {
		return fmt.Errorf("hsa.Timeline: attempted reuse/destroy of signal with %d active cross-queue wait refs", refs)
	}
	return nil
}

// AssertDrained returns an error if any pending timeline signal is still non-zero or referenced.
func (t *Timeline) AssertDrained() error {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for k, e := range t.pending {
		if v := e.sig.LoadAcquire(); v != 0 {
			return fmt.Errorf("hsa.Timeline.AssertDrained: timeline val=%d (q=%d) still incomplete (sig=%d)", k, e.qIdx, v)
		}
	}
	for _, refs := range t.waitRefs {
		if refs > 0 {
			return fmt.Errorf("hsa.Timeline.AssertDrained: %d active cross-queue wait refs remain", refs)
		}
	}
	return nil
}

func (t *Timeline) releaseWaitRefLocked(s *Signal) {
	if t.waitRefs == nil || s == nil {
		return
	}
	if t.waitRefs[s] <= 1 {
		delete(t.waitRefs, s)
	} else {
		t.waitRefs[s]--
	}
}

func (t *Timeline) allocSignalLocked() (*Signal, error) {
	if n := len(t.pool); n > 0 {
		s := t.pool[n-1]
		t.pool = t.pool[:n-1]
		if err := t.checkRecycleSafeLocked(s); err != nil {
			return nil, err
		}
		s.StoreRelease(1)
		return s, nil
	}
	return t.ctx.CreateSignal(1)
}

func (t *Timeline) Destroy() {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, e := range t.pending {
		e.sig.Destroy()
	}
	t.pending = nil
	t.waitRefs = nil
	for _, o := range t.orphans {
		o.compSig.Destroy()
	}
	t.orphans = nil
	for _, r := range t.quarantine {
		r.sig.Destroy()
	}
	t.quarantine = nil
	for _, s := range t.pool {
		s.Destroy()
	}
	t.pool = nil
}

func pinCrossQueueWait(waitTL *Timeline, waitVal uint64, slot uint32) (*Timeline, *Signal) {
	if waitTL == nil || waitVal == 0 {
		return nil, nil
	}
	waitTL.mu.Lock()
	defer waitTL.mu.Unlock()
	ent, ok := waitTL.pending[waitVal]
	if !ok || ent.sig == nil || ent.sig.LoadAcquire() == 0 || ent.qIdx == slot {
		return nil, nil
	}
	// Cross-queue dependency: pin waitSig until THIS submission completes on the GPU
	// (not just until EnqueueBarrierAND returns), so waitSig can never be recycled
	// while the hardware BARRIER_AND packet is still in flight.
	waitTL.waitRefs[ent.sig]++
	return waitTL, ent.sig
}

func unpinCrossQueueWait(tl *Timeline, sig *Signal) {
	if tl == nil || sig == nil {
		return
	}
	tl.mu.Lock()
	tl.releaseWaitRefLocked(sig)
	tl.mu.Unlock()
}

func (c *Context) allocTimelineCompSig(sigTL *Timeline, sigVal uint64, hasWait bool) (*Signal, error) {
	if sigTL != nil && sigVal > 0 {
		sigTL.mu.Lock()
		defer sigTL.mu.Unlock()
		if existing, dup := sigTL.pending[sigVal]; dup && existing.sig != nil {
			return nil, fmt.Errorf("hsa.SubmitTimeline: duplicate pending timeline value %d (existing q=%d, val=%d)",
				sigVal, existing.qIdx, existing.sig.LoadAcquire())
		}
		return sigTL.allocSignalLocked()
	}
	if hasWait {
		// Fire-and-forget submission with a cross-queue wait: track completion on waitTL so
		// waitSig stays pinned until the GPU actually retires the BARRIER_AND packet.
		return c.CreateSignal(1)
	}
	return nil, nil
}

type timelinePublish struct {
	sigTL        *Timeline
	sigVal       uint64
	slot         uint32
	compSig      *Signal
	waitPinnedTL *Timeline
	waitSig      *Signal
}

func publishTimelineCompletion(p timelinePublish) {
	if p.sigTL != nil && p.sigVal > 0 {
		p.sigTL.mu.Lock()
		p.sigTL.pending[p.sigVal] = timelineEntry{
			sig:     p.compSig,
			qIdx:    p.slot,
			waitTL:  p.waitPinnedTL,
			waitSig: p.waitSig,
		}
		p.sigTL.maxIssued = max(p.sigTL.maxIssued, p.sigVal)
		p.sigTL.mu.Unlock()
		return
	}
	if p.compSig != nil {
		// Fire-and-forget cross-queue barrier: track completion separately from caller-managed
		// pending timeline values so we never collide with caller sigVal or maxIssued.
		p.waitPinnedTL.mu.Lock()
		p.waitPinnedTL.orphans = append(p.waitPinnedTL.orphans, orphanBarrier{
			compSig: p.compSig,
			waitSig: p.waitSig,
		})
		p.waitPinnedTL.mu.Unlock()
	}
}

// SubmitTimeline submits rec on queue qIdx with optional GPU-side hardware wait on (waitTL, waitVal)
// and hardware completion signal on (sigTL, sigVal).
func (c *Context) SubmitTimeline(qIdx uint32, rec *PM4Recorder, waitTL *Timeline, waitVal uint64, sigTL *Timeline, sigVal uint64) error {
	if err := rec.Upload(); err != nil {
		return err
	}
	q, err := c.Queue(qIdx)
	if err != nil {
		return err
	}
	slot := qIdx % uint32(len(c.queues))

	// Hold the target queue mutex across waitSig lookup, hardware enqueue, and pending publication.
	// This guarantees a strict DAG: a signal only becomes visible in sigTL.pending AFTER its
	// packet is already in the hardware AQL ring, preventing cross-queue FIFO inversion deadlocks.
	c.queueMu[slot].Lock()
	defer c.queueMu[slot].Unlock()

	waitPinnedTL, waitSig := pinCrossQueueWait(waitTL, waitVal, slot)
	compSig, err := c.allocTimelineCompSig(sigTL, sigVal, waitSig != nil)
	if err != nil {
		unpinCrossQueueWait(waitPinnedTL, waitSig)
		return err
	}
	if waitSig != nil {
		if err := q.EnqueueBarrierAND([]*Signal{waitSig}, nil); err != nil {
			if compSig != nil {
				compSig.Destroy()
			}
			unpinCrossQueueWait(waitPinnedTL, waitSig)
			return err
		}
	}
	if err := q.DispatchPM4IBAsync(rec.ibBuf.Ptr, uint32(len(rec.dw)), true, FenceSystem, FenceSystem, compSig); err != nil {
		if compSig != nil {
			compSig.Destroy()
		}
		unpinCrossQueueWait(waitPinnedTL, waitSig)
		return err
	}
	publishTimelineCompletion(timelinePublish{
		sigTL: sigTL, sigVal: sigVal, slot: slot, compSig: compSig,
		waitPinnedTL: waitPinnedTL, waitSig: waitSig,
	})
	return nil
}

type extWaitRelease struct {
	tl  *Timeline
	sig *Signal
}

func (c *Context) waitTimelineEntry(t *Timeline, value, timeoutNS uint64) error {
	t.mu.Lock()
	ent, ok := t.pending[value]
	t.mu.Unlock()
	if !ok || ent.sig == nil {
		return nil
	}
	err := ent.sig.WaitZero(c.TimeoutTicksNS(timeoutNS), true)
	if err == nil {
		return nil
	}
	t.mu.Lock()
	comp, maxIss, qLen := t.completed, t.maxIssued, len(t.quarantine)
	pendKeys := make([]uint64, 0, len(t.pending))
	for k := range t.pending {
		pendKeys = append(pendKeys, k)
	}
	t.mu.Unlock()
	return fmt.Errorf("hsa.WaitTimeline(val=%d, q=%d, completed=%d, maxIssued=%d, pending=%v, quarantine=%d): %w",
		value, ent.qIdx, comp, maxIss, pendKeys, qLen, err)
}

func (t *Timeline) retireCompletedPendingLocked() []extWaitRelease {
	var extReleases []extWaitRelease
	for k, e := range t.pending {
		if e.sig.LoadAcquire() != 0 {
			continue
		}
		delete(t.pending, k)
		if e.waitTL != nil && e.waitSig != nil {
			if e.waitTL == t {
				t.releaseWaitRefLocked(e.waitSig)
			} else {
				extReleases = append(extReleases, extWaitRelease{tl: e.waitTL, sig: e.waitSig})
			}
		}
		// Quarantine until all submissions issued up to now have completed so no in-flight
		// cross-queue BARRIER_AND packet can ever observe a recycled signal reset to 1.
		t.quarantine = append(t.quarantine, retiredSignal{sig: e.sig, retireAfter: t.maxIssued})
	}
	return extReleases
}

func (t *Timeline) reclaimOrphansLocked() {
	if len(t.orphans) == 0 {
		return
	}
	keepOrph := t.orphans[:0]
	for _, o := range t.orphans {
		if o.compSig.LoadAcquire() == 0 {
			t.releaseWaitRefLocked(o.waitSig)
			o.compSig.Destroy()
		} else {
			keepOrph = append(keepOrph, o)
		}
	}
	t.orphans = keepOrph
}

func (t *Timeline) recycleQuarantineLocked() error {
	watermark := t.maxIssued
	for k := range t.pending {
		watermark = min(watermark, k-1)
	}
	t.completed = max(t.completed, watermark)
	keep := t.quarantine[:0]
	for _, r := range t.quarantine {
		if t.completed < r.retireAfter || t.waitRefs[r.sig] != 0 {
			keep = append(keep, r)
			continue
		}
		if err := t.checkRecycleSafeLocked(r.sig); err != nil {
			return err
		}
		if len(t.pool) < 64 {
			t.pool = append(t.pool, r.sig)
		} else {
			r.sig.Destroy()
		}
	}
	t.quarantine = keep
	return nil
}

// WaitTimeline blocks the host until the submission for value on Timeline t completes,
// safely retiring completed signals without skipping uncompleted out-of-order signals on other queues.
func (c *Context) WaitTimeline(t *Timeline, value uint64, timeoutNS uint64) error {
	if t == nil || value == 0 {
		return nil
	}
	if err := c.waitTimelineEntry(t, value, timeoutNS); err != nil {
		return err
	}
	t.mu.Lock()
	extReleases := t.retireCompletedPendingLocked()
	t.reclaimOrphansLocked()
	err := t.recycleQuarantineLocked()
	t.mu.Unlock()
	if err != nil {
		return err
	}
	for _, er := range extReleases {
		unpinCrossQueueWait(er.tl, er.sig)
	}
	return nil
}

// =========================================================================
// Host-to-GPU Event (Single-CB Megakernel Layer Synchronization)
// =========================================================================

// Event is a fine-grained host-coherent flag waited on by GPU inside a PM4_IB.
type Event struct {
	buf *Buffer
}

func (c *Context) NewEvent() (*Event, error) {
	b, err := c.AllocHostFine(64)
	if err != nil {
		return nil, err
	}
	atomic.StoreUint32((*uint32)(b.Ptr), 0)
	return &Event{buf: b}, nil
}

func (e *Event) Reset() {
	if e != nil && e.buf != nil {
		atomic.StoreUint32((*uint32)(e.buf.Ptr), 0)
	}
}

func (e *Event) Set() {
	if e != nil && e.buf != nil {
		atomic.StoreUint32((*uint32)(e.buf.Ptr), 1)
	}
}

func (e *Event) Destroy() {
	if e != nil && e.buf != nil {
		e.buf.Free()
		e.buf = nil
	}
}

// RecordWaitEventHost stalls the GPU command stream inside rec until ev.Set() is called from the CPU,
// using hardware MEC PACKET3_WAIT_REG_MEM (CACHE_POLICY=BYPASS, zero CU waves consumed, no GL2 flush)
// followed by CSPartialFlush to drain any prior compute waves.
// Prefer wrapping with CP CondExecBegin/CondExecEnd when a zero-cost skip condition exists.
func (c *Context) RecordWaitEventHost(rec *PM4Recorder, ev *Event) error {
	if ev == nil || ev.buf == nil {
		return fmt.Errorf("hsa.RecordWaitEventHost: nil event")
	}
	rec.WaitRegMem(ev.buf.Addr, WaitRegMemFuncEq, 1, 0xFFFFFFFF, 10, true)
	rec.CSPartialFlush()
	return nil
}

// =========================================================================
// Hardware 10 ns Timestamp Pool
// =========================================================================

// TimestampPool holds a host-fine array of 64-bit 100 MHz (10 ns) GPU clock timestamps.
type TimestampPool struct {
	Buf   *Buffer
	Count uint32
	U64   []uint64
}

func (c *Context) NewTimestampPool(count uint32) (*TimestampPool, error) {
	if count == 0 {
		count = 1024
	}
	b, err := c.AllocHostFine(uint64(count) * 8)
	if err != nil {
		return nil, err
	}
	u := b.U64Slice()
	clear(u)
	return &TimestampPool{Buf: b, Count: count, U64: u}, nil
}

func (p *TimestampPool) Destroy() {
	if p != nil && p.Buf != nil {
		p.Buf.Free()
		p.Buf = nil
		p.U64 = nil
	}
}

func (p *TimestampPool) Read(first, count uint32) []uint64 {
	if p == nil || first+count > p.Count {
		return nil
	}
	out := make([]uint64, count)
	copy(out, p.U64[first:first+count])
	return out
}

// RecordWriteTimestamp records a 10 ns bottom-of-pipe GPU clock timestamp at pool[queryIdx].
func (c *Context) RecordWriteTimestamp(rec *PM4Recorder, pool *TimestampPool, queryIdx uint32) {
	if pool == nil || queryIdx >= pool.Count {
		return
	}
	rec.WriteTimestamp(pool.Buf.Addr + uint64(queryIdx)*8)
}

// =========================================================================
// Command Pool (Tracks PM4Recorders for Bulk Cleanup)
// =========================================================================

const (
	cmdPoolKernargSlabBytes     uint64 = 2 * 1024 * 1024
	cmdPoolRecorderKernargBytes uint64 = 32 * 1024
)

// CmdPool tracks allocated PM4Recorders and shared kernarg slabs so subsystem teardown frees all resources cleanly.
type CmdPool struct {
	ctx     *Context
	mu      sync.Mutex
	recs    []*PM4Recorder
	kaSlabs []*Buffer
	kaOff   uint64
}

func (c *Context) NewCmdPool() *CmdPool {
	return &CmdPool{ctx: c}
}

func (p *CmdPool) allocKernargSliceLocked(size uint64) (unsafe.Pointer, uint64, error) {
	if len(p.kaSlabs) == 0 || p.kaOff+size > p.kaSlabs[len(p.kaSlabs)-1].Size {
		slab, err := p.ctx.AllocKernarg(cmdPoolKernargSlabBytes)
		if err != nil {
			return nil, 0, err
		}
		p.kaSlabs = append(p.kaSlabs, slab)
		p.kaOff = 0
	}
	cur := p.kaSlabs[len(p.kaSlabs)-1]
	ptr := unsafe.Add(cur.Ptr, p.kaOff)
	addr := cur.Addr + p.kaOff
	p.kaOff += size
	return ptr, addr, nil
}

// Alloc allocates a PM4Recorder (64 KiB IB, 32 KiB kernarg arena carved from shared 2 MiB slabs; both auto-grow on demand)
// tracked by this pool.
func (p *CmdPool) Alloc() (*PM4Recorder, error) {
	p.mu.Lock()
	ptr, addr, err := p.allocKernargSliceLocked(cmdPoolRecorderKernargBytes)
	if err != nil {
		p.mu.Unlock()
		return nil, err
	}
	p.mu.Unlock()
	arena := newKernargArenaBorrowed(p.ctx, ptr, addr, cmdPoolRecorderKernargBytes, cmdPoolRecorderKernargBytes)
	r, err := p.ctx.newPM4RecorderWithArena(64*1024, arena)
	if err != nil {
		return nil, err
	}
	p.mu.Lock()
	p.recs = append(p.recs, r)
	p.mu.Unlock()
	return r, nil
}

func (p *CmdPool) Destroy() {
	if p == nil {
		return
	}
	p.mu.Lock()
	recs := p.recs
	slabs := p.kaSlabs
	p.recs = nil
	p.kaSlabs = nil
	p.kaOff = 0
	p.mu.Unlock()
	for _, r := range recs {
		r.Free()
	}
	for _, s := range slabs {
		s.Free()
	}
}
