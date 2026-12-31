package engine

import (
	"fmt"
	"sync"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

const (
	DefaultCheckpointInterval = 16384 // 16K token interval per Spec §3.3
	MaxSessionCheckpoints     = 8     // cap total off-heap checkpoints (~900 MiB max)
)

// PrefixCheckpoint stores an off-heap snapshot of all recurrent/conv/indexer state at token position Pos.
// KV pages 0..(Pos-1)/4 are already persisted in kvLayerStore's SysRAM GTT backing store (0 extra KV bytes!).
type PrefixCheckpoint struct {
	Pos    int
	Tokens []int32
	ESPOn  bool
	ESPKey string

	// Off-heap mmap(MAP_ANONYMOUS | MAP_PRIVATE) slab for GPU states:
	// [pleConvHistBuf | 36 x (gdnStateBuf, gdnHistBuf)] (~112.6 MiB, ZERO Go GC heap!)
	gpuSlab []byte

	// Host mirrors
	lastR       []float32
	pleConvHist [9][]float32

	// QSA Indexer state across 12 QSA layers (st.idxPooled[l] is strictly append-only
	// within a session, so checkpoints only record block counts + 0..3 trailing raw K rows —
	// zero 300+ MiB Go heap copies!)
	idxDead       [12][]float32
	idxPoolCount  [12]int
	idxKTail      [12][][]float32 // trailing (Pos % 4) unpooled raw K rows
	idxKRawLen    int
	mtpIdxKTail   [][]float32 // trailing unpooled raw K rows for MTP Drafter
	sealSealedEnd [12]int     // SealKV sealed token boundary per QSA layer
}

func mmapOffHeapBytes(sz uint64) ([]byte, error) {
	if sz == 0 {
		return nil, nil
	}
	pg := uint64(4096)
	allocSz := (sz + pg - 1) &^ (pg - 1)
	b, err := syscall.Mmap(-1, 0, int(allocSz), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, fmt.Errorf("mmap off-heap checkpoint (%d MiB): %w", allocSz/(1024*1024), err)
	}
	return b[:sz], nil
}

func munmapOffHeapBytes(b []byte) {
	if len(b) == 0 {
		return
	}
	pg := 4096
	sz := (cap(b) + pg - 1) &^ (pg - 1)
	_ = syscall.Munmap(b[:sz])
}

func (cp *PrefixCheckpoint) Close() {
	if cp == nil {
		return
	}
	munmapOffHeapBytes(cp.gpuSlab)
	cp.gpuSlab = nil
}

func parallelCopyBytes(dst, src []byte) {
	n := len(src)
	if n < 256*1024 {
		copy(dst[:n], src)
		return
	}
	const nW = 8
	blk := (n + nW - 1) / nW
	var wg sync.WaitGroup
	for w := range nW {
		lo := w * blk
		if lo >= n {
			break
		}
		hi := min(lo+blk, n)
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			copy(dst[lo:hi], src[lo:hi])
		}(lo, hi)
	}
	wg.Wait()
}

func (e *Engine) checkpointGPUSlabBytes(st *SessionState) uint64 {
	var total uint64
	if st.pleConvHistBuf != nil {
		total += align64(st.pleConvHistBuf.Size)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			total += align64(st.gdnStateBufs[l].Size)
			total += align64(st.gdnHistBufs[l].Size)
		} else if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			total += align64(st.sealLayers[l].sinkBuf.Size)
			total += align64(st.sealLayers[l].winBuf.Size)
		}
	}
	return total
}

func (e *Engine) ensureCheckpointStageBuf(sz uint64) error {
	if e.cpStageBuf != nil && uint64(len(e.hCPStage)) >= sz {
		return nil
	}
	if e.cpStageBuf != nil {
		e.cpStageBuf.Free()
		e.cpStageBuf = nil
		e.hCPStage = nil
	}
	b, err := e.hsaCtx.AllocHostFine(align64(sz))
	if err != nil {
		return err
	}
	p := b.Ptr
	e.cpStageBuf = b
	e.hCPStage = unsafe.Slice((*byte)(p), sz)
	return nil
}

func (e *Engine) closeCheckpointResources() {
	if e.cpStageBuf != nil && e.hsaCtx != nil {
		e.cpStageBuf.Free()
		e.cpStageBuf = nil
		e.hCPStage = nil
	}
}

func clearSessionCheckpoints(st *SessionState) {
	if st == nil {
		return
	}
	for _, cp := range st.checkpoints {
		cp.Close()
	}
	st.checkpoints = st.checkpoints[:0]
}

func (e *Engine) recordCheckpointCopy(cb *hsa.PM4Recorder, st *SessionState, toStage bool) {
	var off uint64
	copyPair := func(gpuAddr uint64, sz uint64) {
		stageAddr := e.cpStageBuf.Addr + off
		if toStage {
			e.cmdCopyBytes(cb, gpuAddr, stageAddr, sz)
		} else {
			e.cmdCopyBytes(cb, stageAddr, gpuAddr, sz)
		}
		off += align64(sz)
	}
	if st.pleConvHistBuf != nil {
		copyPair(st.pleConvHistBuf.Addr, st.pleConvHistBuf.Size)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			copyPair(st.gdnStateBufs[l].Addr, st.gdnStateBufs[l].Size)
			copyPair(st.gdnHistBufs[l].Addr, st.gdnHistBufs[l].Size)
		} else if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			sl := st.sealLayers[l]
			copyPair(sl.sinkBuf.Addr, sl.sinkBuf.Size)
			copyPair(sl.winBuf.Addr, sl.winBuf.Size)
		}
	}
}

func (e *Engine) captureCheckpointHostMirrors(st *SessionState, slab []byte) *PrefixCheckpoint {
	cp := &PrefixCheckpoint{
		Pos:        st.Pos,
		Tokens:     append([]int32(nil), st.Tokens[:st.Pos]...),
		ESPOn:      st.ESPOn,
		ESPKey:     st.ESPKey,
		gpuSlab:    slab,
		lastR:      append([]float32(nil), st.LastR[:e.Cfg.HCD]...),
		idxKRawLen: st.Pos,
	}
	for i := range 9 {
		cp.pleConvHist[i] = append([]float32(nil), st.pleConvHist[i]...)
	}
	kd := e.Cfg.IdxKeyDim
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		qi := e.qsaLayerIdx[l]
		if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			cp.sealSealedEnd[qi] = st.sealLayers[l].sealedEnd
		}
		cp.idxDead[qi] = append([]float32(nil), st.idxDead[l]...)
		nP := len(st.idxPooled[l]) / kd
		cp.idxPoolCount[qi] = nP
		cp.idxKTail[qi] = snapshotRingTail(&st.idxKRaw[l], nP*e.Cfg.CompressRatio, st.idxKRaw[l].Len())
	}
	if e.mtp != nil && st.Pos > 1 {
		mtpLen := st.Pos - 1
		mRemStart := (mtpLen / e.Cfg.CompressRatio) * e.Cfg.CompressRatio
		cp.mtpIdxKTail = snapshotRingTail(&e.mtp.idxKRaw, mRemStart, mtpLen)
	}
	return cp
}

func snapshotRingTail(ring *idxRawTail, start, end int) [][]float32 {
	if start >= end || start >= ring.Len() {
		return nil
	}
	tailN := min(end, ring.Len()) - start
	if tailN <= 0 {
		return nil
	}
	out := make([][]float32, tailN)
	for j := range tailN {
		if row := ring.Get(start + j); row != nil {
			out[j] = append([]float32(nil), row...)
		}
	}
	return out
}

func appendCheckpointWithCap(st *SessionState, cp *PrefixCheckpoint) {
	for i, existing := range st.checkpoints {
		if existing.Pos == cp.Pos {
			existing.Close()
			st.checkpoints[i] = cp
			return
		}
	}
	st.checkpoints = append(st.checkpoints, cp)
	if len(st.checkpoints) <= MaxSessionCheckpoints {
		return
	}
	// Evict the oldest non-16K-aligned turn checkpoint first, else oldest checkpoint.
	evictIdx := 0
	for i, c := range st.checkpoints[:len(st.checkpoints)-1] {
		if c.Pos%DefaultCheckpointInterval != 0 {
			evictIdx = i
			break
		}
	}
	st.checkpoints[evictIdx].Close()
	st.checkpoints = append(st.checkpoints[:evictIdx], st.checkpoints[evictIdx+1:]...)
}

// SaveCheckpoint captures an off-heap snapshot of SessionState at st.Pos (~4-7 ms on R9700).
// If a checkpoint at the exact same Pos already exists, replaces it in place.
func (e *Engine) SaveCheckpoint(st *SessionState) error {
	if st == nil || st.Pos <= 0 || e.hsaCtx == nil {
		return nil
	}
	if err := e.waitPendingCommit(); err != nil {
		return err
	}
	if err := e.waitKVPrefetch(); err != nil {
		return err
	}
	slabBytes := e.checkpointGPUSlabBytes(st)
	needSys := slabBytes
	if e.cpStageBuf == nil || e.cpStageBuf.Size < slabBytes {
		needSys += slabBytes
	}
	if !e.ensureSysRAMBudget(st, needSys, false) {
		return nil
	}
	if err := e.ensureCheckpointStageBuf(slabBytes); err != nil {
		return err
	}
	e.hsaCtx.BeginCmd(e.cbA)
	e.recordCheckpointCopy(e.cbA, st, true)
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}
	slab, err := mmapOffHeapBytes(slabBytes)
	if err != nil {
		return err
	}
	parallelCopyBytes(slab, e.hCPStage[:slabBytes])
	appendCheckpointWithCap(st, e.captureCheckpointHostMirrors(st, slab))
	return nil
}

func (e *Engine) restoreCheckpointQSALayer(st *SessionState, cp *PrefixCheckpoint, l int) {
	kd := e.Cfg.IdxKeyDim
	qi := e.qsaLayerIdx[l]
	copy(st.idxDead[l], cp.idxDead[qi])
	nP := cp.idxPoolCount[qi]
	need := nP * kd
	st.idxPooled[l] = st.idxPooled[l][:need]
	if len(st.idxPooledS8[l]) > need {
		st.idxPooledS8[l] = st.idxPooledS8[l][:need]
	}
	if len(st.idxPooledSc[l]) > nP {
		st.idxPooledSc[l] = st.idxPooledSc[l][:nP]
	}
	if l < len(st.idxPoolS8Synced) && st.idxPoolS8Synced[l] > nP {
		st.idxPoolS8Synced[l] = nP
	}
	if e.optInFast && nP > 0 && !e.gpuDecodeIdxEnabled() {
		st.syncIdxPooledS8(l, kd)
	}
	st.idxKRaw[l].ResetAt(nP * e.Cfg.CompressRatio)
	for _, row := range cp.idxKTail[qi] {
		if row != nil {
			st.idxKRaw[l].Append(append([]float32(nil), row...))
		} else {
			st.idxKRaw[l].Append(nil)
		}
	}
	if l < len(st.sealLayers) && st.sealLayers[l] != nil {
		st.sealLayers[l].sealedEnd = cp.sealSealedEnd[qi]
		if st.kvLayers[l] != nil {
			st.kvLayers[l].RollbackToPos(cp.sealSealedEnd[qi])
		}
	} else if st.kvLayers[l] != nil {
		st.kvLayers[l].RollbackToPos(cp.Pos)
	}
}

func (e *Engine) restoreCheckpointQSALayers(st *SessionState, cp *PrefixCheckpoint) {
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			e.restoreCheckpointQSALayer(st, cp, l)
		}
	}
}

// RestoreCheckpoint rolls SessionState back to checkpoint cp (restoring GDN/PLE/Indexer/KV/MTP in ~4-7 ms).
func (e *Engine) RestoreCheckpoint(st *SessionState, cp *PrefixCheckpoint) error {
	if st == nil || cp == nil || e.hsaCtx == nil {
		return nil
	}
	if err := e.waitPendingCommit(); err != nil {
		return err
	}
	if err := e.waitKVPrefetch(); err != nil {
		return err
	}
	e.kvPfStageLayer = -1
	e.kvPfStageReadyP = 0
	kd := e.Cfg.IdxKeyDim
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA && len(st.idxPooled[l]) < cp.idxPoolCount[e.qsaLayerIdx[l]]*kd {
			qi := e.qsaLayerIdx[l]
			return fmt.Errorf("RestoreCheckpoint: layer %d idxPooled len %d < checkpoint %d", l, len(st.idxPooled[l]), cp.idxPoolCount[qi]*kd)
		}
	}
	slabBytes := uint64(len(cp.gpuSlab))
	if err := e.ensureCheckpointStageBuf(slabBytes); err != nil {
		return err
	}
	parallelCopyBytes(e.hCPStage[:slabBytes], cp.gpuSlab)
	e.hsaCtx.BeginCmd(e.cbA)
	e.recordCheckpointCopy(e.cbA, st, false)
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}
	st.Pos = cp.Pos
	st.Tokens = append(st.Tokens[:0], cp.Tokens...)
	st.ESPOn = cp.ESPOn
	st.ESPKey = cp.ESPKey
	copy(st.LastR[:e.Cfg.HCD], cp.lastR)
	for i := range 9 {
		copy(st.pleConvHist[i], cp.pleConvHist[i])
	}
	e.restoreCheckpointQSALayers(st, cp)
	if e.mtp != nil {
		e.mtp.RollbackWithTail(cp.Pos, cp.mtpIdxKTail)
	}
	kept := st.checkpoints[:0]
	for _, c := range st.checkpoints {
		if c.Pos <= cp.Pos {
			kept = append(kept, c)
		} else {
			c.Close()
		}
	}
	st.checkpoints = kept
	return nil
}

// findBestCheckpoint finds the deepest checkpoint matching promptTokens[:maxReuse] and (espOn, espKey).
func findBestCheckpoint(st *SessionState, promptTokens []int32, maxReuse int, espOn bool, espKey string) *PrefixCheckpoint {
	var best *PrefixCheckpoint
	for _, cp := range st.checkpoints {
		if cp.Pos <= 0 || cp.Pos > maxReuse {
			continue
		}
		if cp.ESPOn != espOn || cp.ESPKey != espKey {
			continue
		}
		if best != nil && cp.Pos <= best.Pos {
			continue
		}
		if len(cp.Tokens) < cp.Pos {
			continue
		}
		match := true
		for i := 0; i < cp.Pos; i++ {
			if cp.Tokens[i] != promptTokens[i] {
				match = false
				break
			}
		}
		if match {
			best = cp
		}
	}
	return best
}
