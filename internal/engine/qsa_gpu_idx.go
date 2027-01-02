package engine

import (
	"fmt"
	"math"
	"os"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// gpuDecodeIdxEnabled returns true when GPU-resident Decode QSA Block Indexer is active
// (requires optInFast, compiled pipelines, and SINFERENCE_GPU_DECODE_IDX != "0").
func (e *Engine) gpuDecodeIdxEnabled() bool {
	return e.optInFast && !e.disableGPUDecodeIdx &&
		e.pipeDecIdxNormQ != nil && e.pipeDecIdxPoolTail != nil &&
		e.pipeDecIdxScorer != nil && e.pipeDecIdxTopKHist != nil &&
		e.pipeDecIdxTopKFilter != nil && e.pipeDecIdxTopKFinish != nil &&
		e.scDecIdxQDev != nil && e.scDecIdxQS8 != nil &&
		e.scDecIdxHist != nil && e.scDecIdxCand != nil &&
		e.scDecIdxTailK != nil && e.scDecIdxChosen != nil
}

const decIdxCandCap = 16384

// initGPUDecodeIdx compiles the GPU Decode QSA Block Indexer pipelines (OpSDot Scorer + Multi-WG 0-ULP Top-K)
// and allocates tiny fixed scratch buffers. Score/GroupMax & per-layer S8 pool buffers are grown lazily only when context > 2,051.
func (e *Engine) initGPUDecodeIdx() error {
	e.disableGPUDecodeIdx = (os.Getenv("SINFERENCE_GPU_DECODE_IDX") == "0")
	var err error
	if e.pipeDecIdxNormQ, err = e.hsaCtx.LoadSpec(isa.QSADecodeIdxNormQSpec()); err != nil {
		return fmt.Errorf("QSADecodeIdxNormQ: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxNormQ, "Decode_QSAIdxNormQ")
	if e.pipeDecIdxPoolTail, err = e.hsaCtx.LoadSpec(isa.QSADecodePoolTailS8Spec()); err != nil {
		return fmt.Errorf("QSADecodePoolTailS8: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxPoolTail, "Decode_QSAIdxPoolTailS8")
	if e.pipeDecIdxScorer, err = e.hsaCtx.LoadSpec(isa.QSADecodeScorerSDotSpec()); err == nil {
		e.useSDotDecodeIdx = true
		e.registerPipeline(e.pipeDecIdxScorer, "Decode_QSAIdxScorerSDot")
	} else {
		if e.pipeDecIdxScorer, err = e.hsaCtx.LoadSpec(isa.QSADecodeScorerS8Spec()); err != nil {
			return fmt.Errorf("QSADecodeScorerS8: %w", err)
		}
		e.useSDotDecodeIdx = false
		e.registerPipeline(e.pipeDecIdxScorer, "Decode_QSAIdxScorerS8")
	}
	if e.pipeDecIdxTopK, err = e.hsaCtx.LoadSpec(isa.QSATopKSelectV2Spec()); err != nil {
		return fmt.Errorf("Decode_QSATopKV2: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopK, "Decode_QSAIdxTopKV2")
	if e.pipeDecIdxTopKHist, err = e.hsaCtx.LoadSpec(isa.QSADecodeTopKHistSpec()); err != nil {
		return fmt.Errorf("QSADecodeTopKHist: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKHist, "Decode_QSAIdxTopKHist")
	if e.pipeDecIdxTopKFilter, err = e.hsaCtx.LoadSpec(isa.QSADecodeTopKFilterSpec()); err != nil {
		return fmt.Errorf("QSADecodeTopKFilter: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKFilter, "Decode_QSAIdxTopKFilter")
	if e.pipeDecIdxTopKFinish, err = e.hsaCtx.LoadSpec(isa.QSADecodeTopKFinishSpec()); err != nil {
		return fmt.Errorf("QSADecodeTopKFinish: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKFinish, "Decode_QSAIdxTopKFinish")

	// 1. DEVICE_LOCAL scratch for IdxQ [MaxBatchT, 4, 128] f32 = 32 KiB + packed S8 Q = 9 KiB + Multi-WG TopK Hist/Cand = 2.1 MiB
	qBytes := align64(uint64(MaxBatchT*e.Cfg.IdxHeads*e.Cfg.IdxKeyDim) * 4)
	if e.scDecIdxQDev, err = e.hsaCtx.AllocVRAM(qBytes); err != nil {
		return fmt.Errorf("scDecIdxQDev: %w", err)
	}
	qs8Bytes := align64(uint64(MaxBatchT*e.Cfg.IdxHeads*36) * 4)
	if e.scDecIdxQS8, err = e.hsaCtx.AllocVRAM(qs8Bytes); err != nil {
		return fmt.Errorf("scDecIdxQS8: %w", err)
	}
	histBytes := align64(uint64(MaxBatchT*2052) * 4)
	if e.scDecIdxHist, err = e.hsaCtx.AllocVRAM(histBytes); err != nil {
		return fmt.Errorf("scDecIdxHist: %w", err)
	}
	candBytes := align64(uint64(MaxBatchT*decIdxCandCap*2) * 4)
	if e.scDecIdxCand, err = e.hsaCtx.AllocVRAM(candBytes); err != nil {
		return fmt.Errorf("scDecIdxCand: %w", err)
	}

	// 2. Host-visible tail buffer [12 QSA layers, 3 rows, 128 f32] = 18 KiB (prefer ReBAR, fallback HOST_CACHED)
	tailElems := 12 * 3 * e.Cfg.IdxKeyDim
	tailBytes := align64(uint64(tailElems) * 4)
	e.scDecIdxTailK, err = allocReBAR(e.hsaCtx, tailBytes)
	if err != nil {
		e.scDecIdxTailK, err = e.hsaCtx.AllocHostFine(tailBytes)
		if err != nil {
			return fmt.Errorf("scDecIdxTailK: %w", err)
		}
	}
	pTail := e.scDecIdxTailK.Ptr
	e.hDecIdxTailK = unsafe.Slice((*float32)(pTail), tailElems)

	// 3. HOST_CACHED chosen block IDs [12 QSA layers, MaxBatchT, 512] u32 = 384 KiB (for async post-step KV promotion!)
	chosenElems := 12 * MaxBatchT * 512
	chosenBytes := align64(uint64(chosenElems) * 4)
	if e.scDecIdxChosen, err = e.hsaCtx.AllocHostFine(chosenBytes); err != nil {
		return fmt.Errorf("scDecIdxChosen: %w", err)
	}
	pCh := e.scDecIdxChosen.Ptr
	e.hDecIdxChosen = unsafe.Slice((*uint32)(pCh), chosenElems)
	return nil
}

func (e *Engine) closeGPUDecodeIdx() {
	if e.hsaCtx == nil {
		return
	}
	for _, p := range []*hsa.Kernel{
		e.pipeDecIdxNormQ, e.pipeDecIdxPoolTail, e.pipeDecIdxScorer, e.pipeDecIdxTopK,
		e.pipeDecIdxTopKHist, e.pipeDecIdxTopKFilter, e.pipeDecIdxTopKFinish,
	} {
		if p != nil {
			p.Destroy()
		}
	}
	e.pipeDecIdxNormQ, e.pipeDecIdxPoolTail, e.pipeDecIdxScorer, e.pipeDecIdxTopK = nil, nil, nil, nil
	e.pipeDecIdxTopKHist, e.pipeDecIdxTopKFilter, e.pipeDecIdxTopKFinish = nil, nil, nil
	for _, b := range []*hsa.Buffer{
		e.scDecIdxQDev, e.scDecIdxQS8, e.scDecIdxHist, e.scDecIdxCand,
		e.scDecIdxTailK, e.scDecIdxChosen, e.scDecIdxScores, e.scDecIdxGroupMax,
	} {
		if b != nil {
			b.Free()
		}
	}
	e.scDecIdxQDev, e.scDecIdxQS8, e.scDecIdxHist, e.scDecIdxCand = nil, nil, nil, nil
	e.scDecIdxTailK, e.scDecIdxChosen, e.scDecIdxScores, e.scDecIdxGroupMax = nil, nil, nil, nil
	e.hDecIdxTailK, e.hDecIdxChosen = nil, nil
	e.decIdxCapBlocks = 0
}

// ensureGPUDecodeIdxScoreBufs lazily grows the shared Decode QSA Scores (FP16) & GroupMax (F32) buffers.
// At 32K = 320 KiB; at 1M = 10 MiB total across all 12 layers!
func (e *Engine) ensureGPUDecodeIdxScoreBufs(needBlocks int) error {
	if needBlocks <= e.decIdxCapBlocks && e.scDecIdxScores != nil && e.scDecIdxGroupMax != nil {
		return nil
	}
	capB := max(e.decIdxCapBlocks, 4096)
	for capB < needBlocks {
		capB *= 2
	}
	maxB := (e.maxCtx + 3) / 4
	if capB > maxB {
		capB = maxB
	}
	capGroups := (capB + 7) / 8
	scBytes := align64(uint64(MaxBatchT*capGroups) * 16) // 8 FP16 = 16 B/group
	gmBytes := align64(uint64(MaxBatchT*capGroups) * 4)  // 1 F32 = 4 B/group

	nSc, err := e.hsaCtx.AllocVRAM(scBytes)
	if err != nil {
		return err
	}
	nGM, err := e.hsaCtx.AllocVRAM(gmBytes)
	if err != nil {
		nSc.Free()
		return err
	}
	if e.scDecIdxScores != nil {
		e.scDecIdxScores.Free()
	}
	if e.scDecIdxGroupMax != nil {
		e.scDecIdxGroupMax.Free()
	}
	e.scDecIdxScores = nSc
	e.scDecIdxGroupMax = nGM
	e.decIdxCapBlocks = capB
	e.decIdxBufGen++
	return nil
}

func (e *Engine) shouldUseVRAMForIdxPool(needBlocks int, sz uint64) bool {
	_, freeVRAM := e.QueryVRAMFreeBytes()
	reserve := uint64(256<<20) + sz
	if needBlocks > 65536 && e.kvQuant.IsSealKV() {
		reserve = uint64(768<<20) + sz
	} else if needBlocks > 131072 {
		reserve = uint64(512<<20) + sz
	}
	if e.pf != nil && needBlocks > 65536 && reserve < uint64(384<<20)+sz {
		reserve = uint64(384<<20) + sz
	}
	return freeVRAM > reserve
}

func (e *Engine) copyIdxPoolOnGPU(oldBuf, newBuf *hsa.Buffer, oldSynced int) bool {
	if oldBuf == nil || oldSynced <= 0 || e.kvCB == nil || e.pipeCopyVec4 == nil {
		return false
	}
	if errW := e.waitKVPrefetch(); errW != nil {
		return false
	}
	e.hsaCtx.BeginCmd(e.kvCB)
	e.cmdCopyBytes(e.kvCB, oldBuf.Addr, newBuf.Addr, uint64(oldSynced)*36*4)
	if errE := e.hsaCtx.EndCmd(e.kvCB); errE != nil {
		return false
	}
	return e.hsaCtx.SubmitAndWait(e.kvQueue, e.kvCB) == nil
}

// ensureSessionIdxPoolS8 ensures per-layer packed S8+scale buffer [capB, 36 u32] (144 B/block).
// Prefers ReBAR DEVICE_LOCAL|HOST_VISIBLE (640 GB/s GDDR6 + zero-copy host append) when VRAM headroom permits,
// falling back transparently to HOST_CACHED SysRAM GTT if VRAM is tight.
func (e *Engine) ensureSessionIdxPoolS8(st *SessionState, l int, needBlocks int) error {
	if needBlocks <= st.idxPoolS8Cap[l] && st.idxPoolS8Buf[l] != nil {
		return nil
	}
	capB := max(st.idxPoolS8Cap[l], 4096)
	for capB < needBlocks {
		capB *= 2
	}
	maxB := (e.maxCtx + 3) / 4
	if capB > maxB {
		capB = maxB
	}
	sz := align64(uint64(capB) * 36 * 4)

	var buf *hsa.Buffer
	var err error
	isVRAM := false
	if e.shouldUseVRAMForIdxPool(needBlocks, sz) {
		buf, err = allocReBAR(e.hsaCtx, sz)
		if err == nil {
			isVRAM = true
		}
	}
	if buf == nil {
		buf, err = e.hsaCtx.AllocHostFine(sz)
		if err != nil {
			return fmt.Errorf("idxPoolS8Buf(layer=%d, capB=%d): %w", l, capB, err)
		}
	}
	ptr := buf.Ptr
	newU32 := unsafe.Slice((*uint32)(ptr), capB*36)
	newF32 := unsafe.Slice((*float32)(ptr), capB*36)

	oldBuf := st.idxPoolS8Buf[l]
	oldSynced := min(st.idxPoolS8Synced[l], capB)
	copiedOnGPU := e.copyIdxPoolOnGPU(oldBuf, buf, oldSynced)
	if oldBuf != nil {
		oldBuf.Free()
	}
	st.idxPoolS8Buf[l] = buf
	st.hIdxPoolS8U32[l] = newU32
	st.hIdxPoolS8F32[l] = newF32
	st.idxPoolS8Cap[l] = capB
	st.idxPoolS8VRAM[l] = isVRAM
	if copiedOnGPU {
		st.idxPoolS8Synced[l] = oldSynced
	} else {
		st.idxPoolS8Synced[l] = 0
	}
	st.idxPoolS8Gen++
	return nil
}

// hasGTTIdxPoolS8 returns true if any QSA layer's packed S8 block indexer pool is currently
// residing in SysRAM GTT rather than GDDR6 VRAM.
func (e *Engine) hasGTTIdxPoolS8(st *SessionState) bool {
	if st == nil {
		return false
	}
	for l := 0; l < e.Cfg.BlockCount && l < len(st.idxPoolS8Buf); l++ {
		if e.layers[l].isQSA && st.idxPoolS8Buf[l] != nil && !st.idxPoolS8VRAM[l] {
			return true
		}
	}
	return false
}

type idxPoolCand struct {
	layer  int
	capB   int
	synced int
	sz     uint64
	oldBuf *hsa.Buffer
}

type idxPoolSwap struct {
	c      idxPoolCand
	newBuf *hsa.Buffer
	newU32 []uint32
	newF32 []float32
}

func (e *Engine) collectGTTIdxPoolCands(st *SessionState) ([]idxPoolCand, uint64) {
	var cands []idxPoolCand
	var totalNeed uint64
	for l := 0; l < e.Cfg.BlockCount && l < len(st.idxPoolS8Buf); l++ {
		if !e.layers[l].isQSA || st.idxPoolS8Buf[l] == nil || st.idxPoolS8VRAM[l] {
			continue
		}
		sz := align64(uint64(st.idxPoolS8Cap[l]) * 36 * 4)
		cands = append(cands, idxPoolCand{
			layer:  l,
			capB:   st.idxPoolS8Cap[l],
			synced: st.idxPoolS8Synced[l],
			sz:     sz,
			oldBuf: st.idxPoolS8Buf[l],
		})
		totalNeed += sz
	}
	return cands, totalNeed
}

func (e *Engine) shedSegmentsForIdxPoolLocked(pos int, totalNeed uint64, availEst *uint64, keepReserve uint64, didPrep *bool) int {
	if pos < 131072 || *availEst >= keepReserve+totalNeed {
		return 0
	}
	minKeepSegs := max(int(ceilSegmentBytes(e.vramFloorBytes)/SegmentBytes), 8)
	deficit := keepReserve + totalNeed - *availEst
	wantSegs := min(int((deficit+SegmentBytes-1)/SegmentBytes), 3)
	sysKeepBytes := e.elasticSysRAMKeepMiB << 20
	shrunk := 0
	for range wantSegs {
		if len(e.vramSegs) <= minKeepSegs || ReadMemAvailableBytes() <= sysKeepBytes+(1<<30) {
			break
		}
		if !*didPrep {
			e.prepareElasticOpLocked()
			*didPrep = true
		}
		_, sd, err := e.shrinkTailVRAMSegmentLocked(e.elasticSysRAMKeepMiB)
		if err != nil {
			break
		}
		shrunk++
		*availEst += SegmentBytes
		if sd > 0 {
			break
		}
	}
	return shrunk
}

func (e *Engine) allocIdxPoolSwapBuffers(cands []idxPoolCand, availEst *uint64, keepReserve uint64) ([]idxPoolSwap, uint64) {
	swaps := make([]idxPoolSwap, 0, len(cands))
	var usedBytes uint64
	for _, c := range cands {
		if *availEst < keepReserve+c.sz {
			break
		}
		buf, err := allocReBAR(e.hsaCtx, c.sz)
		if err != nil {
			break
		}
		ptr := buf.Ptr
		swaps = append(swaps, idxPoolSwap{
			c:      c,
			newBuf: buf,
			newU32: unsafe.Slice((*uint32)(ptr), c.capB*36),
			newF32: unsafe.Slice((*float32)(ptr), c.capB*36),
		})
		*availEst -= c.sz
		usedBytes += c.sz
	}
	return swaps, usedBytes
}

func (e *Engine) copyIdxPoolSwapsOnGPU(swaps []idxPoolSwap) bool {
	e.hsaCtx.BeginCmd(e.kvCB)
	for _, sw := range swaps {
		if sw.c.synced > 0 {
			e.cmdCopyBytes(e.kvCB, sw.c.oldBuf.Addr, sw.newBuf.Addr, uint64(sw.c.synced)*36*4)
		}
	}
	if errE := e.hsaCtx.EndCmd(e.kvCB); errE != nil {
		return false
	}
	return e.hsaCtx.SubmitAndWait(e.kvQueue, e.kvCB) == nil
}

// promoteSessionIdxPoolS8ToVRAMLocked promotes any GTT-fallback per-layer S8 indexer pools into
// GDDR6 ReBAR VRAM after transient Prefill buffers are freed, eliminating PCIe bottlenecks during
// long-context Decode (~35 MB/layer x 12 = 420 MB/step). Caller must hold e.elasticMu.
func (e *Engine) promoteSessionIdxPoolS8ToVRAMLocked(st *SessionState, availEst *uint64, keepReserve uint64, didPrep *bool) (promoted int, shrunkSegs int, usedBytes uint64) {
	if st == nil || e.hsaCtx == nil || e.kvCB == nil || e.pipeCopyVec4 == nil {
		return 0, 0, 0
	}
	cands, totalNeed := e.collectGTTIdxPoolCands(st)
	if len(cands) == 0 {
		return 0, 0, 0
	}
	if st.Pos >= 524288 && e.kvQuant.IsSealKV() && keepReserve < (768<<20) {
		keepReserve = 768 << 20
	} else if st.Pos >= 786432 && keepReserve < (600<<20) {
		keepReserve = 600 << 20
	}
	shrunkSegs = e.shedSegmentsForIdxPoolLocked(st.Pos, totalNeed, availEst, keepReserve, didPrep)
	swaps, usedBytes := e.allocIdxPoolSwapBuffers(cands, availEst, keepReserve)
	if len(swaps) == 0 {
		return 0, shrunkSegs, 0
	}
	if !*didPrep {
		e.prepareElasticOpLocked()
		*didPrep = true
	}
	_ = e.waitKVPrefetch()
	if !e.copyIdxPoolSwapsOnGPU(swaps) {
		for _, sw := range swaps {
			sw.newBuf.Free()
			*availEst += sw.c.sz
		}
		return 0, shrunkSegs, 0
	}
	for _, sw := range swaps {
		l := sw.c.layer
		sw.c.oldBuf.Free()
		st.idxPoolS8Buf[l] = sw.newBuf
		st.hIdxPoolS8U32[l] = sw.newU32
		st.hIdxPoolS8F32[l] = sw.newF32
		st.idxPoolS8VRAM[l] = true
		promoted++
	}
	st.idxPoolS8Gen++
	return promoted, shrunkSegs, usedBytes
}

// promoteSessionIdxPoolS8ToVRAM is the standalone lock-acquiring wrapper invoked when a Decode
// step grows idxPoolS8Buf onto GTT outside of Prefill reclaim.
func (e *Engine) promoteSessionIdxPoolS8ToVRAM(st *SessionState) {
	if e.ownRegionShed || !e.hasGTTIdxPoolS8(st) {
		return
	}
	e.elasticMu.Lock()
	defer e.elasticMu.Unlock()
	keepReserve := uint64(384 << 20)
	if e.keepVRAMMiB > 384 {
		keepReserve = e.keepVRAMMiB << 20
	}
	_, availEst := e.QueryVRAMFreeBytes()
	didPrep := false
	_, shrunk, _ := e.promoteSessionIdxPoolS8ToVRAMLocked(st, &availEst, keepReserve, &didPrep)
	if shrunk > 0 {
		e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
	}
}

// syncSessionIdxPoolS8PackOnly quantizes & packs [cur..totalB-1] into an ALREADY-ALLOCATED st.idxPoolS8Buf[l]
// using pure CPU + mapped memory writes (zero GPU API calls -> safe to overlap asynchronously behind GDN layers!).
func (e *Engine) syncSessionIdxPoolS8PackOnly(st *SessionState, l int, maxWorkers int) bool {
	kd := e.Cfg.IdxKeyDim
	totalB := len(st.idxPooled[l]) / kd
	if st.idxPoolS8Buf[l] == nil || st.idxPoolS8Cap[l] < totalB {
		return false
	}
	if st.idxPoolS8Synced[l] > totalB {
		st.idxPoolS8Synced[l] = totalB
	}
	cur := st.idxPoolS8Synced[l]
	if cur >= totalB {
		return false
	}
	// Quantize st.idxPooled[l][cur..totalB-1] directly in 16-block L1 stack tiles -> burst WC copy into dstU32!
	// Avoids allocating 384-768 MiB of Go heap shadow slices (st.idxPooledS8) -> eliminates ~90 ms Go GC Mark Assist pauses!
	srcF32 := st.idxPooled[l]
	dstU32 := st.hIdxPoolS8U32[l]

	nNew := totalB - cur
	packRange := func(lo, hi int) {
		var tmpS8 [16 * 128]int8
		var tmpSc [16]float32
		var tmp [16 * 36]uint32
		for b := lo; b < hi; {
			n := min(hi-b, 16)
			cpuexec.QuantizeBlocksS8(srcF32[b*128:(b+n)*128], tmpS8[:n*128], tmpSc[:n], n, 128)
			for i := 0; i < n; i++ {
				tBase := i * 36
				srcU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&tmpS8[i*128])), 32)
				copy(tmp[tBase:tBase+32], srcU32)
				tmp[tBase+32] = math.Float32bits(tmpSc[i])
				tmp[tBase+33] = 0
				tmp[tBase+34] = 0
				tmp[tBase+35] = 0
			}
			copy(dstU32[b*36:(b+n)*36], tmp[:n*36])
			b += n
		}
	}
	if nNew < 4096 || maxWorkers <= 1 {
		packRange(cur, totalB)
	} else {
		nW := maxWorkers
		blk := (nNew + nW - 1) / nW
		var wg sync.WaitGroup
		for w := range nW {
			lo := cur + w*blk
			if lo >= totalB {
				break
			}
			hi := min(lo+blk, totalB)
			wg.Add(1)
			go func(lo, hi int) {
				defer wg.Done()
				packRange(lo, hi)
			}(lo, hi)
		}
		wg.Wait()
	}
	st.idxPoolS8Synced[l] = totalB
	return true
}

// syncSessionIdxPoolS8 incrementally packs any unsynced CPU S8 indexer blocks [synced..totalB-1] into GPU idxPoolS8Buf[l].
// During steady Decode, QSADecodePoolTailS8 updates idxPoolS8Buf[l] directly on GPU, so synced == totalB -> 0.000 ms!
func (e *Engine) syncSessionIdxPoolS8(st *SessionState, l int, needBlocks int) error {
	kd := e.Cfg.IdxKeyDim
	totalB := len(st.idxPooled[l]) / kd
	if needBlocks < totalB {
		needBlocks = totalB
	}
	if needBlocks == 0 {
		needBlocks = 1
	}
	if err := e.ensureSessionIdxPoolS8(st, l, needBlocks); err != nil {
		return err
	}
	e.syncSessionIdxPoolS8PackOnly(st, l, 8)
	return nil
}

func (e *Engine) closeSessionIdxPoolS8(st *SessionState) {
	if st == nil || e.hsaCtx == nil {
		return
	}
	for l := range st.idxPoolS8Buf {
		if st.idxPoolS8Buf[l] != nil {
			st.idxPoolS8Buf[l].Free()
			st.idxPoolS8Buf[l] = nil
			st.hIdxPoolS8U32[l] = nil
			st.hIdxPoolS8F32[l] = nil
			st.idxPoolS8Cap[l] = 0
			st.idxPoolS8Synced[l] = 0
			st.idxPoolS8VRAM[l] = false
		}
	}
	st.idxPoolS8Gen++
}

func (e *Engine) resetSessionIdxPoolS8(st *SessionState) {
	if st == nil || e.hsaCtx == nil {
		return
	}
	for l := range st.idxPoolS8Buf {
		st.idxPoolS8Synced[l] = 0
		// Return oversized (>32K) GPU indexer pools after long sessions immediately
		if st.idxPoolS8Cap[l] > 8192 && st.idxPoolS8Buf[l] != nil {
			st.idxPoolS8Buf[l].Free()
			st.idxPoolS8Buf[l] = nil
			st.hIdxPoolS8U32[l] = nil
			st.hIdxPoolS8F32[l] = nil
			st.idxPoolS8Cap[l] = 0
			st.idxPoolS8VRAM[l] = false
			st.idxPoolS8Gen++
		}
	}
}

// sessGPUIdxBDASig computes a signature of all GPU Decode Indexer buffer BDAs so preRecChain47Long
// automatically re-records whenever any per-layer idxPoolS8Buf or scratch score buffer reallocates.
func (e *Engine) sessGPUIdxBDASig(st *SessionState) uint64 {
	if e.scDecIdxScores == nil || e.scDecIdxGroupMax == nil {
		return 0
	}
	sig := e.scDecIdxScores.Addr ^ (e.scDecIdxGroupMax.Addr << 7) ^ (st.idxPoolS8Gen * 0x9e3779b97f4a7c15) ^ (e.decIdxBufGen * 0xbf58476d1ce4e5b9)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		if st.idxPoolS8Buf[l] == nil {
			return 0
		}
		sig ^= st.idxPoolS8Buf[l].Addr + uint64(l+1)*0x517cc1b727220a95
	}
	if sig == 0 {
		sig = 1
	}
	return sig
}

// prepareGPUDecodeIdxStep synchronizes all 12 QSA layers' GPU S8 pools, copies trailing unpooled raw K rows
// (0..3 rows/layer <= 18 KiB total), and ensures Score/GroupMax buffers cover (basePos+T)/4 blocks.
func (e *Engine) prepareGPUDecodeIdxStep(st *SessionState, basePos, T int) error {
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	needBlocks := (basePos + T) / cfg.CompressRatio
	if err := e.ensureGPUDecodeIdxScoreBufs(needBlocks + 4); err != nil {
		return err
	}
	rem := basePos & 3
	tailStart := basePos - rem
	for l := 0; l < cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		if err := e.syncSessionIdxPoolS8(st, l, needBlocks+4); err != nil {
			return err
		}
		if rem > 0 {
			qIdx := e.qsaLayerIdx[l]
			dstBase := qIdx * 3 * kd
			for r := range rem {
				row := st.idxKRaw[l].Get(tailStart + r)
				if row != nil {
					copy(e.hDecIdxTailK[dstBase+r*kd:dstBase+(r+1)*kd], row)
				} else {
					clear(e.hDecIdxTailK[dstBase+r*kd : dstBase+(r+1)*kd])
				}
			}
		}
	}
	if st.idxPoolPromoteTriedGen != st.idxPoolS8Gen && e.hasGTTIdxPoolS8(st) {
		e.promoteSessionIdxPoolS8ToVRAM(st)
		st.idxPoolPromoteTriedGen = st.idxPoolS8Gen
	}
	return nil
}

type gpuDecodeIdxArgs struct {
	st             *SessionState
	layer          int
	T              int
	idxKCurBDA     uint64
	liveBasePosBDA uint64
	basePos        int
	pos3DAddr      uint64
}

// cmdGPUDecodeIdx records the 4-dispatch GPU Block Indexer chain inside a QSA command buffer:
//  1. QSADecodePoolTailS8 (append any newly completed 4-token blocks into idxPoolS8Buf[l])
//  2. QSADecodeIdxNormQ   (in-place RMSNorm + Partial YaRN RoPE on scDecIdxQDev)
//  3. QSADecodeScorerS8   (fixed 512-WG grid-stride S8 dot + ReLU -> FP16 Scores + GroupMax)
//  4. QSATopKSelectV2     (exact Top-512 -> e.scSel + e.scWidths + e.scDecIdxChosen[qIdx])
//
// When liveBasePosBDA != 0, all dispatches read basePos dynamically (100% compatible with preRecChain47Long!).
func (e *Engine) cmdGPUDecodeIdx(cb *hsa.PM4Recorder, a gpuDecodeIdxArgs) {
	cfg := &e.Cfg
	gl := &e.layers[a.layer]
	qIdx := e.qsaLayerIdx[a.layer]
	nBlocks := (a.basePos + a.T) / cfg.CompressRatio

	tailBDA := e.scDecIdxTailK.Addr + uint64(qIdx)*uint64(3*cfg.IdxKeyDim*4)
	chosenBDA := e.scDecIdxChosen.Addr + uint64(qIdx)*uint64(MaxBatchT*512*4)

	pcTail := isa.QSADecodePoolTailPushConst{
		TailKAddr:       tailBDA,
		CurKAddr:        a.idxKCurBDA,
		NormWAddr:       gl.idxKNormGPU,
		DstS8Addr:       a.st.idxPoolS8Buf[a.layer].Addr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		LiveBasePosAddr: a.liveBasePosBDA,
		BasePos:         uint32(a.basePos),
		T:               uint32(a.T),
		Eps:             float32(cfg.RMSNormEps),
		RoPEMScale:      e.ropeMScale,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxPoolTail, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), hsa.D3(uint32((a.T+3)/4+1), 1, 1))

	qs8BDA := uint64(0)
	scorerQAddr := e.scDecIdxQDev.Addr
	if e.useSDotDecodeIdx && e.scDecIdxQS8 != nil {
		qs8BDA = e.scDecIdxQS8.Addr
		scorerQAddr = e.scDecIdxQS8.Addr
	}
	pcNQ := isa.QSADecodeIdxNormQPushConst{
		QAddr:           e.scDecIdxQDev.Addr,
		NormWAddr:       gl.idxQNormGPU,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		LiveBasePosAddr: a.liveBasePosBDA,
		Pos3DAddr:       a.pos3DAddr,
		BasePos:         uint32(a.basePos),
		T:               uint32(a.T),
		Eps:             float32(cfg.RMSNormEps),
		RoPEMScale:      e.ropeMScale,
		QS8Addr:         qs8BDA,
		HistZeroAddr:    e.scDecIdxHist.Addr,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxNormQ, unsafe.Pointer(&pcNQ), uint64(uint32(unsafe.Sizeof(pcNQ))), hsa.D3(1, uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	pcSc := isa.QSADecodeScorerS8PushConst{
		IdxQAddr:        scorerQAddr,
		PoolS8Addr:      a.st.idxPoolS8Buf[a.layer].Addr,
		ScoresAddr:      e.scDecIdxScores.Addr,
		GroupMaxAddr:    e.scDecIdxGroupMax.Addr,
		LiveBasePosAddr: a.liveBasePosBDA,
		BasePos:         uint32(a.basePos),
		T:               uint32(a.T),
		NBlocks:         uint32(nBlocks),
		GridStride:      512,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxScorer, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(512, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	pcMTK := isa.QSADecodeTopKPushConst{
		ScoresAddr:       e.scDecIdxScores.Addr,
		GroupMaxAddr:     e.scDecIdxGroupMax.Addr,
		HistBufAddr:      e.scDecIdxHist.Addr,
		CandBufAddr:      e.scDecIdxCand.Addr,
		SelAddr:          e.scSel.Addr,
		WidthsAddr:       e.scWidths.Addr,
		ChosenBlocksAddr: chosenBDA,
		LiveBasePosAddr:  a.liveBasePosBDA,
		BasePos:          uint32(a.basePos),
		T:                uint32(a.T),
		NBlocks:          uint32(nBlocks),
		ResidentCells:    0,
		SelStride:        QSASelStride,
		TopKBlocks:       uint32(cfg.IdxTopK / cfg.CompressRatio),
		NumPartWGs:       64,
		CandCap:          decIdxCandCap,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKHist, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(64, uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKFilter, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(64, uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeDecIdxTopKFinish, unsafe.Pointer(&pcMTK), uint64(uint32(unsafe.Sizeof(pcMTK))), hsa.D3(uint32(a.T), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

// cmdQSAAttentionDecode dispatches QSA decode attention for T tokens (1..MaxBatchT).
// For INT8 KV caches (KVFlags bits 1..2 == 0, including MTP flat INT8 KV), uses the 2-stage
// GQA-grouped (12:1) Split-KV kernel (~4.9x faster at T=1, ~2x at T=4, 12x less KV & GTT traffic),
// falling back to QSAAttentionBatchV2 / QSAAttentionQuant otherwise.
func (e *Engine) cmdQSAAttentionDecode(cb *hsa.PM4Recorder, pc *isa.QSAAttentionBatchPushConst, T int) {
	cfg := &e.Cfg
	if (pc.KVFlags & 6) != 0 {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnQuant, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3(uint32(cfg.NHead), uint32(T), 1))
		return
	}
	if e.pipeQSAAttnSplitS1 != nil && e.pipeQSAAttnSplitS2 != nil && e.scQSASplitPart != nil && T >= 1 && T <= MaxBatchT && cfg.NHead == 24 && cfg.NHeadKV == 2 && cfg.HeadDim == 256 {
		numSplits := uint32(16)
		if T <= 2 {
			numSplits = 32
		}
		pcS1 := *pc
		pcS1.OutAddr = e.scQSASplitPart.Addr
		pcS1.Pad = numSplits
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnSplitS1, unsafe.Pointer(&pcS1), uint64(uint32(unsafe.Sizeof(pcS1))), hsa.D3(uint32(cfg.NHeadKV), uint32(T), numSplits))
		e.hsaCtx.RecordBarrierCompute(cb)
		pcS2 := isa.QSAAttentionSplitReducePushConst{
			PartAddr:  e.scQSASplitPart.Addr,
			QFullAddr: pc.QFullAddr,
			OutAddr:   pc.OutAddr,
			NumSplits: numSplits,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnSplitS2, unsafe.Pointer(&pcS2), uint64(uint32(unsafe.Sizeof(pcS2))), hsa.D3(uint32(cfg.NHead), uint32(T), 1))
		return
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnBatch, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3(uint32(cfg.NHead), uint32(T), 1))
}

type kvPromoteSpan struct {
	layer int
	off   int
	cnt   int
}

type kvPromoteScratch struct {
	missLog  []int32
	missSlot []uint32
	hits     int
	misses   int
}

func (e *Engine) pinActiveAndAnchorPages(ks *kvLayerStore, pStart, pEnd int, gen uint32) {
	for p := pStart; p <= pEnd; p++ {
		if p < len(ks.pageToSlot) {
			if s := ks.pageToSlot[p]; s >= 0 {
				ks.slotPinGen[s] = ks.pinGen
				ks.slotRef[s] = 1
			}
		}
		e.qsaNeedGen[p] = gen
	}
	for p := 0; p < 64 && p < pStart; p++ {
		if s := ks.pageToSlot[p]; s >= 0 {
			ks.slotPinGen[s] = ks.pinGen
			ks.slotRef[s] = 1
		}
	}
}

func (e *Engine) collectKVPromoteLayer(st *SessionState, l, basePos, T, maxPromote int, out *kvPromoteScratch) int {
	ks := st.kvLayers[l]
	if ks == nil || ks.sysSegCount == 0 {
		return 0
	}
	e.qsaNeedCur++
	if e.qsaNeedCur == 0 {
		clear(e.qsaNeedGen)
		e.qsaNeedCur = 1
	}
	gen := e.qsaNeedCur
	ks.BeginPinGroup()
	pStart := basePos / 4
	pEnd := (basePos + T - 1) / 4
	e.pinActiveAndAnchorPages(ks, pStart, pEnd, gen)
	if basePos+1 <= e.Cfg.IdxTopK+e.Cfg.CompressRatio-1 {
		return 0
	}
	sealMinP, sealMaxP := 0, ks.touchedPages
	if e.kvQuant.IsSealKV() && l < len(st.sealLayers) && st.sealLayers[l] != nil {
		sealMinP = isa.SealKVSinkTokens / 4
		sealMaxP = st.sealLayers[l].sealedEnd / 4
	}
	qIdx := e.qsaLayerIdx[l]
	baseOff := qIdx * MaxBatchT * 512
	row := e.hDecIdxChosen[baseOff : baseOff+512]
	layerMiss := 0
	for _, b32 := range row {
		p := int(b32)
		if p < sealMinP || p >= sealMaxP || p >= ks.touchedPages || p >= len(e.qsaNeedGen) || e.qsaNeedGen[p] == gen {
			continue
		}
		e.qsaNeedGen[p] = gen
		if s := ks.pageToSlot[p]; s >= 0 {
			ks.slotPinGen[s] = ks.pinGen
			ks.slotRef[s] = 1
			out.hits++
			continue
		}
		out.misses++
		if layerMiss >= maxPromote {
			continue
		}
		if vSlot, wasMiss := ks.PinOrAlloc(int32(p)); wasMiss {
			out.missLog = append(out.missLog, int32(p))
			out.missSlot = append(out.missSlot, uint32(vSlot))
			layerMiss++
		}
	}
	return layerMiss
}

func (e *Engine) submitKVPromoteBatch(st *SessionState, spans []kvPromoteSpan, missLog []int32, missSlot []uint32) {
	if err := e.ensureKVIndexMaps(len(missLog)); err != nil {
		return
	}
	for i, lp := range missLog {
		e.hKVLogMap[i] = uint32(lp)
		e.hKVSlotMap[i] = missSlot[i]
	}
	e.hsaCtx.BeginCmd(e.kvCB)
	for _, sp := range spans {
		offBytes := uint64(sp.off) * 4
		pc := e.kvDirectTransferPC(st, sp.layer, e.kvSlotMapBuf.Addr+offBytes, e.kvLogMapBuf.Addr+offBytes, 0, sp.cnt)
		_ = e.hsaCtx.RecordDispatch(e.kvCB, e.pipeKVScatter, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(sp.cnt), 1, 1))
	}
	if err := e.hsaCtx.EndCmd(e.kvCB); err != nil {
		return
	}
	e.kvSemSeq++
	sig := e.kvSemSeq
	if err := e.hsaCtx.SubmitTimeline(e.kvQueue, e.kvCB, nil, 0, e.kvSem, sig); err != nil {
		return
	}
	e.kvPrefetchSig = sig
	e.kvPrefetchLayer = -2
}

// scheduleAsyncKVPromote inspects the GPU-selected chosenBlocks across all 12 QSA layers after a >32K forward step,
// pins/allocates VRAM slots for any pages that missed VRAM (and fell back to SysRAM GTT during attention),
// and launches ONE asynchronous Queue-2 KVPageScatter batch overlapped completely with MTP draft & host work!
func (e *Engine) scheduleAsyncKVPromote(st *SessionState, basePos, T int, prof *DecodeProfile) {
	if basePos+T <= st.residentCells || e.hDecIdxChosen == nil {
		return
	}
	step := st.kvPromoteStep
	st.kvPromoteStep++
	if (step & 3) != 0 {
		return
	}
	var t0 time.Time
	if prof != nil {
		t0 = time.Now()
	}
	if err := e.waitKVPrefetch(); err != nil {
		return
	}
	maxP := (basePos+T)/4 + 4
	if len(e.qsaNeedGen) <= maxP {
		e.qsaNeedGen = make([]uint32, max(maxP+1024, len(e.qsaNeedGen)*2))
	}
	maxPromote := 128
	if step == 0 {
		maxPromote = 512
	}
	var spans [12]kvPromoteSpan
	nSpans := 0
	sc := kvPromoteScratch{
		missLog:  e.kvMissLogScratch[:0],
		missSlot: e.kvMissSlotScratch[:0],
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		spanOff := len(sc.missLog)
		if layerMiss := e.collectKVPromoteLayer(st, l, basePos, T, maxPromote, &sc); layerMiss > 0 {
			spans[nSpans] = kvPromoteSpan{layer: l, off: spanOff, cnt: layerMiss}
			nSpans++
		}
	}
	e.kvMissLogScratch = sc.missLog
	e.kvMissSlotScratch = sc.missSlot
	if prof != nil {
		prof.KVPageHits += int64(sc.hits)
		prof.KVPageMisses += int64(sc.misses)
	}
	if len(sc.missLog) > 0 {
		e.submitKVPromoteBatch(st, spans[:nSpans], sc.missLog, sc.missSlot)
	}
	if prof != nil {
		prof.KVPrepMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
}
