package engine

import (
	"fmt"
	"math"
	"os"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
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
	if e.pipeDecIdxNormQ, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeIdxNormQShader(), uint32(unsafe.Sizeof(spirv.QSADecodeIdxNormQPushConst{})), 32); err != nil {
		return fmt.Errorf("QSADecodeIdxNormQ: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxNormQ, "Decode_QSAIdxNormQ")
	if e.pipeDecIdxPoolTail, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodePoolTailS8Shader(), uint32(unsafe.Sizeof(spirv.QSADecodePoolTailPushConst{})), 32); err != nil {
		return fmt.Errorf("QSADecodePoolTailS8: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxPoolTail, "Decode_QSAIdxPoolTailS8")
	if e.pipeDecIdxScorer, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeScorerSDotShader(), uint32(unsafe.Sizeof(spirv.QSADecodeScorerS8PushConst{})), 32); err == nil {
		e.useSDotDecodeIdx = true
		e.registerPipeline(e.pipeDecIdxScorer, "Decode_QSAIdxScorerSDot")
	} else {
		if e.pipeDecIdxScorer, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeScorerS8Shader(), uint32(unsafe.Sizeof(spirv.QSADecodeScorerS8PushConst{})), 32); err != nil {
			return fmt.Errorf("QSADecodeScorerS8: %w", err)
		}
		e.useSDotDecodeIdx = false
		e.registerPipeline(e.pipeDecIdxScorer, "Decode_QSAIdxScorerS8")
	}
	if e.pipeDecIdxTopK, err = e.vkCtx.CreateComputePipeline(spirv.QSATopKSelectV2Shader(), uint32(unsafe.Sizeof(spirv.QSAScorerPushConst{})), 32); err != nil {
		return fmt.Errorf("Decode_QSATopKV2: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopK, "Decode_QSAIdxTopKV2")
	tkSz := uint32(unsafe.Sizeof(spirv.QSADecodeTopKPushConst{}))
	if e.pipeDecIdxTopKHist, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeTopKHistShader(), tkSz, 32); err != nil {
		return fmt.Errorf("QSADecodeTopKHist: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKHist, "Decode_QSAIdxTopKHist")
	if e.pipeDecIdxTopKFilter, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeTopKFilterShader(), tkSz, 32); err != nil {
		return fmt.Errorf("QSADecodeTopKFilter: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKFilter, "Decode_QSAIdxTopKFilter")
	if e.pipeDecIdxTopKFinish, err = e.vkCtx.CreateComputePipeline(spirv.QSADecodeTopKFinishShader(), tkSz, 32); err != nil {
		return fmt.Errorf("QSADecodeTopKFinish: %w", err)
	}
	e.registerPipeline(e.pipeDecIdxTopKFinish, "Decode_QSAIdxTopKFinish")

	// 1. DEVICE_LOCAL scratch for IdxQ [MaxBatchT, 4, 128] f32 = 32 KiB + packed S8 Q = 9 KiB + Multi-WG TopK Hist/Cand = 2.1 MiB
	qBytes := align64(uint64(MaxBatchT*e.Cfg.IdxHeads*e.Cfg.IdxKeyDim) * 4)
	if e.scDecIdxQDev, err = e.vkCtx.CreateBuffer(qBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("scDecIdxQDev: %w", err)
	}
	qs8Bytes := align64(uint64(MaxBatchT*e.Cfg.IdxHeads*36) * 4)
	if e.scDecIdxQS8, err = e.vkCtx.CreateBuffer(qs8Bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("scDecIdxQS8: %w", err)
	}
	histBytes := align64(uint64(MaxBatchT*2052) * 4)
	if e.scDecIdxHist, err = e.vkCtx.CreateBuffer(histBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("scDecIdxHist: %w", err)
	}
	candBytes := align64(uint64(MaxBatchT*decIdxCandCap*2) * 4)
	if e.scDecIdxCand, err = e.vkCtx.CreateBuffer(candBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("scDecIdxCand: %w", err)
	}

	// 2. Host-visible tail buffer [12 QSA layers, 3 rows, 128 f32] = 18 KiB (prefer ReBAR, fallback HOST_CACHED)
	tailElems := 12 * 3 * e.Cfg.IdxKeyDim
	tailBytes := align64(uint64(tailElems) * 4)
	e.scDecIdxTailK, err = e.vkCtx.CreateBuffer(tailBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		e.scDecIdxTailK, err = e.vkCtx.CreateBuffer(tailBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return fmt.Errorf("scDecIdxTailK: %w", err)
		}
	}
	pTail, err := e.vkCtx.MapBuffer(e.scDecIdxTailK)
	if err != nil {
		return fmt.Errorf("map scDecIdxTailK: %w", err)
	}
	e.hDecIdxTailK = unsafe.Slice((*float32)(pTail), tailElems)

	// 3. HOST_CACHED chosen block IDs [12 QSA layers, MaxBatchT, 512] u32 = 384 KiB (for async post-step KV promotion!)
	chosenElems := 12 * MaxBatchT * 512
	chosenBytes := align64(uint64(chosenElems) * 4)
	if e.scDecIdxChosen, err = e.vkCtx.CreateBuffer(chosenBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		return fmt.Errorf("scDecIdxChosen: %w", err)
	}
	pCh, err := e.vkCtx.MapBuffer(e.scDecIdxChosen)
	if err != nil {
		return fmt.Errorf("map scDecIdxChosen: %w", err)
	}
	e.hDecIdxChosen = unsafe.Slice((*uint32)(pCh), chosenElems)
	return nil
}

func (e *Engine) closeGPUDecodeIdx() {
	if e.vkCtx == nil {
		return
	}
	for _, p := range []*vk.ComputePipeline{
		e.pipeDecIdxNormQ, e.pipeDecIdxPoolTail, e.pipeDecIdxScorer, e.pipeDecIdxTopK,
		e.pipeDecIdxTopKHist, e.pipeDecIdxTopKFilter, e.pipeDecIdxTopKFinish,
	} {
		if p != nil {
			e.vkCtx.DestroyComputePipeline(p)
		}
	}
	e.pipeDecIdxNormQ, e.pipeDecIdxPoolTail, e.pipeDecIdxScorer, e.pipeDecIdxTopK = nil, nil, nil, nil
	e.pipeDecIdxTopKHist, e.pipeDecIdxTopKFilter, e.pipeDecIdxTopKFinish = nil, nil, nil
	for _, b := range []*vk.Buffer{
		e.scDecIdxQDev, e.scDecIdxQS8, e.scDecIdxHist, e.scDecIdxCand,
		e.scDecIdxTailK, e.scDecIdxChosen, e.scDecIdxScores, e.scDecIdxGroupMax,
	} {
		if b != nil {
			e.vkCtx.DestroyBuffer(b)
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
	capB := 4096
	if e.decIdxCapBlocks > capB {
		capB = e.decIdxCapBlocks
	}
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

	nSc, err := e.vkCtx.CreateBuffer(scBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return err
	}
	nGM, err := e.vkCtx.CreateBuffer(gmBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		e.vkCtx.DestroyBuffer(nSc)
		return err
	}
	if e.scDecIdxScores != nil {
		e.vkCtx.DestroyBuffer(e.scDecIdxScores)
	}
	if e.scDecIdxGroupMax != nil {
		e.vkCtx.DestroyBuffer(e.scDecIdxGroupMax)
	}
	e.scDecIdxScores = nSc
	e.scDecIdxGroupMax = nGM
	e.decIdxCapBlocks = capB
	e.decIdxBufGen++
	return nil
}

// ensureSessionIdxPoolS8 ensures per-layer packed S8+scale buffer [capB, 36 u32] (144 B/block).
// Prefers ReBAR DEVICE_LOCAL|HOST_VISIBLE (640 GB/s GDDR6 + zero-copy host append) when VRAM headroom permits,
// falling back transparently to HOST_CACHED SysRAM GTT if VRAM is tight.
func (e *Engine) ensureSessionIdxPoolS8(st *SessionState, l int, needBlocks int) error {
	if needBlocks <= st.idxPoolS8Cap[l] && st.idxPoolS8Buf[l] != nil {
		return nil
	}
	capB := 4096
	if st.idxPoolS8Cap[l] > capB {
		capB = st.idxPoolS8Cap[l]
	}
	for capB < needBlocks {
		capB *= 2
	}
	maxB := (e.maxCtx + 3) / 4
	if capB > maxB {
		capB = maxB
	}
	sz := align64(uint64(capB) * 36 * 4)

	// Decide VRAM (ReBAR) vs GTT based on live free VRAM.
	// During >256K Prefill (e.pf != nil), reserve 768 MiB so 1M kvPfStage (975 MiB) never starves or spills hot VRAM experts;
	// copying compact S8 (33 MiB) from HOST_CACHED GTT takes <0.8 ms/layer vs >600 ms for expert spilling!
	useVRAM := false
	_, freeVRAM := e.QueryVRAMFreeBytes()
	reserve := uint64(256<<20) + sz
	if e.pf != nil && needBlocks > 65536 {
		// Preserve >= 384 MiB vkFree headroom so AMDGPU TTM never evicts ws.Buf10K/RFull and ensureQSAScoreBuffers never spills!
		reserve = uint64(384<<20) + sz
	}
	if freeVRAM > reserve {
		useVRAM = true
	}

	var buf *vk.Buffer
	var err error
	isVRAM := false
	if useVRAM {
		buf, err = e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err == nil {
			isVRAM = true
		}
	}
	if buf == nil {
		buf, err = e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return fmt.Errorf("idxPoolS8Buf(layer=%d, capB=%d): %w", l, capB, err)
		}
	}
	ptr, err := e.vkCtx.MapBuffer(buf)
	if err != nil {
		e.vkCtx.DestroyBuffer(buf)
		return err
	}
	newU32 := unsafe.Slice((*uint32)(ptr), capB*36)
	newF32 := unsafe.Slice((*float32)(ptr), capB*36)

	// Preserve already-synced blocks on 2x growth via fast GPU-to-GPU copy (0.03 ms on GDDR6 vs 30+ ms CPU WC repack!)
	oldBuf := st.idxPoolS8Buf[l]
	oldSynced := st.idxPoolS8Synced[l]
	if oldSynced > capB {
		oldSynced = capB
	}
	copiedOnGPU := false
	if oldBuf != nil && oldSynced > 0 && e.kvCB != nil && e.pipeCopyVec4 != nil {
		if errW := e.waitKVPrefetch(); errW == nil {
			if errB := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); errB == nil {
				e.cmdCopyBytes(e.kvCB, oldBuf.BDA, buf.BDA, uint64(oldSynced)*36*4)
				if errE := e.vkCtx.EndCmd(e.kvCB); errE == nil {
					if errS := e.vkCtx.SubmitAndWait(e.kvQueue, e.kvCB); errS == nil {
						copiedOnGPU = true
					}
				}
			}
		}
	}
	if oldBuf != nil {
		e.vkCtx.DestroyBuffer(oldBuf)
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

// promoteSessionIdxPoolS8ToVRAMLocked promotes any GTT-fallback per-layer S8 indexer pools into
// GDDR6 ReBAR VRAM after transient Prefill buffers are freed, eliminating PCIe bottlenecks during
// long-context Decode (~35 MB/layer x 12 = 420 MB/step). Caller must hold e.elasticMu.
func (e *Engine) promoteSessionIdxPoolS8ToVRAMLocked(st *SessionState, availEst *uint64, keepReserve uint64, didPrep *bool) (promoted int, shrunkSegs int, usedBytes uint64) {
	if st == nil || e.vkCtx == nil || e.kvCB == nil || e.pipeCopyVec4 == nil {
		return 0, 0, 0
	}
	type cand struct {
		layer  int
		capB   int
		synced int
		sz     uint64
		oldBuf *vk.Buffer
	}
	var cands []cand
	var totalNeed uint64
	for l := 0; l < e.Cfg.BlockCount && l < len(st.idxPoolS8Buf); l++ {
		if !e.layers[l].isQSA || st.idxPoolS8Buf[l] == nil || st.idxPoolS8VRAM[l] {
			continue
		}
		sz := align64(uint64(st.idxPoolS8Cap[l]) * 36 * 4)
		cands = append(cands, cand{
			layer:  l,
			capB:   st.idxPoolS8Cap[l],
			synced: st.idxPoolS8Synced[l],
			sz:     sz,
			oldBuf: st.idxPoolS8Buf[l],
		})
		totalNeed += sz
	}
	if len(cands) == 0 {
		return 0, 0, 0
	}

	// For >=128K contexts, 12x GTT idxPoolS8 scans cost ~5-8 ms/step on PCIe whereas shedding
	// 1-2 cold tail expert segments (512 MiB -> SysRAM, 0 SSD drops) costs <0.2 ms/step.
	if st.Pos >= 131072 && *availEst < keepReserve+totalNeed {
		minKeepSegs := int(ceilSegmentBytes(e.vramFloorBytes) / SegmentBytes)
		if minKeepSegs < 8 {
			minKeepSegs = 8
		}
		deficit := keepReserve + totalNeed - *availEst
		wantSegs := int((deficit + SegmentBytes - 1) / SegmentBytes)
		if wantSegs > 3 {
			wantSegs = 3
		}
		sysKeepBytes := e.elasticSysRAMKeepMiB << 20
		for i := 0; i < wantSegs; i++ {
			if len(e.vramSegs) <= minKeepSegs || ReadMemAvailableBytes() <= sysKeepBytes+(1<<30) {
				break
			}
			if !*didPrep {
				e.prepareElasticOpLocked()
				*didPrep = true
			}
			if _, sd, err := e.shrinkTailVRAMSegmentLocked(e.elasticSysRAMKeepMiB); err == nil {
				shrunkSegs++
				*availEst += SegmentBytes
				if sd > 0 {
					break
				}
			} else {
				break
			}
		}
	}

	type readySwap struct {
		c      cand
		newBuf *vk.Buffer
		newU32 []uint32
		newF32 []float32
	}
	swaps := make([]readySwap, 0, len(cands))
	for _, c := range cands {
		if *availEst < keepReserve+c.sz {
			break
		}
		buf, err := e.vkCtx.CreateBuffer(c.sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			break
		}
		ptr, err := e.vkCtx.MapBuffer(buf)
		if err != nil {
			e.vkCtx.DestroyBuffer(buf)
			break
		}
		swaps = append(swaps, readySwap{
			c:      c,
			newBuf: buf,
			newU32: unsafe.Slice((*uint32)(ptr), c.capB*36),
			newF32: unsafe.Slice((*float32)(ptr), c.capB*36),
		})
		*availEst -= c.sz
		usedBytes += c.sz
	}
	if len(swaps) == 0 {
		return 0, shrunkSegs, 0
	}

	if !*didPrep {
		e.prepareElasticOpLocked()
		*didPrep = true
	}
	_ = e.waitKVPrefetch()

	// Copy all promoted layers in ONE batched GPU command buffer (~15 ms total for 425 MB!).
	copied := false
	if err := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); err == nil {
		for _, sw := range swaps {
			if sw.c.synced > 0 {
				e.cmdCopyBytes(e.kvCB, sw.c.oldBuf.BDA, sw.newBuf.BDA, uint64(sw.c.synced)*36*4)
			}
		}
		if errE := e.vkCtx.EndCmd(e.kvCB); errE == nil {
			if errS := e.vkCtx.SubmitAndWait(e.kvQueue, e.kvCB); errS == nil {
				copied = true
			}
		}
	}
	if !copied {
		for _, sw := range swaps {
			e.vkCtx.DestroyBuffer(sw.newBuf)
			*availEst += sw.c.sz
		}
		return 0, shrunkSegs, 0
	}
	for _, sw := range swaps {
		l := sw.c.layer
		e.vkCtx.DestroyBuffer(sw.c.oldBuf)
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
// using pure CPU + mapped memory writes (zero Vulkan API calls -> safe to overlap asynchronously behind GDN layers!).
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
			n := hi - b
			if n > 16 {
				n = 16
			}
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
		for w := 0; w < nW; w++ {
			lo := cur + w*blk
			if lo >= totalB {
				break
			}
			hi := lo + blk
			if hi > totalB {
				hi = totalB
			}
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
	if st == nil || e.vkCtx == nil {
		return
	}
	for l := range st.idxPoolS8Buf {
		if st.idxPoolS8Buf[l] != nil {
			e.vkCtx.DestroyBuffer(st.idxPoolS8Buf[l])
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
	if st == nil || e.vkCtx == nil {
		return
	}
	for l := range st.idxPoolS8Buf {
		st.idxPoolS8Synced[l] = 0
		// Return oversized (>32K) GPU indexer pools after long sessions immediately
		if st.idxPoolS8Cap[l] > 8192 && st.idxPoolS8Buf[l] != nil {
			e.vkCtx.DestroyBuffer(st.idxPoolS8Buf[l])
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
	sig := e.scDecIdxScores.BDA ^ (e.scDecIdxGroupMax.BDA << 7) ^ (st.idxPoolS8Gen * 0x9e3779b97f4a7c15) ^ (e.decIdxBufGen * 0xbf58476d1ce4e5b9)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		if st.idxPoolS8Buf[l] == nil {
			return 0
		}
		sig ^= st.idxPoolS8Buf[l].BDA + uint64(l+1)*0x517cc1b727220a95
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
			for r := 0; r < rem; r++ {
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

// cmdGPUDecodeIdx records the 4-dispatch GPU Block Indexer chain inside a QSA command buffer:
//   1. QSADecodePoolTailS8 (append any newly completed 4-token blocks into idxPoolS8Buf[l])
//   2. QSADecodeIdxNormQ   (in-place RMSNorm + Partial YaRN RoPE on scDecIdxQDev)
//   3. QSADecodeScorerS8   (fixed 512-WG grid-stride S8 dot + ReLU -> FP16 Scores + GroupMax)
//   4. QSATopKSelectV2     (exact Top-512 -> e.scSel + e.scWidths + e.scDecIdxChosen[qIdx])
// When liveBasePosBDA != 0, all dispatches read basePos dynamically (100% compatible with preRecChain47Long!).
func (e *Engine) cmdGPUDecodeIdx(cb *vk.CommandBuffer, st *SessionState, l int, T int, idxKCurBDA, liveBasePosBDA uint64, basePos int, pos3DAddr uint64) {
	cfg := &e.Cfg
	gl := &e.layers[l]
	qIdx := e.qsaLayerIdx[l]
	nBlocks := (basePos + T) / cfg.CompressRatio

	tailBDA := e.scDecIdxTailK.BDA + uint64(qIdx)*uint64(3*cfg.IdxKeyDim*4)
	chosenBDA := e.scDecIdxChosen.BDA + uint64(qIdx)*uint64(MaxBatchT*512*4)

	pcTail := spirv.QSADecodePoolTailPushConst{
		TailKAddr:       tailBDA,
		CurKAddr:        idxKCurBDA,
		NormWAddr:       gl.idxKNormGPU,
		DstS8Addr:       st.idxPoolS8Buf[l].BDA,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		BasePos:         uint32(basePos),
		T:               uint32(T),
		Eps:             float32(cfg.RMSNormEps),
		RoPEMScale:      e.ropeMScale,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxPoolTail, unsafe.Pointer(&pcTail), uint32(unsafe.Sizeof(pcTail)), uint32((T+3)/4+1), 1, 1)

	qs8BDA := uint64(0)
	scorerQAddr := e.scDecIdxQDev.BDA
	if e.useSDotDecodeIdx && e.scDecIdxQS8 != nil {
		qs8BDA = e.scDecIdxQS8.BDA
		scorerQAddr = e.scDecIdxQS8.BDA
	}
	pcNQ := spirv.QSADecodeIdxNormQPushConst{
		QAddr:           e.scDecIdxQDev.BDA,
		NormWAddr:       gl.idxQNormGPU,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		Pos3DAddr:       pos3DAddr,
		BasePos:         uint32(basePos),
		T:               uint32(T),
		Eps:             float32(cfg.RMSNormEps),
		RoPEMScale:      e.ropeMScale,
		QS8Addr:         qs8BDA,
		HistZeroAddr:    e.scDecIdxHist.BDA,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	pcSc := spirv.QSADecodeScorerS8PushConst{
		IdxQAddr:        scorerQAddr,
		PoolS8Addr:      st.idxPoolS8Buf[l].BDA,
		ScoresAddr:      e.scDecIdxScores.BDA,
		GroupMaxAddr:    e.scDecIdxGroupMax.BDA,
		LiveBasePosAddr: liveBasePosBDA,
		BasePos:         uint32(basePos),
		T:               uint32(T),
		NBlocks:         uint32(nBlocks),
		GridStride:      512,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	pcMTK := spirv.QSADecodeTopKPushConst{
		ScoresAddr:       e.scDecIdxScores.BDA,
		GroupMaxAddr:     e.scDecIdxGroupMax.BDA,
		HistBufAddr:      e.scDecIdxHist.BDA,
		CandBufAddr:      e.scDecIdxCand.BDA,
		SelAddr:          e.scSel.BDA,
		WidthsAddr:       e.scWidths.BDA,
		ChosenBlocksAddr: chosenBDA,
		LiveBasePosAddr:  liveBasePosBDA,
		BasePos:          uint32(basePos),
		T:                uint32(T),
		NBlocks:          uint32(nBlocks),
		ResidentCells:    0, // raw logical cell IDs -> resolved via ks.pageToSlotBuf (VRAM hit / SysRAM GTT miss)!
		SelStride:        QSASelStride,
		TopKBlocks:       uint32(cfg.IdxTopK / cfg.CompressRatio),
		NumPartWGs:       64,
		CandCap:          decIdxCandCap,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKHist, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKFilter, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)
	e.vkCtx.CmdBindDispatch(cb, e.pipeDecIdxTopKFinish, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), uint32(T), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
}

// cmdQSAAttentionDecode dispatches QSA decode attention for T tokens (1..MaxBatchT).
// For INT8 KV caches (KVFlags bits 1..2 == 0, including MTP flat INT8 KV), uses the 2-stage
// GQA-grouped (12:1) Split-KV kernel (~4.9x faster at T=1, ~2x at T=4, 12x less KV & GTT traffic),
// falling back to QSAAttentionBatchV2 / QSAAttentionQuant otherwise.
func (e *Engine) cmdQSAAttentionDecode(cb *vk.CommandBuffer, pc *spirv.QSAAttentionBatchPushConst, T int) {
	cfg := &e.Cfg
	if (pc.KVFlags & 6) != 0 {
		e.vkCtx.CmdBindDispatch(cb, e.pipeQSAAttnQuant, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), uint32(cfg.NHead), uint32(T), 1)
		return
	}
	if e.pipeQSAAttnSplitS1 != nil && e.pipeQSAAttnSplitS2 != nil && e.scQSASplitPart != nil && T >= 1 && T <= MaxBatchT && cfg.NHead == 24 && cfg.NHeadKV == 2 && cfg.HeadDim == 256 {
		numSplits := uint32(16)
		if T <= 2 {
			numSplits = 32
		}
		pcS1 := *pc
		pcS1.OutAddr = e.scQSASplitPart.BDA
		pcS1.Pad = numSplits
		e.vkCtx.CmdBindDispatch(cb, e.pipeQSAAttnSplitS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), uint32(cfg.NHeadKV), uint32(T), numSplits)
		e.vkCtx.CmdBarrierCompute(cb)
		pcS2 := spirv.QSAAttentionSplitReducePushConst{
			PartAddr:  e.scQSASplitPart.BDA,
			QFullAddr: pc.QFullAddr,
			OutAddr:   pc.OutAddr,
			NumSplits: numSplits,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeQSAAttnSplitS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), uint32(cfg.NHead), uint32(T), 1)
		return
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeQSAAttnBatch, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), uint32(cfg.NHead), uint32(T), 1)
}

// scheduleAsyncKVPromote inspects the GPU-selected chosenBlocks across all 12 QSA layers after a >32K forward step,
// pins/allocates VRAM slots for any pages that missed VRAM (and fell back to SysRAM GTT during attention),
// and launches ONE asynchronous Queue-2 KVPageScatter batch overlapped completely with MTP draft & host work!
func (e *Engine) scheduleAsyncKVPromote(st *SessionState, basePos, T int, prof *DecodeProfile) {
	if basePos+T <= st.residentCells || e.hDecIdxChosen == nil {
		return
	}
	// With 12:1 GQA Split-KV decode attention, infrequent GTT KV misses cost <3 us/layer,
	// whereas scanning 24K chosen entries + DMAing 12 MB on Queue 2 every step adds ~1.3-2.0 ms/step
	// (CPU critical path + PCIe/L2 contention with MTP). Decimate to 1-in-4 steps (always running step 0
	// right after Prefill), scan only anchor token t=0, and cap per-layer DMA to 128 pages (<=3.1 MB).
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
	cfg := &e.Cfg
	type layerSpan struct {
		layer int
		off   int
		cnt   int
	}
	var spans [12]layerSpan
	nSpans := 0
	totalMiss := 0
	totalHit := 0
	// Ensure dedup stamp array covers max touched pages
	maxP := (basePos+T)/4 + 4
	if len(e.qsaNeedGen) <= maxP {
		newSz := maxP + 1024
		if newSz < len(e.qsaNeedGen)*2 {
			newSz = len(e.qsaNeedGen) * 2
		}
		e.qsaNeedGen = make([]uint32, newSz)
	}

	// Pass 1: collect unique chosen pages per QSA layer, update Clock-LRU ref/pin, and gather misses!
	missLogAll := e.kvMissLogScratch[:0]
	missSlotAll := e.kvMissSlotScratch[:0]
	for l := 0; l < cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		ks := st.kvLayers[l]
		if ks == nil || ks.sysSegCount == 0 {
			continue
		}
		qIdx := e.qsaLayerIdx[l]
		e.qsaNeedCur++
		if e.qsaNeedCur == 0 {
			clear(e.qsaNeedGen)
			e.qsaNeedCur = 1
		}
		gen := e.qsaNeedCur

		ks.BeginPinGroup()
		// Keep current write pages pinned
		pStart := basePos / 4
		pEnd := (basePos + T - 1) / 4
		for p := pStart; p <= pEnd; p++ {
			if p < len(ks.pageToSlot) {
				if s := ks.pageToSlot[p]; s >= 0 {
					ks.slotPinGen[s] = ks.pinGen
					ks.slotRef[s] = 1
				}
			}
			e.qsaNeedGen[p] = gen
		}
		// Keep anchor/sink pages [0..63] pinned if resident
		for p := 0; p < 64 && p < pStart; p++ {
			if s := ks.pageToSlot[p]; s >= 0 {
				ks.slotPinGen[s] = ks.pinGen
				ks.slotRef[s] = 1
			}
		}

		// Promote up to 512 pages/layer on step 0 (immediately warming the prompt's working set right
		// after Prefill), then cap steady-state bursts (1-in-4 steps) to <= 128 pages/layer (<= 3.1 MB
		// across 12 layers -> <0.12 ms PCIe Gen4) so Queue-2 DMA never contends with MTP on Queue 0.
		// On speculative T>1 steps, consecutive tokens share ~90%+ Top-512 pages, so scanning only anchor t=0
		// cuts CPU pageToSlot L3 misses by 4x while still promoting the active working set.
		maxPromotePerLayer := 128
		if step == 0 {
			maxPromotePerLayer = 512
		}
		spanOff := len(missLogAll)
		layerMiss := 0
		baseOff := qIdx * MaxBatchT * 512
		scanT := 1
		if scanT > T {
			scanT = T
		}
		for t := 0; t < scanT; t++ {
			if basePos+t+1 <= cfg.IdxTopK+cfg.CompressRatio-1 {
				continue
			}
			row := e.hDecIdxChosen[baseOff+t*512 : baseOff+(t+1)*512]
			sealMinP, sealMaxP := 0, ks.touchedPages
			if e.kvQuant.IsSealKV() && l < len(st.sealLayers) && st.sealLayers[l] != nil {
				sealMinP = spirv.SealKVSinkTokens / 4
				sealMaxP = st.sealLayers[l].sealedEnd / 4
			}
			for _, b32 := range row {
				p := int(b32)
				if p < sealMinP || p >= sealMaxP || p >= ks.touchedPages || p >= len(e.qsaNeedGen) {
					continue
				}
				if e.qsaNeedGen[p] == gen {
					continue
				}
				e.qsaNeedGen[p] = gen
				if s := ks.pageToSlot[p]; s >= 0 {
					ks.slotPinGen[s] = ks.pinGen
					ks.slotRef[s] = 1
					totalHit++
				} else if layerMiss < maxPromotePerLayer {
					vSlot, wasMiss := ks.PinOrAlloc(int32(p))
					if wasMiss {
						missLogAll = append(missLogAll, int32(p))
						missSlotAll = append(missSlotAll, uint32(vSlot))
						layerMiss++
						totalMiss++
					}
				} else {
					totalMiss++
				}
			}
		}
		if layerMiss > 0 {
			spans[nSpans] = layerSpan{layer: l, off: spanOff, cnt: layerMiss}
			nSpans++
		}
	}
	e.kvMissLogScratch = missLogAll
	e.kvMissSlotScratch = missSlotAll

	if prof != nil {
		prof.KVPageHits += int64(totalHit)
		prof.KVPageMisses += int64(totalMiss)
	}
	if len(missLogAll) == 0 {
		if prof != nil {
			prof.KVPrepMS += float64(time.Since(t0).Microseconds()) / 1000.0
		}
		return
	}
	if err := e.ensureKVIndexMaps(len(missLogAll)); err != nil {
		return
	}
	for i, lp := range missLogAll {
		e.hKVLogMap[i] = uint32(lp)
		e.hKVSlotMap[i] = missSlotAll[i]
	}
	if err := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); err != nil {
		return
	}
	for si := 0; si < nSpans; si++ {
		sp := spans[si]
		offBytes := uint64(sp.off) * 4
		pc := e.kvDirectTransferPC(st, sp.layer, e.kvSlotMapBuf.BDA+offBytes, e.kvLogMapBuf.BDA+offBytes, 0, sp.cnt)
		e.vkCtx.CmdBindDispatch(e.kvCB, e.pipeKVScatter, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(sp.cnt), 1, 1)
	}
	if err := e.vkCtx.EndCmd(e.kvCB); err != nil {
		return
	}
	e.kvSemSeq++
	sig := e.kvSemSeq
	if err := e.vkCtx.SubmitTimeline(e.kvQueue, e.kvCB, nil, 0, 0, e.kvSem, sig, vk.StageAllCommands); err != nil {
		return
	}
	e.kvPrefetchSig = sig
	e.kvPrefetchLayer = -2 // sentinel: multi-layer async promotion in flight on Queue 2!
	if prof != nil {
		prof.KVPrepMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
}
