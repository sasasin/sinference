package engine

import (
	"fmt"
	"sync"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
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
	idxDead      [12][]float32
	idxPoolCount [12]int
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
	for w := 0; w < nW; w++ {
		lo := w * blk
		if lo >= n {
			break
		}
		hi := lo + blk
		if hi > n {
			hi = n
		}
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
		e.vkCtx.DestroyBuffer(e.cpStageBuf)
		e.cpStageBuf = nil
		e.hCPStage = nil
	}
	b, err := e.vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	p, err := e.vkCtx.MapBuffer(b)
	if err != nil {
		e.vkCtx.DestroyBuffer(b)
		return err
	}
	e.cpStageBuf = b
	e.hCPStage = unsafe.Slice((*byte)(p), sz)
	return nil
}

func (e *Engine) closeCheckpointResources() {
	if e.cpStageBuf != nil && e.vkCtx != nil {
		e.vkCtx.DestroyBuffer(e.cpStageBuf)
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

// SaveCheckpoint captures an off-heap snapshot of SessionState at st.Pos (~4-7 ms on R9700).
// If a checkpoint at the exact same Pos already exists, replaces it in place.
func (e *Engine) SaveCheckpoint(st *SessionState) error {
	if st == nil || st.Pos <= 0 || e.vkCtx == nil {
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
	// Honor elastic-sysram-keep: evict older checkpoints first if tight, and NEVER evict Tier-2 RAM
	// experts just to hoard checkpoints — skip saving cleanly if SysRAM headroom is still below keep!
	if !e.ensureSysRAMBudget(st, needSys, false) {
		return nil
	}
	if err := e.ensureCheckpointStageBuf(slabBytes); err != nil {
		return err
	}

	// 1. Copy all GPU recurrent/conv state into HOST_CACHED staging buffer in ONE CB (~4 ms at 28 GB/s!)
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return err
	}
	var off uint64
	if st.pleConvHistBuf != nil {
		e.cmdCopyBytes(e.cbA, st.pleConvHistBuf.BDA, e.cpStageBuf.BDA+off, st.pleConvHistBuf.Size)
		off += align64(st.pleConvHistBuf.Size)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			e.cmdCopyBytes(e.cbA, st.gdnStateBufs[l].BDA, e.cpStageBuf.BDA+off, st.gdnStateBufs[l].Size)
			off += align64(st.gdnStateBufs[l].Size)
			e.cmdCopyBytes(e.cbA, st.gdnHistBufs[l].BDA, e.cpStageBuf.BDA+off, st.gdnHistBufs[l].Size)
			off += align64(st.gdnHistBufs[l].Size)
		} else if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			sl := st.sealLayers[l]
			e.cmdCopyBytes(e.cbA, sl.sinkBuf.BDA, e.cpStageBuf.BDA+off, sl.sinkBuf.Size)
			off += align64(sl.sinkBuf.Size)
			e.cmdCopyBytes(e.cbA, sl.winBuf.BDA, e.cpStageBuf.BDA+off, sl.winBuf.Size)
			off += align64(sl.winBuf.Size)
		}
	}
	if err := e.vkCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}

	// 2. Allocate off-heap mmap slab & parallel-copy from staging buffer
	slab, err := mmapOffHeapBytes(slabBytes)
	if err != nil {
		return err
	}
	parallelCopyBytes(slab, e.hCPStage[:slabBytes])

	cp := &PrefixCheckpoint{
		Pos:        st.Pos,
		Tokens:     append([]int32(nil), st.Tokens[:st.Pos]...),
		ESPOn:      st.ESPOn,
		ESPKey:     st.ESPKey,
		gpuSlab:    slab,
		lastR:      append([]float32(nil), st.LastR[:e.Cfg.HCD]...),
		idxKRawLen: st.Pos,
	}
	for i := 0; i < 9; i++ {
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
		remStart := nP * e.Cfg.CompressRatio
		if remStart < st.idxKRaw[l].Len() {
			tailN := st.idxKRaw[l].Len() - remStart
			cp.idxKTail[qi] = make([][]float32, tailN)
			for j := 0; j < tailN; j++ {
				if row := st.idxKRaw[l].Get(remStart + j); row != nil {
					cp.idxKTail[qi][j] = append([]float32(nil), row...)
				}
			}
		}
	}
	if e.mtp != nil && st.Pos > 1 {
		mtpLen := st.Pos - 1
		mRemStart := (mtpLen / e.Cfg.CompressRatio) * e.Cfg.CompressRatio
		if mRemStart < e.mtp.idxKRaw.Len() {
			mTailN := mtpLen - mRemStart
			if mTailN > 0 {
				cp.mtpIdxKTail = make([][]float32, mTailN)
				for j := 0; j < mTailN; j++ {
					if row := e.mtp.idxKRaw.Get(mRemStart + j); row != nil {
						cp.mtpIdxKTail[j] = append([]float32(nil), row...)
					}
				}
			}
		}
	}

	// Replace existing checkpoint at same Pos, or append & enforce MaxSessionCheckpoints cap.
	for i, existing := range st.checkpoints {
		if existing.Pos == cp.Pos {
			existing.Close()
			st.checkpoints[i] = cp
			return nil
		}
	}
	st.checkpoints = append(st.checkpoints, cp)
	if len(st.checkpoints) > MaxSessionCheckpoints {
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
	return nil
}

// RestoreCheckpoint rolls SessionState back to checkpoint cp (restoring GDN/PLE/Indexer/KV/MTP in ~4-7 ms).
func (e *Engine) RestoreCheckpoint(st *SessionState, cp *PrefixCheckpoint) error {
	if st == nil || cp == nil || e.vkCtx == nil {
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

	// Verify append-only idxPooled invariant before mutating session state.
	kd := e.Cfg.IdxKeyDim
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		qi := e.qsaLayerIdx[l]
		if len(st.idxPooled[l]) < cp.idxPoolCount[qi]*kd {
			return fmt.Errorf("RestoreCheckpoint: layer %d idxPooled len %d < checkpoint %d", l, len(st.idxPooled[l]), cp.idxPoolCount[qi]*kd)
		}
	}

	slabBytes := uint64(len(cp.gpuSlab))
	if err := e.ensureCheckpointStageBuf(slabBytes); err != nil {
		return err
	}
	parallelCopyBytes(e.hCPStage[:slabBytes], cp.gpuSlab)

	// 1. Upload all GPU recurrent/conv state back to VRAM in ONE CB (~4 ms!)
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return err
	}
	var off uint64
	if st.pleConvHistBuf != nil {
		e.cmdCopyBytes(e.cbA, e.cpStageBuf.BDA+off, st.pleConvHistBuf.BDA, st.pleConvHistBuf.Size)
		off += align64(st.pleConvHistBuf.Size)
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			e.cmdCopyBytes(e.cbA, e.cpStageBuf.BDA+off, st.gdnStateBufs[l].BDA, st.gdnStateBufs[l].Size)
			off += align64(st.gdnStateBufs[l].Size)
			e.cmdCopyBytes(e.cbA, e.cpStageBuf.BDA+off, st.gdnHistBufs[l].BDA, st.gdnHistBufs[l].Size)
			off += align64(st.gdnHistBufs[l].Size)
		} else if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			sl := st.sealLayers[l]
			e.cmdCopyBytes(e.cbA, e.cpStageBuf.BDA+off, sl.sinkBuf.BDA, sl.sinkBuf.Size)
			off += align64(sl.sinkBuf.Size)
			e.cmdCopyBytes(e.cbA, e.cpStageBuf.BDA+off, sl.winBuf.BDA, sl.winBuf.Size)
			off += align64(sl.winBuf.Size)
		}
	}
	if err := e.vkCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}

	// 2. Restore host state, QSA Indexer, KV layer page tables, and MTP state
	st.Pos = cp.Pos
	st.Tokens = append(st.Tokens[:0], cp.Tokens...)
	st.ESPOn = cp.ESPOn
	st.ESPKey = cp.ESPKey
	copy(st.LastR[:e.Cfg.HCD], cp.lastR)
	for i := 0; i < 9; i++ {
		copy(st.pleConvHist[i], cp.pleConvHist[i])
	}

	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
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

		remStart := nP * e.Cfg.CompressRatio
		st.idxKRaw[l].ResetAt(remStart)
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

	if e.mtp != nil {
		e.mtp.RollbackWithTail(cp.Pos, cp.mtpIdxKTail)
	}

	// Drop any checkpoints strictly after cp.Pos (they belonged to the diverged suffix!)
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
