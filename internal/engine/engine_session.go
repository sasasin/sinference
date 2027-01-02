package engine

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (e *Engine) allocSessionLayerBuffers(st *SessionState, l int, maxPages int, lay kvPageLayout) error {
	allocDevOnly := func(sz uint64) (*hsa.Buffer, error) {
		b, err := e.hsaCtx.AllocVRAM(sz)
		if err != nil {
			if b, err = e.hsaCtx.AllocVRAM(sz); err != nil {
				return nil, err
			}
		}
		return b, nil
	}
	if !e.layers[l].isQSA {
		var err error
		gdnStateSz := uint64(e.Cfg.SSMTimeRank * e.Cfg.SSMStateSize * e.Cfg.SSMStateSize * 4)
		gdnHistSz := uint64(3 * e.Cfg.HCD * 4)
		if st.gdnStateBufs[l], err = allocDevOnly(gdnStateSz); err != nil {
			return err
		}
		st.gdnHistBufs[l], err = allocDevOnly(gdnHistSz)
		return err
	}
	resPages := uint64(st.residentPages)
	var err error
	if st.qsaKCache[l], err = allocDevOnly(resPages * lay.kBytes); err != nil {
		return err
	}
	if st.qsaVCache[l], err = allocDevOnly(resPages * lay.vBytes); err != nil {
		return err
	}
	if st.qsaKScale[l], err = allocDevOnly(resPages * lay.kScBytes); err != nil {
		return err
	}
	if st.qsaVScale[l], err = allocDevOnly(resPages * lay.vScBytes); err != nil {
		return err
	}
	if st.kvLayers[l], err = newKVLayerStore(e.hsaCtx, maxPages, st.residentPages, e.kvQuant); err != nil {
		return err
	}
	if e.kvQuant.IsSealKV() {
		if st.sealLayers[l], err = newSealLayerState(e.hsaCtx); err != nil {
			return err
		}
	}
	st.idxDead[l] = make([]float32, e.Cfg.IdxKeyDim)
	if capF32 := maxPages * e.Cfg.IdxKeyDim; capF32 > 0 {
		capBytes := ((capF32 * 4) + 4095) &^ 4095
		if raw, errM := syscall.Mmap(-1, 0, capBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS); errM == nil && len(raw) >= capF32*4 {
			st.idxPooledMmap[l] = raw
			st.idxPooled[l] = unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), capF32)[:0]
		}
	}
	return nil
}

// NewSession allocates VRAM GDN recurrent state & QSA KV resident cache.
func (e *Engine) NewSession() (*SessionState, error) {
	n := e.Cfg.BlockCount
	st := &SessionState{
		LastR: make([]float32, MaxBatchT*e.Cfg.HCD), pendingIdxKLen: make([]int, n), pendingIdxPoolLen: make([]int, n),
		gdnStateBufs: make([]*hsa.Buffer, n), gdnHistBufs: make([]*hsa.Buffer, n),
		qsaKCache: make([]*hsa.Buffer, n), qsaVCache: make([]*hsa.Buffer, n),
		qsaKScale: make([]*hsa.Buffer, n), qsaVScale: make([]*hsa.Buffer, n),
		kvLayers: make([]*kvLayerStore, n), sealLayers: make([]*sealLayerState, n),
		idxKRaw: make([]idxRawTail, n), idxPooled: make([][]float32, n),
		idxPooledMmap: make([][]byte, n), idxPooledS8: make([][]int8, n), idxPooledSc: make([][]float32, n),
		idxDead: make([][]float32, n), idxPoolS8Buf: make([]*hsa.Buffer, n),
		hIdxPoolS8U32: make([][]uint32, n), hIdxPoolS8F32: make([][]float32, n),
		idxPoolS8Cap: make([]int, n), idxPoolS8Synced: make([]int, n), idxPoolS8VRAM: make([]bool, n),
		residentCells: e.kvResCells, residentPages: e.kvResCells / 4,
	}
	for i := range MaxBatchT {
		st.pendingPLENormed[i] = make([]float32, e.Cfg.HCD)
	}
	for i := range 9 {
		st.pleConvHist[i] = make([]float32, e.Cfg.HCD)
	}
	var err error
	if st.pleConvHistBuf, err = e.hsaCtx.AllocVRAM(uint64(9 * e.Cfg.HCD * 4)); err != nil {
		if st.pleConvHistBuf, err = e.hsaCtx.AllocVRAM(uint64(9 * e.Cfg.HCD * 4)); err != nil {
			e.DestroySession(st)
			return nil, err
		}
	}
	if st.plePendingBuf, err = e.hsaCtx.AllocVRAM(uint64(MaxBatchT * e.Cfg.HCD * 4)); err != nil {
		if st.plePendingBuf, err = e.hsaCtx.AllocVRAM(uint64(MaxBatchT * e.Cfg.HCD * 4)); err != nil {
			e.DestroySession(st)
			return nil, err
		}
	}
	lay := e.kvQuant.pageLayout()
	maxPages := max((e.maxCtx+3)/4, st.residentPages)
	for l := range n {
		if err := e.allocSessionLayerBuffers(st, l, maxPages, lay); err != nil {
			e.DestroySession(st)
			return nil, err
		}
	}
	e.ResetSession(st, false)
	return st, nil
}

func (e *Engine) DestroySession(st *SessionState) {
	if st == nil || e.hsaCtx == nil {
		return
	}
	_ = e.waitKVPrefetch()
	e.closeSessionIdxPoolS8(st)
	clearSessionCheckpoints(st)
	e.kvPfStageLayer, e.kvPfStageReadyP = -1, 0
	if e.kvPfStageCapP > 65536 {
		e.freeKVPrefillStage()
	}
	st.pleConvHistBuf.Free()
	st.plePendingBuf.Free()
	for l := range st.gdnStateBufs {
		st.gdnStateBufs[l].Free()
		st.gdnHistBufs[l].Free()
		st.qsaKCache[l].Free()
		st.qsaVCache[l].Free()
		st.qsaKScale[l].Free()
		st.qsaVScale[l].Free()
		if l < len(st.kvLayers) && st.kvLayers[l] != nil {
			st.kvLayers[l].Close(e.hsaCtx)
			st.kvLayers[l] = nil
		}
		if l < len(st.sealLayers) && st.sealLayers[l] != nil {
			st.sealLayers[l].Close(e.hsaCtx)
			st.sealLayers[l] = nil
		}
		if l < len(st.idxPooledMmap) && st.idxPooledMmap[l] != nil {
			_ = syscall.Munmap(st.idxPooledMmap[l])
			st.idxPooledMmap[l], st.idxPooled[l] = nil, nil
		}
	}
}

func (e *Engine) waitPendingCommit() error {
	if e.pendingCommitSig == 0 {
		return nil
	}
	sig := e.pendingCommitSig
	e.pendingCommitSig = 0
	return e.hsaCtx.WaitTimeline(e.semGPU, sig, math.MaxUint64)
}

func (e *Engine) resetSessionQSALayer(st *SessionState, l int) {
	st.idxKRaw[l].Reset()
	if l < len(st.idxPooledMmap) && len(st.idxPooledMmap[l]) > 0 {
		if len(st.idxPooled[l]) > 0 {
			_ = syscall.Madvise(st.idxPooledMmap[l], syscall.MADV_DONTNEED)
		}
		st.idxPooled[l] = unsafe.Slice((*float32)(unsafe.Pointer(&st.idxPooledMmap[l][0])), len(st.idxPooledMmap[l])/4)[:0]
	} else {
		st.idxPooled[l] = st.idxPooled[l][:0]
	}
	st.idxPooledS8[l] = st.idxPooledS8[l][:0]
	st.idxPooledSc[l] = st.idxPooledSc[l][:0]
	if st.kvLayers[l] != nil {
		st.kvLayers[l].Reset(e.hsaCtx)
	}
	if l < len(st.sealLayers) && st.sealLayers[l] != nil {
		st.sealLayers[l].Reset(e.hsaCtx)
	}
}

func (e *Engine) zeroBufOnCB(b *hsa.Buffer) {
	if b == nil {
		return
	}
	cnt := uint32(b.Size / 4)
	pc := isa.ElemPushConst{AAddr: b.Addr, Count: cnt}
	_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((cnt+255)/256, 1, 1))
}

// ResetSession zeroes all recurrent/conv/indexer state on GPU.
func (e *Engine) ResetSession(st *SessionState, espOn bool) {
	_ = e.waitPendingCommit()
	_ = e.waitKVPrefetch()
	e.resetSessionIdxPoolS8(st)
	clearSessionCheckpoints(st)
	e.kvPfStageLayer, e.kvPfStageReadyP = -1, 0
	if e.kvPfStageCapP > 65536 {
		e.freeKVPrefillStage()
	}
	if e.mtp != nil {
		e.mtp.Reset()
	}
	if st.suffix != nil {
		st.suffix.Reset()
	}
	st.Pos, st.kvPromoteStep, st.Tokens = 0, 0, st.Tokens[:0]
	st.ESPOn, st.ImageDigest, st.MRoPEDelta = espOn, "", 0
	st.activeImgEmbeds, st.activePos3D = nil, nil
	st.ESPKey = ""
	if espOn {
		st.ESPKey = e.espDigest
	}
	for i := range 9 {
		clear(st.pleConvHist[i])
	}
	for l := range e.Cfg.BlockCount {
		if e.layers[l].isQSA {
			e.resetSessionQSALayer(st, l)
		}
	}
	if e.hsaCtx == nil || e.pipeZeroBuf == nil || e.cbA == nil {
		return
	}
	e.hsaCtx.BeginCmd(e.cbA)
	e.zeroBufOnCB(st.pleConvHistBuf)
	for l := range e.Cfg.BlockCount {
		if !e.layers[l].isQSA {
			e.zeroBufOnCB(st.gdnStateBufs[l])
			e.zeroBufOnCB(st.gdnHistBufs[l])
		}
	}
	_ = e.hsaCtx.EndCmd(e.cbA)
	_ = e.hsaCtx.SubmitAndWait(0, e.cbA)
}

// TokenImagePad is the Qwen3.8-Flash-Next <|image_pad|> token ID.
const TokenImagePad int32 = 248056

// ImageSpan represents one Vision-encoded image to inject at <|image_pad|> positions in PromptTokens.
type ImageSpan struct {
	TokenOffset int
	GridW       int
	GridH       int
	Embeds      [][]float32
}

func fillImageSpanPos3D(pos3D []uint32, i, promptLen int, cur uint32, sp ImageSpan) (int, uint32) {
	for my := range sp.GridH {
		for mx := range sp.GridW {
			if i >= promptLen {
				break
			}
			pos3D[i*3+0] = cur
			pos3D[i*3+1] = cur + uint32(my)
			pos3D[i*3+2] = cur + uint32(mx)
			i++
		}
	}
	return i, cur + uint32(max(sp.GridW, sp.GridH, 1))
}

// BuildMRoPEPositions computes 3D Interleaved M-RoPE coordinates and post-prompt MRoPEDelta.
func BuildMRoPEPositions(promptLen int, spans []ImageSpan) ([]uint32, int32) {
	if len(spans) == 0 {
		return nil, 0
	}
	pos3D := make([]uint32, promptLen*3)
	var cur uint32
	spanIdx := 0
	for i := 0; i < promptLen; {
		if spanIdx < len(spans) && i == spans[spanIdx].TokenOffset {
			i, cur = fillImageSpanPos3D(pos3D, i, promptLen, cur, spans[spanIdx])
			spanIdx++
			continue
		}
		pos3D[i*3+0], pos3D[i*3+1], pos3D[i*3+2] = cur, cur, cur
		cur++
		i++
	}
	return pos3D, int32(int64(cur) - int64(promptLen))
}

func computeImageDigest(spans []ImageSpan) string {
	if len(spans) == 0 {
		return ""
	}
	h := sha256.New()
	var buf [8]byte
	for _, sp := range spans {
		binary.LittleEndian.PutUint32(buf[0:4], uint32(sp.TokenOffset))
		binary.LittleEndian.PutUint32(buf[4:8], uint32(sp.GridW<<16|sp.GridH))
		h.Write(buf[:])
		for _, vec := range sp.Embeds {
			for k := 0; k < len(vec); k += 64 {
				binary.LittleEndian.PutUint32(buf[0:4], math.Float32bits(vec[k]))
				h.Write(buf[0:4])
			}
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:8])
}
