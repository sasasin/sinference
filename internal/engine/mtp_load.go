package engine

import (
	"encoding/binary"
	"fmt"
	"os"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type mtpLoader struct {
	m        *MTPDrafter
	eng      *Engine
	f        *gguf.File
	uploader *StagingUploader
	curSlab  *hsa.Buffer
	curOff   uint64
}

func (ld *mtpLoader) allocInSlab(data []byte) (uint64, error) {
	need := align64(uint64(len(data)))
	if ld.curSlab == nil || ld.curOff+need > SegmentBytes {
		sz := max(need, uint64(SegmentBytes))
		b, err := ld.eng.hsaCtx.AllocVRAM(sz)
		if err != nil {
			if b, err = ld.eng.hsaCtx.AllocVRAM(sz); err != nil {
				return 0, err
			}
		}
		ld.m.weightBufs = append(ld.m.weightBufs, b)
		ld.curSlab = b
		ld.curOff = 0
	}
	off := ld.curOff
	if err := ld.uploader.Upload(ld.curSlab, off, data); err != nil {
		return 0, err
	}
	ld.curOff += need
	return ld.curSlab.Addr + off, nil
}

func (ld *mtpLoader) uploadT(name string) (gpuTensor, error) {
	ti, ok := ld.f.TensorMap[name]
	if !ok {
		return gpuTensor{}, fmt.Errorf("MTP missing tensor %s", name)
	}
	raw, err := ld.f.RawBytes(ti)
	if err != nil {
		return gpuTensor{}, err
	}
	cols := uint32(ti.Dims[0])
	rows := uint32(1)
	if len(ti.Dims) > 1 {
		rows = uint32(ti.Dims[1])
	}
	typ := ti.Type
	if typ == gguf.TypeBF16 && rows >= 32 && cols%32 == 0 {
		if q8, qErr := quant.QuantizeBF16ToQ8_0SoA(raw, int(rows), int(cols)); qErr == nil {
			raw, typ = q8, gguf.TypeQ8_0
		}
	} else if typ == gguf.TypeQ6_K && len(ti.Dims) == 2 {
		repacked, qErr := quant.RepackQ6_KToSoA(raw, int(rows), int(cols))
		if qErr != nil {
			return gpuTensor{}, fmt.Errorf("repack Q6_K SoA %s: %w", name, qErr)
		}
		raw = repacked
	}
	bda, err := ld.allocInSlab(raw)
	if err != nil {
		return gpuTensor{}, err
	}
	return gpuTensor{bda: bda, typ: typ, rows: rows, cols: cols}, nil
}

func (ld *mtpLoader) decodeF32(name string, addOne bool) ([]float32, error) {
	ti, ok := ld.f.TensorMap[name]
	if !ok {
		return nil, fmt.Errorf("MTP missing tensor %s", name)
	}
	raw, err := ld.f.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	out := make([]float32, ti.NumElements())
	if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
		return nil, err
	}
	if addOne {
		for i := range out {
			out[i] += 1.0
		}
	}
	return out, nil
}

func (ld *mtpLoader) uploadNormPlus1(name string) (uint64, error) {
	vals, err := ld.decodeF32(name, true)
	if err != nil {
		return 0, err
	}
	return ld.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
}

func (ld *mtpLoader) allocDevOnly(sz uint64) (*hsa.Buffer, error) {
	b, err := ld.eng.hsaCtx.AllocVRAM(sz)
	if err != nil {
		if b, err = ld.eng.hsaCtx.AllocVRAM(sz); err != nil {
			return nil, err
		}
	}
	ld.m.scratchAll = append(ld.m.scratchAll, b)
	return b, nil
}

func (ld *mtpLoader) allocHostCached(sz uint64) (*hsa.Buffer, unsafe.Pointer, error) {
	b, err := ld.eng.hsaCtx.AllocHostFine(sz)
	if err != nil {
		return nil, nil, err
	}
	clear(unsafe.Slice((*byte)(b.Ptr), sz))
	ld.m.scratchAll = append(ld.m.scratchAll, b)
	return b, b.Ptr, nil
}

func (ld *mtpLoader) loadInputWeights() error {
	m := ld.m
	var err error
	if m.preFcNormEmb, err = ld.decodeF32("mtp.pre_fc_norm_embedding.weight", true); err != nil {
		return err
	}
	if m.preFcNormEmbGPU, err = ld.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.preFcNormEmb[0])), len(m.preFcNormEmb)*4)); err != nil {
		return err
	}
	if m.preFcNormHid, err = ld.decodeF32("mtp.pre_fc_norm_hidden.weight", true); err != nil {
		return err
	}
	if m.preFcNormHidGPU, err = ld.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.preFcNormHid[0])), len(m.preFcNormHid)*4)); err != nil {
		return err
	}
	if m.fcEmb, err = ld.uploadT("mtp.fc_embedding.weight"); err != nil {
		return err
	}
	m.fcHid, err = ld.uploadT("mtp.fc_hidden.weight")
	return err
}

func (ld *mtpLoader) loadAttnWeights() error {
	m := ld.m
	var err error
	if m.hcAttnNorm, err = ld.uploadNormPlus1("mtp.layers.0.attn_hyper_connection.hc_norm.weight"); err != nil {
		return err
	}
	if m.hcAttnDown, err = ld.uploadT("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"); err != nil {
		return err
	}
	if m.hcAttnUp, err = ld.uploadT("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"); err != nil {
		return err
	}
	if m.hcAttnInject, err = ld.uploadT("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"); err != nil {
		return err
	}
	if m.attnQ, err = ld.uploadT("mtp.layers.0.self_attn.q_proj.weight"); err != nil {
		return err
	}
	if m.attnK, err = ld.uploadT("mtp.layers.0.self_attn.k_proj.weight"); err != nil {
		return err
	}
	if m.attnV, err = ld.uploadT("mtp.layers.0.self_attn.v_proj.weight"); err != nil {
		return err
	}
	if m.attnOutput, err = ld.uploadT("mtp.layers.0.self_attn.o_proj.weight"); err != nil {
		return err
	}
	if m.attnQNorm, err = ld.uploadNormPlus1("mtp.layers.0.self_attn.q_norm.weight"); err != nil {
		return err
	}
	if m.attnKNorm, err = ld.uploadNormPlus1("mtp.layers.0.self_attn.k_norm.weight"); err != nil {
		return err
	}
	if m.idxQKProj, err = ld.uploadT("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"); err != nil {
		return err
	}
	if m.idxQNorm, err = ld.decodeF32("mtp.layers.0.self_attn.indexer.q_layernorm.weight", true); err != nil {
		return err
	}
	if m.idxQNormGPU, err = ld.uploadNormPlus1("mtp.layers.0.self_attn.indexer.q_layernorm.weight"); err != nil {
		return err
	}
	if m.idxKNorm, err = ld.decodeF32("mtp.layers.0.self_attn.indexer.k_layernorm.weight", true); err != nil {
		return err
	}
	m.idxKNormGPU, err = ld.uploadNormPlus1("mtp.layers.0.self_attn.indexer.k_layernorm.weight")
	return err
}

func (ld *mtpLoader) loadFFNAndExperts() error {
	m := ld.m
	var err error
	if m.hcFFNNorm, err = ld.uploadNormPlus1("mtp.layers.0.mlp_hyper_connection.hc_norm.weight"); err != nil {
		return err
	}
	if m.hcFFNDown, err = ld.uploadT("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"); err != nil {
		return err
	}
	if m.hcFFNUp, err = ld.uploadT("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"); err != nil {
		return err
	}
	if m.hcFFNInject, err = ld.uploadT("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"); err != nil {
		return err
	}
	if m.ffnGateInp, err = ld.uploadT("mtp.layers.0.mlp.gate.weight"); err != nil {
		return err
	}
	if m.ffnGateInpShexp, err = ld.decodeF32("mtp.layers.0.mlp.shared_expert_gate.weight", false); err != nil {
		return err
	}
	if m.shGateWGPU, err = ld.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&m.ffnGateInpShexp[0])), len(m.ffnGateInpShexp)*4)); err != nil {
		return err
	}
	if m.ffnGateShexp, err = ld.uploadT("mtp.layers.0.mlp.shared_expert.gate_proj.weight"); err != nil {
		return err
	}
	if m.ffnUpShexp, err = ld.uploadT("mtp.layers.0.mlp.shared_expert.up_proj.weight"); err != nil {
		return err
	}
	if m.ffnDownShexp, err = ld.uploadT("mtp.layers.0.mlp.shared_expert.down_proj.weight"); err != nil {
		return err
	}
	return ld.loadMTPExperts()
}

func (ld *mtpLoader) loadMTPExperts() error {
	m := ld.m
	guTi := ld.f.TensorMap["mtp.layers.0.mlp.experts.gate_up_proj"]
	dnTi := ld.f.TensorMap["mtp.layers.0.mlp.experts.down_proj"]
	if guTi == nil || dnTi == nil {
		return fmt.Errorf("MTP missing experts tensors")
	}
	if ld.eng.batchGateUpPipes[guTi.Type] == nil {
		return fmt.Errorf("MTP unsupported gate_up_proj type %s", guTi.Type)
	}
	if ld.eng.batchDownPipes[dnTi.Type] == nil {
		return fmt.Errorf("MTP unsupported down_proj type %s", dnTi.Type)
	}
	m.expGateUpType, m.expDownType = guTi.Type, dnTi.Type
	guRaw, err := ld.f.RawBytes(guTi)
	if err != nil {
		return err
	}
	dnRaw, err := ld.f.RawBytes(dnTi)
	if err != nil {
		return err
	}
	guBuf, err := ld.uploader.UploadNewBuffer(guRaw)
	if err != nil {
		return err
	}
	m.weightBufs = append(m.weightBufs, guBuf)
	m.expGateUpBDA = guBuf.Addr
	m.expGUStride = guTi.SizeBytes / 512
	m.expGateBytes = m.expGUStride / 2
	m.expUpOff = m.expGateBytes
	dnBuf, err := ld.uploader.UploadNewBuffer(dnRaw)
	if err != nil {
		return err
	}
	m.weightBufs = append(m.weightBufs, dnBuf)
	m.expDownBDA = dnBuf.Addr
	m.expDnStride = dnTi.SizeBytes / 512
	return nil
}

func (ld *mtpLoader) loadOutputAndDraftHead(draftVocabPath string) error {
	m := ld.m
	var err error
	if m.outHCNorm, err = ld.uploadNormPlus1("mtp.hyper_connection_mixer.hc_norm.weight"); err != nil {
		return err
	}
	if m.outHCDown, err = ld.uploadT("mtp.hyper_connection_mixer.input_mix_weight_down.weight"); err != nil {
		return err
	}
	if m.outHCUp, err = ld.uploadT("mtp.hyper_connection_mixer.input_mix_weight_up.weight"); err != nil {
		return err
	}
	if draftVocabPath != "" {
		ld.tryLoadDraftVocab(draftVocabPath)
	}
	if m.draftHead.bda == 0 {
		m.draftHead = ld.eng.outputWeight
	}
	if len(m.draftVocabIDs) > 0 {
		vmapBytes := unsafe.Slice((*byte)(unsafe.Pointer(&m.draftVocabIDs[0])), len(m.draftVocabIDs)*4)
		if vb, vErr := ld.uploader.UploadNewBuffer(vmapBytes); vErr == nil {
			m.weightBufs = append(m.weightBufs, vb)
			m.draftVocabBuf = vb
		}
	}
	return nil
}

func (ld *mtpLoader) tryLoadDraftVocab(draftVocabPath string) {
	rawIDs, err := os.ReadFile(draftVocabPath)
	if err != nil || len(rawIDs) < 4 || len(rawIDs)%4 != 0 {
		return
	}
	nVocab := len(rawIDs) / 4
	ids := make([]int32, nVocab)
	for i := range nVocab {
		ids[i] = int32(binary.LittleEndian.Uint32(rawIDs[i*4 : i*4+4]))
	}
	outTi := ld.eng.shard2.TensorMap["output.weight"]
	outRaw, err := ld.eng.shard2.RawBytes(outTi)
	if err != nil {
		return
	}
	rb, _ := outTi.RowBytes()
	cols := int(outTi.Dims[0])
	packed := make([]byte, uint64(nVocab)*rb)
	for i, tid := range ids {
		srcOff := uint64(tid) * rb
		copy(packed[uint64(i)*rb:uint64(i+1)*rb], outRaw[srcOff:srcOff+rb])
	}
	if outTi.Type == gguf.TypeQ6_K {
		if repacked, rErr := quant.RepackQ6_KToSoA(packed, nVocab, cols); rErr == nil {
			packed = repacked
		}
	}
	if hb, err := ld.uploader.UploadNewBuffer(packed); err == nil {
		ld.m.weightBufs = append(ld.m.weightBufs, hb)
		ld.m.draftVocabIDs = ids
		ld.m.draftHead = gpuTensor{bda: hb.Addr, typ: outTi.Type, rows: uint32(nVocab), cols: uint32(cols)}
	}
}

func (ld *mtpLoader) allocDraftEmbTable() {
	m, eng := ld.m, ld.eng
	if eng.tokenEmbdInfo == nil || eng.tokenEmbdInfo.Type != gguf.TypeIQ4_XS || len(eng.tokenEmbdData) == 0 {
		return
	}
	embRB, _ := eng.tokenEmbdInfo.RowBytes()
	if len(m.draftVocabIDs) > 0 {
		sz := uint64(len(m.draftVocabIDs)) * embRB
		b, ep, err := ld.allocHostCached(sz)
		if err != nil {
			return
		}
		dst := unsafe.Slice((*byte)(ep), sz)
		for i, tid := range m.draftVocabIDs {
			srcOff := uint64(tid) * embRB
			copy(dst[uint64(i)*embRB:uint64(i+1)*embRB], eng.tokenEmbdData[srcOff:srcOff+embRB])
		}
		m.embTableBuf = b
		m.draftIDMap = make([]int32, eng.Cfg.VocabSize)
		for i := range m.draftIDMap {
			m.draftIDMap[i] = -1
		}
		for i, tid := range m.draftVocabIDs {
			if tid >= 0 && int(tid) < len(m.draftIDMap) {
				m.draftIDMap[tid] = int32(i)
			}
		}
		return
	}
	sz := uint64(len(eng.tokenEmbdData))
	if b, ep, err := ld.allocHostCached(sz); err == nil {
		copy(unsafe.Slice((*byte)(ep), sz), eng.tokenEmbdData)
		m.embTableBuf = b
		m.draftIDMap = make([]int32, eng.Cfg.VocabSize)
		for i := range m.draftIDMap {
			m.draftIDMap[i] = int32(i)
		}
	}
}

func (ld *mtpLoader) allocIdxRing() {
	m, eng := ld.m, ld.eng
	ringB := m.resCells / eng.Cfg.CompressRatio
	if ringB <= 0 {
		return
	}
	sz := align64(uint64(ringB) * 36 * 4)
	var b *hsa.Buffer
	var bp unsafe.Pointer
	if rb, err := allocReBAR(eng.hsaCtx, sz); err == nil {
		if rb.Ptr != nil {
			b, bp = rb, rb.Ptr
			m.scratchAll = append(m.scratchAll, b)
		} else {
			rb.Free()
		}
	}
	if b == nil {
		if hb, hp, err := ld.allocHostCached(sz); err == nil {
			b, bp = hb, hp
		}
	}
	if b == nil {
		return
	}
	m.idxPoolS8Buf = b
	m.hIdxPoolS8U32 = unsafe.Slice((*uint32)(bp), ringB*36)
	m.hIdxPoolS8F32 = unsafe.Slice((*float32)(bp), ringB*36)
	ringG := (ringB + 7) / 8
	if scB, err := ld.allocDevOnly(uint64(ringG) * 16); err == nil {
		m.scIdxScores = scB
	}
	if gmB, err := ld.allocDevOnly(uint64(ringG) * 4); err == nil {
		m.scIdxGroupMax = gmB
	}
	if tkB, tkP, err := ld.allocHostCached(uint64(3 * eng.Cfg.IdxKeyDim * 4)); err == nil {
		m.scIdxTailK = tkB
		m.hIdxTailK = unsafe.Slice((*float32)(tkP), 3*eng.Cfg.IdxKeyDim)
	}
	if ckB, err := ld.allocDevOnly(uint64(len(m.cbPrepAndPopLong) * eng.Cfg.IdxKeyDim * 4)); err == nil {
		m.scIdxCurK = ckB
	}
}

func (ld *mtpLoader) allocScratchAndKV() error {
	m, eng := ld.m, ld.eng
	var err error
	kvDataSz := uint64(m.resCells * eng.Cfg.NHeadKV * eng.Cfg.HeadDim)
	kvScaleSz := uint64(m.resCells * eng.Cfg.NHeadKV * 4)
	if m.kCache, err = ld.allocDevOnly(kvDataSz); err != nil {
		return err
	}
	if m.vCache, err = ld.allocDevOnly(kvDataSz); err != nil {
		return err
	}
	if m.kScale, err = ld.allocDevOnly(kvScaleSz); err != nil {
		return err
	}
	if m.vScale, err = ld.allocDevOnly(kvScaleSz); err != nil {
		return err
	}
	var p unsafe.Pointer
	if m.scEmbIn, p, err = ld.allocHostCached(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		return err
	}
	m.hEmbIn = unsafe.Slice((*float32)(p), MaxBatchT*eng.Cfg.D)
	if m.scEmbDev, err = ld.allocDevOnly(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		return err
	}
	if m.scEmbProj, err = ld.allocDevOnly(uint64(MaxBatchT * eng.Cfg.D * 4)); err != nil {
		return err
	}
	if m.scHidIn, p, err = ld.allocHostCached(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		return err
	}
	m.hHidIn = unsafe.Slice((*float32)(p), MaxBatchT*eng.Cfg.HCD)
	if m.scHidNormDev, err = ld.allocDevOnly(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		return err
	}
	if m.scHidProj, err = ld.allocDevOnly(uint64(MaxBatchT * eng.Cfg.HCD * 4)); err != nil {
		return err
	}
	if m.scLogits, err = ld.allocDevOnly(uint64(m.draftHead.rows) * 4); err != nil {
		return err
	}
	if m.scArgmaxPart, err = ld.allocDevOnly(64 * 16); err != nil {
		return err
	}
	if m.scTopKPart, err = ld.allocDevOnly(uint64(isa.GPUSamplePartStride * 8)); err != nil {
		return err
	}
	if m.scMTPSampParam, p, err = ld.allocHostCached(256); err != nil {
		return err
	}
	m.hMTPSampParam = (*isa.GPUSampleParam)(p)
	if m.scDraftDist, p, err = ld.allocHostCached(uint64(MaxBatchT * isa.DraftDistStepBytes)); err != nil {
		return err
	}
	m.hDraftDist = (*[MaxBatchT]isa.DraftDistStep)(p)
	if m.scTop1Out, p, err = ld.allocHostCached(64); err != nil {
		return err
	}
	m.hTop1U32 = unsafe.Slice((*uint32)(p), 16)
	m.hTop1F32 = unsafe.Slice((*float32)(p), 16)
	ld.allocDraftEmbTable()
	if m.scPosBuf, p, err = ld.allocHostCached(64); err != nil {
		return err
	}
	m.hPosU32 = unsafe.Slice((*uint32)(p), 16)
	if m.scPopPosBuf, p, err = ld.allocHostCached(64); err != nil {
		return err
	}
	m.hPopPosU32 = unsafe.Slice((*uint32)(p), 16)
	if m.scStepToks, p, err = ld.allocHostCached(64); err != nil {
		return err
	}
	m.hStepToksU32 = unsafe.Slice((*uint32)(p), 16)
	if m.scDraftCtrl, err = ld.allocDevOnly(1024); err != nil {
		return err
	}
	if m.scDraftCfg, p, err = ld.allocHostCached(1024); err != nil {
		return err
	}
	m.hDraftCfgU32 = unsafe.Slice((*uint32)(p), 256)
	m.hDraftCfgF32 = unsafe.Slice((*float32)(p), 256)
	if m.scIdxQK, p, err = ld.allocHostCached(uint64(MaxBatchT * (eng.Cfg.IdxHeads + 1) * eng.Cfg.IdxKeyDim * 4)); err != nil {
		return err
	}
	m.hIdxQK = unsafe.Slice((*float32)(p), MaxBatchT*(eng.Cfg.IdxHeads+1)*eng.Cfg.IdxKeyDim)
	m.idxDead = make([]float32, eng.Cfg.IdxKeyDim)
	ld.allocIdxRing()
	return nil
}

func allocCmdBufSlice(pool *hsa.CmdPool, cbs []*hsa.PM4Recorder) error {
	for i := range cbs {
		cb, err := pool.Alloc()
		if err != nil {
			return err
		}
		cbs[i] = cb
	}
	return nil
}

func (ld *mtpLoader) allocCmdBufs() error {
	m, pool := ld.m, ld.eng.cmdPool
	var err error
	if m.cb, err = pool.Alloc(); err != nil {
		return err
	}
	if m.cbPre, err = pool.Alloc(); err != nil {
		return err
	}
	if m.cbPreNext, err = pool.Alloc(); err != nil {
		return err
	}
	for _, s := range [][]*hsa.PM4Recorder{
		m.cbDraft[:], m.cbDraftCont[:], m.cbPrepAndPop[:], m.cbDraftGPU[:],
		m.cbPrepAndPopLong[:], m.cbDraftGPULong[:], m.cbDraftContGPU[:],
		m.cbDraftStoch[:], m.cbPrepAndPopStoch[:], m.cbDraftGPUStoch[:],
		m.cbPrepAndPopLongSt[:], m.cbDraftGPULongSt[:],
	} {
		if err := allocCmdBufSlice(pool, s); err != nil {
			return err
		}
	}
	return nil
}

// LoadMTP loads mtp-q2_0.gguf + optional draft vocab binary into VRAM.
func LoadMTP(eng *Engine, uploader *StagingUploader, mtpPath, draftVocabPath string) (*MTPDrafter, error) {
	if mtpPath == "" {
		return nil, nil
	}
	f, err := gguf.Open(mtpPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return nil, fmt.Errorf("open MTP %s: %w", mtpPath, err)
	}
	m := &MTPDrafter{eng: eng, f: f, resCells: min(eng.kvResCells, 32768)}
	ld := &mtpLoader{m: m, eng: eng, f: f, uploader: uploader}
	fail := func(err error) (*MTPDrafter, error) {
		m.Close()
		return nil, err
	}
	if err := ld.loadInputWeights(); err != nil {
		return fail(err)
	}
	if err := ld.loadAttnWeights(); err != nil {
		return fail(err)
	}
	if err := ld.loadFFNAndExperts(); err != nil {
		return fail(err)
	}
	if err := ld.loadOutputAndDraftHead(draftVocabPath); err != nil {
		return fail(err)
	}
	if err := ld.allocScratchAndKV(); err != nil {
		return fail(err)
	}
	if err := ld.allocCmdBufs(); err != nil {
		return fail(err)
	}
	if err := m.RebuildPreRecCB(); err != nil {
		return fail(err)
	}
	return m, nil
}
