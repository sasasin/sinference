package engine

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/oracle"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/tokenizer"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type modelFiles struct {
	s1          *gguf.File
	s2          *gguf.File
	pleFile     *gguf.File
	pleInfo     *gguf.TensorInfo
	pleRowBytes uint64
	tok         *tokenizer.Tokenizer
}

func (mf *modelFiles) close() {
	if mf.s1 != nil {
		_ = mf.s1.Close()
	}
	if mf.s2 != nil {
		_ = mf.s2.Close()
	}
	if mf.pleFile != nil {
		_ = mf.pleFile.Close()
	}
}

func openModelFiles(opts Options) (*modelFiles, error) {
	mf := &modelFiles{}
	var err error
	if mf.s1, err = gguf.Open(opts.Shard1Path, gguf.OpenOptions{SkipLargeArrays: false, Mmap: false}); err != nil {
		return nil, fmt.Errorf("open shard1: %w", err)
	}
	if mf.s2, err = gguf.Open(opts.Shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true}); err != nil {
		mf.close()
		return nil, fmt.Errorf("open shard2: %w", err)
	}
	if mf.pleFile, err = gguf.Open(opts.PLEPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: false}); err != nil {
		mf.close()
		return nil, fmt.Errorf("open ple: %w", err)
	}
	mf.pleInfo = mf.pleFile.TensorMap["per_layer_token_embd.weight"]
	if mf.pleRowBytes, err = plecache.ValidatePLETensor(mf.pleInfo); err != nil {
		mf.close()
		return nil, err
	}
	if mf.tok, err = tokenizer.LoadFromGGUF(mf.s1); err != nil {
		mf.close()
		return nil, err
	}
	return mf, nil
}

func prefetchS2Tensors(s2 *gguf.File, pfStop *atomic.Bool) byte {
	var sink byte
	for _, ti := range s2.Tensors {
		if pfStop.Load() {
			return sink
		}
		if strings.Contains(ti.Name, "_exps.") {
			continue
		}
		raw, err := s2.RawBytes(ti)
		if err != nil {
			continue
		}
		for off := 0; off < len(raw); off += 4096 {
			sink ^= raw[off]
		}
	}
	return sink
}

func prefetchFileSequential(path string, pfStop *atomic.Bool) {
	if path == "" || pfStop.Load() {
		return
	}
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer func() { _ = f.Close() }()
	buf := make([]byte, 1<<20)
	for !pfStop.Load() {
		if _, err := f.Read(buf); err != nil {
			break
		}
	}
}

func startLoadPrefetch(s2 *gguf.File, mtpPath string) func() {
	var pfStop atomic.Bool
	var pfWG sync.WaitGroup
	if readMemAvailableGiB() >= 12.0 {
		pfWG.Go(func() {
			_ = prefetchS2Tensors(s2, &pfStop)
			prefetchFileSequential(mtpPath, &pfStop)
		})
	}
	return func() {
		pfStop.Store(true)
		pfWG.Wait()
	}
}

func initPLEReaderWithCache(opts Options, mf *modelFiles) (*plecache.PLEReader, uint64, error) {
	pleReader, err := plecache.NewPLEReader(opts.PLEPath, mf.pleInfo.FileOffset, mf.pleRowBytes, 64)
	if err != nil {
		return nil, 0, fmt.Errorf("io_uring PLE init: %w", err)
	}
	if !opts.DisablePLECache {
		pleMaxMiB := -1
		if opts.PLECacheMaxMiB > 0 {
			pleMaxMiB = opts.PLECacheMaxMiB
		}
		sc, errSC := plecache.NewPLESlabCache(plecache.PLECacheConfig{RowBytes: mf.pleRowBytes, MaxMiB: pleMaxMiB})
		if errSC != nil {
			pleReader.Close()
			return nil, 0, fmt.Errorf("PLE hot cache init: %w", errSC)
		}
		pleReader.SetSlabCache(sc)
	}
	var pleFileSize uint64
	if stPLE, errStat := os.Stat(opts.PLEPath); errStat == nil {
		pleFileSize = uint64(stPLE.Size())
	}
	return pleReader, pleFileSize, nil
}

func buildOracleConfig(s1 *gguf.File, tok *tokenizer.Tokenizer) oracle.Config {
	u64 := func(k string, def uint64) int {
		if v, ok := s1.Uint64(k); ok {
			return int(v)
		}
		return int(def)
	}
	f64 := func(k string, def float64) float64 {
		if v, ok := s1.Float64(k); ok {
			return v
		}
		return def
	}
	pleMults, _ := s1.Uint64Slice("qwen4exp.ple.layer_multipliers")
	pleSizes, _ := s1.Uint64Slice("qwen4exp.ple.head_vocab_sizes")
	pleOffsets, _ := s1.Uint64Slice("qwen4exp.ple.head_offsets")
	cfg := oracle.Config{
		BlockCount: u64("qwen4exp.block_count", 48), ContextLength: u64("qwen4exp.context_length", 262144),
		D: u64("qwen4exp.embedding_length", 2560), HC: u64("qwen4exp.hyper_connection.count", 4),
		HCLR: u64("qwen4exp.hyper_connection.low_rank", 320), VocabSize: tok.VocabSize(),
		RMSNormEps:   f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
		RoPEFreqBase: f64("qwen4exp.rope.freq_base", 1e7), RoPEDim: u64("qwen4exp.rope.dimension_count", 64),
		FullAttnIntv: u64("qwen4exp.full_attention_interval", 4), SSMGroupCount: u64("qwen4exp.ssm.group_count", 16),
		SSMTimeRank: u64("qwen4exp.ssm.time_step_rank", 48), SSMStateSize: u64("qwen4exp.ssm.state_size", 128),
		SSMConvKernel: u64("qwen4exp.ssm.conv_kernel", 4), SSMInnerSize: u64("qwen4exp.ssm.inner_size", 6144),
		NHead: u64("qwen4exp.attention.head_count", 24), NHeadKV: u64("qwen4exp.attention.head_count_kv", 2),
		HeadDim: u64("qwen4exp.attention.key_length", 256), CompressRatio: 4,
		IdxHeads: u64("qwen4exp.attention.indexer.head_count", 4), IdxKeyDim: u64("qwen4exp.attention.indexer.key_length", 128),
		IdxTopK: u64("qwen4exp.attention.indexer.top_k", 2048), ExpertCount: u64("qwen4exp.expert_count", 512),
		ExpertUsedCount: u64("qwen4exp.expert_used_count", 10), ExpertFFNDim: u64("qwen4exp.expert_feed_forward_length", 640),
		SharedFFNDim: u64("qwen4exp.expert_shared_feed_forward_length", 640), PLELayer: 1,
		PLENGramSize: u64("qwen4exp.ple.ngram_size", 3), PLEHeadsPerNG: u64("qwen4exp.ple.heads_per_ngram", 8),
		PLEHeadDim: u64("qwen4exp.embedding_length_per_layer_input", 160), PLEConvKernel: u64("qwen4exp.ple.conv_kernel", 4),
		PLEEOSTokenID:  int32(u64("qwen4exp.ple.eos_token_id", 248044)),
		PLEMultipliers: pleMults, PLEHeadSizes: pleSizes, PLEHeadOffsets: pleOffsets,
	}
	cfg.HCD = cfg.HC * cfg.D
	return cfg
}

func (e *Engine) initEngineCommandState() error {
	var err error
	e.cmdPool = e.hsaCtx.NewCmdPool()
	if e.cbA, err = e.cmdPool.Alloc(); err != nil {
		return err
	}
	if e.cbB, err = e.cmdPool.Alloc(); err != nil {
		return err
	}
	if e.cbCommit, err = e.cmdPool.Alloc(); err != nil {
		return err
	}
	if e.hsaCtx.Info.MaxQueues > 1 {
		e.commitQueue = 1
	}
	e.semGPU = e.hsaCtx.NewTimeline()
	if err = e.compilePipelines(); err != nil {
		return fmt.Errorf("compile pipelines: %w", err)
	}
	if err = e.initKVStreamingResources(); err != nil {
		return fmt.Errorf("init KV streaming resources: %w", err)
	}
	if err = e.allocScratch(); err != nil {
		return fmt.Errorf("alloc scratch: %w", err)
	}
	return nil
}

func (e *Engine) initEngineSubsystems(opts Options, uploader *StagingUploader, stopPrefetch func()) (func(), func(), error) {
	if err := e.uploadDenseAndLUTs(uploader, opts); err != nil {
		return nil, nil, fmt.Errorf("upload dense weights: %w", err)
	}
	stopPrefetch()
	sess, err := e.NewSession()
	if err != nil {
		return nil, nil, fmt.Errorf("alloc session state: %w", err)
	}
	e.activeSession = sess
	if opts.MTPPath != "" {
		if e.mtp, err = LoadMTP(e, uploader, opts.MTPPath, opts.DraftVocabPath); err != nil {
			return nil, nil, fmt.Errorf("load MTP: %w", err)
		}
	}
	startPhase2, cleanupPhase2, err := e.loadExpertsFast2Stage(uploader, opts)
	if err != nil {
		return nil, nil, fmt.Errorf("load experts 3-tier: %w", err)
	}
	if err := e.preRecordGDNBuffers(sess); err != nil {
		return startPhase2, cleanupPhase2, fmt.Errorf("prerecord GDN command buffers: %w", err)
	}
	if err := e.initMegakernel(sess, uploader); err != nil {
		return startPhase2, cleanupPhase2, fmt.Errorf("init Phase 7 megakernel: %w", err)
	}
	if err := e.initDGCCommit(); err != nil {
		return startPhase2, cleanupPhase2, fmt.Errorf("init DGC commit: %w", err)
	}
	if err := e.initGPUDecodeIdx(); err != nil {
		return startPhase2, cleanupPhase2, fmt.Errorf("init GPU Decode QSA indexer: %w", err)
	}
	if e.mtp != nil {
		if err := e.mtp.RebuildPreRecCB(); err != nil {
			return startPhase2, cleanupPhase2, fmt.Errorf("rebuild MTP preRec CB: %w", err)
		}
	}
	if e.adapt, err = NewAdaptiveCache(e.hsaCtx, e.Cfg.BlockCount*e.Cfg.ExpertCount, opts.Adapt); err != nil {
		return startPhase2, cleanupPhase2, fmt.Errorf("adaptive cache: %w", err)
	}
	return startPhase2, cleanupPhase2, nil
}

func Load(opts Options) (*Engine, error) {
	tStart := time.Now()
	if opts.KeepVRAMMiB == 0 {
		opts.KeepVRAMMiB = 2048
	}
	if opts.KVResidentCells == 0 {
		opts.KVResidentCells = 32768
	}
	mf, err := openModelFiles(opts)
	if err != nil {
		return nil, err
	}
	stopPrefetch := startLoadPrefetch(mf.s2, opts.MTPPath)
	defer stopPrefetch()

	hsaCtx, err := hsa.NewContext()
	if err != nil {
		mf.close()
		return nil, fmt.Errorf("hsa init: %w", err)
	}
	pleReader, pleFileSize, err := initPLEReaderWithCache(opts, mf)
	if err != nil {
		hsaCtx.Close()
		mf.close()
		return nil, err
	}
	kvQuantMode, err := ParseKVQuantMode(opts.KVQuant)
	if err != nil {
		pleReader.Close()
		hsaCtx.Close()
		mf.close()
		return nil, err
	}
	cfg := buildOracleConfig(mf.s1, mf.tok)
	pool := cpuexec.NewPool(opts.CPUWorkers)
	auxCPUs, err := cpuexec.ParseAuxCPUs(opts.AuxCPUs, pool.Workers())
	if err != nil {
		pool.Close()
		pleReader.Close()
		hsaCtx.Close()
		mf.close()
		return nil, err
	}
	optInFast := !opts.DeterministicPrefill && os.Getenv("SINFERENCE_OPTIN") != "0"
	cpIntv := opts.CheckpointInterval
	if cpIntv == 0 {
		cpIntv = DefaultCheckpointInterval
	}
	e := &Engine{
		Cfg: cfg, Tokenizer: mf.tok, hsaCtx: hsaCtx, cpuPool: pool, auxCPUs: auxCPUs,
		pinHostCore0: len(auxCPUs) > 0, pleReader: pleReader, pleType: mf.pleInfo.Type,
		pleRowBytes: mf.pleRowBytes, pleCacheFile: opts.PLECacheFile,
		pleCacheMeta: plecache.PLECacheMeta{
			PLEType: uint32(mf.pleInfo.Type), RowBytes: mf.pleRowBytes, PLEFileSize: pleFileSize,
			ConfigHash: plecache.ComputePLEConfigHash(cfg.PLEEOSTokenID, cfg.PLEMultipliers, cfg.PLEHeadSizes, cfg.PLEHeadOffsets),
		},
		shard1: mf.s1, shard2: mf.s2, pleFile: mf.pleFile,
		layers: make([]gpuLayer, cfg.BlockCount), expertLocs: make([]ExpertLoc, cfg.BlockCount*cfg.ExpertCount),
		gdnLayerIdx: make([]int, cfg.BlockCount), qsaLayerIdx: make([]int, cfg.BlockCount),
		kvResCells: max((opts.KVResidentCells/4)*4, 256), kvQuant: kvQuantMode, kvFlags: kvQuantMode.KVFlags(),
		maxCtx: max(opts.MaxContextLength, cfg.ContextLength), kvPrefetchLayer: -1, kvPfStageLayer: -1,
		optInFast: optInFast, checkpointIntv: cpIntv, disableSpeculative: opts.DisableSpeculative,
		mtpSpecOverride: opts.MTPSpec, mtpCumOverride: float32(opts.MTPCum),
	}
	gIdx, qIdx := 0, 0
	for l := range cfg.BlockCount {
		if l%cfg.FullAttnIntv == cfg.FullAttnIntv-1 {
			e.gdnLayerIdx[l], e.qsaLayerIdx[l] = -1, qIdx
			qIdx++
		} else {
			e.gdnLayerIdx[l], e.qsaLayerIdx[l] = gIdx, -1
			gIdx++
		}
	}
	e.initShard2ExpertRaw()
	if err := e.initEngineCommandState(); err != nil {
		e.Close()
		return nil, err
	}
	uploader, err := NewStagingUploader(hsaCtx)
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("staging uploader: %w", err)
	}
	defer uploader.Close()
	startPhase2, cleanupPhase2, err := e.initEngineSubsystems(opts, uploader, stopPrefetch)
	if cleanupPhase2 != nil {
		defer cleanupPhase2()
	}
	if err != nil {
		e.Close()
		return nil, err
	}
	uploader.Close()
	if startPhase2 != nil {
		startPhase2()
	}
	e.Metrics.LoadDurationSec = time.Since(tStart).Seconds()
	return e, nil
}

func (e *Engine) destroyEnginePipelines() {
	for _, p := range e.matVecPipes {
		p.Destroy()
	}
	for bt := range 5 {
		for _, p := range e.matVecBatchPipes[bt] {
			p.Destroy()
		}
		e.matVecBF16SmallPipes[bt].Destroy()
		e.matVecQ8SmallPipes[bt].Destroy()
	}
	for _, m := range []map[gguf.TensorType]*hsa.Kernel{e.batchGateUpPipes, e.batchDownPipes, e.uniqGateUpPipes, e.uniqDownPipes} {
		for _, p := range m {
			p.Destroy()
		}
	}
	for _, p := range []*hsa.Kernel{
		e.pipeReduceDown, e.pipePLEApply, e.pipePLECommit, e.pipeMTPRouter,
		e.pipeArgmaxTop1, e.pipeArgmaxTop1S1, e.pipeArgmaxTop1S2, e.pipeArgmaxTop1S2Gate,
		e.pipeSamplePenalty, e.pipeSampleTopKS1, e.pipeSampleVerifyS2, e.pipeMTPSampleS2Gate,
		e.pipeQ8Coop, e.pipeQ8CoopV4, e.pipeQ6Coop, e.pipeQ6Coop32,
		e.pipeQ6CoopWMMA, e.pipeQ6CoopWMMA16, e.pipeQ6T1_8R, e.pipeQ6T1_16R, e.pipeQ6T1_32R,
		e.pipeUniqGateUpIQ2S16R, e.pipeUniqDownIQ4NL64R, e.pipeUniqDownQ20_64R,
		e.pipeHCNorm, e.pipeHCNormBatch, e.pipeSiLUDiv4, e.pipeHCMixUp, e.pipeHCMixUpBatch,
		e.pipeSwiGLU, e.pipeVecAdd, e.pipeGDNConv, e.pipeGDNConvBatch, e.pipeGDNConvCom,
		e.pipeGDNL2, e.pipeGDNL2Batch, e.pipeGDNRec, e.pipeGDNRecBatch, e.pipeGDNStateCom,
		e.pipeQSANorm, e.pipeQSANormBatch, e.pipeQSAAttn, e.pipeQSAAttnBatch,
		e.pipeQSAAttnSplitS1, e.pipeQSAAttnSplitS2, e.pipeZeroBuf, e.pipeCopyVec4,
		e.pipeMTPFuseR, e.pipeMTPEmbNorm, e.pipeMatVecQ4SoAT1,
	} {
		if p != nil {
			p.Destroy()
		}
	}
}

func (e *Engine) Close() {
	if e == nil {
		return
	}
	e.phase2Cancel.Store(true)
	e.phase2WG.Wait()
	if e.adapt != nil {
		e.adapt.Close()
		e.adapt = nil
	}
	if e.mtp != nil {
		e.mtp.Close()
		e.mtp = nil
	}
	if e.hsaCtx != nil {
		_ = e.hsaCtx.WaitIdle()
	}
	if e.activeSession != nil {
		e.DestroySession(e.activeSession)
		e.activeSession = nil
	}
	e.elasticMu.Lock()
	for _, s := range e.ramSegs {
		s.Free()
	}
	e.ramSegs = nil
	for _, sp := range e.spillSegs {
		sp.Free()
	}
	e.spillSegs = nil
	if e.hsaCtx != nil {
		e.closeCheckpointResources()
		e.closeKVStreamingResources()
		e.closeGPUDecodeIdx()
		e.closeDGCCommit()
		e.closeMegakernel()
		e.closeElasticBounce()
		e.closePrefill()
		for _, s := range e.vramSegs {
			s.Buf.Free()
		}
		e.vramSegs = nil
		for _, b := range e.denseBufs {
			b.Free()
		}
		e.denseBufs = nil
		for _, b := range e.scratchAll {
			b.Free()
		}
		e.scratchAll = nil
		e.destroyEnginePipelines()
		e.semGPU.Destroy()
		e.cmdPool.Destroy()
		e.hsaCtx.Close()
		e.hsaCtx = nil
	}
	e.elasticMu.Unlock()
	if e.cpuPool != nil {
		e.cpuPool.Close()
		e.cpuPool = nil
	}
	e.plePreloadCancel.Store(true)
	e.plePreloadWG.Wait()
	if e.pleCacheFile != "" {
		_, _ = e.SavePLECacheIfDirty(false)
	}
	if e.pleReader != nil {
		e.pleReader.Close()
		e.pleReader = nil
	}
	if e.shard1 != nil {
		_ = e.shard1.Close()
	}
	if e.shard2 != nil {
		_ = e.shard2.Close()
	}
	if e.pleFile != nil {
		_ = e.pleFile.Close()
	}
}

type denseUploader struct {
	e        *Engine
	uploader *StagingUploader
	curSlab  *hsa.Buffer
	curOff   uint64
}

func (du *denseUploader) allocInSlab(data []byte) (uint64, error) {
	need := align64(uint64(len(data)))
	if du.curSlab == nil || du.curOff+need > SegmentBytes {
		sz := max(need, uint64(SegmentBytes))
		b, err := du.e.hsaCtx.AllocVRAM(sz)
		if err != nil {
			if b, err = du.e.hsaCtx.AllocVRAM(sz); err != nil {
				return 0, err
			}
		}
		du.e.denseBufs = append(du.e.denseBufs, b)
		du.curSlab, du.curOff = b, 0
	}
	off := du.curOff
	if err := du.uploader.Upload(du.curSlab, off, data); err != nil {
		return 0, err
	}
	du.curOff += need
	return du.curSlab.Addr + off, nil
}

func (du *denseUploader) uploadTensor(name string) (gpuTensor, error) {
	ti, ok := du.e.shard2.TensorMap[name]
	if !ok {
		return gpuTensor{}, fmt.Errorf("missing tensor %s", name)
	}
	raw, err := du.e.shard2.RawBytes(ti)
	if err != nil {
		return gpuTensor{}, err
	}
	cols := uint32(ti.Dims[0])
	rows := uint32(1)
	if len(ti.Dims) > 1 {
		rows = uint32(ti.Dims[1])
	}
	data := raw
	if ti.Type == gguf.TypeQ8_0 && len(ti.Dims) == 2 {
		if data, err = quant.RepackQ8_0ToSoA(raw, int(rows), int(cols)); err != nil {
			return gpuTensor{}, fmt.Errorf("repack Q8_0 SoA %s: %w", name, err)
		}
	} else if ti.Type == gguf.TypeQ6_K && len(ti.Dims) == 2 {
		if data, err = quant.RepackQ6_KToSoA(raw, int(rows), int(cols)); err != nil {
			return gpuTensor{}, fmt.Errorf("repack Q6_K SoA %s: %w", name, err)
		}
	}
	bda, err := du.allocInSlab(data)
	if err != nil {
		return gpuTensor{}, err
	}
	return gpuTensor{bda: bda, typ: ti.Type, rows: rows, cols: cols}, nil
}

func (du *denseUploader) decodeHostF32(name string) ([]float32, error) {
	ti, ok := du.e.shard2.TensorMap[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %s", name)
	}
	raw, err := du.e.shard2.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	out := make([]float32, ti.NumElements())
	if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (du *denseUploader) uploadQuantLUTs() error {
	e := du.e
	var err error
	if e.lutXXSBDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8)); err != nil {
		return err
	}
	if e.lutSBDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8)); err != nil {
		return err
	}
	if e.lutSignsBDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128)); err != nil {
		return err
	}
	if e.lutIQ4BDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16)); err != nil {
		return err
	}
	iq2sF16 := quant.IQ2SGridF16()
	if e.lutSF16BDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&iq2sF16[0][0])), len(iq2sF16)*16)); err != nil {
		return err
	}
	iq2xxsF16 := quant.IQ2XXSGridF16()
	if e.lutXXSF16BDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&iq2xxsF16[0][0])), len(iq2xxsF16)*16)); err != nil {
		return err
	}
	signF16 := quant.SignMaskF16()
	if e.lutSignMaskF16BDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&signF16[0][0])), len(signF16)*16)); err != nil {
		return err
	}
	xxsSignF16 := quant.IQ2XXSSignMaskF16()
	e.lutXXSSignF16BDA, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&xxsSignF16[0][0])), len(xxsSignF16)*16))
	return err
}

func (du *denseUploader) uploadLayerPLE(gl *gpuLayer, p string) error {
	gl.hasPLE = true
	var err error
	if gl.pleKey, err = du.uploadTensor(p + "ple_key.weight"); err != nil {
		return err
	}
	if gl.pleValue, err = du.uploadTensor(p + "ple_value.weight"); err != nil {
		return err
	}
	if gl.pleConv1D, err = du.decodeHostF32(p + "ple_conv1d.weight"); err != nil {
		return err
	}
	if gl.pleNormConv, err = du.decodeHostF32(p + "ple_norm_conv.weight"); err != nil {
		return err
	}
	if gl.pleNormKey, err = du.decodeHostF32(p + "ple_norm_key.weight"); err != nil {
		return err
	}
	if gl.pleNormQuery, err = du.decodeHostF32(p + "ple_norm_query.weight"); err != nil {
		return err
	}
	if gl.pleConv1DGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleConv1D[0])), len(gl.pleConv1D)*4)); err != nil {
		return err
	}
	if gl.pleNormConvGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormConv[0])), len(gl.pleNormConv)*4)); err != nil {
		return err
	}
	if gl.pleNormKeyGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormKey[0])), len(gl.pleNormKey)*4)); err != nil {
		return err
	}
	gl.pleNormQueryGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.pleNormQuery[0])), len(gl.pleNormQuery)*4))
	return err
}

func (du *denseUploader) uploadLayerQSA(gl *gpuLayer, p string) error {
	var err error
	var gt gpuTensor
	if gl.attnQ, err = du.uploadTensor(p + "attn_q.weight"); err != nil {
		return err
	}
	if gl.attnK, err = du.uploadTensor(p + "attn_k.weight"); err != nil {
		return err
	}
	if gl.attnV, err = du.uploadTensor(p + "attn_v.weight"); err != nil {
		return err
	}
	if gl.attnOutput, err = du.uploadTensor(p + "attn_output.weight"); err != nil {
		return err
	}
	if gt, err = du.uploadTensor(p + "attn_q_norm.weight"); err != nil {
		return err
	}
	gl.attnQNorm = gt.bda
	if gt, err = du.uploadTensor(p + "attn_k_norm.weight"); err != nil {
		return err
	}
	gl.attnKNorm = gt.bda
	if gl.idxQProj, err = du.uploadTensor(p + "indexer.q_proj.weight"); err != nil {
		return err
	}
	if gl.idxKProj, err = du.uploadTensor(p + "indexer.k_proj.weight"); err != nil {
		return err
	}
	if gl.idxQNorm, err = du.decodeHostF32(p + "indexer.q_norm.weight"); err != nil {
		return err
	}
	if gl.idxKNorm, err = du.decodeHostF32(p + "indexer.k_norm.weight"); err != nil {
		return err
	}
	if gl.idxQNormGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.idxQNorm[0])), len(gl.idxQNorm)*4)); err != nil {
		return err
	}
	gl.idxKNormGPU, err = du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.idxKNorm[0])), len(gl.idxKNorm)*4))
	return err
}

func (du *denseUploader) uploadLayerGDN(gl *gpuLayer, p string) error {
	var err error
	var gt gpuTensor
	if gl.attnQKV, err = du.uploadTensor(p + "attn_qkv.weight"); err != nil {
		return err
	}
	if gl.attnGate, err = du.uploadTensor(p + "attn_gate.weight"); err != nil {
		return err
	}
	if gl.ssmOut, err = du.uploadTensor(p + "ssm_out.weight"); err != nil {
		return err
	}
	if gl.ssmAlpha, err = du.uploadTensor(p + "ssm_alpha.weight"); err != nil {
		return err
	}
	if gl.ssmBeta, err = du.uploadTensor(p + "ssm_beta.weight"); err != nil {
		return err
	}
	if gt, err = du.uploadTensor(p + "ssm_conv1d.weight"); err != nil {
		return err
	}
	gl.ssmConv1D = gt.bda
	if gt, err = du.uploadTensor(p + "ssm_a"); err != nil {
		return err
	}
	gl.ssmA = gt.bda
	if gt, err = du.uploadTensor(p + "ssm_dt.bias"); err != nil {
		return err
	}
	gl.ssmDtBias = gt.bda
	if gt, err = du.uploadTensor(p + "ssm_norm.weight"); err != nil {
		return err
	}
	gl.ssmNorm = gt.bda
	return nil
}

func (du *denseUploader) uploadLayerDense(l int) error {
	p := fmt.Sprintf("blk.%d.", l)
	gl := &du.e.layers[l]
	gl.isQSA = (l%du.e.Cfg.FullAttnIntv == du.e.Cfg.FullAttnIntv-1)
	var err error
	var gt gpuTensor
	if gt, err = du.uploadTensor(p + "hc_attn_norm.weight"); err != nil {
		return err
	}
	gl.hcAttnNorm = gt.bda
	if gl.hcAttnDown, err = du.uploadTensor(p + "hc_attn_down.weight"); err != nil {
		return err
	}
	if gl.hcAttnUp, err = du.uploadTensor(p + "hc_attn_up.weight"); err != nil {
		return err
	}
	if gl.hcAttnInject, err = du.uploadTensor(p + "hc_attn_inject.weight"); err != nil {
		return err
	}
	if gt, err = du.uploadTensor(p + "hc_ffn_norm.weight"); err != nil {
		return err
	}
	gl.hcFFNNorm = gt.bda
	if gl.hcFFNDown, err = du.uploadTensor(p + "hc_ffn_down.weight"); err != nil {
		return err
	}
	if gl.hcFFNUp, err = du.uploadTensor(p + "hc_ffn_up.weight"); err != nil {
		return err
	}
	if gl.hcFFNInject, err = du.uploadTensor(p + "hc_ffn_inject.weight"); err != nil {
		return err
	}
	if l == du.e.Cfg.PLELayer {
		if err := du.uploadLayerPLE(gl, p); err != nil {
			return err
		}
	}
	if gl.isQSA {
		if err := du.uploadLayerQSA(gl, p); err != nil {
			return err
		}
	} else if err := du.uploadLayerGDN(gl, p); err != nil {
		return err
	}
	if gl.ffnGateInp, err = du.uploadTensor(p + "ffn_gate_inp.weight"); err != nil {
		return err
	}
	if gl.ffnGateInpShexp, err = du.decodeHostF32(p + "ffn_gate_inp_shexp.weight"); err != nil {
		return err
	}
	shBDA, err := du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&gl.ffnGateInpShexp[0])), len(gl.ffnGateInpShexp)*4))
	if err != nil {
		return err
	}
	gl.ffnGateInpShexpGPU = gpuTensor{bda: shBDA, typ: gguf.TypeF32, rows: 1, cols: uint32(len(gl.ffnGateInpShexp))}
	if gl.ffnGateShexp, err = du.uploadTensor(p + "ffn_gate_shexp.weight"); err != nil {
		return err
	}
	if gl.ffnUpShexp, err = du.uploadTensor(p + "ffn_up_shexp.weight"); err != nil {
		return err
	}
	gl.ffnDownShexp, err = du.uploadTensor(p + "ffn_down_shexp.weight")
	return err
}

func (du *denseUploader) loadControlVectorSums(cvecs []ControlVectorSpec, singleLayer, firstL, lastL int) ([][]float64, bool, error) {
	sumVecs := make([][]float64, du.e.Cfg.BlockCount)
	negScaleOnly := true
	for _, cv := range cvecs {
		if cv.Scale >= 0 {
			negScaleOnly = false
		}
		ef, err := gguf.Open(cv.Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
		if err != nil {
			return nil, false, fmt.Errorf("open control vector %s: %w", cv.Path, err)
		}
		lo, hi := firstL, lastL
		if singleLayer >= 0 {
			lo, hi = singleLayer, singleLayer
		}
		for l := lo; l <= hi; l++ {
			if err := du.addControlVectorLayer(ef, cv.Scale, l, sumVecs); err != nil {
				_ = ef.Close()
				return nil, false, err
			}
		}
		_ = ef.Close()
	}
	return sumVecs, negScaleOnly, nil
}

func (du *denseUploader) addControlVectorLayer(ef *gguf.File, scale float64, l int, sumVecs [][]float64) error {
	ti := ef.TensorMap[fmt.Sprintf("direction.%d", l)]
	if ti == nil {
		return nil
	}
	raw, err := ef.RawBytes(ti)
	if err != nil {
		return err
	}
	v := make([]float32, du.e.Cfg.D)
	if err := quant.DequantizeRow(ti.Type, raw, v); err != nil {
		return err
	}
	if sumVecs[l] == nil {
		sumVecs[l] = make([]float64, du.e.Cfg.D)
	}
	for i, x := range v {
		sumVecs[l][i] += scale * float64(x)
	}
	return nil
}

func (du *denseUploader) uploadControlVec(vec64 []float64, negScaleOnly bool) (uint64, float32, error) {
	var nsq float64
	for _, x := range vec64 {
		nsq += x * x
	}
	norm := math.Sqrt(nsq)
	if norm == 0 {
		return 0, 0, nil
	}
	v := make([]float32, du.e.Cfg.D)
	for i, x := range vec64 {
		v[i] = float32(x / norm)
	}
	bda, err := du.allocInSlab(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
	if err != nil {
		return 0, 0, err
	}
	sc := float32(norm)
	if !du.e.espModeAdd && negScaleOnly {
		sc = -sc
	}
	return bda, sc, nil
}

func parseCVecOptions(opts Options, blockCount int) (mode, dirMode string, singleLayer, firstL, lastL int, err error) {
	mode = strings.ToLower(strings.TrimSpace(opts.CVecMode))
	if mode == "" {
		mode = "project"
	}
	if mode != "project" && mode != "add" {
		return "", "", 0, 0, 0, fmt.Errorf("invalid cvec-mode %q (want project or add)", opts.CVecMode)
	}
	dirMode = strings.ToLower(strings.TrimSpace(opts.CVecDir))
	if dirMode == "" {
		dirMode = "per-layer"
	}
	singleLayer = -1
	if after, ok := strings.CutPrefix(dirMode, "single:"); ok {
		lvl, errA := strconv.Atoi(after)
		if errA != nil || lvl < 0 || lvl >= blockCount {
			return "", "", 0, 0, 0, fmt.Errorf("invalid cvec-dir %q (layer must be 0..%d)", opts.CVecDir, blockCount-1)
		}
		singleLayer = lvl
	} else if dirMode != "per-layer" {
		return "", "", 0, 0, 0, fmt.Errorf("invalid cvec-dir %q (want per-layer or single:L)", opts.CVecDir)
	}
	firstL, lastL = opts.CVecLayerFirst, opts.CVecLayerLast
	if firstL == 0 && lastL == 0 {
		firstL, lastL = 4, 44
	}
	firstL = max(firstL, 0)
	lastL = min(lastL, blockCount-1)
	return mode, dirMode, singleLayer, firstL, lastL, nil
}

func (du *denseUploader) uploadControlVectors(opts Options) error {
	e := du.e
	e.espDirs = make([]uint64, e.Cfg.BlockCount)
	e.espScales = make([]float32, e.Cfg.BlockCount)
	cvecs := opts.ControlVectors
	if len(cvecs) == 0 && opts.ESPPath != "" {
		cvecs = []ControlVectorSpec{{Path: opts.ESPPath, Scale: 1.0}}
	}
	if len(cvecs) == 0 {
		return nil
	}
	mode, dirMode, singleLayer, firstL, lastL, err := parseCVecOptions(opts, e.Cfg.BlockCount)
	if err != nil {
		return err
	}
	e.espModeAdd = (mode == "add")
	sumVecs, negScaleOnly, err := du.loadControlVectorSums(cvecs, singleLayer, firstL, lastL)
	if err != nil {
		return err
	}
	if singleLayer >= 0 && sumVecs[singleLayer] != nil {
		bda, sc, err := du.uploadControlVec(sumVecs[singleLayer], negScaleOnly)
		if err != nil {
			return err
		}
		for l := firstL; l <= lastL; l++ {
			e.espDirs[l], e.espScales[l] = bda, sc
		}
	} else {
		for l := firstL; l <= lastL; l++ {
			if sumVecs[l] == nil {
				continue
			}
			bda, sc, err := du.uploadControlVec(sumVecs[l], negScaleOnly)
			if err != nil {
				return err
			}
			e.espDirs[l], e.espScales[l] = bda, sc
		}
	}
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "esp:%s:%s:%d-%d:", mode, dirMode, firstL, lastL)
	for _, cv := range cvecs {
		_, _ = fmt.Fprintf(h, "%s@%.6g;", cv.Path, cv.Scale)
	}
	var tmp [4]byte
	for l := range e.Cfg.BlockCount {
		binary.LittleEndian.PutUint32(tmp[:], math.Float32bits(e.espScales[l]))
		h.Write(tmp[:])
	}
	e.espDigest = hex.EncodeToString(h.Sum(nil)[:8])
	e.espLoaded = true
	return nil
}

func (e *Engine) uploadDenseAndLUTs(uploader *StagingUploader, opts Options) error {
	du := &denseUploader{e: e, uploader: uploader}
	if err := du.uploadQuantLUTs(); err != nil {
		return err
	}
	e.tokenEmbdInfo = e.shard2.TensorMap["token_embd.weight"]
	if e.tokenEmbdInfo == nil {
		return fmt.Errorf("missing token_embd.weight")
	}
	var err error
	if e.tokenEmbdData, err = e.shard2.RawBytes(e.tokenEmbdInfo); err != nil {
		return err
	}
	if e.outputWeight, err = du.uploadTensor("output.weight"); err != nil {
		return err
	}
	tOutNorm, err := du.uploadTensor("output_hc_norm.weight")
	if err != nil {
		return err
	}
	e.outputHCNorm = tOutNorm.bda
	if e.outputHCDown, err = du.uploadTensor("output_hc_down.weight"); err != nil {
		return err
	}
	if e.outputHCUp, err = du.uploadTensor("output_hc_up.weight"); err != nil {
		return err
	}
	for l := range e.Cfg.BlockCount {
		if err := du.uploadLayerDense(l); err != nil {
			return err
		}
	}
	return du.uploadControlVectors(opts)
}
