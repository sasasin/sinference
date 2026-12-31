package prefill

import (
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

// Workspace manages the dedicated VRAM `own_region` for chunked Prefill (Section 5.3 #2),
// sizing all intermediate tensors for up to maxT tokens cleanly in pure GDDR6 VRAM with buffer aliasing.
type Workspace struct {
	hsaCtx   *hsa.Context
	maxT     int
	bufs     []*hsa.Buffer
	hostBufs []*hsa.Buffer

	// Core activation buffers in pure GDDR6 VRAM:
	// RFull [maxT, 4, 2560] f32 is used for exact layers 0 & 40..47, and ALIASSES RQ16 + RQ16Scale
	// (21,760 B/tok <= 40,960 B/tok) in-place during layers 1..39 -> saves 425 MiB at 20K!
	RFull        *hsa.Buffer // [maxT, 4, 2560] f32 (also hosts RQ16 + RQ16Scale for layers 1..39!)
	RQ16BDA      uint64      // aliased to RFull.Addr
	RQ16ScaleBDA uint64      // aliased to RFull.Addr + align64(maxT * 10240 * 2)
	X            *hsa.Buffer // [maxT, 2560] f32 (mixed_h, also PLE decoded emb)
	XFP16        *hsa.Buffer // [maxT, 2560] fp16 (XCACHE 10-bit lossless FP16, reused across K=2560 Dense)

	// HC intermediates
	Lo      *hsa.Buffer // [maxT, 320] f32
	PrevOut *hsa.Buffer // [maxT, 2560] f32
	PrevInj *hsa.Buffer // [maxT, 4] f32

	// MoE Q16 combined output Dm (layers 1..39)
	DmQ16      *hsa.Buffer // [maxT, 2560] s16
	DmQ16Scale *hsa.Buffer // [maxT, 80] f32

	// Aliased large chunk activation buffers (mutually exclusive lifetimes across HC / PLE / GDN / QSA / Fused MoE!):
	Buf12K *hsa.Buffer
	Buf10K *hsa.Buffer
	Buf6K  *hsa.Buffer
	Alpha  *hsa.Buffer // [maxT, 48] f32
	Beta   *hsa.Buffer // [maxT, 48] f32
	ShDot  *hsa.Buffer // [maxT] f32

	// Fixed-size shared Dense FP16 scratch (60 MiB)
	WFP16 *hsa.Buffer // 12288 * 2560 * 2 B (60 MiB)

	// Compact ReBAR descriptors for Grouped Fused MoE (~180 KB total)
	MoEJobsBuf    *hsa.Buffer
	HMoEJobsBytes []byte
	MoETilesBuf   *hsa.Buffer
	HMoETilesU32  []uint32

	// Host-accessible staging buffers (HostFine SysRAM for CPU read/write, ReBAR write-only for bucket/reduce indices)
	HostR         *hsa.Buffer // [maxT, 10240] f32
	HHostR        []float32
	HHostRBytes   []byte
	Router        *hsa.Buffer // [maxT, 512] f32
	HRouter       []float32
	HostIdxK      *hsa.Buffer // [maxT, 128] f32
	HHostIdxK     []float32
	HostIdxQ      *hsa.Buffer // [maxT, 512] f32
	HHostIdxQ     []float32
	MoEBucketIdx  *hsa.Buffer // [maxT * 10] u32
	HMoEBucketI   []uint32
	MoEBucketWt   *hsa.Buffer // [maxT * 10] f32
	HMoEBucketW   []float32
	MoERedTokOff  *hsa.Buffer // [maxT * 10 * 2] u32
	HMoERedTokOff []uint32
	MoERedRow     *hsa.Buffer // [maxT * 10] u32
	HMoERedRow    []uint32
	MoERedWt      *hsa.Buffer // [maxT * 10] f32
	HMoERedWt     []float32
	Pos3D         *hsa.Buffer // [maxT * 3] u32
	HPos3D        []uint32

	// On-demand long-context QSA Block Indexer GPU buffers (grown lazily when nKV > 2051)
	qsaCapBlocks  int
	qsaVRAMBytes  uint64      // GDDR6 VRAM bytes currently held by QSA score buffers (included in TotalVRAMBytes!)
	QSAPooledK    *hsa.Buffer // [qsaCapBlocks, 128] f32 (HostFine staging for host<->GPU prefix sync)
	HQSAPooledK   []float32
	QSAPooledKDev *hsa.Buffer // [qsaCapBlocks, 128] f32 (PURE GDDR6)
	QSAPooledKS8  *hsa.Buffer // [qsaCapBlocks, 36 u32] packed S8+scale (144 B/block, PURE GDDR6)
	QSAScores     *hsa.Buffer // [QSAScoreBatch, qsaCapBlocks] f32 (PURE GDDR6)
	QSAGroupMax   *hsa.Buffer // [QSAScoreBatch, ceil(qsaCapBlocks/8)] f32 (PURE GDDR6)

	TotalVRAMBytes uint64
}

// EstimateWorkspaceBytes returns the pure DEVICE_LOCAL VRAM bytes required by NewWorkspace(maxT).
func EstimateWorkspaceBytes(maxT int) uint64 {
	return EstimateWorkspaceBytesExtra(maxT, 0)
}

// EstimateWorkspaceBytesExtra returns the pure DEVICE_LOCAL VRAM bytes required by NewWorkspaceWithExtraBuf10K.
func EstimateWorkspaceBytesExtra(maxT int, extraBuf10K uint64) uint64 {
	if maxT < 64 {
		maxT = 64
	}
	T := uint64(maxT)
	perTok := uint64(
		10240*4 + // RFull (aliases RQ16 + RQ16Scale for layers 1..39!)
			2560*4 + 2560*2 + // X + XFP16 (XCACHE)
			320*4 + 2560*4 + 4*4 + // Lo, PrevOut, PrevInj
			2560*2 + 80*4 + // DmQ16
			12800*4 + 10240*4 + 6144*4 + // Buf12K (exact 10*T FP16 rows for 1-flush MoE!), Buf10K, Buf6K (aliased for HC/GDN/QSA/FusedMoE!)
			48*4 + 48*4 + 4 + // Alpha, Beta, ShDot
			10*4*6, // ReBAR MoEBucketIdx/Wt + MoERedTokOff/Row/Wt
	)
	fixed := uint64(
		12288*2560*2 + // WFP16 (60 MiB)
			MoEGroupMaxJobs*48 + MoEGroupMaxTiles*8, // Grouped Fused MoE descriptors (~180 KB)
	)
	return T*perTok + fixed + align64(extraBuf10K)
}

// NewWorkspace allocates the dedicated `own_region` Prefill workspace for up to maxT tokens.
func NewWorkspace(hsaCtx *hsa.Context, maxT int) (*Workspace, error) {
	return NewWorkspaceWithExtraBuf10K(hsaCtx, maxT, 0)
}

// NewWorkspaceWithExtraBuf10K allocates the Prefill workspace with optional extra bytes appended to Buf10K.
func NewWorkspaceWithExtraBuf10K(hsaCtx *hsa.Context, maxT int, extraBuf10K uint64) (*Workspace, error) {
	if maxT < 64 {
		maxT = 64
	}
	w := &Workspace{hsaCtx: hsaCtx, maxT: maxT}
	T := uint64(maxT)
	if err := w.allocCoreBuffers(T, extraBuf10K); err != nil {
		w.Close()
		return nil, err
	}
	if err := w.allocHostStagingBuffers(maxT); err != nil {
		w.Close()
		return nil, err
	}
	if err := w.allocMoEIndexBuffers(maxT); err != nil {
		w.Close()
		return nil, err
	}
	return w, nil
}

func (w *Workspace) allocDev(bytes uint64) (*hsa.Buffer, error) {
	bytes = align64(bytes)
	b, err := w.hsaCtx.AllocVRAM(bytes)
	if err != nil {
		return nil, err
	}
	w.bufs = append(w.bufs, b)
	w.TotalVRAMBytes += bytes
	return b, nil
}

func (w *Workspace) allocHostF32(nF32 int) (*hsa.Buffer, []float32, unsafe.Pointer, error) {
	bytes := align64(uint64(nF32) * 4)
	b, err := w.hsaCtx.AllocHostFine(bytes)
	if err != nil {
		return nil, nil, nil, err
	}
	w.hostBufs = append(w.hostBufs, b)
	return b, unsafe.Slice((*float32)(b.Ptr), nF32), b.Ptr, nil
}

func (w *Workspace) allocReBAR(bytes uint64) (*hsa.Buffer, unsafe.Pointer, error) {
	bytes = align64(bytes)
	if b, err := w.hsaCtx.AllocVRAM(bytes); err == nil {
		if err := b.AllowCPUAccess(); err == nil {
			w.bufs = append(w.bufs, b)
			w.TotalVRAMBytes += bytes
			return b, b.Ptr, nil
		}
		b.Free()
	}
	b, err := w.hsaCtx.AllocHostFine(bytes)
	if err != nil {
		return nil, nil, err
	}
	w.hostBufs = append(w.hostBufs, b)
	return b, b.Ptr, nil
}

type devBufSlot struct {
	dst   **hsa.Buffer
	bytes uint64
}

func (w *Workspace) allocCoreBuffers(T, extraBuf10K uint64) error {
	slots := []devBufSlot{
		{&w.RFull, T * 10240 * 4},
		{&w.X, T * 2560 * 4},
		{&w.XFP16, T * 2560 * 2},
		{&w.Lo, T * 320 * 4},
		{&w.PrevOut, T * 2560 * 4},
		{&w.PrevInj, T * 4 * 4},
		{&w.DmQ16, T * 2560 * 2},
		{&w.DmQ16Scale, T * 80 * 4},
		{&w.Buf12K, T * 12800 * 4},
		{&w.Buf10K, T*10240*4 + align64(extraBuf10K)},
		{&w.Buf6K, T * 6144 * 4},
		{&w.Alpha, T * 48 * 4},
		{&w.Beta, T * 48 * 4},
		{&w.ShDot, T * 4},
		{&w.WFP16, 12288 * 2560 * 2}, // Fixed-size Dense FP16 scratch (60 MiB)
	}
	for _, s := range slots {
		b, err := w.allocDev(s.bytes)
		if err != nil {
			return err
		}
		*s.dst = b
	}
	w.RQ16BDA = w.RFull.Addr
	w.RQ16ScaleBDA = w.RFull.Addr + align64(T*10240*2)
	return nil
}

func (w *Workspace) allocHostStagingBuffers(maxT int) error {
	var pJobs, pTiles, pR unsafe.Pointer
	var err error
	if w.MoEJobsBuf, pJobs, err = w.allocReBAR(MoEGroupMaxJobs * 48); err != nil {
		return err
	}
	w.HMoEJobsBytes = unsafe.Slice((*byte)(pJobs), MoEGroupMaxJobs*48)
	if w.MoETilesBuf, pTiles, err = w.allocReBAR(MoEGroupMaxTiles * 8); err != nil {
		return err
	}
	w.HMoETilesU32 = unsafe.Slice((*uint32)(pTiles), MoEGroupMaxTiles*2)
	if w.HostR, w.HHostR, pR, err = w.allocHostF32(maxT * 10240); err != nil {
		return err
	}
	w.HHostRBytes = unsafe.Slice((*byte)(pR), maxT*10240*4)
	if w.Router, w.HRouter, _, err = w.allocHostF32(maxT * 512); err != nil {
		return err
	}
	if w.HostIdxK, w.HHostIdxK, _, err = w.allocHostF32(maxT * 128); err != nil {
		return err
	}
	if w.HostIdxQ, w.HHostIdxQ, _, err = w.allocHostF32(maxT * 512); err != nil {
		return err
	}
	return nil
}

func (w *Workspace) allocMoEIndexBuffers(maxT int) error {
	T := uint64(maxT)
	var pBI, pBW, pRTO, pRR, pRW, pP3 unsafe.Pointer
	var err error
	if w.MoEBucketIdx, pBI, err = w.allocReBAR(T * 10 * 4); err != nil {
		return err
	}
	w.HMoEBucketI = unsafe.Slice((*uint32)(pBI), maxT*10)
	if w.MoEBucketWt, pBW, err = w.allocReBAR(T * 10 * 4); err != nil {
		return err
	}
	w.HMoEBucketW = unsafe.Slice((*float32)(pBW), maxT*10)
	if w.MoERedTokOff, pRTO, err = w.allocReBAR(T * 10 * 2 * 4); err != nil {
		return err
	}
	w.HMoERedTokOff = unsafe.Slice((*uint32)(pRTO), maxT*10*2)
	if w.MoERedRow, pRR, err = w.allocReBAR(T * 10 * 4); err != nil {
		return err
	}
	w.HMoERedRow = unsafe.Slice((*uint32)(pRR), maxT*10)
	if w.MoERedWt, pRW, err = w.allocReBAR(T * 10 * 4); err != nil {
		return err
	}
	w.HMoERedWt = unsafe.Slice((*float32)(pRW), maxT*10)
	if w.Pos3D, pP3, err = w.allocReBAR(T * 3 * 4); err != nil {
		return err
	}
	w.HPos3D = unsafe.Slice((*uint32)(pP3), maxT*3)
	return nil
}

// qsaScoreBufSizes returns the DEVICE_LOCAL VRAM bytes and batch size for QSA Block Indexer buffers.
func qsaScoreBufSizes(capB int) (scoreBatch int, scBytes, gmBytes uint64) {
	nGrp := (capB + 7) / 8
	if capB <= 65536 {
		scoreBatch = QSAScoreBatchFast
		scBytes = align64(uint64(scoreBatch) * uint64(capB) * 2)
		gmBytes = align64(uint64(scoreBatch) * uint64(nGrp) * 4)
		// Coarse-to-Fine V5 (active at totalB > 24576) needs >= 76 MiB QSAScores (3072 tok x 12288 cand FP16 = 75.5 MiB)
		// and >= 32 MiB QSAGroupMax (CandBlocks 14.1 MiB + CoarseQ 2 MiB + Fine GM/SG 10.6 MiB).
		if capB > 24576 {
			if scBytes < (76 << 20) {
				scBytes = 76 << 20
			}
			if gmBytes < (32 << 20) {
				gmBytes = 32 << 20
			}
		}
		return
	}
	// >256K (512K..1M): Coarse-to-Fine V5 time-shares QSAScores between Coarse (<=288 tiles x capB FP16)
	// and Fine (2048 tok x 16384 cand FP16 = 64 MiB), saving 144 MiB VRAM at 1M while keeping fallback exact
	// scoring safe at scoreBatch=256 (256 x 262144 x 2 = 128 MiB <= 144 MiB, GM = 32 MiB)!
	scoreBatch = 256
	scBytes = align64(uint64(288) * uint64(capB) * 2)
	if minFine := uint64(76 << 20); scBytes < minFine {
		scBytes = minFine
	}
	gmBytes = 32 << 20
	if needGM := align64(uint64(scoreBatch) * uint64(nGrp) * 4); gmBytes < needGM {
		gmBytes = needGM
	}
	return
}

func qsaPooledKDevBytes(capB int) uint64 {
	// gpuIdxAligned writes only newB <= maxT/4 (~4,608 blocks = 2.3 MiB) relative to offset 0;
	// cap QSAPooledKDev at 8192 blocks (4 MiB) for >64K ctx -> saves 124 MiB VRAM at 1M!
	devB := capB
	if devB > 16384 {
		devB = 8192
	}
	return align64(uint64(devB * 128 * 4))
}

// EstimateQSAScoreBytes returns the (vramBytes, sysBytes) that will be allocated
// by EnsureQSAScoreBuffers(needBlocks).
func EstimateQSAScoreBytes(needBlocks int) (vramBytes, sysBytes uint64) {
	capB := 2048
	for capB < needBlocks {
		capB *= 2
	}
	pkBytes := align64(uint64(capB * 128 * 4))
	pkDevBytes := qsaPooledKDevBytes(capB)
	pkS8Bytes := align64(uint64(capB * 36 * 4))
	_, scBytes, gmBytes := qsaScoreBufSizes(capB)
	return pkDevBytes + pkS8Bytes + scBytes + gmBytes, pkBytes
}

// EnsureQSAScoreBuffers lazily allocates/grows the long-context QSA Block Indexer GPU buffers for >= needBlocks blocks.
// Accounts all DEVICE_LOCAL QSA score buffers into w.TotalVRAMBytes so own_region has zero off-book VRAM.
func (w *Workspace) EnsureQSAScoreBuffers(needBlocks int) error {
	if needBlocks <= w.qsaCapBlocks && w.QSAPooledK != nil {
		return nil
	}
	capB := 2048
	for capB < needBlocks {
		capB *= 2
	}
	if w.TotalVRAMBytes >= w.qsaVRAMBytes {
		w.TotalVRAMBytes -= w.qsaVRAMBytes
	} else {
		w.TotalVRAMBytes = 0
	}
	w.qsaVRAMBytes = 0
	if w.QSAPooledK != nil {
		w.QSAPooledK.Free()
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.QSAPooledKDev.Free()
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.QSAPooledKS8.Free()
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.QSAScores.Free()
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.QSAGroupMax.Free()
		w.QSAGroupMax = nil
	}
	w.qsaCapBlocks = 0

	pkBytes := align64(uint64(capB * 128 * 4))
	pk, err := w.hsaCtx.AllocHostFine(pkBytes)
	if err != nil {
		return err
	}
	pkDevBytes := qsaPooledKDevBytes(capB)
	pkDev, err := w.hsaCtx.AllocVRAM(pkDevBytes)
	if err != nil {
		pk.Free()
		return err
	}
	pkS8Bytes := align64(uint64(capB * 36 * 4))
	pkS8, err := w.hsaCtx.AllocVRAM(pkS8Bytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		return err
	}
	_, scBytes, gmBytes := qsaScoreBufSizes(capB)
	sc, err := w.hsaCtx.AllocVRAM(scBytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		pkS8.Free()
		return err
	}
	gm, err := w.hsaCtx.AllocVRAM(gmBytes)
	if err != nil {
		pk.Free()
		pkDev.Free()
		pkS8.Free()
		sc.Free()
		return err
	}
	w.QSAPooledK = pk
	w.HQSAPooledK = unsafe.Slice((*float32)(pk.Ptr), capB*128)
	w.QSAPooledKDev = pkDev
	w.QSAPooledKS8 = pkS8
	w.QSAScores = sc
	w.QSAGroupMax = gm
	w.qsaCapBlocks = capB
	w.qsaVRAMBytes = pkDevBytes + pkS8Bytes + scBytes + gmBytes
	w.TotalVRAMBytes += w.qsaVRAMBytes
	return nil
}

// QSACapBlocks returns the current block capacity of QSA score buffers (0 if unallocated).
func (w *Workspace) QSACapBlocks() int { return w.qsaCapBlocks }

// QSAVRAMBytes returns the currently allocated GDDR6 VRAM bytes for QSA score buffers.
func (w *Workspace) QSAVRAMBytes() uint64 { return w.qsaVRAMBytes }

// QSAScoreBatchTokens returns the active token batch size allocated in QSAScores/QSAGroupMax.
func (w *Workspace) QSAScoreBatchTokens() int {
	sb, _, _ := qsaScoreBufSizes(w.qsaCapBlocks)
	return sb
}

func (w *Workspace) MaxTokens() int { return w.maxT }

func (w *Workspace) Close() {
	if w == nil {
		return
	}
	if w.QSAPooledK != nil {
		w.QSAPooledK.Free()
		w.QSAPooledK = nil
	}
	if w.QSAPooledKDev != nil {
		w.QSAPooledKDev.Free()
		w.QSAPooledKDev = nil
	}
	if w.QSAPooledKS8 != nil {
		w.QSAPooledKS8.Free()
		w.QSAPooledKS8 = nil
	}
	if w.QSAScores != nil {
		w.QSAScores.Free()
		w.QSAScores = nil
	}
	if w.QSAGroupMax != nil {
		w.QSAGroupMax.Free()
		w.QSAGroupMax = nil
	}
	for _, b := range w.bufs {
		b.Free()
	}
	for _, b := range w.hostBufs {
		b.Free()
	}
	w.bufs = nil
	w.hostBufs = nil
	w.qsaCapBlocks = 0
	w.qsaVRAMBytes = 0
	w.TotalVRAMBytes = 0
}
