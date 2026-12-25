package spirv

import "math"

const (
	// KVSysSegShift / KVSysSegPages / KVSysSegMask define fixed-size zero-copy SysRAM GTT segments:
	//   - 8192 pages = 32,768 cells per segment (~32.5 MiB/layer for INT8).
	//   - Segment directory [KVSysMaxSegs][4] uint64 holds {segK, segV, segKSc, segVSc} BDAs.
	KVSysSegShift = 13
	KVSysSegPages = 1 << KVSysSegShift // 8192 pages = 32K tokens
	KVSysSegMask  = KVSysSegPages - 1  // 8191
	KVSysMaxSegs  = 64                 // up to 524,288 pages = 2M tokens

	// KVFlagSysSegmented (bit 3 of KVFlags) selects segmented SysRAM directory addressing in QSA Attention kernels
	// (SysKCacheAddr = dirBDA; SysV/KSc/VSc unused). Linear staging buffers keep bit 3 = 0 for zero overhead.
	KVFlagSysSegmented = uint32(1 << 3)

	// KVFlagSysCompactStage (bit 4 of KVFlags) selects compact GDDR6 staging + seamless segmented SysRAM overflow
	// in QSAPrefillAttnV5 (SysKCacheAddr points to [6]uint64 {stageK, stageV, stageKSc, stageVSc, pageToStage, sysDir}).
	KVFlagSysCompactStage = uint32(1 << 4)

	// KVTransferFlagSegmented (bit 0 of KVPageTransferPushConst.Flags) selects segmented SysRAM directory addressing
	// in KVPageScatter/KVPageGather (StageKAddr = dirBDA; StageV/KSc/VSc unused).
	KVTransferFlagSegmented = uint32(1 << 0)

	// KVTransferFlagIndirectCount (bit 1 of KVPageTransferPushConst.Flags) enables persistent-grid indirect scatter
	// where StageVAddr holds the IndirectCmd BDA ({gridX, 1, 1, totalU}) so Queue-2 scatter saturates PCIe 5.0
	// with only MaxWGs workgroups while leaving 85%+ of CUs free for concurrent compute!
	KVTransferFlagIndirectCount = uint32(1 << 1)

	// KVTransferFlagStageSlotByLogPage (bit 2 of KVPageTransferPushConst.Flags) indexes SlotMapAddr by stPage
	// (logical page -> compact GDDR6 stage slot) instead of by indirect work item idx!
	KVTransferFlagStageSlotByLogPage = uint32(1 << 2)

	// KVTransferFlagLinearSlot (bit 3 of KVPageTransferPushConst.Flags) writes directly to vSlot = StageBasePage + idx
	// without reading SlotMapAddr (100% disjoint from kvSelPageToStage for Dual-Stage pipelining!).
	KVTransferFlagLinearSlot = uint32(1 << 3)
)

// KVPageTransferPushConst is the push constant block for KVPageScatterShader and KVPageGatherShader (120 bytes <= 128 B).
// Supports all 3 KV quantization modes (INT8, K8V4, Q4_0) via per-page u32 counts,
// and direct zero-copy indexing into linear or segmented SysRAM GTT backing stores via StageBasePage or LogPageMapAddr.
type KVPageTransferPushConst struct {
	StageKAddr     uint64 // [*, KU32PerPage] u32 (or [KVSysMaxSegs][4] u64 directory when Flags&KVTransferFlagSegmented != 0)
	StageVAddr     uint64 // [*, VU32PerPage] u32
	StageKScAddr   uint64 // [*, KScU32PerPage] u32
	StageVScAddr   uint64 // [*, VScU32PerPage] u32
	CacheKAddr     uint64 // [residentPages, KU32PerPage] u32 (VRAM)
	CacheVAddr     uint64 // [residentPages, VU32PerPage] u32
	CacheKScAddr   uint64 // [residentPages, KScU32PerPage] u32
	CacheVScAddr   uint64 // [residentPages, VScU32PerPage] u32
	SlotMapAddr    uint64 // [Count] u32 -> destination (Scatter) or source (Gather) VRAM vPage index
	Count          uint32
	KU32PerPage    uint32 // INT8: 512 (2048 B), Q4_0: 256 (1024 B)
	VU32PerPage    uint32 // INT8: 512 (2048 B), K8V4/Q4_0: 256 (1024 B)
	KScU32PerPage  uint32 // INT8: 8 (32 B), Q4_0: 32 (128 B)
	VScU32PerPage  uint32 // INT8: 8 (32 B), K8V4/Q4_0: 32 (128 B)
	StageBasePage  uint32 // base page index in Stage* when LogPageMapAddr==0 (0 = contiguous 0..Count-1)
	LogPageMapAddr uint64 // optional [Count] u32 -> page index in Stage* (overrides StageBasePage+idx when !=0)
	BasePosPtr     uint64 // optional live uint32 BasePos BDA for pre-recorded Gather (Count=T, SlotMapAddr=pageToSlotBuf!)
	Flags          uint32 // bit 0: KVTransferFlagSegmented
	Pad            uint32
}

func kvPageTransferShader(isScatter bool) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84, 88, 92, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	vStPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vStPage, StorageFunction)
	vLocalPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vLocalPage, StorageFunction)
	vSlotVar := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSlotVar, StorageFunction)
	vLim := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vLim, StorageFunction)
	vStride := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vStride, StorageFunction)
	vStK := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStK, StorageFunction)
	vStV := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStV, StorageFunction)
	vStKSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStKSc, StorageFunction)
	vStVSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vStVSc, StorageFunction)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.LoadPC(9, kb.TU32)
	basePosPtr := kb.LoadPC(16, kb.TU64)
	flags := kb.LoadPC(17, kb.TU32)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)

	kb.M.Op(OpStore, vLim, count)
	kb.M.Op(OpStore, vStride, count) // default single-pass: idx = wgX, next = wgX + count >= lim!
	kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
		bp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, basePosPtr), kb.C0)
		pStart := kb.Shr(bp, kb.C2)
		pEnd := kb.Shr(kb.ISub(kb.IAdd(bp, count), kb.C1), kb.C2)
		nWriteP := kb.IAdd(kb.ISub(pEnd, pStart), kb.C1)
		kb.M.Op(OpStore, vLim, nWriteP)
		kb.M.Op(OpStore, vStride, nWriteP)
	})
	kb.If(kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), func() {
		indBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		kb.M.Op(OpStore, vStride, kb.LoadU32(indBuf, kb.C0))
		kb.M.Op(OpStore, vLim, kb.LoadU32(indBuf, kb.C3))
	})
	customStride := kb.Shr(flags, kb.C16)
	kb.If(kb.UGt(customStride, kb.C0), func() {
		kb.M.Op(OpStore, vStride, customStride)
	})
	lim := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, lim, vLim)
	stride := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, stride, vStride)

	stageKAddr := kb.LoadPC(0, kb.TU64)
	stageVAddr := kb.LoadPC(1, kb.TU64)
	stageKScAddr := kb.LoadPC(2, kb.TU64)
	stageVScAddr := kb.LoadPC(3, kb.TU64)
	slotMap := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(8, kb.TU64))
	cacheKV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(4, kb.TU64))
	cacheVV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(5, kb.TU64))
	cacheKScV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(6, kb.TU64))
	cacheVScV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(7, kb.TU64))

	kU32 := kb.LoadPC(10, kb.TU32)
	vU32 := kb.LoadPC(11, kb.TU32)
	kScU32 := kb.LoadPC(12, kb.TU32)
	vScU32 := kb.LoadPC(13, kb.TU32)
	stageBasePage := kb.LoadPC(14, kb.TU32)
	logMapAddr := kb.LoadPC(15, kb.TU64)
	kV4 := kb.Shr(kU32, kb.C2)
	vV4 := kb.Shr(vU32, kb.C2)
	kScV4 := kb.Shr(kScU32, kb.C2)
	vScV4 := kb.Shr(vScU32, kb.C2)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c127 := kb.M.ConstantU32(kb.TU32, 127)

	kb.ForU32(wgX, lim, stride, func(idx uint32) {
		kb.IfElse(kb.INeU64(basePosPtr, cU64Zero), func() {
			bp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, basePosPtr), kb.C0)
			lp := kb.IAdd(kb.Shr(bp, kb.C2), idx)
			kb.M.Op(OpStore, vStPage, lp)
			kb.M.Op(OpStore, vSlotVar, kb.LoadU32(slotMap, lp))
		}, func() {
			kb.M.Op(OpStore, vStPage, kb.IAdd(stageBasePage, idx))
			kb.If(kb.INeU64(logMapAddr, cU64Zero), func() {
				logMap := kb.U64ToBuf(kb.PtrBufU32, logMapAddr)
				kb.M.Op(OpStore, vStPage, kb.LoadU32(logMap, idx))
			})
			spTmp := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, spTmp, vStPage)
			isLinearSlot := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
			kb.IfElse(isLinearSlot, func() {
				kb.M.Op(OpStore, vSlotVar, kb.IAdd(stageBasePage, idx))
			}, func() {
				slotIdx := kb.Select(kb.TU32, kb.INe(kb.BitAnd(flags, kb.C4), kb.C0), spTmp, idx)
				kb.M.Op(OpStore, vSlotVar, kb.LoadU32(slotMap, slotIdx))
			})
		})
		stPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, stPage, vStPage)
		vSlot := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vSlot, vSlotVar)

		kb.M.Op(OpStore, vStK, stageKAddr)
		kb.M.Op(OpStore, vStV, stageVAddr)
		kb.M.Op(OpStore, vStKSc, stageKScAddr)
		kb.M.Op(OpStore, vStVSc, stageVScAddr)
		kb.M.Op(OpStore, vLocalPage, stPage)
		kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
			dirU64 := kb.U64ToBuf(kb.PtrBufU64, stageKAddr)
			dirBase := kb.Shl(kb.Shr(stPage, cSegShift), kb.C2)
			kb.M.Op(OpStore, vStK, kb.LoadU64(dirU64, dirBase))
			kb.M.Op(OpStore, vStV, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C1)))
			kb.M.Op(OpStore, vStKSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C2)))
			kb.M.Op(OpStore, vStVSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.C3)))
			kb.M.Op(OpStore, vLocalPage, kb.BitAnd(stPage, cSegMask))
		})
		stKAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, stKAddr, vStK)
		stVAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, stVAddr, vStV)
		stKScAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, stKScAddr, vStKSc)
		stVScAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, stVScAddr, vStVSc)
		stLocalPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, stLocalPage, vLocalPage)

		stageKV4 := kb.U64ToBuf(kb.PtrBufVec4U32, stKAddr)
		stageVV4 := kb.U64ToBuf(kb.PtrBufVec4U32, stVAddr)
		stageKScV4 := kb.U64ToBuf(kb.PtrBufVec4U32, stKScAddr)
		stageVScV4 := kb.U64ToBuf(kb.PtrBufVec4U32, stVScAddr)

		// 128-bit coalesced non-temporal Vec4U32 stores bypass L2/L3 cache so concurrent QSAScorer K stays 100% hot in L3!
		copyBufV4 := func(stBuf, caBuf, nV4 uint32) {
			stBase := kb.IMul(stLocalPage, nV4)
			caBase := kb.IMul(vSlot, nV4)
			kb.ForU32(lid, nV4, c256, func(j uint32) {
				if isScatter {
					kb.StoreVec4U32NT(caBuf, kb.IAdd(caBase, j), kb.LoadVec4U32(stBuf, kb.IAdd(stBase, j)))
				} else {
					kb.StoreVec4U32NT(stBuf, kb.IAdd(stBase, j), kb.LoadVec4U32(caBuf, kb.IAdd(caBase, j)))
				}
			})
		}
		kb.IfElse(kb.LogAnd(kb.IEq(kV4, c128), kb.IEq(vV4, c128)), func() {
			// INT8 fast path: 1 single 128-bit load + NT store per thread covers BOTH K (0..127) and V (128..255) in parallel!
			isV := kb.UGe(lid, c128)
			j := kb.BitAnd(lid, c127)
			stBase := kb.IMul(stLocalPage, c128)
			caBase := kb.IMul(vSlot, c128)
			stIdx := kb.IAdd(stBase, j)
			caIdx := kb.IAdd(caBase, j)
			kb.IfElse(isV, func() {
				if isScatter {
					kb.StoreVec4U32NT(cacheVV4, caIdx, kb.LoadVec4U32(stageVV4, stIdx))
				} else {
					kb.StoreVec4U32NT(stageVV4, stIdx, kb.LoadVec4U32(cacheVV4, caIdx))
				}
			}, func() {
				if isScatter {
					kb.StoreVec4U32NT(cacheKV4, caIdx, kb.LoadVec4U32(stageKV4, stIdx))
				} else {
					kb.StoreVec4U32NT(stageKV4, stIdx, kb.LoadVec4U32(cacheKV4, caIdx))
				}
			})
		}, func() {
			copyBufV4(stageKV4, cacheKV4, kV4)
			copyBufV4(stageVV4, cacheVV4, vV4)
		})
		copyBufV4(stageKScV4, cacheKScV4, kScV4)
		copyBufV4(stageVScV4, cacheVScV4, vScV4)
	})
	return kb.EndMain()
}

// KVPageScatterShader scatters Count staged KV pages from contiguous staging buffers into target VRAM vSlot pages.
// Grid = (Count, 1, 1), local_size_x = 256.
func KVPageScatterShader() []uint32 { return kvPageTransferShader(true) }

// KVPageGatherShader gathers Count newly written KV pages from VRAM vSlot pages into contiguous host-visible staging buffers.
// Grid = (Count, 1, 1), local_size_x = 256.
func KVPageGatherShader() []uint32 { return kvPageTransferShader(false) }

// KVCompactEvictedPushConst is the push constant block for KVCompactEvictedPagesShader (72 bytes <= 128 B).
type KVCompactEvictedPushConst struct {
	UsedBitsAddr    uint64 // [ceil(PStart/32)] uint32 bitmask populated by QSATopKSelectV2/V3
	PageToSlotAddr  uint64 // [MaxPages] uint32 logicalPage -> VRAM slot (0xFFFFFFFF = evicted to SysRAM)
	OutLogPages     uint64 // [MaxPages] uint32 compacted list of unique evicted logical pages < PStart
	IndirectCmd     uint64 // [4] uint32 {gridX, 1, 1, totalU}
	PStart          uint32 // exclusive upper bound of prefix logical pages to inspect
	MaxWGs          uint32 // optional cap on gridX (0 = U, >0 = min(U, MaxWGs) for persistent-grid low-CU-footprint scatter!)
	SkipBitsAddr    uint64 // optional [ceil(PStart/32)] uint32 bitmask of pages already staged in Pass 1 (0 = single-pass)
	PageToStageAddr uint64 // optional [MaxPages] uint32 logicalPage -> compact GDDR6 stage slot (0xFFFFFFFF = overflow to SysRAM)
	BaseSlotPtr     uint64 // optional IndirectCmd BDA from Pass 1 (reads [3] = U1 as compact stage base slot; 0 = base 0)
	StageCapP       uint32 // compact GDDR6 stage slot capacity (0 = unlimited; bit 31 = Stage-2 MSB tag)
	MinRefs         uint32 // optional hot-page threshold: stage only evicted pages with RefCnt[p] >= MinRefs (0 = all)
	RefCntAddr      uint64 // optional [PStart] u32 per-page reference counts populated by QSATopKSelectV3 (Flags&8)
	NumWGs          uint32 // dispatch gridX (0 or 1 = single WG; >1 = parallel multi-WG compaction using indBuf[4..5]!)
	Pad             uint32
}

// KVCompactEvictedPagesShader scans the UsedBits bitmask [0..PStart-1] (optionally masking out SkipBits),
// filters for evicted pages (pageToSlot[p] == 0xFFFFFFFF), assigns compact stage slots [baseSlot..stageCapP-1]
// into PageToStageAddr (writing 0xFFFFFFFF for overflow pages so QSAPrefillAttnV5 falls back seamlessly to SysRAM),
// appends staged logical page IDs to OutLogPages[0..U-1], and writes VkDispatchIndirectCommand {min(U, MaxWGs), 1, 1} + U at [3]!
// Grid = (max(1, NumWGs), 1, 1), local_size_x = 256.
func KVCompactEvictedPagesShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 48, 56, 64, 68, 72, 80, 84}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smemCnt, ptrSCnt := kb.DeclareWorkgroupU32(1)
	smemWave, ptrSWave := kb.DeclareWorkgroupU32(8)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBits := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBits, StorageFunction)
	vBaseSlot := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBaseSlot, StorageFunction)
	vEvMask := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEvMask, StorageFunction)
	vEvCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEvCnt, StorageFunction)
	vDstPos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vDstPos, StorageFunction)
	vHot := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vHot, StorageFunction)
	vIsEv := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vIsEv, StorageFunction)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	usedBitsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	p2sAddr := kb.LoadPC(1, kb.TU64)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	outLogBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	indBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	pStart := kb.LoadPC(4, kb.TU32)
	maxWGs := kb.LoadPC(5, kb.TU32)
	skipBitsAddr := kb.LoadPC(6, kb.TU64)
	p2StageAddr := kb.LoadPC(7, kb.TU64)
	baseSlotPtr := kb.LoadPC(8, kb.TU64)
	stageCapRaw := kb.LoadPC(9, kb.TU32)
	minRefs := kb.LoadPC(10, kb.TU32)
	refCntAddr := kb.LoadPC(11, kb.TU64)
	numWGsPC := kb.LoadPC(12, kb.TU32)
	nWGs := kb.Select(kb.TU32, kb.UGt(numWGsPC, kb.C0), numWGsPC, kb.C1)
	wgID := kb.WGIdX()
	cMSB := kb.M.ConstantU32(kb.TU32, 0x80000000)
	cLow31 := kb.M.ConstantU32(kb.TU32, 0x7FFFFFFF)
	stageTagBit := kb.BitAnd(stageCapRaw, cMSB)
	stageCapP := kb.BitAnd(stageCapRaw, cLow31)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c32 := kb.C32
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	hasSkip := kb.INeU64(skipBitsAddr, cU64Zero)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasP2Stage := kb.INeU64(p2StageAddr, cU64Zero)
	hasCap := kb.INe(stageCapP, kb.C0)
	hasMinRefs := kb.LogAnd(kb.UGt(minRefs, kb.C0), kb.INeU64(refCntAddr, cU64Zero))
	refCntBuf := kb.U64ToBuf(kb.PtrBufU32, refCntAddr)
	p2StageBuf := kb.U64ToBuf(kb.PtrBufU32, p2StageAddr)

	kb.M.Op(OpStore, vBaseSlot, kb.C0)
	kb.If(kb.INeU64(baseSlotPtr, cU64Zero), func() {
		bsBuf := kb.U64ToBuf(kb.PtrBufU32, baseSlotPtr)
		kb.M.Op(OpStore, vBaseSlot, kb.LoadU32(bsBuf, kb.C3))
	})
	baseSlot := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, baseSlot, vBaseSlot)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreSharedU32(smemCnt, ptrSCnt, kb.C0, kb.C0)
	})
	kb.WorkgroupBarrier()

	// Parallel multi-WG ascending logical-page prefix-sum compaction (preserves L2$ spatial locality in KVPageScatter & QSAAttnV5!)
	nWords := kb.Shr(kb.IAdd(pStart, c31), kb.C5)
	wordsPerWG := kb.UDiv(kb.IAdd(nWords, kb.ISub(nWGs, kb.C1)), nWGs)
	wStart := kb.IMul(wgID, wordsPerWG)
	wEndRaw := kb.IAdd(wStart, wordsPerWG)
	wEnd := kb.Select(kb.TU32, kb.ULt(wEndRaw, nWords), wEndRaw, nWords)
	kb.ForU32(wStart, wEnd, c256, func(wChunk uint32) {
		kb.M.Op(OpStore, vEvMask, kb.C0)
		kb.M.Op(OpStore, vEvCnt, kb.C0)
		w := kb.IAdd(wChunk, lid)
		kb.If(kb.ULt(w, wEnd), func() {
			kb.M.Op(OpStore, vBits, kb.LoadU32(usedBitsBuf, w))
			kb.If(hasSkip, func() {
				skipBuf := kb.U64ToBuf(kb.PtrBufU32, skipBitsAddr)
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, cur, vBits)
				sk := kb.LoadU32(skipBuf, w)
				kb.M.Op(OpStore, vBits, kb.BitAnd(cur, kb.BitXor(sk, cInvalid)))
			})
			bits := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, bits, vBits)
			kb.If(kb.INe(bits, kb.C0), func() {
				pBase := kb.Shl(w, kb.C5)
				kb.ForU32DontUnroll(kb.C0, c32, kb.C1, func(bit uint32) {
					mask := kb.Shl(kb.C1, bit)
					kb.If(kb.INe(kb.BitAnd(bits, mask), kb.C0), func() {
						p := kb.IAdd(pBase, bit)
						kb.If(kb.ULt(p, pStart), func() {
							kb.IfElse(hasP2S, func() {
								kb.M.Op(OpStore, vIsEv, kb.Select(kb.TU32, kb.IEq(kb.LoadU32(p2sBuf, p), cInvalid), kb.C1, kb.C0))
							}, func() {
								kb.M.Op(OpStore, vIsEv, kb.C1)
							})
							isEvU := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, isEvU, vIsEv)
							kb.If(kb.INe(isEvU, kb.C0), func() {
								kb.M.Op(OpStore, vHot, kb.C1) // 1=hot(stage), 0=cold(0xFFFFFFFF), 2=already staged in Pass 1(skip)
								kb.If(hasMinRefs, func() {
									rc := kb.LoadU32(refCntBuf, p)
									kb.IfElse(kb.INe(kb.BitAnd(rc, cMSB), kb.C0), func() {
										kb.M.Op(OpStore, vHot, kb.C2)
									}, func() {
										kb.IfElse(kb.ULt(rc, minRefs), func() {
											kb.M.Op(OpStore, vHot, kb.C0)
										}, func() {
											// Mark MSB so a subsequent Pass-2 compaction skips this already-staged hot page!
											kb.StoreU32(refCntBuf, p, cMSB)
										})
									})
								})
								hotState := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, hotState, vHot)
								kb.IfElse(kb.IEq(hotState, kb.C1), func() {
									m := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, m, vEvMask)
									kb.M.Op(OpStore, vEvMask, kb.BitOr(m, mask))
									c := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, c, vEvCnt)
									kb.M.Op(OpStore, vEvCnt, kb.IAdd(c, kb.C1))
								}, func() {
									// Cold evicted page (< MinRefs): mark 0xFFFFFFFF so QSAPrefillAttnV5 reads directly via SysRAM GTT!
									kb.If(kb.LogAnd(kb.IEq(hotState, kb.C0), hasP2Stage), func() {
										kb.StoreU32(p2StageBuf, p, cInvalid)
									})
								})
							})
						})
					})
				})
			})
		})

		evCnt := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, evCnt, vEvCnt)
		inWave := kb.SubgroupExclusiveAddU32(evCnt)
		waveTot := kb.SubgroupUAdd(evCnt)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedU32(smemWave, ptrSWave, subID, waveTot)
		})
		kb.WorkgroupBarrier()

		wavePref := kb.C0
		chunkTot := kb.C0
		for wi := uint32(0); wi < 8; wi++ {
			cwi := kb.M.ConstantU32(kb.TU32, wi)
			wv := kb.LoadSharedU32(smemWave, ptrSWave, cwi)
			wavePref = kb.IAdd(wavePref, kb.Select(kb.TU32, kb.ULt(cwi, subID), wv, kb.C0))
			chunkTot = kb.IAdd(chunkTot, wv)
		}
		kb.If(kb.UGt(chunkTot, kb.C0), func() {
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreSharedU32(smemCnt, ptrSCnt, kb.C0, kb.AtomicAddGlobalU32(indBuf, kb.C4, chunkTot))
			})
			kb.WorkgroupBarrier()
			curCnt := kb.LoadSharedU32(smemCnt, ptrSCnt, kb.C0)
			kb.If(kb.UGt(evCnt, kb.C0), func() {
				evMask := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, evMask, vEvMask)
				kb.M.Op(OpStore, vDstPos, kb.IAdd(curCnt, kb.IAdd(wavePref, inWave)))
				pBase := kb.Shl(w, kb.C5)
				kb.ForU32DontUnroll(kb.C0, c32, kb.C1, func(bit uint32) {
					mask := kb.Shl(kb.C1, bit)
					kb.If(kb.INe(kb.BitAnd(evMask, mask), kb.C0), func() {
						dstIdx := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, dstIdx, vDstPos)
						p := kb.IAdd(pBase, bit)
						slot := kb.IAdd(baseSlot, dstIdx)
						fits := kb.LogOr(kb.LogNot(hasCap), kb.ULt(slot, stageCapP))
						kb.If(fits, func() {
							kb.StoreU32(outLogBuf, dstIdx, p)
						})
						kb.If(hasP2Stage, func() {
							p2StageBuf := kb.U64ToBuf(kb.PtrBufU32, p2StageAddr)
							kb.StoreU32(p2StageBuf, p, kb.Select(kb.TU32, fits, kb.BitOr(slot, stageTagBit), cInvalid))
						})
						kb.M.Op(OpStore, vDstPos, kb.IAdd(dstIdx, kb.C1))
					})
				})
			})
		})
		kb.WorkgroupBarrier()
	})

	kb.If(kb.IEq(lid, kb.C0), func() {
		donePrev := kb.AtomicAddGlobalU32(indBuf, kb.C5, kb.C1)
		kb.If(kb.IEq(kb.IAdd(donePrev, kb.C1), nWGs), func() {
			uRaw := kb.AtomicAddGlobalU32(indBuf, kb.C4, kb.C0)
			avail := kb.Select(kb.TU32, kb.ULt(baseSlot, stageCapP), kb.ISub(stageCapP, baseSlot), kb.C0)
			u := kb.Select(kb.TU32, kb.LogAnd(hasCap, kb.UGt(uRaw, avail)), avail, uRaw)
			gridX := kb.Select(kb.TU32, kb.LogAnd(kb.INe(maxWGs, kb.C0), kb.UGt(u, maxWGs)), maxWGs, u)
			kb.StoreU32(indBuf, kb.C0, gridX)
			kb.StoreU32(indBuf, kb.C1, kb.C1)
			kb.StoreU32(indBuf, kb.C2, kb.C1)
			kb.StoreU32(indBuf, kb.C3, u)
			kb.StoreU32(indBuf, kb.C4, kb.C0)
			kb.StoreU32(indBuf, kb.C5, kb.C0)
		})
	})
	return kb.EndMain()
}

// emitFWHT256Strided performs an exact orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements d = lane + j*32 (j = 0..7). Zero LDS, zero barriers.
func emitFWHT256Strided(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	// 1. Inter-lane butterflies for bits 0..4 (strides 1, 2, 4, 8, 16)
	for b := uint32(0); b < 5; b++ {
		mask := kb.M.ConstantU32(kb.TU32, 1<<b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXorF32(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(kb.TF32, isHi, sub, add)
		}
	}
	// 2. Intra-lane butterflies for bits 5, 6, 7 (strides 32, 64, 128 -> j ^ 1, j ^ 2, j ^ 4)
	for step := 1; step <= 4; step <<= 1 {
		var nxt [8]uint32
		for j := 0; j < 8; j++ {
			if (j & step) == 0 {
				a, bVal := v[j], v[j|step]
				nxt[j] = kb.FAdd(a, bVal)
				nxt[j|step] = kb.FSub(a, bVal)
			}
		}
		v = nxt
	}
	cfInv16 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

// emitFWHT256Block4 performs the exact same orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements:
//   q8[0..3] = d = lane*4 + 0..3,  q8[4..7] = d = (lane+32)*4 + 0..3.
// Zero LDS, zero barriers!
func emitFWHT256Block4(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	// 1. Intra-lane butterflies for bit 0 (stride 1: pairs (0,1),(2,3),(4,5),(6,7))
	for base := 0; base < 8; base += 2 {
		a, b := v[base], v[base+1]
		v[base] = kb.FAdd(a, b)
		v[base+1] = kb.FSub(a, b)
	}
	// 2. Intra-lane butterflies for bit 1 (stride 2: pairs (0,2),(1,3),(4,6),(5,7))
	for _, base := range []int{0, 4} {
		a0, b0 := v[base], v[base+2]
		a1, b1 := v[base+1], v[base+3]
		v[base], v[base+2] = kb.FAdd(a0, b0), kb.FSub(a0, b0)
		v[base+1], v[base+3] = kb.FAdd(a1, b1), kb.FSub(a1, b1)
	}
	// 3. Inter-lane butterflies for bits 2..6 (strides 4, 8, 16, 32, 64 -> lane ^ 1,2,4,8,16)
	for b := uint32(0); b < 5; b++ {
		mask := kb.M.ConstantU32(kb.TU32, 1<<b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXorF32(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(kb.TF32, isHi, sub, add)
		}
	}
	// 4. Intra-lane butterfly for bit 7 (stride 128: pairs (0,4),(1,5),(2,6),(3,7))
	for j := 0; j < 4; j++ {
		a, b := v[j], v[j+4]
		v[j] = kb.FAdd(a, b)
		v[j+4] = kb.FSub(a, b)
	}
	cfInv16 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

// emitCosSinHighPrec computes (cos(theta), sin(theta)) using 3-term Cody-Waite 2*pi range reduction
// so FP32 GPU RoPE stays accurate (< 1e-5) against FP64 even at 300K–1M+ context positions!
func emitCosSinHighPrec(kb *KernelBuilder, theta uint32) (uint32, uint32) {
	cfInv2Pi := kb.M.ConstantF32(kb.TF32, float32(1.0/(2.0*math.Pi)))
	// 2*pi = 6.25 (5 sig bits) + 0.033203125 (5 sig bits) - 1.78178204135231e-5 -> exact multiply up to k = 524,288 (pos > 3M)!
	cf2Pi0 := kb.M.ConstantF32(kb.TF32, -6.25)
	cf2Pi1 := kb.M.ConstantF32(kb.TF32, -0.033203125)
	cf2Pi2 := kb.M.ConstantF32(kb.TF32, float32(-(2.0*math.Pi - 6.25 - 0.033203125)))
	k := kb.ExtF32(GLSLRoundEven, kb.FMul(theta, cfInv2Pi))
	r := kb.FMA(k, cf2Pi2, kb.FMA(k, cf2Pi1, kb.FMA(k, cf2Pi0, theta)))
	return kb.Cos(r), kb.Sin(r)
}

// emitMRoPEPos resolves the 3D Interleaved M-RoPE [11, 11, 10, 0] position for (tokIdx, pairIdx in 0..31):
//   - If pos3DAddr == 0: returns fallbackPos (1D RoPE, zero overhead).
//   - If pos3DAddr != 0: loads pos3D[tokIdx*3 + (pairIdx % 3)] (0=T: 11 pairs, 1=H: 11 pairs, 2=W: 10 pairs).
func emitMRoPEPos(kb *KernelBuilder, vPos, pos3DAddr, tokIdx, pairIdx, fallbackPos uint32) uint32 {
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vPos, fallbackPos)
	kb.If(kb.INeU64(pos3DAddr, cU64Zero), func() {
		p3Buf := kb.U64ToBuf(kb.PtrBufU32, pos3DAddr)
		axis := kb.UMod(pairIdx, kb.C3)
		kb.M.Op(OpStore, vPos, kb.LoadU32(p3Buf, kb.IAdd(kb.IMul(tokIdx, kb.C3), axis)))
	})
	res := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, res, vPos)
	return res
}

// QSANormRoPEKVQuantShader applies Q/K RMSNorm + partial NEOX RoPE(64) (with optional YaRN invFreq + mscale)
// + Paged [vPage][kvh][4][...] KV cache write with Hadamard-rotated Q4_0 for K8V4 or Q4_0 modes!
//   - KVFlags bits 1..2: 1 = K8V4 (K=INT8, V=FWHT256+Q4_0), 2 = Q4_0 (K=FWHT256+Q4_0, V=FWHT256+Q4_0).
//   - Q4_0 layout per cellHead: 8 sub-blocks x 32 elems -> 32 u32 data (128 B) + 4 u32 packed FP16 scales (16 B).
//   - Grid = (4, T, 1) [8 heads/WG], local_size_x = 256. Uses QSANormRoPEKVBatchPushConst.
func QSANormRoPEKVQuantShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vBP := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBP, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.M.ConstantU32(kb.TU32, 26)

	kb.If(kb.ULt(h, c26), func() {
		qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		kInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		vInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		qNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		kNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
		kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
		kScU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
		vScU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(8, kb.TU64))
		basePosPC := kb.LoadPC(9, kb.TU32)
		resCells := kb.LoadPC(10, kb.TU32)
		basePosPtrAddr := kb.LoadPC(11, kb.TU64)
		p2sAddr := kb.LoadPC(12, kb.TU64)
		invFreqAddr := kb.LoadPC(13, kb.TU64)
		mscalePC := kb.LoadPC(14, kb.TF32)
		kvFlags := kb.LoadPC(15, kb.TU32)
		pos3DAddr := kb.LoadPC(16, kb.TU64)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		basePos := basePosPC
		kb.M.Op(OpStore, vBP, basePos)
		kb.If(kb.INeU64(basePosPtrAddr, cU64Zero), func() {
			bpBuf := kb.U64ToBuf(kb.PtrBufU32, basePosPtrAddr)
			kb.M.Op(OpStore, vBP, kb.LoadU32(bpBuf, kb.C0))
		})
		bpVal := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, bpVal, vBP)
		pos := kb.IAdd(bpVal, tok)

		// Resolve VRAM physical page via pageToSlot table when provided, else pos % resCells
		kb.M.Op(OpStore, vVPage, kb.Shr(kb.UMod(pos, resCells), kb.C2))
		kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
			p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, kb.Shr(pos, kb.C2)))
		})
		vPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vPage, vVPage)
		subCell := kb.BitAnd(pos, kb.C3)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c32 := kb.C32
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cF := kb.M.ConstantU32(kb.TU32, 0xF)
		cfInv256 := kb.M.ConstantF32(kb.TF32, 1.0/256.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cf7 := kb.M.ConstantF32(kb.TF32, 7.0)
		cfNeg8 := kb.M.ConstantF32(kb.TF32, -8.0)
		cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-12)
		cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

		// YaRN frequency + mscale
		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
			kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, lane))
		}, func() {
			kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		freq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		isPack4Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		pack4Col := kb.Shr(lane, kb.C2) // 0..7
		isPack8Leader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)
		pack8Col := kb.Shr(lane, kb.C3) // 0..3

		// Q4_0 Hadamard pack+store: applies FWHT256, quantizes each 32-elem sub-block j=0..7 into 4-bit [-8..7] (+8 offset),
		// writes 32 u32 data + 4 u32 packed FP16 scales!
		quantQ4Store := func(dstDataU32, dstScU32, cellHead uint32, vals [8]uint32) {
			rot := emitFWHT256Strided(kb, lane, vals)
			dataBase := kb.IMul(cellHead, c32)
			scBase := kb.Shl(cellHead, kb.C2)
			var sc [8]uint32
			for j := uint32(0); j < 8; j++ {
				mx := kb.SubgroupFMax(kb.FAbs(rot[j]))
				s := kb.FMax(kb.FDiv(mx, cf7), cfMinSc)
				sc[j] = s
				scaled := kb.FMul(rot[j], kb.FDiv(kb.CF1, s))
				adj := kb.FAdd(kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, scaled), cfNeg8, cf7), cf8) // [0..15]
				u32q := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u32q, adj)
				q0 := kb.BitAnd(u32q, cF)
				// Pack 8 consecutive lanes (lane&7 == 0..7) into 1 u32!
				q1 := kb.SubgroupShuffleXorU32(q0, kb.C1)
				p2 := kb.BitOr(q0, kb.Shl(q1, kb.C4)) // valid at even lanes
				p2n := kb.SubgroupShuffleXorU32(p2, kb.C2)
				p4 := kb.BitOr(p2, kb.Shl(p2n, kb.C8)) // valid at lane%4==0
				p4n := kb.SubgroupShuffleXorU32(p4, kb.C4)
				p8 := kb.BitOr(p4, kb.Shl(p4n, kb.C16)) // valid at lane%8==0
				kb.If(isPack8Leader, func() {
					kb.StoreU32(dstDataU32, kb.IAdd(dataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), pack8Col)), p8)
				})
			}
			kb.If(kb.IEq(lane, kb.C0), func() {
				for p := uint32(0); p < 4; p++ {
					kb.StoreU32(dstScU32, kb.IAdd(scBase, kb.M.ConstantU32(kb.TU32, p)), kb.PackHalf2x16(sc[p*2], sc[p*2+1]))
				}
			})
		}

		quantS8Store := func(dstU32, baseU32, invSc uint32, vals [8]uint32) {
			for j := uint32(0); j < 8; j++ {
				scaled := kb.FMul(vals[j], invSc)
				adj := kb.Select(kb.TF32, kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
				adj = kb.ExtF32(GLSLFClamp, adj, cfNeg127, cf127)
				s32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, s32, adj)
				q0 := kb.BitAnd(kb.BitcastU32(s32), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.If(isPack4Leader, func() {
					kb.StoreU32(dstU32, kb.IAdd(baseU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), pack4Col)), pk)
				})
			}
		}

		kb.IfElse(kb.ULt(h, c24), func() {
			qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(h, c512))
			var v [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
				sq = kb.FMA(v[j], v[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(qNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(v[0], cv), kb.FMul(v[1], sv))
			r1 := kb.FAdd(kb.FMul(v[0], sv), kb.FMul(v[1], cv))
			v[0], v[1] = r0, r1
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
			}
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))
			// Paged layout: [vPage][kvh][4][...] -> cellHead = ((vPage*2 + kvh)*4 + subCell)
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)

			// K: RMSNorm + RoPE (+ YaRN mscale)
			var kv [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.LoadF32(kInBuf, kb.IAdd(kvBase, d))
				sq = kb.FMA(kv[j], kv[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(kNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(kv[0], cv), kb.FMul(kv[1], sv))
			r1 := kb.FAdd(kb.FMul(kv[0], sv), kb.FMul(kv[1], cv))
			kv[0], kv[1] = r0, r1

			isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0) // quant mode 2 (Q4_0) -> bit 2 set
			kb.IfElse(isKQ4, func() {
				quantQ4Store(kCacheU32, kScU32Buf, cellHead, kv)
			}, func() {
				kMax := kb.CF0
				for j := 0; j < 8; j++ {
					kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
				}
				kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), cf127), cfMinSc)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })
				quantS8Store(kCacheU32, kb.IMul(cellHead, c64), kb.FDiv(kb.CF1, kScale), kv)
			})

			// V: always Hadamard Q4_0 in this kernel (both K8V4 and Q4_0 modes!)
			var vv [8]uint32
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
			}
			quantQ4Store(vCacheU32, vScU32Buf, cellHead, vv)
		})
	})
	return kb.EndMain()
}

// QSAAttentionQuantShader computes causal 12:1 GQA attention over Paged Hadamard Q4_0 / K8V4 KV caches!
//   - 8-Wave Split-KV design (same Grid=(24, T, 1), local_size_x=256 as QSAAttentionBatchV2Shader),
//   - Supports both K8V4 (KVFlags bit 1=1, bit 2=0: INT8 K + FWHT256 Q4_0 V) and Q4_0 (bit 2=1: FWHT256 Q4_0 K + V),
//   - Supports PageToSlotAddr indirection (SysRAM KV Streaming) and Pad=1 packed FP16 output (Prefill) / Pad=0 FP32 output (Decode)!
//   - Inverse FWHT256 on V is applied ONCE at epilogue after online-softmax reduction (zero cost inside KV loop!).
func QSAAttentionQuantShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemM, ptrSM := kb.DeclareWorkgroupF32(8)
	smemL, ptrSL := kb.DeclareWorkgroupF32(8)
	smemAcc, ptrSAcc := kb.DeclareWorkgroupF32(8 * 256)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vLogit := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vLogit, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffK := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffK, StorageFunction)
	vEffV := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffV, StorageFunction)
	vEffKSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffKSc, StorageFunction)
	vEffVSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffVSc, StorageFunction)
	var vAcc [8]uint32
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[j], StorageFunction)
	}
	for j := 0; j < 8; j++ {
		kb.M.Op(OpStore, vAcc[j], kb.CF0)
	}
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)
	kb.M.Op(OpStore, vMax, cNegHuge)
	kb.M.Op(OpStore, vSum, kb.CF0)

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qAddr := kb.LoadPC(0, kb.TU64)
	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, qAddr)
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	padOutF16 := kb.LoadPC(9, kb.TU32)
	p2sAddr := kb.LoadPC(10, kb.TU64)
	kvFlags := kb.LoadPC(11, kb.TU32)
	sysKAddr := kb.LoadPC(13, kb.TU64)
	sysVAddr := kb.LoadPC(14, kb.TU64)
	sysKScAddr := kb.LoadPC(15, kb.TU64)
	sysVScAddr := kb.LoadPC(16, kb.TU64)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalidSlot := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	isSysSeg := kb.INe(kb.BitAnd(kvFlags, kb.C8), kb.C0)
	sysDirU64 := kb.U64ToBuf(kb.PtrBufU64, sysKAddr)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	kvh := kb.UDiv(qh, c12)
	// Load Q[0..255] in strided layout d = lane + j*32 (matches Q4_0 sub-blocks j=0..7 directly!)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]uint32
	for j := uint32(0); j < 8; j++ {
		q8[j] = kb.LoadF32(qFullF32, kb.IAdd(qBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
	}
	// If K is Hadamard Q4_0, rotate Q once outside the KV loop: (H Q).(H K) == Q.K!
	qRot := emitFWHT256Strided(kb, lane, q8)
	for j := 0; j < 8; j++ {
		q8[j] = kb.Select(kb.TF32, isKQ4, qRot[j], q8[j])
	}

	// Lane mapping for Q4_0 unpack (32 elems per sub-block j -> 4 u32s = 8 nibbles/u32):
	q4WordInBlk := kb.Shr(lane, kb.C3)              // 0..3
	q4Shift := kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2) // 0,4,8,12,16,20,24,28
	// Lane mapping for INT8 K unpack (strided d = lane + j*32 -> u32 = j*8 + (lane>>2), byte = (lane&3)*8):
	s8WordInBlk := kb.Shr(lane, kb.C2)              // 0..7
	s8Shift := kb.Shl(kb.BitAnd(lane, kb.C3), kb.C3) // 0,8,16,24

	unpackQ4SubBlockSc := func(scBufU32, scBase uint32) [8]uint32 {
		var sc [8]uint32
		for p := uint32(0); p < 4; p++ {
			w := kb.LoadU32(scBufU32, kb.IAdd(scBase, kb.M.ConstantU32(kb.TU32, p)))
			v2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, w)
			sc[p*2] = kb.Extract(kb.TF32, v2, 0)
			sc[p*2+1] = kb.Extract(kb.TF32, v2, 1)
		}
		return sc
	}

	kb.ForU32DontUnroll(subID, width, kb.C8, func(si uint32) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		logPage := kb.Shr(slot, kb.C2)
		kb.M.Op(OpStore, vVPage, logPage)
		kb.If(hasP2S, func() {
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, logPage))
		})
		vp := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vp, vVPage)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		kb.M.Op(OpStore, vEffPage, kb.Select(kb.TU32, isSys, logPage, vp))
		kb.M.Op(OpStore, vEffK, kb.Select(kb.TU64, isSys, sysKAddr, kCacheAddr))
		kb.M.Op(OpStore, vEffV, kb.Select(kb.TU64, isSys, sysVAddr, vCacheAddr))
		kb.M.Op(OpStore, vEffKSc, kb.Select(kb.TU64, isSys, sysKScAddr, kScAddr))
		kb.M.Op(OpStore, vEffVSc, kb.Select(kb.TU64, isSys, sysVScAddr, vScAddr))
		kb.If(kb.LogAnd(isSys, isSysSeg), func() {
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
			kb.M.Op(OpStore, vEffK, kb.LoadU64(sysDirU64, dirBase))
			kb.M.Op(OpStore, vEffV, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C1)))
			kb.M.Op(OpStore, vEffKSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C2)))
			kb.M.Op(OpStore, vEffVSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C3)))
		})
		effPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, effPage, vEffPage)
		effK := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effK, vEffK)
		effV := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effV, vEffV)
		effKScAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effKScAddr, vEffKSc)
		effVScAddr := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effVScAddr, vEffVSc)
		cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))

		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effK)
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effV)
		kScF32 := kb.U64ToBuf(kb.PtrBufF32, effKScAddr)
		kScU32 := kb.U64ToBuf(kb.PtrBufU32, effKScAddr)
		vScU32 := kb.U64ToBuf(kb.PtrBufU32, effVScAddr)

		// Compute Q.K logit (Q4_0 or INT8)
		kb.IfElse(isKQ4, func() {
			kDataBase := kb.IMul(cellHead, c32)
			kSc := unpackQ4SubBlockSc(kScU32, kb.Shl(cellHead, kb.C2))
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(kCacheU32, kb.IAdd(kDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), q4WordInBlk)))
				qVal := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8)
				dotPart = kb.FMA(q8[j], kb.FMul(qVal, kSc[j]), dotPart)
			}
			kb.M.Op(OpStore, vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256))
		}, func() {
			kDataBase := kb.IMul(cellHead, c64)
			kSc := kb.LoadF32(kScF32, cellHead)
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(kCacheU32, kb.IAdd(kDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), s8WordInBlk)))
				qVal := kb.S32ToF32(kb.BitFieldSExtract(w, s8Shift, kb.C8))
				dotPart = kb.FMA(q8[j], qVal, dotPart)
			}
			kb.M.Op(OpStore, vLogit, kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256))
		})
		logit := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, logit, vLogit)

		curM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curM, vMax)
		curL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curL, vSum)
		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		newL := kb.FMA(curL, alpha, p)
		kb.M.Op(OpStore, vMax, newM)
		kb.M.Op(OpStore, vSum, newL)

		// Accumulate Hadamard-rotated Q4_0 V
		vDataBase := kb.IMul(cellHead, c32)
		vSc := unpackQ4SubBlockSc(vScU32, kb.Shl(cellHead, kb.C2))
		for j := uint32(0); j < 8; j++ {
			w := kb.LoadU32(vCacheU32, kb.IAdd(vDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), q4WordInBlk)))
			vVal := kb.FMul(kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8), vSc[j])
			curA := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, curA, vAcc[j])
			kb.M.Op(OpStore, vAcc[j], kb.FMA(p, vVal, kb.FMul(curA, alpha)))
		}
	})

	// Merge 8 Wave32 online-softmax partials in LDS (1 barrier total!)
	kb.If(kb.IEq(lane, kb.C0), func() {
		mW := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, mW, vMax)
		lW := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, lW, vSum)
		kb.StoreSharedF32(smemM, ptrSM, subID, mW)
		kb.StoreSharedF32(smemL, ptrSL, subID, lW)
	})
	subAccBase := kb.IMul(subID, c256)
	for j := uint32(0); j < 8; j++ {
		a := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, a, vAcc[j])
		kb.StoreSharedF32(smemAcc, ptrSAcc, kb.IAdd(subAccBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))), a)
	}
	kb.WorkgroupBarrier()

	// Wave 0 owns all 256 dims (lane + j*32), merges all 8 waves, applies inverse FWHT256 ONCE, gates & stores!
	kb.If(kb.IEq(subID, kb.C0), func() {
		var mArr [8]uint32
		var lArr [8]uint32
		mGlob := cNegHuge
		for w := uint32(0); w < 8; w++ {
			cw := kb.M.ConstantU32(kb.TU32, w)
			mArr[w] = kb.LoadSharedF32(smemM, ptrSM, cw)
			lArr[w] = kb.LoadSharedF32(smemL, ptrSL, cw)
			mGlob = kb.FMax(mGlob, mArr[w])
		}
		var scaleW [8]uint32
		totL := kb.CF0
		for w := uint32(0); w < 8; w++ {
			sw := kb.Select(kb.TF32, kb.FGt(lArr[w], kb.CF0), kb.Exp(kb.FSub(mArr[w], mGlob)), kb.CF0)
			scaleW[w] = sw
			totL = kb.FMA(lArr[w], sw, totL)
		}
		invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)

		var merged [8]uint32
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
			sumA := kb.CF0
			for w := uint32(0); w < 8; w++ {
				a := kb.LoadSharedF32(smemAcc, ptrSAcc, kb.IAdd(kb.M.ConstantU32(kb.TU32, w*256), d))
				sumA = kb.FMA(a, scaleW[w], sumA)
			}
			merged[j] = kb.FMul(sumA, invL)
		}
		// Single inverse Walsh-Hadamard Transform across all 256 dims!
		unrot := emitFWHT256Strided(kb, lane, merged)

		outTokBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
		gateBase := kb.IAdd(qBase, c256)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
			gateVal := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(gateVal))
			outIdx := kb.IAdd(outTokBase, d)
			kb.IfElse(outIsF16, func() {
				partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
				})
			}, func() {
				kb.StoreF32(outBuf, outIdx, outVal)
			})
		}
	})
	return kb.EndMain()
}
