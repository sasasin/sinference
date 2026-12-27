package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecBF16BatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// BF16 batched MatVec kernel for fixed batchT (1..8), 100% compatible with MatVecPushConst (56 B)
// and Grid = (ceil(Rows/4), 1, 1), localX = 128 (4 waves, 1 row/wave).
// Uses 128-bit coalesced BF16 loads (8 BF16s/lane = 256 cols = 512 B/wave per iter),
// software-pipelined weight prefetching with deferred FIFO scheduling, and exact F32 FMAs!
// Fits in <= 64 VGPRs (W/SM=16 max occupancy, ZERO LDS, ZERO barriers!).
func BuildMatVecBF16BatchRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	name := fmt.Sprintf("MatVecBF16_B%d", batchT)

	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12 // 4-SGPR aligned for SLoadB128!
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sSubID           = 16
		sRow             = 17
		sRowLo, sRowHi   = 18, 19
		sCurXLo, sCurXHi = 20, 21
		sTokXLo, sTokXHi = 22, 23
		sRowBytes        = 24
		sColsBytes       = 25
		sRowsBytes       = 26
		sFull256         = 27
		sRem             = 28
		sCol             = 29
		sHasNext         = 30
		sSaveExec        = 31
	)

	// VGPR layout (<= 56 VGPRs for batchT<=8 -> W/SM=16 max occupancy!):
	//   v[0 .. batchT-1] : vAcc[0..batchT-1]
	//   b = batchT:
	//     b+0..b+3   : vPrefW[0..3] (8 BF16s = 128-bit load)
	//     b+4..b+7   : vCurW[0..3]
	//     b+8..b+15  : vWF[0..7] (8 unpacked F32 weights reused across ALL tokens!)
	//     b+16..b+23 : vX0[0..7] (2x Vec4F32 for token t)
	//     b+24..b+31 : vX1[0..7] (ping-pong for token t+1 when batchT > 1)
	//     invariants : vLane, vWOff, vXOff, vTmp0, vTmp1
	b := uint32(batchT)
	vPrefW := b + 0
	vCurW := b + 4
	vWF := b + 8
	vX0 := b + 16
	var vX1, vLane, vWOff, vXOff, vTmp0, vTmp1, vgprCount uint32
	if batchT == 1 {
		vLane = b + 24
		vWOff = b + 25
		vXOff = b + 26
		vTmp0 = b + 27
		vTmp1 = b + 28
		vgprCount = ((b + 29 + 7) / 8) * 8 // 32 VGPRs
	} else {
		vX1 = b + 24
		vLane = b + 32
		vWOff = b + 33
		vXOff = b + 34
		vTmp0 = b + 35
		vTmp1 = b + 36
		vgprCount = ((b + 37 + 7) / 8) * 8 // <= 48 VGPRs for batchT<=8!
	}

	a := rdna4.NewAsm()
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.SLoadB128(sWLo, 0, 0x00)   // WAddr, XAddr
	a.SLoadB64(sYLo, 0, 0x10)    // YAddr
	a.SLoadB128(sRows, 0, 0x28)  // Rows, Cols, Scale, Accum
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), 0)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), 0)

	a.SLshlB32(sRow, 2, rdna4.SImm(2))
	a.SAddCoU32(sRow, sRow, sSubID)
	a.SCmpGeU32(sRow, sRows)
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(sRowBytes, sCols, rdna4.SImm(1))  // Cols * 2
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2)) // Cols * 4
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2)) // Rows * 4
	a.SAndB32Lit(sFull256, sCols, 0xFFFFFF00)
	a.SAndB32Lit(sRem, sCols, 0xFF)

	// sRowLo/Hi = WAddr + uint64(sRow) * uint64(sRowBytes)
	a.SMulI32(sTmp0, sRow, sRowBytes)
	a.SMulHiU32(sTmp1, sRow, sRowBytes)
	a.SAddCoU32(sRowLo, sWLo, sTmp0)
	a.SAddCoCiU32(sRowHi, sWHi, sTmp1)

	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sCol, rdna4.SImm(0))

	// vWOff = lane * 16 B (8 BF16s), vXOff = lane * 32 B (8 F32s)
	a.VLshlrevB32(vWOff, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vXOff, rdna4.SImm(5), vLane)

	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	a.SCmpEqU32(sFull256, rdna4.SImm(0))
	a.SCBranchSCC1("tail_cols")

	// Prologue: load first 256-col BF16 chunk (512 B/wave)
	a.GlobalLoadB128Ex(vPrefW, vWOff, sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)

	// Main software-pipelined 256-col loop
	a.Label("col256_loop")
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurW+i, rdna4.VReg(vPrefW+i))
	}
	a.SAddCoU32Lit(sCol, sCol, 256)
	a.SAddCoU32Lit(sRowLo, sRowLo, 512)
	a.SAddCoCiU32(sRowHi, sRowHi, rdna4.SImm(0))
	a.SCmpLtU32(sCol, sFull256)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	// Issue X[0] (and X[1] if batchT > 1) FIRST!
	a.SClause(1)
	a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 16)
	if batchT > 1 {
		a.SAddCoU32(sTokXLo, sCurXLo, sColsBytes)
		a.SAddCoCiU32(sTokXHi, sCurXHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128(vX1+0, vXOff, sTokXLo, 0)
		a.GlobalLoadB128(vX1+4, vXOff, sTokXLo, 16)
	}
	if batchT <= 2 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("skip_w_early")
		a.GlobalLoadB128Ex(vPrefW, vWOff, sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label("skip_w_early")
	}

	// Unpack 8 BF16s -> 8 exact F32s in vWF[0..7] while X loads arrive!
	for i := uint32(0); i < 4; i++ {
		a.VLshlrevB32(vWF+i*2+0, rdna4.SImm(16), vCurW+i)
		a.VAndB32Lit(vWF+i*2+1, 0xFFFF0000, vCurW+i)
	}

	if batchT <= 2 {
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("wt_x0_0")
		a.SWaitLoadCnt(1) // keep next 512 B BF16 prefetch in flight!
		a.SBranch("wt_x0_d")
		a.Label("wt_x0_0")
		a.SWaitLoadCnt(0)
		a.Label("wt_x0_d")
	} else {
		a.SWaitLoadCnt(0)
	}

	// Token 0 FMAs
	for k := uint32(0); k < 8; k++ {
		a.VFmacF32(0, rdna4.VReg(vWF+k), vX0+k)
	}

	// Tokens 1..batchT-1 with ping-pong X loads & deferred GDDR6 BF16 prefetch!
	for t := uint32(1); t < uint32(batchT); t++ {
		curX, nxtX := vX1, vX0
		if t&1 == 0 {
			curX, nxtX = vX0, vX1
		}
		if t >= 2 {
			if int(t) == batchT-1 {
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("wt_xt0_%d", t))
				a.SWaitLoadCnt(1)
				a.SBranch(fmt.Sprintf("wt_xtd_%d", t))
				a.Label(fmt.Sprintf("wt_xt0_%d", t))
				a.SWaitLoadCnt(0)
				a.Label(fmt.Sprintf("wt_xtd_%d", t))
			} else {
				a.SWaitLoadCnt(0)
			}
		}
		if int(t+1) < batchT {
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128(nxtX+0, vXOff, sTokXLo, 0)
			a.GlobalLoadB128(nxtX+4, vXOff, sTokXLo, 16)
			if int(t+1) == batchT-1 {
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("sk_wpref_%d", t))
				a.GlobalLoadB128Ex(vPrefW, vWOff, sRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("sk_wpref_%d", t))
			}
		}
		for k := uint32(0); k < 8; k++ {
			a.VFmacF32(t, rdna4.VReg(vWF+k), curX+k)
		}
	}

	a.SAddCoU32Lit(sCurXLo, sCurXLo, 1024)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("tail_cols")
	a.SWaitLoadCnt(0)
	a.SBranch("col256_loop")

	// Tail columns (sRem = Cols & 255 != 0): handle element-by-element per lane
	a.Label("tail_cols")
	a.SCmpEqU32(sRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")
	a.VMovB32(vTmp0, rdna4.VReg(vLane))
	a.Label("tail_loop")
	a.VCmpGtU32(sRem, vTmp0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tail_done")
	a.VLshlrevB32(vTmp1, rdna4.SImm(1), vTmp0)
	a.GlobalLoadU16(vCurW, vTmp1, sRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(vWF, rdna4.SImm(16), vCurW)
	a.VLshlrevB32(vTmp1, rdna4.SImm(2), vTmp0)
	a.SMovB32(sTokXLo, sCurXLo)
	a.SMovB32(sTokXHi, sCurXHi)
	for t := uint32(0); t < uint32(batchT); t++ {
		if t > 0 {
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB32(vX0, vTmp1, sTokXLo, 0)
		a.SWaitLoadCnt(0)
		a.VFmacF32(t, rdna4.VReg(vWF), vX0)
	}
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.VAddNcU32(vTmp0, rdna4.SImm(32), vTmp0)
	a.SBranch("tail_loop")
	a.Label("tail_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Wave32 Reduction & Y Store
	a.Label("reduce_store")
	a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, vTmp0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(t, sScale, t)
		a.VMovB32(vTmp0, sTmp0)
		a.SCmpEqU32(sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", t))
		a.GlobalLoadB32(vTmp1, vTmp0, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(t, rdna4.VReg(t), vTmp1)
		a.Label(fmt.Sprintf("st_ow_%d", t))
		a.GlobalStoreB32(vTmp0, t, sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < uint32(batchT) {
			a.SAddCoU32(sTmp0, sTmp0, sRowsBytes)
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecBF16BatchRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   40,
		LDSBytes:    0,
		KernargSize: 56,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 3},
			{Offset: 0x34, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
