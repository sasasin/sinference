package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ6KCoopWMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q6_K weights across BatchT in 1..16.
// Requires cols % 256 == 0. Grid = (ceil(Rows/rowsPerWG), 1, 1), localX = 128 (4 waves).
// rowsPerWG must be a positive multiple of 16 (e.g. 16 for QSA projections, 64 for LMHead).
//
// High-occupancy design (11,840 B LDS -> 5 WGs/WGP = 20 waves/WGP; 64 VGPRs -> W/SM=16!):
//   - Each Q6_K block (256 cols = 210 B/row) for 16 rows (3,360 B) is loaded in 2 coalesced
//     128-bit bursts per wave (lanes 0..12 = 208 B via GlobalLoadB128Ex TH_LOAD_NT, lane 13 = 2 B d
//     via GlobalLoadU16) directly into per-wave smemRaw (ZERO cross-wave barrier for smemRaw!).
//   - Each 256-col block is evaluated as TWO 128-col WMMA halves (h=0, h=1):
//     4-byte aligned DSLoadB32 dequant -> smemW + cooperative X -> smemX -> 2x VWmmaF16F32 + split-barrier!
//   - During half h=1, the NEXT 256-col Q6_K block is prefetched AFTER X[h=1] is issued,
//     overlapping GDDR6 latency with h=1 dequant + 2x WMMA with ZERO FIFO stall on X!
func BuildMatVecQ6KCoopWMMARawSpec(name string, rowsPerWG uint32) rdna4.KernelSpec {
	if rowsPerWG == 0 || rowsPerWG%16 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopWMMARawSpec: rowsPerWG=%d must be multiple of 16", rowsPerWG))
	}
	numTiles := rowsPerWG / 16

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
		sBatchT          = 16
		sWgRowBase       = 17
		sTileRowBase     = 18
		sRowMaxInTile    = 19
		sNb              = 20
		sRowBytes        = 21
		sWBaseLo, sWBaseHi = 22, 23
		sCurXLo, sCurXHi = 24, 25
		sB               = 26
		sHasNext         = 27
		sSaveExec        = 28
		sTOkMask         = 29
		sSubID           = 30
		sRowsBytes       = 31
		sMask13          = 32 // 0x1FFF1FFF (lanes 0..12 and 16..28)
		sMaskD           = 33 // 0x20002000 (lanes 13 and 29)
		sNeg32           = 34 // -32.0f
		sTileIdx         = 35
		sTileRowBytes    = 36 // 16 * sRowBytes
		sWRowBaseLo      = 38 // WAddr + wgRowBase * sRowBytes
		sWRowBaseHi      = 39
	)

	// LDS map (11,840 B total -> fits 5 WGs/WGP = 20 waves/WGP!):
	//   [0 .. 4223]     : smemX   (16 tokens x 128 FP16, stride 264 B)
	//   [4224 .. 8447]  : smemW   (16 rows   x 128 FP16, stride 264 B)
	//   [8448 .. 11839] : smemRaw (16 rows   x 212 B, 4-byte aligned per row!)
	const (
		rowStride  uint32 = 264
		rawStride  uint32 = 212
		ldsXBase   uint16 = 0
		ldsWBase   uint16 = 4224
		ldsRawBase uint16 = 8448
	)

	// VGPR map (64 VGPRs -> W/SM=16 max occupancy!):
	//   v[0..7]   : vAccC (WMMA 16x16 F32 accumulator)
	//   v[8..11]  : vPref0[0..3] (pass 0: 2 rows/wave B128)
	//   v[12..15] : vPref1[0..3] (pass 1: 2 rows/wave B128)
	//   v16, v17  : vPrefD0, vPrefD1 (pass 0/1 U16 d)
	//   v[18..25] : vPingA[0..3], vPingB[0..3] (WMMA + X load hi)
	//   v[26..33] : vPongA[0..3], vPongB[0..3] (WMMA + X load lo)
	//   v[34..47] : invariants:
	//     v34 = vLid
	//     v35 = vWOff0   (pass 0 byte offset within 16-row tile)
	//     v36 = vWOff1   (pass 1 byte offset within 16-row tile)
	//     v37 = vSmRaw0  (pass 0 smemRaw byte offset)
	//     v38 = vSmRaw1  (pass 1 smemRaw byte offset)
	//     v39 = vRawQlRd (smemRaw + rowLocal*212 + g4*4)
	//     v40 = vRawScRd (smemRaw + rowLocal*212 + is)
	//     v41 = vRawDRd  (smemRaw + rowLocal*212)
	//     v42 = vMask    (0xFFFFFFFF if rowLocal <= sRowMaxInTile else 0)
	//     v43 = vSmWrW   (ldsWBase + rowLocal*264 + g4*8)
	//     v44 = vSmWrX   (tLd*264 + kLd*32)
	//     v45 = vXOff    ((tLd*Cols + kLd*16)*4)
	//     v46 = vRdOff   (WMMA LDS read offset shared by smemX & smemW)
	//     v47 = vD       (cached FP32 d for current 256-col block!)
	//   v[48..63] : dequant scratch:
	//     v48 = vQl0W, v49 = vQl32W, v50 = vQhW
	//     v[51..54] = vSc[0..3]
	//     v[55..62] = vT0..vT7
	//     v63 = vRowLocal (subID*4 + rInWave, invariant for multi-tile mask recompute!)
	const (
		vPref0    = 8
		vPref1    = 12
		vPrefD0   = 16
		vPrefD1   = 17
		vPingA    = 18
		vPingB    = 22
		vPongA    = 26
		vPongB    = 30
		vLid      = 34
		vWOff0    = 35
		vWOff1    = 36
		vSmRaw0   = 37
		vSmRaw1   = 38
		vRawQlRd  = 39
		vRawScRd  = 40
		vRawDRd   = 41
		vMask     = 42
		vSmWrW    = 43
		vSmWrX    = 44
		vXOff     = 45
		vRdOff    = 46
		vD        = 47
		vQl0W     = 48
		vQl32W    = 49
		vQhW      = 50
		vSc       = 51 // 51..54
		vT0       = 55
		vT1       = 56
		vT2       = 57
		vT3       = 58
		vT4       = 59
		vT5       = 60
		vT6       = 61
		vT7       = 62
		vRowLocal = 63
	)

	a := rdna4.NewAsm()

	// 1. Save lid, load kernargs
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(sWLo, 0, 0x00)
	a.SLoadB64(sYLo, 0, 0x10)
	a.SLoadB128(sRows, 0, 0x28)
	a.SLoadB32(sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SMulI32Lit(sWgRowBase, 2, rowsPerWG)
	a.SCmpGeU32(sWgRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(8))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(sRowBytes, sNb, 210)
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SMulI32Lit(sTileRowBytes, sRowBytes, 16)

	a.SMovB32Lit(sMask13, 0x1FFF1FFF)
	a.SMovB32Lit(sMaskD, 0x20002000)
	a.SMovB32Lit(sNeg32, 0xC2000000) // -32.0f

	// sWRowBase = WAddr + wgRowBase * sRowBytes
	a.SMulI32(sTmp0, sWgRowBase, sRowBytes)
	a.SMulHiU32(sTmp1, sWgRowBase, sRowBytes)
	a.SAddCoU32(sWRowBaseLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWRowBaseHi, sWHi, sTmp1)

	a.VLshrrevB32(vT1, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT1, rdna4.SImm(0))
	a.VAndB32(vT0, rdna4.SImm(31), vLid) // lane (0..31)

	// 2. Dequant & smemW offsets (4 rows/wave -> rInWave = lane>>3, g4 = lane&7, is = g4>>2):
	a.VLshrrevB32(vT2, rdna4.SImm(3), vT0)  // rInWave (0..3)
	a.VAndB32(vT3, rdna4.SImm(7), vT0)      // g4 (0..7)
	a.VLshrrevB32(vT4, rdna4.SImm(2), vT3)  // is (0..1)
	a.VLshlrevB32(vRowLocal, rdna4.SImm(2), vT1)
	a.VAddNcU32(vRowLocal, rdna4.VReg(vRowLocal), vT2) // rowLocal = subID*4 + rInWave (0..15)

	// vRawDRd  = ldsRawBase + rowLocal * 212
	// vRawQlRd = vRawDRd + g4 * 4
	// vRawScRd = vRawDRd + is
	a.VMulLoU32Lit(vRawDRd, rdna4.VReg(vRowLocal), rawStride)
	a.VAddNcU32Lit(vRawDRd, uint32(ldsRawBase), vRawDRd)
	a.VLshlrevB32(vT5, rdna4.SImm(2), vT3) // g4 * 4
	a.VAddNcU32(vRawQlRd, rdna4.VReg(vRawDRd), vT5)
	a.VAddNcU32(vRawScRd, rdna4.VReg(vRawDRd), vT4)

	// vSmWrW = ldsWBase + rowLocal * 264 + g4 * 8
	a.VLshlrevB32(vT5, rdna4.SImm(3), vT3) // g4 * 8
	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vRowLocal), rowStride, rdna4.VReg(vT5))
	a.VAddNcU32Lit(vSmWrW, uint32(ldsWBase), vSmWrW)

	// smemRaw store offsets for Pass 0 (pairInWave = lane>>4, c = lane&15):
	//   rP0 = subID*4 + pairInWave (0..15)
	//   vSmRaw0 = ldsRawBase + rP0*212 + c*16
	//   vSmRaw1 = vSmRaw0 + 2*212
	a.VLshrrevB32(vT2, rdna4.SImm(4), vT0) // pairInWave (0..1)
	a.VAndB32(vT3, rdna4.SImm(15), vT0)    // c (0..15)
	a.VLshlrevB32(vT4, rdna4.SImm(2), vT1) // subID * 4
	a.VAddNcU32(vT4, rdna4.VReg(vT4), vT2) // rP0 (0..15)
	a.VLshlrevB32(vT5, rdna4.SImm(4), vT3) // c * 16
	a.VMadU32U24Lit(vSmRaw0, rdna4.VReg(vT4), rawStride, rdna4.VReg(vT5))
	a.VAddNcU32Lit(vSmRaw0, uint32(ldsRawBase), vSmRaw0)
	a.VAddNcU32Lit(vSmRaw1, 2*rawStride, vSmRaw0)

	// 3. X loader offsets (128 threads = 16 tokens x 8 groups of 16 floats = 4x B128/thread)
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLid)
	a.VAndB32(vT2, rdna4.SImm(7), vLid)
	a.VCmpGtU32(sBatchT, vT1)
	a.SMovB32(sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(vXOff, rdna4.VReg(vT1), sCols)
	a.VLshlrevB32(vT6, rdna4.SImm(4), vT2)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT6)
	a.VLshlrevB32(vXOff, rdna4.SImm(2), vXOff)

	a.VLshlrevB32(vT6, rdna4.SImm(5), vT2)
	a.VMadU32U24Lit(vSmWrX, rdna4.VReg(vT1), rowStride, rdna4.VReg(vT6))

	// Zero smemX padding rows (tLd >= BatchT) ONCE before tile loop!
	a.SNotB32(sTmp0, sTOkMask)
	a.SAndSaveExecB32(sSaveExec, sTmp0)
	a.SCBranchExecZ("skip_x_zero")
	a.VMovB32(vPingA+0, rdna4.SImm(0))
	a.VMovB32(vPingA+1, rdna4.SImm(0))
	a.VMovB32(vPingA+2, rdna4.SImm(0))
	a.VMovB32(vPingA+3, rdna4.SImm(0))
	a.SClause(1)
	a.DSStoreB128(vSmWrX, vPingA, 0)
	a.DSStoreB128(vSmWrX, vPingA, 16)
	a.Label("skip_x_zero")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// 4. Shared WMMA LDS read offset vRdOff
	a.VAndB32(vT3, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(6))
	a.VAddNcU32(vT2, sTmp0, vT2)
	a.VMadU32U24Lit(vRdOff, rdna4.VReg(vT3), rowStride, rdna4.VReg(vT2))

	emitLoadBlock256 := func() {
		a.SMovB32(rdna4.RegExecLo, sMask13)
		a.SClause(1)
		a.GlobalLoadB128Ex(vPref0, vWOff0, sWBaseLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPref1, vWOff1, sWBaseLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SMovB32(rdna4.RegExecLo, sMaskD)
		a.SClause(1)
		a.GlobalLoadU16(vPrefD0, vWOff0, sWBaseLo, 0)
		a.GlobalLoadU16(vPrefD1, vWOff1, sWBaseLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	emitCommitBlock256 := func() {
		a.SMovB32(rdna4.RegExecLo, sMask13)
		a.SClause(1)
		a.DSStoreB128(vSmRaw0, vPref0, 0)
		a.DSStoreB128(vSmRaw1, vPref1, 0)
		a.SMovB32(rdna4.RegExecLo, sMaskD)
		a.SClause(1)
		a.DSStoreB16(vSmRaw0, vPrefD0, 0)
		a.DSStoreB16(vSmRaw1, vPrefD1, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.SWaitDSCnt(0) // wave-local only!
	}

	// =========================================================================
	// 5. Outer Tile Loop (numTiles = 1 for 16R, 4 for 64R LMHead!)
	// =========================================================================
	a.SMovB32(sTileIdx, rdna4.SImm(0))
	a.SMovB32(sTileRowBase, sWgRowBase)

	a.Label("tile_loop")
	a.SCmpGeU32(sTileRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(sRowMaxInTile, sRows, sTileRowBase)
	a.SSubCoU32(sRowMaxInTile, sRowMaxInTile, rdna4.SImm(1))

	// Compute vMask and clamped vWOff0/vWOff1 for this 16-row tile
	a.VCmpGeU32(sRowMaxInTile, vRowLocal)
	a.VCndMaskB32E64(vMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)

	// Recompute rP0 = subID*4 + (lane>>4), rP1 = rP0 + 2, c16 = (lane&15)*16
	a.VAndB32(vT0, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(4), vT0)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.VAddNcU32(vT1, sTmp0, vT1) // rP0
	a.VAddNcU32(vT2, rdna4.SImm(2), vT1) // rP1
	a.VAndB32(vT3, rdna4.SImm(15), vT0)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT3) // c * 16

	a.VMinU32(vT1, sRowMaxInTile, vT1)
	a.VMulLoU32(vWOff0, rdna4.VReg(vT1), sRowBytes)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vT3)

	a.VMinU32(vT2, sRowMaxInTile, vT2)
	a.VMulLoU32(vWOff1, rdna4.VReg(vT2), sRowBytes)
	a.VAddNcU32(vWOff1, rdna4.VReg(vWOff1), vT3)

	a.SMovB32(sWBaseLo, sWRowBaseLo)
	a.SMovB32(sWBaseHi, sWRowBaseHi)
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sB, rdna4.SImm(0))
	for r := uint32(0); r < 8; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// Prologue: load block b=0 into smemRaw!
	emitLoadBlock256()
	a.SWaitLoadCnt(0)
	emitCommitBlock256()

	// Helper: evaluate one 128-col half (h=0 or h=1) of the 256-col block in smemRaw
	emitEvalHalf := func(h uint32) {
		tag := fmt.Sprintf("h%d", h)

		// 1. Issue X[h] (4x B128) FIRST!
		a.SAndSaveExecB32(sSaveExec, sTOkMask)
		a.SCBranchExecZ(tag + "_sk_xld")
		a.SClause(3)
		a.GlobalLoadB128(vPongA+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vPongA+4, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vPingA+0, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vPingA+4, vXOff, sCurXLo, 48)
		a.Label(tag + "_sk_xld")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SAddCoU32Lit(sCurXLo, sCurXLo, 512)
		a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))

		// On h==1, advance sB/sWBase & IMMEDIATELY prefetch next 256-col Q6_K block (4 loads newest in FIFO)!
		if h == 1 {
			a.SAddCoU32(sB, sB, rdna4.SImm(1))
			a.SAddCoU32Lit(sWBaseLo, sWBaseLo, 210)
			a.SAddCoCiU32(sWBaseHi, sWBaseHi, rdna4.SImm(0))
			a.SCmpLtU32(sB, sNb)
			a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
			a.SCBranchSCC0("skip_b_pref")
			emitLoadBlock256()
			a.Label("skip_b_pref")
		}

		// 2. Read Q6_K operands for half h from per-wave smemRaw (4-byte aligned DSLoadB32!)
		qlOff := uint16(h * 64)
		qhOff := uint16(128 + h*32)
		scOff := uint16(192 + h*8)
		if h == 0 {
			a.SClause(7)
			a.DSLoadB32(vQl0W, vRawQlRd, qlOff)
			a.DSLoadB32(vQl32W, vRawQlRd, qlOff+32)
			a.DSLoadB32(vQhW, vRawQlRd, qhOff)
			a.DSLoadI8(vSc+0, vRawScRd, scOff+0)
			a.DSLoadI8(vSc+1, vRawScRd, scOff+2)
			a.DSLoadI8(vSc+2, vRawScRd, scOff+4)
			a.DSLoadI8(vSc+3, vRawScRd, scOff+6)
			a.DSLoadU16(vD, vRawDRd, 208)
		} else {
			a.SClause(6)
			a.DSLoadB32(vQl0W, vRawQlRd, qlOff)
			a.DSLoadB32(vQl32W, vRawQlRd, qlOff+32)
			a.DSLoadB32(vQhW, vRawQlRd, qhOff)
			a.DSLoadI8(vSc+0, vRawScRd, scOff+0)
			a.DSLoadI8(vSc+1, vRawScRd, scOff+2)
			a.DSLoadI8(vSc+2, vRawScRd, scOff+4)
			a.DSLoadI8(vSc+3, vRawScRd, scOff+6)
		}
		a.SWaitDSCnt(0)

		if h == 0 {
			a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
			a.VAndB32(vD, rdna4.VReg(vMask), vD) // zero padded rows beyond Rows!
		}
		for i := uint32(0); i < 4; i++ {
			a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
			a.VMulF32(vSc+i, rdna4.VReg(vD), vSc+i)
		}

		// Decode all 4 quadrants x 4 weights -> scale -> VCvtPkRtzF16F32 -> DSStoreB64 into smemW!
		// Quadrant 0: ql0 low nibble | (qh bits [1:0] << 4)
		// Quadrant 1: ql32 low nibble | (qh bits [3:2] << 4)
		// Quadrant 2: ql0 high nibble | (qh bits [5:4] << 4)
		// Quadrant 3: ql32 high nibble | (qh bits [7:6] << 4)
		for quad := uint32(0); quad < 4; quad++ {
			qlReg := uint32(vQl0W)
			if quad&1 == 1 {
				qlReg = uint32(vQl32W)
			}
			hiNib := quad >= 2
			qhBit := quad * 2
			for k := uint32(0); k < 4; k++ {
				sh := k * 8
				if hiNib {
					a.VBfeU32(vT4, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
				} else {
					a.VBfeU32(vT4, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
				}
				a.VBfeU32(vT5, rdna4.VReg(vQhW), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
				a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(4), rdna4.VReg(vT4))
				a.VCvtF32U32(vT0+k, rdna4.VReg(vT4))
				a.VAddF32(vT0+k, sNeg32, vT0+k)
				a.VMulF32(vT0+k, rdna4.VReg(vSc+quad), vT0+k)
			}
			a.VCvtPkRtzF16F32(vT6, rdna4.VReg(vT0), vT1)
			a.VCvtPkRtzF16F32(vT7, rdna4.VReg(vT2), vT3)
			a.DSStoreB64(vSmWrW, vT6, uint16(quad*64))
		}

		// 3. Wait ONLY for X[h] (keeping b+1's 4 weight loads in flight on h==1!), pack & store smemX!
		a.SAndSaveExecB32(sSaveExec, sTOkMask)
		a.SCBranchExecZ(tag + "_sk_xst")
		if h == 1 {
			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("h1_xw0")
			a.SWaitLoadCnt(4) // 2x B128 + 2x U16 weight prefetches in flight!
			a.SBranch("h1_xwd")
			a.Label("h1_xw0")
			a.SWaitLoadCnt(0)
			a.Label("h1_xwd")
		} else {
			a.SWaitLoadCnt(0)
		}
		for p := uint32(0); p < 4; p++ {
			a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPongA+p*2), vPongA+p*2+1)
		}
		a.DSStoreB128(vSmWrX, vT0, 0)
		for p := uint32(0); p < 4; p++ {
			a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPingA+p*2), vPingA+p*2+1)
		}
		a.DSStoreB128(vSmWrX, vT0, 16)
		a.Label(tag + "_sk_xst")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SWaitDSCnt(0)
		a.SBarrier()

		// 4. Ping/pong 2x FP16->F32 WMMAs (32 K-cols/wave x 4 waves = 128 cols) + split barrier!
		a.SClause(3)
		a.DSLoadB128(vPingA, vRdOff, ldsWBase+0)
		a.DSLoadB128(vPingB, vRdOff, ldsXBase+0)
		a.DSLoadB128(vPongA, vRdOff, ldsWBase+32)
		a.DSLoadB128(vPongB, vRdOff, ldsXBase+32)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(0, vPingA, vPingB, 0)
		a.SWaitDSCnt(0)
		a.SBarrierSignal()
		a.VWmmaF16F32(0, vPongA, vPongB, 0)
		a.SBarrierWait()
	}

	// =========================================================================
	// 6. Main 256-Col Q6_K Block Loop
	// =========================================================================
	a.Label("b_loop")
	emitEvalHalf(0)
	emitEvalHalf(1)

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("b_done")
	a.SWaitLoadCnt(0)
	emitCommitBlock256()
	a.SBranch("b_loop")

	// =========================================================================
	// 7. 4-Way Split-K Reduction in LDS[0..3071] & Y Store (Wave 0)
	// =========================================================================
	a.Label("b_done")
	a.VAndB32(vT0, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(5), vT0)
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC1("red_wave0")
	a.SSubCoU32(sTmp0, sSubID, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10))
	a.VAddNcU32(vT2, sTmp0, vT1)
	a.SClause(1)
	a.DSStoreB128(vT2, 0, 0)
	a.DSStoreB128(vT2, 4, 16)
	a.Label("red_wave0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tile_epilog_done")

	a.SClause(5)
	a.DSLoadB128(vPingA+0, vT1, 0)
	a.DSLoadB128(vPingA+4, vT1, 16)
	a.DSLoadB128(vPongA+0, vT1, 1024)
	a.DSLoadB128(vPongA+4, vT1, 1040)
	a.DSLoadB128(vPref0+0, vT1, 2048)
	a.DSLoadB128(vPref0+4, vT1, 2064)
	a.SWaitDSCnt(0)
	for e := uint32(0); e < 8; e++ {
		a.VAddF32(e, rdna4.VReg(e), vPingA+e)
		a.VAddF32(vPongA+e, rdna4.VReg(vPongA+e), vPref0+e)
		a.VAddF32(e, rdna4.VReg(e), vPongA+e)
		a.VMulF32(e, sScale, e)
	}

	a.VAndB32(vT2, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)
	a.VAddNcU32(vT3, sTileRowBase, vT3)

	a.VCmpGtU32(sBatchT, vT2)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tile_epilog_restore")

	a.VMulLoU32(vT4, rdna4.VReg(vT2), sRowsBytes)

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT1, rdna4.SImm(e), vT3)
		a.VCmpGtU32(sRows, vT1)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))

		a.VLshlrevB32(vT2, rdna4.SImm(2), vT1)
		a.VAddNcU32(vT2, rdna4.VReg(vT4), vT2)

		a.SCmpEqU32(sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("y_ow_%d", e))
		a.GlobalLoadB32(vT0, vT2, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(e, rdna4.VReg(e), vT0)
		a.Label(fmt.Sprintf("y_ow_%d", e))
		a.GlobalStoreB32(vT2, e, sYLo, 0)

		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, sTmp0)
	}

	a.Label("tile_epilog_restore")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("tile_epilog_done")

	if numTiles > 1 {
		a.SAddCoU32(sTileIdx, sTileIdx, rdna4.SImm(1))
		a.SCmpLtU32(sTileIdx, rdna4.SImm(numTiles))
		a.SCBranchSCC0("all_done")
		// Wait for wave 0's LDS reduction reads before next tile reuses smemX[0..3071]!
		a.SBarrier()
		// Re-zero smemX padding rows (LDS[0..3071] was overwritten by Split-K reduction!)
		a.SNotB32(sTmp0, sTOkMask)
		a.SAndSaveExecB32(sSaveExec, sTmp0)
		a.SCBranchExecZ("skip_x_zero2")
		a.VMovB32(vPingA+0, rdna4.SImm(0))
		a.VMovB32(vPingA+1, rdna4.SImm(0))
		a.VMovB32(vPingA+2, rdna4.SImm(0))
		a.VMovB32(vPingA+3, rdna4.SImm(0))
		a.SClause(1)
		a.DSStoreB128(vSmWrX, vPingA, 0)
		a.DSStoreB128(vSmWrX, vPingA, 16)
		a.Label("skip_x_zero2")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)

		a.SAddCoU32(sTileRowBase, sTileRowBase, rdna4.SImm(16))
		a.SAddCoU32(sWRowBaseLo, sWRowBaseLo, sTileRowBytes)
		a.SAddCoCiU32(sWRowBaseHi, sWRowBaseHi, rdna4.SImm(0))
		a.SBranch("tile_loop")
	}

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopWMMARawSpec(%s): %v", name, err))
	}

	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   64,
		SGPRCount:   48,
		LDSBytes:    11840,
		KernargSize: 64,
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
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
