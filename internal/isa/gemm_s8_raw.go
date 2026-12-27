package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)


const (
	SchedBasic    = 0 // 112 VGPRs, standard barriers
	SchedSplit144 = 1 // 136 VGPRs (fits VGPR=144, 2.5 WGs/CU): 24x ds_load + double split-barrier + 32-WMMA global overlap
	SchedSplit120 = 2 // 120 VGPRs (fits VGPR=120, 3.0 WGs/CU): 24x ds_load + double split-barrier + dead-slot global overlap
)

// GemmS8ISAOpts configures our pure-Go hand-scheduled RDNA4 (gfx1201) GemmS8_128x128_Row kernel.
// Computes Y[M, N] = Scale * (X_S8[M, K] @ W_S8[N, K]^T) * xScale[m] * wScale[n].
// Tile = 128x128x64, localX = 256 (8 Wave32s: 2M x 4N, each wave computes 4x2 = 8 tiles of 16x16 = 64x32).
type GemmS8ISAOpts struct {
	VGPRCount  uint32 // e.g. 120 (W/SM=12, 3 WGs/CU), 144 (W/SM=10, 2.5 WGs/CU), 168 (W/SM=8, 2 WGs/CU)
	OutFP16    bool   // false = F32 output (Flags=0), true = packed FP16 output (Flags=4)
	UseClause  bool   // emit s_clause around global/LDS load bursts
	PipelineDS bool   // only for SchedBasic: double-buffer ping/pong ds_load_b64
	UseL2Swiz  bool   // 8-wide M-group L2 tile swizzle (wgM = wgIdY*8 + (wgIdX&7), wgN = wgIdX>>3)
	SchedMode  int    // SchedBasic, SchedSplit144, SchedSplit120
	LoadHintX  uint32 // 0=default, 1=TH_LOAD_NT, 2=TH_LOAD_HT
	LoadHintW   uint32 // 0=default, 1=TH_LOAD_NT, 2=TH_LOAD_HT
	UseSetPrio  bool   // wrap WMMA bursts with s_setprio 1 / 0
	SkipGlobal  bool   // diagnostic: skip global_load in K-loop
	SkipEpilog  bool   // diagnostic: skip epilogue stores
	SkipWaitDS0 bool   // diagnostic: match ACO (no wait_dscnt(0) before split barrier)
	WGPModeZero bool   // diagnostic: test WGP_MODE=0 (CU mode) vs WGP_MODE=1
	SwizWidth   uint32 // diagnostic: 0->8, 1->no swiz, 4->4-wide, 16->16-wide
}

// GemmS8Kernarg is the 64-byte kernarg block for BuildGemmS8RowISA.
type GemmS8Kernarg struct {
	XAddr      uint64 // 0x00
	WAddr      uint64 // 0x08
	YAddr      uint64 // 0x10
	XScaleAddr uint64 // 0x18
	WScaleAddr uint64 // 0x20
	M          uint32 // 0x28
	N          uint32 // 0x2C
	K          uint32 // 0x30
	Scale      float32 // 0x34
	GridN      uint32 // 0x38
	GridM      uint32 // 0x3C
}

// BuildGemmS8RowISA emits a 100% pure-Go RDNA4 (.hsaco) GemmS8_128x128_Row kernel.
// VGPR map (total = 112 VGPRs -> fits cleanly in VGPR=120 for W/SM=12 = 3 WGs/CU!):
//   v[0:63]   : 8 accumulators C[hm=0..3][hn=0..1], 8 VGPRs each
//   v[64:79]  : Global prefetch registers: prefA0=v[64:67], prefA1=v[68:71], prefB0=v[72:75], prefB1=v[76:79]
//   v[80:95]  : Double-buffered LDS operand regs for WMMA:
//                 ping: b0=v[80:81], b1=v[82:83], a0=v[84:85], a1=v[86:87]
//                 pong: b0=v[88:89], b1=v[90:91], a0=v[92:93], a1=v[94:95]
//   v96       : lid (saved v0)
//   v97       : smWriteA byte offset (0..5119; +5120=A1, +10240=B0, +15360=B1)
//   v98       : smReadA byte offset
//   v99       : smReadB byte offset
//   v100..103 : xOff0, xOff1, wOff0, wOff1 (32-bit byte offsets from 64-bit SGPR tile base!)
//   v104..111 : setup & epilogue temporaries
func BuildGemmS8RowSpec(name string, opts GemmS8ISAOpts) (rdna4.KernelSpec, error) {
	if opts.VGPRCount == 0 {
		if opts.SchedMode == SchedSplit144 {
			opts.VGPRCount = 144
		} else {
			opts.VGPRCount = 120
		}
	}
	minVGPR := uint32(112)
	if opts.SchedMode == SchedSplit120 {
		minVGPR = 120
	} else if opts.SchedMode == SchedSplit144 {
		minVGPR = 136
	}
	if opts.VGPRCount < minVGPR {
		return rdna4.KernelSpec{}, fmt.Errorf("VGPRCount must be >= %d for SchedMode=%d, got %d", minVGPR, opts.SchedMode, opts.VGPRCount)
	}

	// SGPR allocation:
	//   s[0:1]   : kernarg_segment_ptr (ABI)
	//   s2       : wgIdX (ABI)
	//   s3       : wgIdY (ABI)
	//   s[4:5]   : XAddr -> xTileBase (advances +64 each K iter!)
	//   s[6:7]   : WAddr -> wTileBase (advances +64 each K iter!)
	//   s[8:9]   : YAddr -> yTileBase (in epilogue)
	//   s[10:11] : XScaleAddr
	//   s[12:13] : WScaleAddr
	//   s14      : M
	//   s15      : N
	//   s16      : K
	//   s17      : Scale (f32)
	//   s18      : GridN
	//   s19      : GridM
	//   s20      : wgM -> tileMBase
	//   s21      : wgN -> tileNBase
	//   s22      : mMaxInTile = min(127, M - tileMBase - 1)
	//   s23      : nMaxInTile = min(127, N - tileNBase - 1)
	//   s24      : kNext loop counter
	//   s25..31  : temporaries & saved exec_lo
	const (
		sXLo, sXHi   = 4, 5
		sWLo, sWHi   = 6, 7
		sYLo, sYHi   = 8, 9
		sXSLo, sXSHi = 10, 11
		sWSLo, sWSHi = 12, 13
		sM           = 14
		sN           = 15
		sK           = 16
		sScale       = 17
		sGridN       = 18
		sGridM       = 19
		sTileM       = 20
		sTileN       = 21
		sMMax        = 22
		sNMax        = 23
		sKNext       = 24
		sTmp0        = 25
		sTmp1        = 26
		sTmp2        = 27
		sSaveExec    = 28
		sSaveExec2   = 29
	)

	invBase := uint32(96)
	if opts.SchedMode == SchedSplit120 {
		invBase = 112
	} else if opts.SchedMode == SchedSplit144 {
		invBase = 128
	}

	const (
		vPrefA0 = 64
		vPrefA1 = 68
		vPrefB0 = 72
		vPrefB1 = 76

		vT0   = 104
		vT1   = 105
		vT2   = 106
		vT3   = 107
		vT4   = 108
		vT5   = 109
		vWSc0 = 110
		vWSc1 = 111
	)
	vLid := invBase + 0
	vSmWrA := invBase + 1
	vSmRdA := invBase + 2
	vSmRdB := invBase + 3
	vXOff0 := invBase + 4
	vXOff1 := invBase + 5
	vWOff0 := invBase + 6
	vWOff1 := invBase + 7

	a := rdna4.NewAsm()

	// 1. Save threadIdx.x (v0 -> vLid), gfx1201 hardware workgroup_id_x/y (ttmp9 -> s2, ttmp7 -> s3), & load kernargs
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)       // wgIdX
	a.SMovB32(3, rdna4.RegTTmp7)       // wgIdY
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WAddr
	a.SLoadB128(sYLo, 0, 0x10)   // YAddr, XScaleAddr
	a.SLoadB128(sWSLo, 0, 0x20)  // WScaleAddr, M, N
	a.SLoadB64(sK, 0, 0x30)      // K, Scale (from PrefillGemmPushConst!)
	a.SWaitKMCnt(0)
	// Compute GridN = (N + 127) >> 7, GridM = (M + 127) >> 7
	a.SAddCoU32Lit(sGridN, sN, 127)
	a.SLshrB32(sGridN, sGridN, rdna4.SImm(7))
	a.SAddCoU32Lit(sGridM, sM, 127)
	a.SLshrB32(sGridM, sGridM, rdna4.SImm(7))

	// 2. Compute wgM, wgN (with optional 8-wide M-group L2 cache tile swizzle)
	if opts.UseL2Swiz {
		// wgM = (wgIdY << 3) + (wgIdX & 7), wgN = wgIdX >> 3
		a.SLshlB32(sTmp0, 3, rdna4.SImm(3))
		a.SAndB32(sTmp1, 2, rdna4.SImm(7))
		a.SAddCoU32(sTileM, sTmp0, sTmp1)
		a.SLshrB32(sTileN, 2, rdna4.SImm(3))
	} else {
		a.SMovB32(sTileM, 3) // wgIdY
		a.SMovB32(sTileN, 2) // wgIdX
	}
	// Early exit if wgM >= GridM or wgN >= GridN
	a.SCmpGeU32(sTileM, sGridM)
	a.SCBranchSCC1("early_exit")
	a.SCmpGeU32(sTileN, sGridN)
	a.SCBranchSCC1("early_exit")

	// tileMBase = wgM << 7, tileNBase = wgN << 7
	a.SLshlB32(sTileM, sTileM, rdna4.SImm(7))
	a.SLshlB32(sTileN, sTileN, rdna4.SImm(7))

	// mMaxInTile = M - tileMBase - 1 (always >= 0 since wgM < GridM)
	a.SSubCoU32(sMMax, sM, sTileM)
	a.SSubCoU32(sMMax, sMMax, rdna4.SImm(1))
	a.SSubCoU32(sNMax, sN, sTileN)
	a.SSubCoU32(sNMax, sNMax, rdna4.SImm(1))

	// Advance 64-bit SGPR tile bases: xBase += uint64(tileMBase) * uint64(K), wBase += uint64(tileNBase) * uint64(K)
	a.SMulI32(sTmp0, sTileM, sK)
	a.SMulHiU32(sTmp1, sTileM, sK)
	a.SAddCoU32(sXLo, sXLo, sTmp0)
	a.SAddCoCiU32(sXHi, sXHi, sTmp1)

	a.SMulI32(sTmp0, sTileN, sK)
	a.SMulHiU32(sTmp1, sTileN, sK)
	a.SAddCoU32(sWLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWHi, sWHi, sTmp1)

	// 3. Precompute global load VGPR offsets (xOff0, xOff1, wOff0, wOff1) & LDS write/read offsets
	// ldRow0 = lid >> 2 (0..63), ldColB = (lid & 3) << 4 (0, 16, 32, 48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid) // vT0 = ldRow0
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // vT1 = ldColB (0, 16, 32, 48)

	// smWriteA = ldRow0 * 80 + ldColB
	a.VMadU32U24Lit(vSmWrA, rdna4.VReg(vT0), 80, rdna4.VReg(vT1))

	// r0SafeX = min(ldRow0, sMMax), xOff0 = r0SafeX * K + ldColB
	a.VMinU32(vT2, sMMax, vT0)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vXOff0, rdna4.VReg(vXOff0), vT1)

	// r1 = ldRow0 + 64, r1SafeX = min(r1, sMMax), xOff1 = r1SafeX * K + ldColB
	a.VAddNcU32(vT3, rdna4.SImm(64), vT0) // vT3 = ldRow0 + 64
	a.VMinU32(vT2, sMMax, vT3)
	a.VMulLoU32(vXOff1, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vXOff1, rdna4.VReg(vXOff1), vT1)

	// Same for W: wOff0, wOff1
	a.VMinU32(vT2, sNMax, vT0)
	a.VMulLoU32(vWOff0, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vT1)

	a.VMinU32(vT2, sNMax, vT3)
	a.VMulLoU32(vWOff1, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vWOff1, rdna4.VReg(vWOff1), vT1)

	// Issue PROLOGUE global loads (k=0) RIGHT NOW while we finish setup & zero v[0:63]!
	if opts.UseClause {
		a.SClause(3)
	}
	a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)

	// Precompute smReadA & smReadB while prologue global loads are in flight!
	// subID = lid >> 5 (0..7), subM = subID >> 2 (0..1), subN = subID & 3 (0..3)
	// lane = lid & 31, laneRow = lane & 15, laneK8 = (lane >> 4) << 3 (0 or 8)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // vT0 = subID
	a.VLshrrevB32(vT1, rdna4.SImm(2), vT0)  // vT1 = subM (0..1)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)  // vT1 = subM * 64 (0 or 64)
	a.VAndB32(vT2, rdna4.SImm(3), vT0)      // vT2 = subN (0..3)
	a.VLshlrevB32(vT2, rdna4.SImm(5), vT2)  // vT2 = subN * 32 (0, 32, 64, 96)

	a.VAndB32(vT3, rdna4.SImm(15), vLid)    // vT3 = laneRow (0..15)
	a.VLshrrevB32(vT4, rdna4.SImm(4), vLid) // (lid >> 4)
	a.VAndB32(vT4, rdna4.SImm(1), vT4)      // (lane >> 4) (0 or 1)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)  // vT4 = laneK8 (0 or 8)

	// smReadA = (subM*64 + laneRow) * 80 + laneK8
	a.VAddNcU32(vT1, rdna4.VReg(vT1), vT3)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT1), 80, rdna4.VReg(vT4))

	// smReadB = 10240 + (subN*32 + laneRow) * 80 + laneK8
	a.VAddNcU32(vT2, rdna4.VReg(vT2), vT3)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT2), 80, rdna4.VReg(vT4))
	a.VAddNcU32Lit(vSmRdB, 10240, vSmRdB)

	// Zero all 64 accumulator VGPRs v[0:63] (hides prologue load latency for free!)
	for r := uint32(0); r < 64; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// Commit k=0 tile into LDS
	a.SWaitLoadCnt(0)
	if opts.UseClause {
		a.SClause(3)
	}
	a.DSStoreB128(vSmWrA, vPrefA0, 0)
	a.DSStoreB128(vSmWrA, vPrefA1, 5120)
	a.DSStoreB128(vSmWrA, vPrefB0, 10240)
	a.DSStoreB128(vSmWrA, vPrefB1, 15360)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Helper: emit 32 WMMAs (ks=0..3, hm=0..3, hn=0..1) from current LDS!
	emit32WMMA := func() {
		if !opts.PipelineDS {
			// Simple non-pipelined DS load (16 VGPRs ping only): load b0,b1,a0,a1 -> wait 0 -> 4 WMMA -> load a2,a3 -> wait 0 -> 4 WMMA
			for ks := uint16(0); ks < 4; ks++ {
				kOff := ks * 16
				if opts.UseClause {
					a.SClause(5)
				}
				a.DSLoadB64(80, vSmRdB, kOff)        // b0
				a.DSLoadB64(82, vSmRdB, 1280+kOff)   // b1
				a.DSLoadB64(84, vSmRdA, kOff)        // a0
				a.DSLoadB64(86, vSmRdA, 1280+kOff)   // a1
				a.DSLoadB64(88, vSmRdA, 2560+kOff)   // a2
				a.DSLoadB64(90, vSmRdA, 3840+kOff)   // a3
				a.SWaitDSCnt(3)                      // b0, b1, a0 ready!
				a.VWmmaS8(0, 84, 80, 0)
				a.VWmmaS8(8, 84, 82, 8)
				a.SWaitDSCnt(2)                      // a1 ready!
				a.VWmmaS8(16, 86, 80, 16)
				a.VWmmaS8(24, 86, 82, 24)
				a.SWaitDSCnt(1)                      // a2 ready!
				a.VWmmaS8(32, 88, 80, 32)
				a.VWmmaS8(40, 88, 82, 40)
				a.SWaitDSCnt(0)                      // a3 ready!
				a.VWmmaS8(48, 90, 80, 48)
				a.VWmmaS8(56, 90, 82, 56)
			}
			return
		}

		// Double-buffered ping/pong LDS prefetch across ks=0..3!
		// ping: b0=80, b1=82, a0=84, a1=86
		// pong: b0=88, b1=90, a0=92, a1=94
		// Pre-issue ks=0: b0, b1, a0, a1 (4 DS loads in flight)
		if opts.UseClause {
			a.SClause(3)
		}
		a.DSLoadB64(80, vSmRdB, 0)
		a.DSLoadB64(82, vSmRdB, 1280)
		a.DSLoadB64(84, vSmRdA, 0)
		a.DSLoadB64(86, vSmRdA, 1280)

		for ks := uint16(0); ks < 4; ks++ {
			curB0 := uint32(80)
			nxtB0 := uint32(88)
			if ks&1 == 1 {
				curB0, nxtB0 = 88, 80
			}
			curB1 := curB0 + 2
			curA0 := curB0 + 4
			curA1 := curB0 + 6
			nxtB1 := nxtB0 + 2
			nxtA0 := nxtB0 + 4
			nxtA1 := nxtB0 + 6
			kOff := ks * 16

			// Currently 4 loads in flight for cur (b0, b1, a0, a1).
			// Wait for curB0, curB1, curA0 -> dscnt(1) (curA1 still in flight!)
			a.SWaitDSCnt(1)
			a.VWmmaS8(0, curA0, curB0, 0)
			a.VWmmaS8(8, curA0, curB1, 8)

			// Now curA0 is dead! Reuse curA0 to load a2 (offset 2560+kOff), while waiting for curA1!
			// Wait for curA1 -> dscnt(0) BEFORE issuing a2? Even better: issue a2 now (dscnt=2: curA1, a2), wait dscnt(1) -> curA1 ready!
			a.DSLoadB64(curA0, vSmRdA, 2560+kOff) // a2 into curA0!
			a.SWaitDSCnt(1)                       // curA1 is ready! (a2 still in flight)
			a.VWmmaS8(16, curA1, curB0, 16)
			a.VWmmaS8(24, curA1, curB1, 24)

			// Now curA1 is dead! Load a3 into curA1, AND if ks < 3 prefetch nxtB0, nxtB1!
			if ks < 3 {
				nOff := (ks + 1) * 16
				if opts.UseClause {
					a.SClause(2)
				}
				a.DSLoadB64(curA1, vSmRdA, 3840+kOff) // a3
				a.DSLoadB64(nxtB0, vSmRdB, nOff)      // next b0
				a.DSLoadB64(nxtB1, vSmRdB, 1280+nOff) // next b1
				// In flight: [a2, a3, nxtB0, nxtB1] -> wait dscnt(3) for a2!
				a.SWaitDSCnt(3)
				a.VWmmaS8(32, curA0, curB0, 32)
				a.VWmmaS8(40, curA0, curB1, 40)

				// Now prefetch nxtA0, nxtA1 while waiting for a3!
				if opts.UseClause {
					a.SClause(1)
				}
				a.DSLoadB64(nxtA0, vSmRdA, nOff)      // next a0
				a.DSLoadB64(nxtA1, vSmRdA, 1280+nOff) // next a1
				// In flight: [a3, nxtB0, nxtB1, nxtA0, nxtA1] -> wait dscnt(4) for a3!
				a.SWaitDSCnt(4)
				a.VWmmaS8(48, curA1, curB0, 48)
				a.VWmmaS8(56, curA1, curB1, 56)
				// Exit with exact 4 loads in flight: [nxtB0, nxtB1, nxtA0, nxtA1]!
			} else {
				a.DSLoadB64(curA1, vSmRdA, 3840+kOff) // a3
				a.SWaitDSCnt(1)                       // a2 ready!
				a.VWmmaS8(32, curA0, curB0, 32)
				a.VWmmaS8(40, curA0, curB1, 40)
				a.SWaitDSCnt(0)                       // a3 ready!
				a.VWmmaS8(48, curA1, curB0, 48)
				a.VWmmaS8(56, curA1, curB1, 56)
			}
		}
	}

	// Helper: issue all 24 ds_load_b64 for ks=0..3 into dsBase..dsBase+47
	emit24DSLoad := func(dsBase uint32) {
		for ks := uint16(0); ks < 4; ks++ {
			b := dsBase + uint32(ks)*12
			kOff := ks * 16
			a.DSLoadB64(b+0, vSmRdB, kOff)
			a.DSLoadB64(b+2, vSmRdB, 1280+kOff)
			a.DSLoadB64(b+4, vSmRdA, kOff)
			a.DSLoadB64(b+6, vSmRdA, 1280+kOff)
			a.DSLoadB64(b+8, vSmRdA, 2560+kOff)
			a.DSLoadB64(b+10, vSmRdA, 3840+kOff)
		}
	}
	emitKS8WMMA := func(dsBase uint32, ks uint16, w0, w1, w2, w3 uint16) {
		b := dsBase + uint32(ks)*12
		b0, b1 := b+0, b+2
		a0, a1, a2, a3 := b+4, b+6, b+8, b+10
		a.SWaitDSCnt(w0)
		a.VWmmaS8(0, a0, b0, 0)
		a.VWmmaS8(8, a0, b1, 8)
		a.SWaitDSCnt(w1)
		a.VWmmaS8(16, a1, b0, 16)
		a.VWmmaS8(24, a1, b1, 24)
		a.SWaitDSCnt(w2)
		a.VWmmaS8(32, a2, b0, 32)
		a.VWmmaS8(40, a2, b1, 40)
		a.SWaitDSCnt(w3)
		a.VWmmaS8(48, a3, b0, 48)
		a.VWmmaS8(56, a3, b1, 56)
	}

	emitKS8WMMANoWait := func(dsBase uint32, ks uint16) {
		b := dsBase + uint32(ks)*12
		b0, b1 := b+0, b+2
		a0, a1, a2, a3 := b+4, b+6, b+8, b+10
		a.VWmmaS8(0, a0, b0, 0)
		a.VWmmaS8(8, a0, b1, 8)
		a.VWmmaS8(16, a1, b0, 16)
		a.VWmmaS8(24, a1, b1, 24)
		a.VWmmaS8(32, a2, b0, 32)
		a.VWmmaS8(40, a2, b1, 40)
		a.VWmmaS8(48, a3, b0, 48)
		a.VWmmaS8(56, a3, b1, 56)
	}

	// 4. Software-pipelined Main K-loop (kNext = 64; kNext < K; kNext += 64)
	a.SMovB32(sKNext, rdna4.SImm(64))
	a.SCmpGeU32(sKNext, sK)
	a.SCBranchSCC1("k_loop_done")

	a.Label("k_loop")
	switch opts.SchedMode {
	case SchedSplit144:
		// 136 VGPRs (fits VGPR=144 -> 2.5 WGs/CU = 20 waves/CU!):
		// 100% WGP-race-free double split-barrier:
		//   ks=0 hides 24 ds_loads -> wait_dscnt(0) -> barrier_signal -> ks=1 hides barrier #1 -> barrier_wait
		//   -> 4x ds_store -> ks=2 hides 4 ds_stores -> wait_dscnt(0) -> barrier_signal -> ks=3 hides barrier #2 -> barrier_wait!
		a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
		a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
		a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
		a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))

		if !opts.SkipGlobal {
			if opts.UseClause {
				a.SClause(3)
			}
			a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
		}

		emit24DSLoad(80)
		if opts.SkipWaitDS0 {
			a.SBarrierSignal()
			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(80, 0, 21, 20, 19, 18)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(3)
			}
			a.DSStoreB128(vSmWrA, vPrefA0, 0)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(2)
			}
			a.DSStoreB128(vSmWrA, vPrefA1, 5120)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(1)
			}
			a.DSStoreB128(vSmWrA, vPrefB0, 10240)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(0)
			}
			a.DSStoreB128(vSmWrA, vPrefB1, 15360)
			a.SBarrierSignal()
			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(80, 1, 19, 18, 17, 16)
			emitKS8WMMA(80, 2, 13, 12, 11, 10)
			emitKS8WMMA(80, 3, 7, 6, 5, 4)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()
		} else {
			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(80, 0, 21, 20, 19, 18)
			a.SWaitDSCnt(0) // all 24 ds_loads already completed during ks=0!
			a.SBarrierSignal()
			emitKS8WMMANoWait(80, 1) // hides barrier #1!
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()

			if !opts.SkipGlobal {
				a.SWaitLoadCnt(3)
			}
			a.DSStoreB128(vSmWrA, vPrefA0, 0)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(2)
			}
			a.DSStoreB128(vSmWrA, vPrefA1, 5120)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(1)
			}
			a.DSStoreB128(vSmWrA, vPrefB0, 10240)
			if !opts.SkipGlobal {
				a.SWaitLoadCnt(0)
			}
			a.DSStoreB128(vSmWrA, vPrefB1, 15360)

			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMANoWait(80, 2) // hides 4x ds_store_b128 completion!
			a.SWaitDSCnt(0)          // all 4 ds_stores committed to WGP LDS!
			a.SBarrierSignal()
			emitKS8WMMANoWait(80, 3) // hides barrier #2!
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()
		}

	case SchedSplit120:
		// EXACTLY 120 VGPRs (fits VGPR=120 -> 3.0 WGs/CU = 24 waves/CU = 1,536 LIVE WAVES in CU mode!):
		// Double split-barrier + dead-slot global prefetch!
		emit24DSLoad(64)
		if opts.SkipWaitDS0 {
			a.SBarrierSignal()
			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(64, 0, 21, 20, 19, 18)

			a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
			a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
			a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
			a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))

			a.SWaitDSCnt(15)
			a.VWmmaS8(0, 80, 76, 0)
			a.VWmmaS8(8, 80, 78, 8)
			if opts.UseClause {
				a.SClause(2)
			}
			a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
			a.SWaitDSCnt(14)
			a.VWmmaS8(16, 82, 76, 16)
			a.VWmmaS8(24, 82, 78, 24)
			a.SWaitDSCnt(13)
			a.VWmmaS8(32, 84, 76, 32)
			a.VWmmaS8(40, 84, 78, 40)
			// a0,a1 (v[80:83]) are now 100% retired -> issue 4th global load early (18 WMMAs left)!
			a.GlobalLoadB128Ex(80, vWOff1, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
			a.SWaitDSCnt(12)
			a.VWmmaS8(48, 86, 76, 48)
			a.VWmmaS8(56, 86, 78, 56)

			emitKS8WMMA(64, 2, 9, 8, 7, 6)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()

			a.SWaitLoadCnt(3)
			a.DSStoreB128(vSmWrA, vPrefA0, 0)
			a.SWaitLoadCnt(2)
			a.DSStoreB128(vSmWrA, vPrefA1, 5120)
			a.SWaitLoadCnt(1)
			a.DSStoreB128(vSmWrA, vPrefB0, 10240)
			a.SWaitLoadCnt(0)
			a.DSStoreB128(vSmWrA, 80, 15360)
			a.SBarrierSignal()

			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(64, 3, 7, 6, 5, 4)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()
		} else {
			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			emitKS8WMMA(64, 0, 21, 20, 19, 18)
			a.SWaitDSCnt(0) // all 24 ds_loads completed during ks=0!
			a.SBarrierSignal()

			// Advance 64-bit SGPR bases
			a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
			a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
			a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
			a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))

			// ks=1 first 2 WMMAs, then issue 3 global loads into dead v[64:75]!
			a.VWmmaS8(0, 80, 76, 0)
			a.VWmmaS8(8, 80, 78, 8)
			if opts.UseClause {
				a.SClause(2)
			}
			a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
			// ks=1 remaining 6 WMMAs (issue 4th global load early into dead v[80:83]!)
			a.VWmmaS8(16, 82, 76, 16)
			a.VWmmaS8(24, 82, 78, 24)
			a.VWmmaS8(32, 84, 76, 32)
			a.VWmmaS8(40, 84, 78, 40)
			a.GlobalLoadB128Ex(80, vWOff1, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
			a.VWmmaS8(48, 86, 76, 48)
			a.VWmmaS8(56, 86, 78, 56)

			emitKS8WMMANoWait(64, 2)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait() // 16 WMMAs hid barrier #1!

			a.SWaitLoadCnt(3)
			a.DSStoreB128(vSmWrA, vPrefA0, 0)
			a.SWaitLoadCnt(2)
			a.DSStoreB128(vSmWrA, vPrefA1, 5120)
			a.SWaitLoadCnt(1)
			a.DSStoreB128(vSmWrA, vPrefB0, 10240)
			a.SWaitLoadCnt(0)
			a.DSStoreB128(vSmWrA, 80, 15360)

			if opts.UseSetPrio {
				a.SSetPrio(1)
			}
			// ks=3 first 4 WMMAs hide ds_store_b128 completion, remaining 4 hide barrier #2!
			a.VWmmaS8(0, 104, 100, 0)
			a.VWmmaS8(8, 104, 102, 8)
			a.VWmmaS8(16, 106, 100, 16)
			a.VWmmaS8(24, 106, 102, 24)
			a.SWaitDSCnt(0)
			a.SBarrierSignal()
			a.VWmmaS8(32, 108, 100, 32)
			a.VWmmaS8(40, 108, 102, 40)
			a.VWmmaS8(48, 110, 100, 48)
			a.VWmmaS8(56, 110, 102, 56)
			if opts.UseSetPrio {
				a.SSetPrio(0)
			}
			a.SBarrierWait()
		}

	default:
		// SchedBasic: Advance 64-bit SGPR bases by 64 bytes
		a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
		a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
		a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
		a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))

		if opts.UseClause {
			a.SClause(3)
		}
		a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, opts.LoadHintX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, opts.LoadHintW, rdna4.ScopeCU)

		emit32WMMA()

		a.SBarrier()
		a.SWaitLoadCnt(0)
		if opts.UseClause {
			a.SClause(3)
		}
		a.DSStoreB128(vSmWrA, vPrefA0, 0)
		a.DSStoreB128(vSmWrA, vPrefA1, 5120)
		a.DSStoreB128(vSmWrA, vPrefB0, 10240)
		a.DSStoreB128(vSmWrA, vPrefB1, 15360)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.SAddCoU32(sKNext, sKNext, rdna4.SImm(64))
	a.SCmpLtU32(sKNext, sK)
	a.SCBranchSCC1("k_loop")

	a.Label("k_loop_done")
	// Final K tile WMMA
	switch opts.SchedMode {
	case SchedSplit144:
		emit24DSLoad(80)
		emitKS8WMMA(80, 0, 21, 20, 19, 18)
		a.SWaitDSCnt(0)
		a.SBarrierSignal()
		emitKS8WMMANoWait(80, 1)
		emitKS8WMMANoWait(80, 2)
		emitKS8WMMANoWait(80, 3)
		a.SBarrierWait()
	case SchedSplit120:
		emit24DSLoad(64)
		emitKS8WMMA(64, 0, 21, 20, 19, 18)
		a.SWaitDSCnt(0)
		a.SBarrierSignal()
		emitKS8WMMANoWait(64, 1)
		emitKS8WMMANoWait(64, 2)
		emitKS8WMMANoWait(64, 3)
		a.SBarrierWait()
	default:
		emit32WMMA()
		a.SBarrier() // ensure all waves done with smemA/smemB before epilogue reuses LDS!
	}

	if opts.SkipEpilog {
		a.SBranch("early_exit")
	}

	// =========================================================================
	// 5. Epilogue: Load 128 X scales * gScale -> LDS[0..511], 128 W scales -> LDS[512..1023]
	// =========================================================================
	// Save full exec_lo (0xFFFFFFFF)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)

	// Threads 0..127 load xSc[tileMBase + lid] * gScale -> LDS[lid*4]
	a.SMovB32Lit(sTmp0, 128)
	a.VCmpGtU32(sTmp0, vLid) // vLid < 128
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xsc")
	a.VMinU32(vT0, sMMax, vLid)
	a.VAddNcU32(vT0, sTileM, vT0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // byte offset
	a.GlobalLoadB32(vT1, vT0, sXSLo, 0)
	a.SWaitLoadCnt(0)
	a.VMulF32(vT1, sScale, vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(2), vLid) // LDS byte off = lid*4
	a.DSStoreB32(vT2, vT1, 0)
	a.Label("skip_xsc")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Threads 128..255 load wSc[tileNBase + (lid-128)] -> LDS[512 + (lid-128)*4]
	a.VCmpGtU32(sTmp0, vLid) // vLid < 128 -> we want vLid >= 128: check (lid - 128) < 128!
	a.VAddNcU32Lit(vT0, 0xFFFFFF80, vLid) // vT0 = lid - 128
	a.VCmpGtU32(sTmp0, vT0)               // (lid - 128) < 128 (unsigned) -> true iff 128 <= lid < 256!
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_wsc")
	a.VMinU32(vT1, sNMax, vT0)
	a.VAddNcU32(vT1, sTileN, vT1)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
	a.GlobalLoadB32(vT2, vT1, sWSLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(vT3, rdna4.SImm(2), vT0)
	a.DSStoreB32(vT3, vT2, 512)
	a.Label("skip_wsc")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SWaitDSCnt(0)
	a.SBarrier()

	// Precompute per-lane subMInWG, subNInWG, rnLane, rmBase
	// vT0 = subID = lid >> 5
	// vT1 = subMInWG = (subID >> 2) << 6 (0 or 64)
	// vT2 = subNInWG = (subID & 3) << 5 (0, 32, 64, 96)
	// vT3 = rnLane = lid & 15 (0..15)
	// vT4 = rmBase = ((lid >> 4) & 1) << 3 (0 or 8)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(2), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)
	a.VAndB32(vT2, rdna4.SImm(3), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(5), vT2)
	a.VAndB32(vT3, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vT4, rdna4.SImm(4), vLid)
	a.VAndB32(vT4, rdna4.SImm(1), vT4)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)

	// Load wSc0 = LDS[512 + (subNInWG + rnLane)*4], wSc1 = LDS[512 + (subNInWG + 16 + rnLane)*4]
	a.VAddNcU32(vT5, rdna4.VReg(vT2), vT3)
	a.VLshlrevB32(vT5, rdna4.SImm(2), vT5)
	a.DSLoadB32(vWSc0, vT5, 512)
	a.DSLoadB32(vWSc1, vT5, 512+64)
	a.SWaitDSCnt(0)

	// Re-use vPrefA0..vPrefB1 (v[64:79]) as epilogue scratch!
	// Advance Y base to row tileMBase:
	//   F32: yTileBase = YAddr + uint64(tileMBase) * uint64(N) * 4
	//   FP16: yTileBase = YAddr + uint64(tileMBase) * uint64(N) * 2
	// Debug probe: if we're here, sTileM/sTileN passed early_exit!
	// Wait: check if s_load_b128 loaded M/N/K/GridM properly or if v_wmma / ds_load / global_load failed!
	// Temporarily check by inspecting whether GlobalStoreB32NT works on HostFine!
	if !opts.OutFP16 {
		// Fast 128-bit coalesced F32 NT store via dead LDS staging (512B/wave = full GDDR6 burst!)
		// Falls back to scalar global_store_b32 only on the right-edge boundary tile if (tileNBase + 128 > N)!
		// sTmp2 = N * 4 (row stride in bytes)
		a.SLshlB32(sTmp2, sN, rdna4.SImm(2))
		a.SMulI32(sTmp0, sTileM, sTmp2)
		a.SMulHiU32(sTmp1, sTileM, sTmp2)
		a.SAddCoU32(sYLo, sYLo, sTmp0)
		a.SAddCoCiU32(sYHi, sYHi, sTmp1)

		// Check if (tileNBase + 128) <= N (i.e. sNMax >= 127): if < 127, jump to scalar edge path!
		a.SMovB32Lit(sTmp0, 127)
		a.SCmpLtU32(sNMax, sTmp0)
		a.SCBranchSCC1("f32_edge_path")

		// === FAST PATH: Full-width 128 cols -> 16x128 F32 LDS stage -> 256-thread GlobalStoreB128NT! ===
		// Stage base per subM: subM==0 -> LDS 1024 (8192 B), subM==1 -> LDS 10240 (8192 B)
		a.VLshrrevB32(64, rdna4.SImm(7), vLid)
		a.VMulLoU32Lit(64, rdna4.VReg(64), 9216)
		a.VAddNcU32Lit(64, 1024, 64)

		a.VAddNcU32(65, rdna4.VReg(vT2), vT3)
		a.VLshlrevB32(65, rdna4.SImm(2), 65)
		a.VLshlrevB32(66, rdna4.SImm(9), vT4) // rmBase * 512
		a.VAddNcU32(66, rdna4.VReg(64), 66)
		a.VAddNcU32(66, rdna4.VReg(66), 65)

		a.VAddNcU32(68, rdna4.VReg(vT1), vT4)
		a.VLshlrevB32(69, rdna4.SImm(2), 68)

		// 256 threads flush 8 rows x 32 groups of 4 F32s (= 128 cols) per half-pass (2 passes = 16 rows):
		// stR8 = lid >> 5 (0..7), stC32 = lid & 31 (0..31)
		// ldsReadOff = stR8*512 + stC32*16
		// globColB   = (tileNBase + stC32*4) * 4 = tileNBase*4 + stC32*16
		a.VLshrrevB32(84, rdna4.SImm(5), vLid) // v84 = stR8 (0..7)
		a.VAndB32(85, rdna4.SImm(31), vLid)    // v85 = stC32 (0..31)
		a.VLshlrevB32(86, rdna4.SImm(9), 84)   // stR8 * 512
		a.VLshlrevB32(87, rdna4.SImm(4), 85)   // stC32 * 16
		a.VAddNcU32(86, rdna4.VReg(86), 87)    // v86 = ldsReadOff
		a.SLshlB32(sTmp0, sTileN, rdna4.SImm(2))
		a.VAddNcU32(88, sTmp0, 87)       // v88 = globColB

		for hm := uint32(0); hm < 4; hm++ {
			for e := uint32(0); e < 8; e++ {
				a.DSLoadB32(70+e, 69, uint16((hm*16+e)*4))
			}
			a.SWaitDSCnt(0)

			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wScReg := uint32(vWSc0)
				if hn == 1 {
					wScReg = vWSc1
				}
				for e := uint32(0); e < 8; e++ {
					a.VCvtF32I32(80, rdna4.VReg(ci*8+e))
					a.VMulF32(81, rdna4.VReg(70+e), wScReg)
					a.VMulF32(80, rdna4.VReg(80), 81)
					a.DSStoreB32(66, 80, uint16(e*512+hn*64))
				}
			}
			a.SWaitDSCnt(0)
			a.SBarrier()

			for half := uint32(0); half < 2; half++ {
				ldsOff := uint16(1024)
				if half == 1 {
					ldsOff = 10240
				}
				for rBlk := uint32(0); rBlk < 2; rBlk++ {
					rowBase := half*64 + hm*16 + rBlk*8
					a.VAddNcU32Lit(89, rowBase, 84) // localRow
					a.VAddNcU32(90, sTileM, 89)     // globRow
					a.VCmpGtU32(sM, 90)
					a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
					a.SCBranchExecZ(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))

					a.DSLoadB128(92, 86, ldsOff+uint16(rBlk*4096))
					a.SWaitDSCnt(0)
					a.VMulLoU32(91, rdna4.VReg(89), sTmp2)
					a.VAddNcU32(91, rdna4.VReg(91), 88)
					a.GlobalStoreB128NT(91, 92, sYLo, 0)

					a.Label(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))
					a.SMovB32(rdna4.RegExecLo, sSaveExec)
				}
			}
			if hm < 3 {
				a.SBarrier()
			}
		}
		a.SBranch("epilog_done")

		// === SCALAR EDGE PATH (only for right-boundary partial tile where tileNBase+128 > N) ===
		a.Label("f32_edge_path")
		// v64 = col0 = tileNBase + subNInWG + rnLane
		// v65 = col1 = col0 + 16
		// v66 = col0 * 4, v67 = col1 * 4
		a.VAddNcU32(64, rdna4.VReg(vT2), vT3)
		a.VAddNcU32(64, sTileN, 64)
		a.VAddNcU32(65, rdna4.SImm(16), 64)
		a.VLshlrevB32(66, rdna4.SImm(2), 64)
		a.VLshlrevB32(67, rdna4.SImm(2), 65)

		// v68 = localRowBase = subMInWG + rmBase (0, 8, 64, 72)
		a.VAddNcU32(68, rdna4.VReg(vT1), vT4)
		// v69 = ldsXScBase = localRowBase * 4
		a.VLshlrevB32(69, rdna4.SImm(2), 68)

		for hm := uint32(0); hm < 4; hm++ {
			// Load 8 xSc values into v[70:77]
			for e := uint32(0); e < 8; e++ {
				a.DSLoadB32(70+e, 69, uint16((hm*16+e)*4))
			}
			a.SWaitDSCnt(0)

			// For hn=0..1, e=0..7: compute float(C) * (xSc * wSc), store if row < M && col < N
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wScReg := uint32(vWSc0)
				colReg := uint32(64)
				colBReg := uint32(66)
				if hn == 1 {
					wScReg = vWSc1
					colReg = 65
					colBReg = 67
				}
				// Mask lanes with col < N
				a.VCmpGtU32(sN, colReg)
				a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("skip_col_%d_%d", hm, hn))

				for e := uint32(0); e < 8; e++ {
					// v78 = localRow = localRowBase + hm*16 + e
					a.VAddNcU32(78, rdna4.SImm(hm*16+e), 68)
					// Compute globRow = tileMBase + localRow -> compare < sM
					a.VAddNcU32(79, sTileM, 78)
					a.VCmpGtU32(sM, 79)
					a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
					a.SCBranchExecZ(fmt.Sprintf("skip_row_%d_%d_%d", hm, hn, e))

					// val = float(v[ci*8 + e]) * (xSc[e] * wSc)
					a.VCvtF32I32(80, rdna4.VReg(ci*8+e))
					a.VMulF32(81, rdna4.VReg(70+e), wScReg)
					a.VMulF32(80, rdna4.VReg(80), 81)
					// byteOff = localRow * (N*4) + col*4
					a.VMulLoU32(82, rdna4.VReg(78), sTmp2)
					a.VAddNcU32(82, rdna4.VReg(82), colBReg)
					a.GlobalStoreB32NT(82, 80, sYLo, 0)

					a.Label(fmt.Sprintf("skip_row_%d_%d_%d", hm, hn, e))
					a.SMovB32(rdna4.RegExecLo, sTmp0)
				}
				a.Label(fmt.Sprintf("skip_col_%d_%d", hm, hn))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		a.Label("epilog_done")
	} else {
		// Packed FP16 output (Flags=4) via dead LDS staging (smemA[1024..] for subM=0, smemB[0..] for subM=1)
		// Matches kernels_prefill_gemm_s8.go: 16x128 F32 staging -> 256B-coalesced 128-bit GlobalStoreB128NT!
		// sTmp2 = N * 2 (FP16 row stride in bytes)
		a.SLshlB32(sTmp2, sN, rdna4.SImm(1))
		a.SMulI32(sTmp0, sTileM, sTmp2)
		a.SMulHiU32(sTmp1, sTileM, sTmp2)
		a.SAddCoU32(sYLo, sYLo, sTmp0)
		a.SAddCoCiU32(sYHi, sYHi, sTmp1)

		// Stage base per subM: subM==0 -> LDS offset 1024 (size 8192 B: 1024..9215), subM==1 -> LDS offset 10240 (10240..18431)
		// v64 = stageBase = (subM == 0) ? 1024 : 10240
		a.VLshrrevB32(64, rdna4.SImm(7), vLid) // 0 for subM=0 (lid<128), 1 for subM=1 (lid>=128)
		a.VMulLoU32Lit(64, rdna4.VReg(64), 9216)
		a.VAddNcU32Lit(64, 1024, 64)

		// v65 = stageWriteColB = (subNInWG + rnLane) * 4
		a.VAddNcU32(65, rdna4.VReg(vT2), vT3)
		a.VLshlrevB32(65, rdna4.SImm(2), 65)
		// v66 = stageWriteBase = stageBase + rmBase * 512 + stageWriteColB
		a.VLshlrevB32(66, rdna4.SImm(9), vT4) // rmBase * 512 (0 or 4096)
		a.VAddNcU32(66, rdna4.VReg(64), 66)
		a.VAddNcU32(66, rdna4.VReg(66), 65)

		// v68 = localRowBase = subMInWG + rmBase, v69 = localRowBase * 4
		a.VAddNcU32(68, rdna4.VReg(vT1), vT4)
		a.VLshlrevB32(69, rdna4.SImm(2), 68)

		// Coalesced FP16 store coords for all 256 threads:
		// 16 rows x 16 groups of 8 FP16s (= 128 cols): stR16 = lid >> 4 (0..15), stC16 = lid & 15 (0..15)
		// Each thread reads 8 F32s (2x DSLoadB128) from LDS[stage + stR16*512 + stC16*32], packs into 4x u32 (8 FP16s), stores GlobalStoreB128NT!
		a.VLshrrevB32(84, rdna4.SImm(4), vLid) // v84 = stR16 (0..15)
		a.VAndB32(85, rdna4.SImm(15), vLid)    // v85 = stC16 (0..15)
		a.VLshlrevB32(86, rdna4.SImm(9), 84)   // stR16 * 512
		a.VLshlrevB32(87, rdna4.SImm(5), 85)   // stC16 * 32
		a.VAddNcU32(86, rdna4.VReg(86), 87)    // v86 = stR16*512 + stC16*32 (LDS read offset within 8KB stage)
		// Global col byte offset = (tileNBase + stC16*8) * 2 = tileNBase*2 + stC16*16
		a.VLshlrevB32(87, rdna4.SImm(3), 85)   // stC16 * 8 (elem col)
		a.VAddNcU32(87, sTileN, 87)      // v87 = globCol8
		a.VLshlrevB32(88, rdna4.SImm(1), 87)   // v88 = globCol8 * 2 (byte offset)

		for hm := uint32(0); hm < 4; hm++ {
			for e := uint32(0); e < 8; e++ {
				a.DSLoadB32(70+e, 69, uint16((hm*16+e)*4))
			}
			a.SWaitDSCnt(0)

			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wScReg := uint32(vWSc0)
				if hn == 1 {
					wScReg = vWSc1
				}
				for e := uint32(0); e < 8; e++ {
					a.VCvtF32I32(80, rdna4.VReg(ci*8+e))
					a.VMulF32(81, rdna4.VReg(70+e), wScReg)
					a.VMulF32(80, rdna4.VReg(80), 81)
					a.DSStoreB32(66, 80, uint16(e*512+hn*64))
				}
			}
			a.SWaitDSCnt(0)
			a.SBarrier()

			// Flush both halves (half=0 -> subM=0 @ LDS 1024, half=1 -> subM=1 @ LDS 10240)
			for half := uint32(0); half < 2; half++ {
				ldsOff := uint16(1024)
				if half == 1 {
					ldsOff = 10240
				}
				// Check globCol8 < N AND tileMBase + half*64 + hm*16 + stR16 < M
				a.VAddNcU32Lit(89, half*64+hm*16, 84) // localRow
				a.VAddNcU32(90, sTileM, 89)              // globRow
				a.VCmpGtU32(sN, 87)                      // globCol8 < N
				a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
				a.VCmpGtU32(sM, 90)                      // globRow < M
				a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("skip_f16_%d_%d", hm, half))

				a.DSLoadB128(92, 86, ldsOff)
				a.DSLoadB128(72, 86, ldsOff+16)
				a.SWaitDSCnt(0)
				a.VCvtPkRtzF16F32(80, rdna4.VReg(92), 93)
				a.VCvtPkRtzF16F32(81, rdna4.VReg(94), 95)
				a.VCvtPkRtzF16F32(82, rdna4.VReg(72), 73)
				a.VCvtPkRtzF16F32(83, rdna4.VReg(74), 75)
				a.VMulLoU32(91, rdna4.VReg(89), sTmp2)
				a.VAddNcU32(91, rdna4.VReg(91), 88)
				a.GlobalStoreB128NT(91, 80, sYLo, 0)

				a.Label(fmt.Sprintf("skip_f16_%d_%d", hm, half))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
			if hm < 3 {
				a.SBarrier()
			}
		}
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		return rdna4.KernelSpec{}, err
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   opts.VGPRCount,
		SGPRCount:   48,
		LDSBytes:    20480,
		KernargSize: 64,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: opts.WGPModeZero,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1}, // XAddr
			{Offset: 0x08, Size: 8, Kind: 1}, // WAddr
			{Offset: 0x10, Size: 8, Kind: 1}, // YAddr
			{Offset: 0x18, Size: 8, Kind: 1}, // XScaleAddr
			{Offset: 0x20, Size: 8, Kind: 1}, // WScaleAddr
			{Offset: 0x28, Size: 4, Kind: 2}, // M
			{Offset: 0x2C, Size: 4, Kind: 2}, // N
			{Offset: 0x30, Size: 4, Kind: 2}, // K
			{Offset: 0x34, Size: 4, Kind: 3}, // Scale
			{Offset: 0x38, Size: 4, Kind: 2}, // GridN
			{Offset: 0x3C, Size: 4, Kind: 2}, // GridM
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		return rdna4.KernelSpec{}, err
	}
	return spec, nil
}
