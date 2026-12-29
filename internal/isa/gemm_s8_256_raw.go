package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGemmS8ProdSpec emits our hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 128x128 S8 WMMA GEMM kernel with 100% PrefillGemmPushConst ABI & Flags parity:
//   - per256 == false: per-row scale (120 VGPRs -> W/SM=12, 3 WGs/CU in CU/WGP mode)
//   - per256 == true:  per-256-block scale (176 VGPRs -> W/SM=8, 2 WGs/CU in WGP mode)
//   - Grid = (ceil(N/128), ceil(M/128), 1), localX = 256 (8 Wave32s, 4M x 2N tiles/wave)
//   - Flags: bit0 = Y += out (F32 accum), bit1 = SiLU(out * 0.25), bit2 = packed FP16 out
//   - 8-wide M-group L2 cache tile swizzle (division-free bijection on full groups)
//   - Ping/pong double-buffered LDS reads overlapping 4x GlobalLoadB128 prefetches
//   - 128-bit coalesced LDS-staged epilogue stores for both F32 (normal/accum) and FP16
func BuildGemmS8ProdSpec(per256 bool) rdna4.KernelSpec {
	return buildGemmS8ProdSpecTH(per256, rdna4.THDefault, rdna4.THDefault)
}

func buildGemmS8ProdSpecTH(per256 bool, thX, thW uint32) rdna4.KernelSpec {
	name := "GemmS8_128x128_Row"
	if per256 {
		name = "GemmS8_128x128_256"
	}

	// SGPR map (48 SGPRs total):
	//   s[0:1]   : kernarg_segment_ptr (ABI)
	//   s2       : wgIdX
	//   s3       : wgIdY
	//   s[4:5]   : XAddr -> xTileBase (+64/step)
	//   s[6:7]   : WAddr -> wTileBase (+64/step)
	//   s[8:9]   : YAddr -> yTileBase
	//   s[10:11] : XScaleAddr (+4 per 256-K block when per256)
	//   s[12:13] : WScaleAddr (+4 per 256-K block when per256)
	//   s14      : M
	//   s15      : N
	//   s16      : K
	//   s17      : Scale (f32)
	//   s18      : Flags (u32)
	//   s19      : _pad -> nBlk (K >> 8)
	//   s20      : tileMBase
	//   s21      : tileNBase
	//   s22      : mMaxInTile = M - tileMBase - 1
	//   s23      : nMaxInTile = N - tileNBase - 1
	//   s24      : kLoop counter (kNext)
	//   s25      : gridN
	//   s26      : gridM
	//   s27..31  : temporaries & saved exec_lo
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
		sFlags       = 18
		sNBlk        = 19
		sTileM       = 20
		sTileN       = 21
		sMMax        = 22
		sNMax        = 23
		sKNext       = 24
		sGridN       = 25
		sGridM       = 26
		sTmp0        = 27
		sTmp1        = 28
		sTmp2        = 29
		sSaveExec    = 30
		sSaveExec2   = 31
		sSaveExec3   = 32
	)

	// VGPR layout:
	//   per256 == false (120 VGPRs):
	//     v[0:63]   : S32 WMMA accumulators vC[0..7]
	//     v[64:79]  : Global prefetch vPrefA0(64), vPrefA1(68), vPrefB0(72), vPrefB1(76)
	//     v[80:95]  : Ping/pong LDS WMMA operands (ping=80..87, pong=88..95)
	//     v[96:103] : Loop invariants (vLid, vSmWrA, vSmRdA, vSmRdB, vXOff0, vXOff1, vWOff0, vWOff1)
	//     v[104:119]: Setup & epilogue scratch (16 VGPRs)
	//
	//   per256 == true (176 VGPRs):
	//     v[0:63]   : S32 WMMA accumulators vC[0..7] (zeroed every 256-K block)
	//     v[64:127] : F32 block-scaled accumulators accF[0..7]
	//     v[128:143]: Global prefetch vPrefA0(128), vPrefA1(132), vPrefB0(136), vPrefB1(140)
	//     v[144:159]: Ping/pong LDS WMMA operands (ping=144..151, pong=152..159)
	//     v[160:169]: Loop invariants (vLid, vSmWrA, vSmRdA, vSmRdB, vXOff0, vXOff1, vWOff0, vWOff1, vScOff, vScTmp)
	//     v[170:175]: Setup & block-scale scratch (vWSc0, vWSc1, vXScBase, vT0..vT2)
	var (
		vPrefA0, vPrefA1, vPrefB0, vPrefB1 uint32
		vPing, vPong                       uint32
		vLid, vSmWrA, vSmRdA, vSmRdB       uint32
		vXOff0, vXOff1, vWOff0, vWOff1     uint32
		vScOff, vScTmp                     uint32
		vT0, vT1, vT2, vT3, vT4, vT5       uint32
		vWSc0, vWSc1                       uint32
		vWScOff, vXScOff                   uint32
		vgprCount                          uint32
	)
	if !per256 {
		vPrefA0, vPrefA1, vPrefB0, vPrefB1 = 64, 68, 72, 76
		vPing, vPong = 80, 88
		vLid, vSmWrA, vSmRdA, vSmRdB = 96, 97, 98, 99
		vXOff0, vXOff1, vWOff0, vWOff1 = 100, 101, 102, 103
		vT0, vT1, vT2, vT3, vT4, vT5 = 104, 105, 106, 107, 108, 109
		vWSc0, vWSc1 = 110, 111
		vgprCount = 120
	} else {
		vPrefA0, vPrefA1, vPrefB0, vPrefB1 = 128, 132, 136, 140
		vPing, vPong = 144, 152
		vLid, vSmWrA, vSmRdA, vSmRdB = 160, 161, 162, 163
		vXOff0, vXOff1, vWOff0, vWOff1 = 164, 165, 166, 167
		vScOff, vScTmp = 168, 169
		vT0, vT1, vT2, vT3, vT4, vT5 = 144, 145, 146, 147, 148, 149 // safe outside WMMA
		vWSc0, vWSc1 = 170, 171
		vWScOff, vXScOff = 172, 173
		vgprCount = 176
	}

	// LDS map (21,504 B total):
	//   [0 .. 10239]     : smemA (128 rows x 80 B; padded +16B/row to avoid bank conflicts)
	//   [10240 .. 20479] : smemB (128 rows x 80 B)
	//   [20480 .. 20991] : smemXSc (128 f32 = 512 B)
	//   [20992 .. 21503] : smemWSc (128 f32 = 512 B)
	const (
		ldsA0  uint16 = 0
		ldsA1  uint16 = 5120
		ldsB0  uint16 = 10240
		ldsB1  uint16 = 15360
		ldsXSc uint16 = 20480
		ldsWSc uint16 = 20992
	)

	a := rdna4.NewAsm()

	// 1. Save threadIdx.x (v0 -> vLid), wgIdX/Y, & load all 64 B of PrefillGemmPushConst
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.SMovB32(3, rdna4.RegTTmp7) // wgIdY
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WAddr
	a.SLoadB128(sYLo, 0, 0x10)   // YAddr, XScaleAddr
	a.SLoadB128(sWSLo, 0, 0x20)  // WScaleAddr, M, N
	a.SLoadB128(sK, 0, 0x30)     // K, Scale, Flags, _pad
	a.SWaitKMCnt(0)

	// Early exit if M == 0 || N == 0 || K == 0
	a.SCmpEqU32(sK, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sM, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sN, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// GridN = (N + 127) >> 7, GridM = (M + 127) >> 7, nBlk = K >> 8
	a.SAddCoU32Lit(sGridN, sN, 127)
	a.SLshrB32(sGridN, sGridN, rdna4.SImm(7))
	a.SAddCoU32Lit(sGridM, sM, 127)
	a.SLshrB32(sGridM, sGridM, rdna4.SImm(7))
	a.SLshrB32(sNBlk, sK, rdna4.SImm(8))

	// 2. Division-free 8-wide M-group L2 cache tile swizzle on standard Grid(gridN, gridM, 1):
	//    firstM = wgIdY & ~7; if firstM + 8 <= gridM:
	//      inGrp = (wgIdY & 7) * gridN + wgIdX
	//      wgM = firstM + (inGrp & 7), wgN = inGrp >> 3
	//    else (tail < 8 rows): wgM = wgIdY, wgN = wgIdX
	a.SAndB32Lit(sTmp0, 3, 0xFFFFFFF8) // firstM = wgIdY & ~7
	a.SAddCoU32(sTmp1, sTmp0, rdna4.SImm(8))
	a.SCmpLeU32(sTmp1, sGridM)
	a.SCBranchSCC0("swiz_tail")
	a.SAndB32(sTmp1, 3, rdna4.SImm(7))     // wgIdY & 7
	a.SMulI32(sTmp1, sTmp1, sGridN)        // (wgIdY & 7) * gridN
	a.SAddCoU32(sTmp1, sTmp1, 2)           // inGrp
	a.SAndB32(sTmp2, sTmp1, rdna4.SImm(7)) // inGrp & 7
	a.SAddCoU32(sTileM, sTmp0, sTmp2)      // wgM
	a.SLshrB32(sTileN, sTmp1, rdna4.SImm(3)) // wgN
	a.SBranch("swiz_done")
	a.Label("swiz_tail")
	a.SMovB32(sTileM, 3)
	a.SMovB32(sTileN, 2)
	a.Label("swiz_done")

	a.SCmpGeU32(sTileM, sGridM)
	a.SCBranchSCC1("early_exit")
	a.SCmpGeU32(sTileN, sGridN)
	a.SCBranchSCC1("early_exit")

	// tileMBase = wgM << 7, tileNBase = wgN << 7
	a.SLshlB32(sTileM, sTileM, rdna4.SImm(7))
	a.SLshlB32(sTileN, sTileN, rdna4.SImm(7))

	// mMaxInTile = M - tileMBase - 1, nMaxInTile = N - tileNBase - 1
	a.SSubCoU32(sMMax, sM, sTileM)
	a.SSubCoU32(sMMax, sMMax, rdna4.SImm(1))
	a.SSubCoU32(sNMax, sN, sTileN)
	a.SSubCoU32(sNMax, sNMax, rdna4.SImm(1))

	// Advance 64-bit SGPR tile bases: xBase += tileMBase * K, wBase += tileNBase * K
	a.SMulI32(sTmp0, sTileM, sK)
	a.SMulHiU32(sTmp1, sTileM, sK)
	a.SAddCoU32(sXLo, sXLo, sTmp0)
	a.SAddCoCiU32(sXHi, sXHi, sTmp1)

	a.SMulI32(sTmp0, sTileN, sK)
	a.SMulHiU32(sTmp1, sTileN, sK)
	a.SAddCoU32(sWLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWHi, sWHi, sTmp1)

	// 3. Precompute global load VGPR offsets & LDS write/read offsets
	// ldRow0 = lid >> 2 (0..63), ldColB = (lid & 3) << 4 (0, 16, 32, 48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)

	// smWriteA = ldRow0 * 80 + ldColB
	a.VMadU32U24Lit(vSmWrA, rdna4.VReg(vT0), 80, rdna4.VReg(vT1))

	// xOff0, xOff1, wOff0, wOff1 (clamped to valid rows)
	a.VMinU32(vT2, sMMax, vT0)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vXOff0, rdna4.VReg(vXOff0), vT1)

	a.VAddNcU32(vT3, rdna4.SImm(64), vT0)
	a.VMinU32(vT2, sMMax, vT3)
	a.VMulLoU32(vXOff1, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vXOff1, rdna4.VReg(vXOff1), vT1)

	a.VMinU32(vT2, sNMax, vT0)
	a.VMulLoU32(vWOff0, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vT1)

	a.VMinU32(vT2, sNMax, vT3)
	a.VMulLoU32(vWOff1, rdna4.VReg(vT2), sK)
	a.VAddNcU32(vWOff1, rdna4.VReg(vWOff1), vT1)

	// Issue PROLOGUE global loads (k=0) right now to hide latency behind setup & accumulator zeroing!
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, thW, rdna4.ScopeCU)

	// Precompute smReadA & smReadB while prologue loads are in flight
	// subID = lid >> 5 (0..7), subM = subID >> 2 (0..1), subN = subID & 3 (0..3)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(2), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1) // subM * 64
	a.VAndB32(vT2, rdna4.SImm(3), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(5), vT2) // subN * 32
	a.VAndB32(vT3, rdna4.SImm(15), vLid)   // laneRow (0..15)
	a.VLshrrevB32(vT4, rdna4.SImm(4), vLid)
	a.VAndB32(vT4, rdna4.SImm(1), vT4)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT4) // laneK8 (0 or 8)

	// smReadA = (subM*64 + laneRow) * 80 + laneK8
	a.VAddNcU32(vT5, rdna4.VReg(vT1), vT3)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT5), 80, rdna4.VReg(vT4))

	// smReadB = 10240 + (subN*32 + laneRow) * 80 + laneK8
	a.VAddNcU32(vT5, rdna4.VReg(vT2), vT3)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT5), 80, rdna4.VReg(vT4))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB0), vSmRdB)

	// For per256: precompute per-lane scale LDS offsets (vWScOff, vXScOff) & global scale byte offset vScOff:
	//   vWScOff = (subN*32 + laneRow) * 4
	//   vXScOff = (subM*64 + laneK8) * 4   (note: laneK8 == rmBase == 0 or 8!)
	//   lid < 128 : (min(tileMBase + lid, M-1) * nBlk) * 4
	//   lid >= 128: (min(tileNBase + (lid - 128), N-1) * nBlk) * 4
	if per256 {
		a.VLshlrevB32(vWScOff, rdna4.SImm(2), vT5)
		a.VAddNcU32(vXScOff, rdna4.VReg(vT1), vT4)
		a.VLshlrevB32(vXScOff, rdna4.SImm(2), vXScOff)

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(sTmp0, 128)
		a.VCmpGtU32(sTmp0, vLid) // vcc = (lid < 128)
		// Compute both clamped indices & select via v_cndmask
		a.VMinU32(vT0, sMMax, vLid)
		a.VAddNcU32(vT0, sTileM, vT0) // mg
		a.VAddNcU32Lit(vT1, 0xFFFFFF80, vLid) // lid - 128
		a.VMinU32(vT1, sNMax, vT1)
		a.VAddNcU32(vT1, sTileN, vT1) // ng
		a.VCndMaskB32(vScOff, rdna4.VReg(vT1), vT0) // vcc=1 (lid<128) -> mg, else ng
		a.VMulLoU32(vScOff, rdna4.VReg(vScOff), sNBlk)
		a.VLshlrevB32(vScOff, rdna4.SImm(2), vScOff)
		// Zero F32 accumulators accF v[64:127]
		for r := uint32(64); r < 128; r++ {
			a.VMovB32(r, rdna4.SImm(0))
		}
	}

	// Zero S32 accumulators vC v[0:63]
	for r := uint32(0); r < 64; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// Commit k=0 tile into LDS
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrA, vPrefA0, ldsA0)
	a.DSStoreB128(vSmWrA, vPrefA1, ldsA1)
	a.DSStoreB128(vSmWrA, vPrefB0, ldsB0)
	a.DSStoreB128(vSmWrA, vPrefB1, ldsB1)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Helper: double-buffered ping/pong LDS prefetch + 32 S8 WMMAs (ks=0..3, 4M x 2N tiles)
	// Uses split barrier (s_barrier_signal before final 4 WMMAs, s_barrier_wait after) so
	// waves overlap the last 4 WMMAs with cross-wave barrier synchronization!
	emit32WMMA := func() {
		a.SClause(3)
		a.DSLoadB64(vPing+0, vSmRdB, 0)
		a.DSLoadB64(vPing+2, vSmRdB, 1280)
		a.DSLoadB64(vPing+4, vSmRdA, 0)
		a.DSLoadB64(vPing+6, vSmRdA, 1280)

		for ks := uint16(0); ks < 4; ks++ {
			curB0, nxtB0 := vPing, vPong
			if ks&1 == 1 {
				curB0, nxtB0 = vPong, vPing
			}
			curB1, curA0, curA1 := curB0+2, curB0+4, curB0+6
			nxtB1, nxtA0, nxtA1 := nxtB0+2, nxtB0+4, nxtB0+6
			kOff := ks * 16

			a.SWaitDSCnt(1)
			a.VWmmaS8(0, curA0, curB0, 0)
			a.VWmmaS8(8, curA0, curB1, 8)

			if ks < 3 {
				a.DSLoadB64(curA0, vSmRdA, 2560+kOff) // a2
				a.SWaitDSCnt(1)
				a.VWmmaS8(16, curA1, curB0, 16)
				a.VWmmaS8(24, curA1, curB1, 24)

				nOff := (ks + 1) * 16
				a.SClause(2)
				a.DSLoadB64(curA1, vSmRdA, 3840+kOff) // a3
				a.DSLoadB64(nxtB0, vSmRdB, nOff)
				a.DSLoadB64(nxtB1, vSmRdB, 1280+nOff)
				a.SWaitDSCnt(3)
				a.VWmmaS8(32, curA0, curB0, 32)
				a.VWmmaS8(40, curA0, curB1, 40)

				a.SClause(1)
				a.DSLoadB64(nxtA0, vSmRdA, nOff)
				a.DSLoadB64(nxtA1, vSmRdA, 1280+nOff)
				a.SWaitDSCnt(4)
				a.VWmmaS8(48, curA1, curB0, 48)
				a.VWmmaS8(56, curA1, curB1, 56)
			} else {
				// Last ks=3: issue a2 & a3 early, then wait for all LDS reads to finish,
				// signal barrier BEFORE the last 4 WMMAs, and wait barrier AFTER them!
				a.DSLoadB64(curA0, vSmRdA, 2560+kOff) // a2
				a.SWaitDSCnt(1)
				a.VWmmaS8(16, curA1, curB0, 16)
				a.VWmmaS8(24, curA1, curB1, 24)

				a.DSLoadB64(curA1, vSmRdA, 3840+kOff) // a3
				a.SWaitDSCnt(1)
				a.VWmmaS8(32, curA0, curB0, 32)
				a.VWmmaS8(40, curA0, curB1, 40)
				a.SWaitDSCnt(0)
				a.SBarrierSignal()
				a.VWmmaS8(48, curA1, curB0, 48)
				a.VWmmaS8(56, curA1, curB1, 56)
				a.SBarrierWait()
			}
		}
	}

	emitAdvanceAndPrefetch := func() {
		a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
		a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
		a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
		a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, thX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, thX, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, thW, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, thW, rdna4.ScopeCU)
	}

	emitCommitLDS := func() {
		a.SClause(3)
		a.DSStoreB128(vSmWrA, vPrefA0, ldsA0)
		a.DSStoreB128(vSmWrA, vPrefA1, ldsA1)
		a.DSStoreB128(vSmWrA, vPrefB0, ldsB0)
		a.DSStoreB128(vSmWrA, vPrefB1, ldsB1)
	}

	// =========================================================================
	// 4. Main K-Loop
	// =========================================================================
	if !per256 {
		// Per-row mode: software-pipelined 64-K loop
		a.SMovB32(sKNext, rdna4.SImm(64))
		a.SCmpGeU32(sKNext, sK)
		a.SCBranchSCC1("row_k_done")

		a.Label("row_k_loop")
		emitAdvanceAndPrefetch()
		emit32WMMA()
		a.SWaitLoadCnt(0)
		emitCommitLDS()
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.SAddCoU32(sKNext, sKNext, rdna4.SImm(64))
		a.SCmpLtU32(sKNext, sK)
		a.SCBranchSCC1("row_k_loop")

		a.Label("row_k_done")
		emit32WMMA()

		// Load per-row scales into LDS[ldsXSc] (xSc*gScale) and LDS[ldsWSc] (wSc)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(sTmp0, 128)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("row_skip_xsc")
		a.VMinU32(vT0, sMMax, vLid)
		a.VAddNcU32(vT0, sTileM, vT0)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.GlobalLoadB32(vT1, vT0, sXSLo, 0)
		a.SWaitLoadCnt(0)
		a.VMulF32(vT1, sScale, vT1)
		a.VLshlrevB32(vT2, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT2, vT1, ldsXSc)
		a.Label("row_skip_xsc")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.VAddNcU32Lit(vT0, 0xFFFFFF80, vLid)
		a.VCmpGtU32(sTmp0, vT0)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("row_skip_wsc")
		a.VMinU32(vT1, sNMax, vT0)
		a.VAddNcU32(vT1, sTileN, vT1)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.GlobalLoadB32(vT2, vT1, sWSLo, 0)
		a.SWaitLoadCnt(0)
		a.VLshlrevB32(vT3, rdna4.SImm(2), vT0)
		a.DSStoreB32(vT3, vT2, ldsWSc)
		a.Label("row_skip_wsc")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SWaitDSCnt(0)
		a.SBarrier()

		// Convert vC[0:63] (S32) -> scaled F32 in-place in v[0:63] so epilogue is 100% shared!
		// Recompute per-lane subMInWG(vT1), subNInWG(vT2), rnLane(vT3), rmBase(vT4)
		a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
		a.VLshrrevB32(vT1, rdna4.SImm(2), vT0)
		a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)
		a.VAndB32(vT2, rdna4.SImm(3), vT0)
		a.VLshlrevB32(vT2, rdna4.SImm(5), vT2)
		a.VAndB32(vT3, rdna4.SImm(15), vLid)
		a.VLshrrevB32(vT4, rdna4.SImm(4), vLid)
		a.VAndB32(vT4, rdna4.SImm(1), vT4)
		a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)

		a.VAddNcU32(vT5, rdna4.VReg(vT2), vT3)
		a.VLshlrevB32(vT5, rdna4.SImm(2), vT5)
		a.DSLoadB32(vWSc0, vT5, ldsWSc)
		a.DSLoadB32(vWSc1, vT5, ldsWSc+64)
		a.VAddNcU32(vT0, rdna4.VReg(vT1), vT4)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // xSc byte offset
		a.SWaitDSCnt(0)

		for hm := uint32(0); hm < 4; hm++ {
			for e := uint32(0); e < 8; e++ {
				a.DSLoadB32(vPrefA0+e, vT0, ldsXSc+uint16((hm*16+e)*4))
			}
			a.SWaitDSCnt(0)
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wScReg := vWSc0
				if hn == 1 {
					wScReg = vWSc1
				}
				for e := uint32(0); e < 8; e++ {
					a.VCvtF32I32(ci*8+e, rdna4.VReg(ci*8+e))
					a.VMulF32(vPrefB0, rdna4.VReg(vPrefA0+e), wScReg)
					a.VMulF32(ci*8+e, rdna4.VReg(ci*8+e), vPrefB0)
				}
			}
		}
	} else {
		// Per-256-block mode: outer loop over 256-K blocks (sKNext = 0, 256, ..., K-256)
		// On entry to each block, its ki=0 tile is ALREADY in LDS[0..20479] and v[0:63] == 0!
		a.SMovB32(sKNext, rdna4.SImm(0))

		a.Label("blk_loop")
		// Inner steps ki = 0, 1, 2: prefetch ki+1 -> 32 WMMA (incl. split barrier) -> commit ki+1 -> barrier
		for ki := 0; ki < 3; ki++ {
			emitAdvanceAndPrefetch()
			emit32WMMA()
			a.SWaitLoadCnt(0)
			emitCommitLDS()
			a.SWaitDSCnt(0)
			a.SBarrier()
		}

		// Inner step ki = 3 (last 64-K of this 256-K block):
		// 1. Issue global load for this block's xSc/wSc (1 dword/thread) BEFORE ki=3 WMMAs!
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(sTmp0, 128)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("blk_skip_xsc_ld")
		a.GlobalLoadB32(vScTmp, vScOff, sXSLo, 0)
		a.Label("blk_skip_xsc_ld")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.VAddNcU32Lit(vT0, 0xFFFFFF80, vLid)
		a.VCmpGtU32(sTmp0, vT0)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("blk_skip_wsc_ld")
		a.GlobalLoadB32(vScTmp, vScOff, sWSLo, 0)
		a.Label("blk_skip_wsc_ld")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Advance scale SGPR pointers by 4 bytes for the next 256-K block
		a.SAddCoU32(sXSLo, sXSLo, rdna4.SImm(4))
		a.SAddCoCiU32(sXSHi, sXSHi, rdna4.SImm(0))
		a.SAddCoU32(sWSLo, sWSLo, rdna4.SImm(4))
		a.SAddCoCiU32(sWSHi, sWSHi, rdna4.SImm(0))

		// 2. If there is a next 256-K block (sKNext + 256 < K), also prefetch its ki=0 tile now!
		a.SAddCoU32Lit(sKNext, sKNext, 256)
		a.SCmpLtU32(sKNext, sK)
		a.SCBranchSCC0("blk_no_next_pref")
		emitAdvanceAndPrefetch()
		a.Label("blk_no_next_pref")

		// 3. Execute ki=3's 32 WMMAs (incl. split barrier; hides scale loads AND next block's 4x GlobalLoadB128!)
		emit32WMMA()

		// 4. Commit this block's scales into LDS[20480 + lid*4] AND (if next block) next ki=0 into LDS[0..20479]
		a.SWaitLoadCnt(0)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT0, vScTmp, ldsXSc)

		a.SCmpLtU32(sKNext, sK)
		a.SCBranchSCC0("blk_no_next_commit")
		emitCommitLDS()
		a.Label("blk_no_next_commit")

		a.SWaitDSCnt(0)
		a.SBarrier()

		// 5. Scale & accumulate vC[0:63] into accF[64:127] using precomputed vWScOff/vXScOff
		//    and 128-bit DSLoadB128 + 4-way pipelined VALU (zero RAW stalls)!
		a.SClause(1)
		a.DSLoadB32(vWSc0, vWScOff, ldsWSc)
		a.DSLoadB32(vWSc1, vWScOff, ldsWSc+64)

		for hm := uint32(0); hm < 4; hm++ {
			// Load 8 contiguous xSc values (32B aligned!) into v[150:157] via 2x DSLoadB128
			a.SClause(1)
			a.DSLoadB128(150, vXScOff, ldsXSc+uint16(hm*64))
			a.DSLoadB128(154, vXScOff, ldsXSc+uint16(hm*64+16))
			a.SWaitDSCnt(0)

			// 4-way pipelined cvt(v144..147) / mul(v148,149,158,159) / fmac(accF)
			mulRegs := [4]uint32{148, 149, 158, 159}
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				wScReg := vWSc0
				if hn == 1 {
					wScReg = vWSc1
				}
				for grp := uint32(0); grp < 2; grp++ {
					eBase := grp * 4
					for k := uint32(0); k < 4; k++ {
						a.VCvtF32I32(144+k, rdna4.VReg(ci*8+eBase+k))
					}
					for k := uint32(0); k < 4; k++ {
						a.VMulF32(mulRegs[k], rdna4.VReg(150+eBase+k), wScReg)
					}
					for k := uint32(0); k < 4; k++ {
						a.VFmacF32(64+ci*8+eBase+k, rdna4.VReg(144+k), mulRegs[k])
					}
				}
			}
		}

		// Loop back if more 256-K blocks remain (re-zero vC[0:63] only when looping!)
		a.SCmpLtU32(sKNext, sK)
		a.SCBranchSCC0("blk_done")
		for r := uint32(0); r < 64; r++ {
			a.VMovB32(r, rdna4.SImm(0))
		}
		a.SBranch("blk_loop")

		a.Label("blk_done")
		// Apply global gScale and copy accF[64:127] -> v[0:63] so epilogue is 100% unified!
		for r := uint32(0); r < 64; r++ {
			a.VMulF32(r, sScale, 64+r)
		}
	}

	// =========================================================================
	// 5. Unified Epilogue (final F32 values live in v[0:63])
	//    Scratch registers v[64:95] are completely free in BOTH modes!
	// =========================================================================

	// 5a. Optional Flags bit 1: SiLU(val * 0.25) = x / (1 + exp(-x)), x = val * 0.25
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(2))
	a.SCBranchSCC0("epilog_skip_silu")
	const (
		bitsQuarter   uint32 = 0x3E800000 // 0.25f
		bitsNegLog2E  uint32 = 0xBFB8AA3B // -log2(e)
	)
	for r := uint32(0); r < 64; r++ {
		// v64 = x = val * 0.25
		a.VMulF32Lit(64, bitsQuarter, r)
		// v65 = exp(-x) = 2^(-x * log2(e))
		a.VMulF32Lit(65, bitsNegLog2E, 64)
		a.VExpF32(65, rdna4.VReg(65))
		// v65 = 1.0 + exp(-x)
		a.VAddF32(65, rdna4.SFltPos1, 65)
		// Accurate reciprocal: r0 = rcp(denom); r1 = fma(fma(-denom, r0, 1.0), r0, r0)
		a.VRcpF32(66, rdna4.VReg(65))
		a.VFmaF32Mod(67, rdna4.VReg(65), rdna4.VReg(66), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(66, rdna4.VReg(67), rdna4.VReg(66), rdna4.VReg(66))
		a.VMulF32(r, rdna4.VReg(64), 66)
	}
	a.Label("epilog_skip_silu")

	// Precompute per-lane epilogue coordinates in v[64:68]:
	//   v64 = subID = lid >> 5
	//   v65 = subMInWG = (subID >> 2) << 6
	//   v66 = subNInWG = (subID & 3) << 5
	//   v67 = rnLane   = lid & 15
	//   v68 = rmBase   = ((lid >> 4) & 1) << 3
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VLshrrevB32(64, rdna4.SImm(5), vLid)
	a.VLshrrevB32(65, rdna4.SImm(2), 64)
	a.VLshlrevB32(65, rdna4.SImm(6), 65)
	a.VAndB32(66, rdna4.SImm(3), 64)
	a.VLshlrevB32(66, rdna4.SImm(5), 66)
	a.VAndB32(67, rdna4.SImm(15), vLid)
	a.VLshrrevB32(68, rdna4.SImm(4), vLid)
	a.VAndB32(68, rdna4.SImm(1), 68)
	a.VLshlrevB32(68, rdna4.SImm(3), 68)

	// Branch to FP16 output if Flags bit 2 is set
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(4))
	a.SCBranchSCC1("epilog_fp16")

	// -------------------------------------------------------------------------
	// 5b. F32 Output (Flags bit 2 == 0): supports both overwrite (bit0=0) & accum (bit0=1)
	// -------------------------------------------------------------------------
	// sTmp2 = N * 4 (row stride in bytes), advance sYLo/Hi to row tileMBase
	a.SLshlB32(sTmp2, sN, rdna4.SImm(2))
	a.SMulI32(sTmp0, sTileM, sTmp2)
	a.SMulHiU32(sTmp1, sTileM, sTmp2)
	a.SAddCoU32(sYLo, sYLo, sTmp0)
	a.SAddCoCiU32(sYHi, sYHi, sTmp1)

	// If right-boundary partial tile (sNMax < 127), jump to scalar F32 edge path
	a.SMovB32Lit(sTmp0, 127)
	a.SCmpLtU32(sNMax, sTmp0)
	a.SCBranchSCC1("f32_edge_path")

	// Fast 128-bit coalesced F32 store (and F32 accum) via LDS[0..16383]:
	//   subM=0 stage: LDS[0 .. 8191] (16 rows x 128 F32)
	//   subM=1 stage: LDS[8192 .. 16383]
	a.SBarrier() // ensure all waves finished reading LDS[0..20479]
	a.VLshrrevB32(69, rdna4.SImm(7), vLid)
	a.VLshlrevB32(69, rdna4.SImm(13), 69) // subM * 8192
	a.VAddNcU32(70, rdna4.VReg(66), 67)
	a.VLshlrevB32(70, rdna4.SImm(2), 70) // (subNInWG + rnLane) * 4
	a.VLshlrevB32(71, rdna4.SImm(9), 68) // rmBase * 512
	a.VAddNcU32(71, rdna4.VReg(69), 71)
	a.VAddNcU32(71, rdna4.VReg(71), 70) // v71 = stageWriteBase

	// Coalesced flush coords: 256 threads = 8 rows x 32 vec4s (= 128 cols)
	a.VLshrrevB32(72, rdna4.SImm(5), vLid) // v72 = stR8 (0..7)
	a.VAndB32(73, rdna4.SImm(31), vLid)    // v73 = stC32 (0..31)
	a.VLshlrevB32(74, rdna4.SImm(9), 72)   // stR8 * 512
	a.VLshlrevB32(75, rdna4.SImm(4), 73)   // stC32 * 16
	a.VAddNcU32(74, rdna4.VReg(74), 75)    // v74 = ldsReadOff
	a.SLshlB32(sTmp0, sTileN, rdna4.SImm(2))
	a.VAddNcU32(76, sTmp0, 75) // v76 = globColB = tileNBase*4 + stC32*16

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			for e := uint32(0); e < 8; e++ {
				a.DSStoreB32(71, ci*8+e, uint16(e*512+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

		for half := uint32(0); half < 2; half++ {
			ldsOff := uint16(half * 8192)
			for rBlk := uint32(0); rBlk < 2; rBlk++ {
				rowBase := half*64 + hm*16 + rBlk*8
				a.VAddNcU32Lit(77, rowBase, 72) // localRow
				a.VAddNcU32(78, sTileM, 77)     // globRow
				a.VCmpGtU32(sM, 78)
				a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))

				a.DSLoadB128(80, 74, ldsOff+uint16(rBlk*4096))
				a.VMulLoU32(79, rdna4.VReg(77), sTmp2)
				a.VAddNcU32(79, rdna4.VReg(79), 76)

				// Check Flags bit 0 (accum)
				a.SAndB32(sTmp0, sFlags, rdna4.SImm(1))
				a.SCBranchSCC1(fmt.Sprintf("f32v4_acc_%d_%d_%d", hm, half, rBlk))

				a.SWaitDSCnt(0)
				a.GlobalStoreB128NT(79, 80, sYLo, 0)
				a.SBranch(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))

				a.Label(fmt.Sprintf("f32v4_acc_%d_%d_%d", hm, half, rBlk))
				a.GlobalLoadB128(84, 79, sYLo, 0)
				a.SWaitLoadCntDSCnt(0, 0)
				a.VAddF32(80, rdna4.VReg(80), 84)
				a.VAddF32(81, rdna4.VReg(81), 85)
				a.VAddF32(82, rdna4.VReg(82), 86)
				a.VAddF32(83, rdna4.VReg(83), 87)
				a.GlobalStoreB128(79, 80, sYLo, 0)

				a.Label(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
	a.SBranch("epilog_done")

	// Scalar F32 edge path (only when tileNBase + 128 > N)
	a.Label("f32_edge_path")
	a.VAddNcU32(69, rdna4.VReg(66), 67)
	a.VAddNcU32(69, sTileN, 69)         // col0
	a.VAddNcU32(70, rdna4.SImm(16), 69) // col1
	a.VLshlrevB32(71, rdna4.SImm(2), 69) // col0 * 4
	a.VLshlrevB32(72, rdna4.SImm(2), 70) // col1 * 4
	a.VAddNcU32(73, rdna4.VReg(65), 68)  // localRowBase = subMInWG + rmBase

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			colReg, colBReg := uint32(69), uint32(71)
			if hn == 1 {
				colReg, colBReg = 70, 72
			}
			a.VCmpGtU32(sN, colReg)
			a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("edge_f32_col_%d_%d", hm, hn))

			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(74, rdna4.SImm(hm*16+e), 73) // localRow
				a.VAddNcU32(75, sTileM, 74)              // globRow
				a.VCmpGtU32(sM, 75)
				a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))

				a.VMulLoU32(76, rdna4.VReg(74), sTmp2)
				a.VAddNcU32(76, rdna4.VReg(76), colBReg)

				a.SAndB32(sTmp0, sFlags, rdna4.SImm(1))
				a.SCBranchSCC1(fmt.Sprintf("edge_f32_acc_%d_%d_%d", hm, hn, e))

				a.GlobalStoreB32NT(76, ci*8+e, sYLo, 0)
				a.SBranch(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))

				a.Label(fmt.Sprintf("edge_f32_acc_%d_%d_%d", hm, hn, e))
				a.GlobalLoadB32(77, 76, sYLo, 0)
				a.SWaitLoadCnt(0)
				a.VAddF32(77, rdna4.VReg(77), ci*8+e)
				a.GlobalStoreB32(76, 77, sYLo, 0)

				a.Label(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec3)
			}
			a.Label(fmt.Sprintf("edge_f32_col_%d_%d", hm, hn))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}
	a.SBranch("epilog_done")

	// -------------------------------------------------------------------------
	// 5c. Packed FP16 Output (Flags bit 2 == 1): RNE conversion + 128-bit coalesced store
	// -------------------------------------------------------------------------
	a.Label("epilog_fp16")
	// sTmp2 = N * 2 (FP16 row stride in bytes), advance sYLo/Hi to row tileMBase
	a.SLshlB32(sTmp2, sN, rdna4.SImm(1))
	a.SMulI32(sTmp0, sTileM, sTmp2)
	a.SMulHiU32(sTmp1, sTileM, sTmp2)
	a.SAddCoU32(sYLo, sYLo, sTmp0)
	a.SAddCoCiU32(sYHi, sYHi, sTmp1)

	// If N is not a multiple of 8 on the right edge (sNMax < 127), use safe scalar FP16 path
	a.SMovB32Lit(sTmp0, 127)
	a.SCmpLtU32(sNMax, sTmp0)
	a.SCBranchSCC1("f16_edge_path")

	a.SBarrier()
	a.VLshrrevB32(69, rdna4.SImm(7), vLid)
	a.VLshlrevB32(69, rdna4.SImm(13), 69) // subM * 8192
	a.VAddNcU32(70, rdna4.VReg(66), 67)
	a.VLshlrevB32(70, rdna4.SImm(2), 70)
	a.VLshlrevB32(71, rdna4.SImm(9), 68)
	a.VAddNcU32(71, rdna4.VReg(69), 71)
	a.VAddNcU32(71, rdna4.VReg(71), 70) // stageWriteBase

	// Coalesced FP16 flush coords: 16 rows x 16 groups of 8 FP16s (= 128 cols)
	a.VLshrrevB32(72, rdna4.SImm(4), vLid) // stR16 (0..15)
	a.VAndB32(73, rdna4.SImm(15), vLid)    // stC16 (0..15)
	a.VLshlrevB32(74, rdna4.SImm(9), 72)   // stR16 * 512
	a.VLshlrevB32(75, rdna4.SImm(5), 73)   // stC16 * 32
	a.VAddNcU32(74, rdna4.VReg(74), 75)    // ldsReadOff
	a.VLshlrevB32(75, rdna4.SImm(4), 73)   // stC16 * 16 bytes (8 FP16s)
	a.SLshlB32(sTmp0, sTileN, rdna4.SImm(1))
	a.VAddNcU32(76, sTmp0, 75) // globColB = tileNBase*2 + stC16*16

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			for e := uint32(0); e < 8; e++ {
				a.DSStoreB32(71, ci*8+e, uint16(e*512+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

		for half := uint32(0); half < 2; half++ {
			ldsOff := uint16(half * 8192)
			a.VAddNcU32Lit(77, half*64+hm*16, 72) // localRow
			a.VAddNcU32(78, sTileM, 77)           // globRow
			a.VCmpGtU32(sM, 78)
			a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("skip_f16_%d_%d", hm, half))

			a.DSLoadB128(80, 74, ldsOff)
			a.DSLoadB128(84, 74, ldsOff+16)
			a.SWaitDSCnt(0)
			// RNE F32->F16 pack into v[88:91] (8 FP16s = 16 bytes)
			for p := uint32(0); p < 4; p++ {
				a.VCvtF16F32E64(92, rdna4.VReg(80+p*2))
				a.VCvtF16F32E64(93, rdna4.VReg(80+p*2+1))
				a.VPackB32F16(88+p, rdna4.VReg(92), rdna4.VReg(93))
			}
			a.VMulLoU32(79, rdna4.VReg(77), sTmp2)
			a.VAddNcU32(79, rdna4.VReg(79), 76)
			a.GlobalStoreB128NT(79, 88, sYLo, 0)

			a.Label(fmt.Sprintf("skip_f16_%d_%d", hm, half))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
	a.SBranch("epilog_done")

	// Scalar FP16 edge path (only when tileNBase + 128 > N)
	a.Label("f16_edge_path")
	a.VAddNcU32(69, rdna4.VReg(66), 67)
	a.VAddNcU32(69, sTileN, 69)         // col0
	a.VAddNcU32(70, rdna4.SImm(16), 69) // col1
	a.VLshlrevB32(71, rdna4.SImm(1), 69) // col0 * 2
	a.VLshlrevB32(72, rdna4.SImm(1), 70) // col1 * 2
	a.VAddNcU32(73, rdna4.VReg(65), 68)  // localRowBase

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			colReg, colBReg := uint32(69), uint32(71)
			if hn == 1 {
				colReg, colBReg = 70, 72
			}
			a.VCmpGtU32(sN, colReg)
			a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("edge_f16_col_%d_%d", hm, hn))

			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(74, rdna4.SImm(hm*16+e), 73)
				a.VAddNcU32(75, sTileM, 74)
				a.VCmpGtU32(sM, 75)
				a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("edge_f16_row_%d_%d_%d", hm, hn, e))

				a.VCvtF16F32E64(77, rdna4.VReg(ci*8+e))
				a.VMulLoU32(76, rdna4.VReg(74), sTmp2)
				a.VAddNcU32(76, rdna4.VReg(76), colBReg)
				a.GlobalStoreB16(76, 77, sYLo, 0)

				a.Label(fmt.Sprintf("edge_f16_row_%d_%d_%d", hm, hn, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec3)
			}
			a.Label(fmt.Sprintf("edge_f16_col_%d_%d", hm, hn))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}

	a.Label("epilog_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	// Ensure unused math import guard (for bitsNegLog2E sanity check)
	_ = math.Log2E

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGemmS8ProdSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   48,
		LDSBytes:    21504,
		KernargSize: 64,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true, // CU mode (single-CU LDS & zero cross-CU barriers, matches RADV ACO)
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
			{Offset: 0x38, Size: 4, Kind: 2}, // Flags
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
