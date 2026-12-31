package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildDecodeHCWriteNormDownSiLUDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel for HCDownSiLU [320 x 10240 Q8_0 SoA] + optional
// HCInject [4 x 10240 BF16]. When fuseWriteNorm=true, Phase 1 also executes HCWriteNorm
// [4 x T WGs] followed by a lock-free 64-WG GlobalBarrier (ScopeDEV).
// Grid = (64, 1, 1) (1.00 WG/CU exact — zero tail imbalance!), localX = 320 (10 waves = 5 rows/WG x 2 K-halves).
func BuildDecodeHCWriteNormDownSiLUDynRawSpec(fuseWriteNorm bool) rdna4.KernelSpec {
	name := "decode_hc_down_silu_inj_dyn"
	if fuseWriteNorm {
		name = "decode_hc_writenorm_down_inj_dyn"
	}
	loadScope := rdna4.ScopeCU
	if fuseWriteNorm {
		loadScope = rdna4.ScopeDEV
	}
	b := &hcWNDownDynBuilder{
		a:             rdna4.NewAsm(),
		fuseWriteNorm: fuseWriteNorm,
		loadScope:     loadScope,
	}
	b.emitPrologue()
	if fuseWriteNorm {
		b.emitPhase1()
	}
	b.emitPhase2Setup()
	b.emitPhase2KLoop()
	b.emitPhase2EpilogueReduce()
	b.emitPhase2EpilogueStoreLDS()
	b.emitPhase2EpilogueStoreGlobal()

	b.a.Label("epilog_done")
	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCWriteNormDownSiLUDynRawSpec(%v): %v", fuseWriteNorm, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   96,
		SGPRCount:   80,
		LDSBytes:    hcwnLDSBytes,
		KernargSize: 128,
		MaxWGSize:   320,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
			{Offset: 0x78, Size: 4, Kind: 3},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *hcWNDownDynBuilder) emitPhase2Setup() {
	a := b.a
	if b.fuseWriteNorm {
		a.SCmpEqU32(hcwnSPrefetched, rdna4.SImm(1))
		a.SCBranchSCC1("p2_ptrs_ready")
	}
	a.SMulI32Lit(hcwnSTmp0, hcwnSRow, hcwnRowBytesQ8)
	a.SAddCoU32(hcwnSScLo, hcwnSWDownLo, hcwnSTmp0)
	a.SAddCoCiU32(hcwnSScHi, hcwnSWDownHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hcwnSQsLo, hcwnSScLo, hcwnScBytesQ8)
	a.SAddCoCiU32(hcwnSQsHi, hcwnSScHi, rdna4.SImm(0))
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("p2_kh0")
	a.SAddCoU32Lit(hcwnSQsLo, hcwnSQsLo, 512)
	a.SAddCoCiU32(hcwnSQsHi, hcwnSQsHi, rdna4.SImm(0))
	a.SAddCoU32(hcwnSScLo, hcwnSScLo, rdna4.SImm(32))
	a.SAddCoCiU32(hcwnSScHi, hcwnSScHi, rdna4.SImm(0))
	a.Label("p2_kh0")
	a.SMulI32Lit(hcwnSTmp0, 2, hcwnInjRowB)
	a.SAddCoU32(hcwnSInjWPtrLo, hcwnSWInjLo, hcwnSTmp0)
	a.SAddCoCiU32(hcwnSInjWPtrHi, hcwnSWInjHi, rdna4.SImm(0))
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("p2_ikh0")
	a.SAddCoU32Lit(hcwnSInjWPtrLo, hcwnSInjWPtrLo, 1024)
	a.SAddCoCiU32(hcwnSInjWPtrHi, hcwnSInjWPtrHi, rdna4.SImm(0))
	a.Label("p2_ikh0")
	b.emitLoadW512(hcwnVPrefQ, hcwnVPrefD, "p2_pref0")
	a.Label("p2_ptrs_ready")

	for t := range uint32(16) {
		a.VMovB32(hcwnVAcc+t, rdna4.SImm(0))
		a.VMovB32(hcwnVInjAcc+t, rdna4.SImm(0))
	}

	a.VLshlrevB32(hcwnVXOff, rdna4.SImm(4), hcwnVLane)
	a.SLshlB32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(11))
	a.SAddCoU32(hcwnSTmp0, hcwnSTmp0, hcwnSHalfOff)
	a.VAddNcU32(hcwnVSmXWr, hcwnSTmp0, hcwnVXOff)
	a.VLshlrevB32(hcwnVRdXOff, rdna4.SImm(6), hcwnVLane)
	a.VAddNcU32(hcwnVRdXOff, hcwnSHalfOff, hcwnVRdXOff)
}

func (b *hcWNDownDynBuilder) emitIssueLoadXPass0(tBase uint32, tag string) {
	a := b.a
	a.SAddCoU32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(tBase))
	a.SCmpLtU32(hcwnSTmp0, hcwnSBatchT)
	a.SCBranchSCC0(tag + "_p0i_sk")
	a.SMulI32Lit(hcwnSTmp1, hcwnSTmp0, hcwnHCD*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSXNLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSXNHi, rdna4.SImm(0))
	a.SMulI32Lit(hcwnSTmp1, hcwnSKHalf, 512*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSTokXLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSTokXHi, rdna4.SImm(0))
	a.SMulI32Lit(hcwnSTmp1, hcwnSIter, 1024*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSTokXLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSTokXHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(hcwnVT0, hcwnVXOff, hcwnSTokXLo, 0, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVT4, hcwnVXOff, hcwnSTokXLo, 512, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVX0, hcwnVXOff, hcwnSTokXLo, 1024, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVX1, hcwnVXOff, hcwnSTokXLo, 1536, rdna4.THDefault, b.loadScope)
	a.Label(tag + "_p0i_sk")
}

func (b *hcWNDownDynBuilder) emitStoreXPass0AndPass1(tBase uint32, tag string) {
	a := b.a
	a.SAddCoU32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(tBase))
	a.SCmpLtU32(hcwnSTmp0, hcwnSBatchT)
	a.SCBranchSCC0(tag + "_p0s_sk")
	a.SClause(3)
	a.DSStoreB128(hcwnVSmXWr, hcwnVT0, 0)
	a.DSStoreB128(hcwnVSmXWr, hcwnVT4, 512)
	a.DSStoreB128(hcwnVSmXWr, hcwnVX0, 1024)
	a.DSStoreB128(hcwnVSmXWr, hcwnVX1, 1536)
	a.Label(tag + "_p0s_sk")

	a.SAddCoU32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(tBase+5))
	a.SCmpLtU32(hcwnSRLocal, rdna4.SImm(3))
	a.SCBranchSCC0(tag + "_p1_sk")
	a.SCmpLtU32(hcwnSTmp0, hcwnSBatchT)
	a.SCBranchSCC0(tag + "_p1_sk")
	a.SMulI32Lit(hcwnSTmp1, hcwnSTmp0, hcwnHCD*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSXNLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSXNHi, rdna4.SImm(0))
	a.SMulI32Lit(hcwnSTmp1, hcwnSKHalf, 512*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSTokXLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSTokXHi, rdna4.SImm(0))
	a.SMulI32Lit(hcwnSTmp1, hcwnSIter, 1024*4)
	a.SAddCoU32(hcwnSTokXLo, hcwnSTokXLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTokXHi, hcwnSTokXHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(hcwnVT0, hcwnVXOff, hcwnSTokXLo, 0, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVT4, hcwnVXOff, hcwnSTokXLo, 512, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVX0, hcwnVXOff, hcwnSTokXLo, 1024, rdna4.THDefault, b.loadScope)
	a.GlobalLoadB128Ex(hcwnVX1, hcwnVXOff, hcwnSTokXLo, 1536, rdna4.THDefault, b.loadScope)
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(hcwnVSmXWr, hcwnVT0, 5*2048+0)
	a.DSStoreB128(hcwnVSmXWr, hcwnVT4, 5*2048+512)
	a.DSStoreB128(hcwnVSmXWr, hcwnVX0, 5*2048+1024)
	a.DSStoreB128(hcwnVSmXWr, hcwnVX1, 5*2048+1536)
	a.Label(tag + "_p1_sk")
}

func (b *hcWNDownDynBuilder) emitDotSmemX8(tBase uint32, tag string) {
	a := b.a
	a.SMinU32(hcwnSLim, hcwnSBatchT, rdna4.SImm(tBase+8))
	a.SSubCoU32(hcwnSLim, hcwnSLim, rdna4.SImm(tBase))
	for dt := uint32(0); dt < 8; dt += 2 {
		t0 := tBase + dt
		a.SCmpLeU32(hcwnSLim, rdna4.SImm(dt))
		a.SCBranchSCC1(tag + "_done")
		off0 := uint16(dt * 2048)
		off1 := uint16((dt + 1) * 2048)
		a.SCmpLeU32(hcwnSLim, rdna4.SImm(dt+1))
		a.SCBranchSCC1(fmt.Sprintf("%s_odd_%d", tag, dt))

		b.emitDotSmemX8Even(t0, dt, off0, off1, tag)
		a.SBranch(fmt.Sprintf("%s_nxt_%d", tag, dt))

		a.Label(fmt.Sprintf("%s_odd_%d", tag, dt))
		b.emitDotSmemX8Odd(t0, dt, off0, tag)
		a.SBranch(tag + "_done")
		a.Label(fmt.Sprintf("%s_nxt_%d", tag, dt))
	}
	a.Label(tag + "_done")
}

func (b *hcWNDownDynBuilder) emitDotSmemX8Even(t0, dt uint32, off0, off1 uint16, tag string) {
	a := b.a
	evenBuf0 := [2]uint32{hcwnVX0, hcwnVCurQ}
	evenBuf1 := [2]uint32{hcwnVX1, hcwnVT4}
	a.SClause(1)
	a.DSLoadB128(evenBuf0[0], hcwnVRdXOff, off0)
	a.DSLoadB128(evenBuf1[0], hcwnVRdXOff, off1)
	a.SClause(1)
	a.DSLoadB128(evenBuf0[1], hcwnVRdXOff, off0+16)
	a.DSLoadB128(evenBuf1[1], hcwnVRdXOff, off1+16)
	for g := range uint32(4) {
		wB := g * 4
		b0 := evenBuf0[g&1]
		b1 := evenBuf1[g&1]
		if g == 1 || g == 2 {
			nxt := (g + 1) & 1
			nxtOff := uint16((g + 1) * 16)
			a.SClause(1)
			a.DSLoadB128(evenBuf0[nxt], hcwnVRdXOff, off0+nxtOff)
			a.DSLoadB128(evenBuf1[nxt], hcwnVRdXOff, off1+nxtOff)
		}
		if g < 3 {
			a.SWaitDSCnt(2)
		} else {
			a.SWaitDSCnt(0)
		}
		a.VDualFmacF32(hcwnVAcc+t0, rdna4.VReg(hcwnVW+wB+0), b0+0, hcwnVAcc+t0+1, rdna4.VReg(hcwnVW+wB+1), b1+1)
		a.VDualFmacF32(hcwnVAcc+t0, rdna4.VReg(hcwnVW+wB+1), b0+1, hcwnVAcc+t0+1, rdna4.VReg(hcwnVW+wB+0), b1+0)
		a.VDualFmacF32(hcwnVAcc+t0, rdna4.VReg(hcwnVW+wB+2), b0+2, hcwnVAcc+t0+1, rdna4.VReg(hcwnVW+wB+3), b1+3)
		a.VDualFmacF32(hcwnVAcc+t0, rdna4.VReg(hcwnVW+wB+3), b0+3, hcwnVAcc+t0+1, rdna4.VReg(hcwnVW+wB+2), b1+2)

		a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("%s_noinj_%d_%d", tag, dt, g))
		a.VLshlrevB32(hcwnVT0, rdna4.SImm(16), hcwnVInjW+g*2+0)
		a.VAndB32Lit(hcwnVT1, 0xFFFF0000, hcwnVInjW+g*2+0)
		a.VLshlrevB32(hcwnVT2, rdna4.SImm(16), hcwnVInjW+g*2+1)
		a.VAndB32Lit(hcwnVT3, 0xFFFF0000, hcwnVInjW+g*2+1)
		a.VDualFmacF32(hcwnVInjAcc+t0, rdna4.VReg(hcwnVT0), b0+0, hcwnVInjAcc+t0+1, rdna4.VReg(hcwnVT1), b1+1)
		a.VDualFmacF32(hcwnVInjAcc+t0, rdna4.VReg(hcwnVT1), b0+1, hcwnVInjAcc+t0+1, rdna4.VReg(hcwnVT0), b1+0)
		a.VDualFmacF32(hcwnVInjAcc+t0, rdna4.VReg(hcwnVT2), b0+2, hcwnVInjAcc+t0+1, rdna4.VReg(hcwnVT3), b1+3)
		a.VDualFmacF32(hcwnVInjAcc+t0, rdna4.VReg(hcwnVT3), b0+3, hcwnVInjAcc+t0+1, rdna4.VReg(hcwnVT2), b1+2)
		a.Label(fmt.Sprintf("%s_noinj_%d_%d", tag, dt, g))
	}
}

func (b *hcWNDownDynBuilder) emitDotSmemX8Odd(t0, dt uint32, off0 uint16, tag string) {
	a := b.a
	oddBuf := [2]uint32{hcwnVX0, hcwnVCurQ}
	a.SClause(1)
	a.DSLoadB128(oddBuf[0], hcwnVRdXOff, off0)
	a.DSLoadB128(oddBuf[1], hcwnVRdXOff, off0+16)
	for g := range uint32(4) {
		wB := g * 4
		b0 := oddBuf[g&1]
		if g == 1 || g == 2 {
			nxt := (g + 1) & 1
			nxtOff := uint16((g + 1) * 16)
			a.DSLoadB128(oddBuf[nxt], hcwnVRdXOff, off0+nxtOff)
		}
		if g < 3 {
			a.SWaitDSCnt(1)
		} else {
			a.SWaitDSCnt(0)
		}
		for k := range uint32(4) {
			a.VFmacF32(hcwnVAcc+t0, rdna4.VReg(hcwnVW+wB+k), b0+k)
		}
		a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("%s_noinjo_%d_%d", tag, dt, g))
		a.VLshlrevB32(hcwnVT0, rdna4.SImm(16), hcwnVInjW+g*2+0)
		a.VAndB32Lit(hcwnVT1, 0xFFFF0000, hcwnVInjW+g*2+0)
		a.VLshlrevB32(hcwnVT2, rdna4.SImm(16), hcwnVInjW+g*2+1)
		a.VAndB32Lit(hcwnVT3, 0xFFFF0000, hcwnVInjW+g*2+1)
		for k := range uint32(4) {
			a.VFmacF32(hcwnVInjAcc+t0, rdna4.VReg(hcwnVT0+k), b0+k)
		}
		a.Label(fmt.Sprintf("%s_noinjo_%d_%d", tag, dt, g))
	}
}

func (b *hcWNDownDynBuilder) emitPhase2KLoop() {
	a := b.a
	a.SMovB32(hcwnSIter, rdna4.SImm(0))
	a.Label("dn_kloop")
	a.SWaitLoadCnt(0)
	for i := range uint32(4) {
		a.VMovB32(hcwnVCurQ+i, rdna4.VReg(hcwnVPrefQ+i))
	}
	a.VMovB32(hcwnVCurD, rdna4.VReg(hcwnVPrefD))

	b.emitIssueLoadXPass0(0, "dx0")

	a.VCvtF32F16E64(hcwnVCurD, rdna4.VReg(hcwnVCurD), false)
	for w := range uint32(4) {
		for k := range uint32(4) {
			a.VBfeI32(hcwnVW+w*4+k, rdna4.VReg(hcwnVCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VCvtF32I32(hcwnVW+w*4+k, rdna4.VReg(hcwnVW+w*4+k))
		}
	}
	a.VMovB32(hcwnVCurQ+0, rdna4.VReg(hcwnVCurD))
	for i := uint32(0); i < 16; i += 2 {
		a.VDualMulF32(hcwnVW+i, rdna4.VReg(hcwnVCurQ+0), hcwnVW+i, hcwnVW+i+1, rdna4.VReg(hcwnVCurD), hcwnVW+i+1)
	}

	a.SWaitLoadCnt(0)
	b.emitStoreXPass0AndPass1(0, "dx0")

	a.SAddCoU32(hcwnSIter, hcwnSIter, rdna4.SImm(1))
	a.SAddCoU32Lit(hcwnSQsLo, hcwnSQsLo, 1024)
	a.SAddCoCiU32(hcwnSQsHi, hcwnSQsHi, rdna4.SImm(0))
	a.SAddCoU32(hcwnSScLo, hcwnSScLo, rdna4.SImm(64))
	a.SAddCoCiU32(hcwnSScHi, hcwnSScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hcwnSInjWPtrLo, hcwnSInjWPtrLo, 2048)
	a.SAddCoCiU32(hcwnSInjWPtrHi, hcwnSInjWPtrHi, rdna4.SImm(0))
	a.SCmpLtU32(hcwnSIter, rdna4.SImm(10))
	a.SCSelectB32(hcwnSHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(hcwnSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_wd_pref")
	b.emitLoadWDown(hcwnVPrefQ, hcwnVPrefD)
	a.Label("skip_wd_pref")

	b.emitDotSmemX8(0, "dd0")

	a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("dn_chunks_done")
	a.SBarrier()
	a.SSubCoU32(hcwnSIter, hcwnSIter, rdna4.SImm(1))
	b.emitIssueLoadXPass0(8, "dx8")
	a.SWaitLoadCnt(0)
	b.emitStoreXPass0AndPass1(8, "dx8")
	a.SAddCoU32(hcwnSIter, hcwnSIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	b.emitDotSmemX8(8, "dd8")
	a.Label("dn_chunks_done")

	a.SCmpEqU32(hcwnSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("dn_kloop_done")
	b.emitLoadWInj("dn_ipref")
	a.SBarrier()
	a.SBranch("dn_kloop")

	a.Label("dn_kloop_done")
}

func (b *hcWNDownDynBuilder) emitPhase2EpilogueReduce() {
	a := b.a
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("dred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, hcwnVAcc+t, hcwnVT0)
	}
	a.Label("dred_done")
	a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ired")
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("ired_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, hcwnVInjAcc+t, hcwnVT0)
	}
	a.Label("ired_done")
	a.Label("skip_ired")
	a.SBarrier()
}

func (b *hcWNDownDynBuilder) emitPhase2EpilogueStoreLDS() {
	a := b.a
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("skip_red_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(6))
	a.VMovB32(hcwnVT0, hcwnSTmp0)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rwr_done")
		}
		a.DSStoreB32(hcwnVT0, hcwnVAcc+t, hcwnLDSRed+uint16(t*4))
	}
	a.Label("rwr_done")
	a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_iwr")
	a.VMovB32(hcwnVT0, rdna4.SImm(0))
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("iwr_done")
		}
		a.DSStoreB32(hcwnVT0, hcwnVInjAcc+t, hcwnLDSRed+uint16(5*64+t*4))
	}
	a.Label("iwr_done")
	a.Label("skip_iwr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_red_wr")

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *hcWNDownDynBuilder) emitPhase2EpilogueStoreGlobal() {
	a := b.a
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hcwnSTmp0, hcwnSRLocal, rdna4.SImm(6))
	a.VMovB32(hcwnVT0, hcwnSTmp0)
	a.SLshlB32(hcwnSTmp1, hcwnSRow, rdna4.SImm(2))
	a.VMovB32(hcwnVT4, hcwnSTmp1)
	a.SMovB32Lit(hcwnSQuarter, hcwnBitsQuarter)
	a.SMovB32Lit(hcwnSNegLog2E, hcwnBitsNegLog2E)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("dst_done")
		}
		a.DSLoadB32(hcwnVT1, hcwnVT0, hcwnLDSRed+uint16(t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(hcwnVT1, rdna4.VReg(hcwnVAcc+t), hcwnVT1)
		a.VMulF32(hcwnVT1, hcwnSQuarter, hcwnVT1)
		a.VMulF32(hcwnVT2, hcwnSNegLog2E, hcwnVT1)
		a.VExpF32(hcwnVT2, rdna4.VReg(hcwnVT2))
		a.VAddF32(hcwnVT2, rdna4.SFltPos1, hcwnVT2)
		a.VRcpF32(hcwnVT2, rdna4.VReg(hcwnVT2))
		a.VMulF32(hcwnVT1, rdna4.VReg(hcwnVT1), hcwnVT2)
		a.GlobalStoreB32(hcwnVT4, hcwnVT1, hcwnSYDownLo, int32(t*320*4))
	}
	a.Label("dst_done")

	a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ist")
	a.VMovB32(hcwnVT0, rdna4.SImm(0))
	a.SLshlB32(hcwnSTmp1, 2, rdna4.SImm(2))
	a.VMovB32(hcwnVT4, hcwnSTmp1)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(hcwnSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("ist_done")
		}
		a.DSLoadB32(hcwnVT1, hcwnVT0, hcwnLDSRed+uint16(5*64+t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(hcwnVT1, rdna4.VReg(hcwnVInjAcc+t), hcwnVT1)
		a.GlobalStoreB32(hcwnVT4, hcwnVT1, hcwnSYInjLo, int32(t*4*4))
	}
	a.Label("ist_done")
	a.Label("skip_ist")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
}
