package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	rsdD         = 2560
	rsdSXLo      = 0
	rsdSWRtrLo   = 2
	rsdSWRtrHi   = 3
	rsdSRtrOutLo = 4
	rsdSWShLo    = 6
	rsdSShOutLo  = 8
	rsdSWRow0Lo  = 14
	rsdSWRow0Hi  = 15
	rsdSWRow1Lo  = 16
	rsdSWRow1Hi  = 17
	rsdSSubID    = 18
	rsdSRow0     = 19
	rsdSTmp0     = 20
	rsdSIsShWave = 22
	rsdSWg       = 23
)

type routerShDotRawBuilder struct {
	a         *rdna4.Asm
	batchT    int
	vPrefW0   uint32
	vPrefW1   uint32
	vCurW0    uint32
	vCurW1    uint32
	vX0       uint32
	vX1       uint32
	vShW      uint32
	vLid      uint32
	vOff0     uint32
	vTmp0     uint32
	vgprCount uint32
}

// BuildDecodeRouterShDotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
//   - batchT == 1: Grid = (128, 1, 1), localX = 128 (4 waves x 1 row/wave, ZERO LDS, ZERO barriers,
//     2-acc VDualFmacF32, 2x wave occupancy vs localX=64!).
//   - batchT >= 2: Grid = (128, 1, 1), localX = 64  (2 waves x 2 rows/wave, ZERO LDS, ZERO barriers).
func BuildDecodeRouterShDotRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	if batchT == 1 {
		return buildDecodeRouterShDotT1FastRawSpec()
	}
	name := fmt.Sprintf("decode_router_shdot_t%d", batchT)
	base := uint32(3 * batchT)
	b := &routerShDotRawBuilder{
		a:         rdna4.NewAsm(),
		batchT:    batchT,
		vPrefW0:   base + 0,
		vPrefW1:   base + 8,
		vCurW0:    base + 16,
		vCurW1:    base + 24,
		vX0:       base + 32,
		vX1:       base + 40,
		vShW:      base + 48,
		vLid:      base + 56,
		vOff0:     base + 57,
		vTmp0:     base + 58,
		vgprCount: ((base + 59 + 7) / 8) * 8,
	}
	b.emitPrologue()
	for iter := range uint32(10) {
		b.emitIter(iter)
	}
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeRouterShDotRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:           name,
		VGPRCount:      b.vgprCount,
		SGPRCount:      32,
		LDSBytes:       0,
		KernargSize:    40,
		MaxWGSize:      64,
		WGPModeZero:    true,
		DirectUserSGPR: 10,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *routerShDotRawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(b.vLid, rdna4.VReg(0))
	a.SMovB32(rsdSWg, rdna4.RegTTmp9)

	a.VLshrrevB32(b.vTmp0, rdna4.SImm(5), b.vLid)
	a.VReadLaneB32(rsdSSubID, b.vTmp0, rdna4.SImm(0))
	a.VAndB32(b.vTmp0, rdna4.SImm(31), b.vLid)
	a.VLshlrevB32(b.vOff0, rdna4.SImm(4), b.vTmp0)

	a.SLshlB32(rsdSRow0, rsdSWg, rdna4.SImm(2))
	a.SLshlB32(rsdSTmp0, rsdSSubID, rdna4.SImm(1))
	a.SAddCoU32(rsdSRow0, rsdSRow0, rsdSTmp0)

	a.SCmpEqU32(rsdSRow0, rdna4.SImm(0))
	a.SCSelectB32(rsdSIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SMulI32Lit(rsdSTmp0, rsdSRow0, rsdD*4)
	a.SAddCoU32(rsdSWRow0Lo, rsdSWRtrLo, rsdSTmp0)
	a.SAddCoCiU32(rsdSWRow0Hi, rsdSWRtrHi, rdna4.SImm(0))
	a.SAddCoU32Lit(rsdSWRow1Lo, rsdSWRow0Lo, rsdD*4)
	a.SAddCoCiU32(rsdSWRow1Hi, rsdSWRow0Hi, rdna4.SImm(0))

	for t := uint32(0); t < uint32(3*b.batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	a.SClause(3)
	a.GlobalLoadB128Ex(b.vPrefW0+0, b.vOff0, rsdSWRow0Lo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW0+4, b.vOff0, rsdSWRow0Lo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW1+0, b.vOff0, rsdSWRow1Lo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW1+4, b.vOff0, rsdSWRow1Lo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
}

func (b *routerShDotRawBuilder) emitIter(iter uint32) {
	a := b.a
	baseOff := int32(iter * 1024)

	a.SWaitLoadCnt(0)
	for i := range uint32(8) {
		a.VMovB32(b.vCurW0+i, rdna4.VReg(b.vPrefW0+i))
		a.VMovB32(b.vCurW1+i, rdna4.VReg(b.vPrefW1+i))
	}

	a.SCmpEqU32(rsdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("skip_sh_ld_%d", iter))
	a.SClause(1)
	a.GlobalLoadB128(b.vShW+0, b.vOff0, rsdSWShLo, baseOff)
	a.GlobalLoadB128(b.vShW+4, b.vOff0, rsdSWShLo, baseOff+512)
	a.Label(fmt.Sprintf("skip_sh_ld_%d", iter))

	a.SClause(1)
	a.GlobalLoadB128(b.vX0+0, b.vOff0, rsdSXLo, baseOff)
	a.GlobalLoadB128(b.vX0+4, b.vOff0, rsdSXLo, baseOff+512)
	if b.batchT > 1 {
		a.SClause(1)
		a.GlobalLoadB128(b.vX1+0, b.vOff0, rsdSXLo, baseOff+rsdD*4)
		a.GlobalLoadB128(b.vX1+4, b.vOff0, rsdSXLo, baseOff+rsdD*4+512)
	}

	if iter < 9 && b.batchT <= 2 {
		b.emitPrefetchWeights(int32((iter + 1) * 1024))
		a.SWaitLoadCnt(4)
	} else {
		a.SWaitLoadCnt(0)
	}

	for k := range uint32(8) {
		a.VFmacF32(0, rdna4.VReg(b.vCurW0+k), b.vX0+k)
		a.VFmacF32(uint32(b.batchT)+0, rdna4.VReg(b.vCurW1+k), b.vX0+k)
	}
	a.SCmpEqU32(rsdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("skip_sh0_%d", iter))
	for k := range uint32(8) {
		a.VFmacF32(uint32(2*b.batchT)+0, rdna4.VReg(b.vShW+k), b.vX0+k)
	}
	a.Label(fmt.Sprintf("skip_sh0_%d", iter))

	for t := uint32(1); t < uint32(b.batchT); t++ {
		b.emitTokenStep(iter, t, baseOff)
	}
}

func (b *routerShDotRawBuilder) emitPrefetchWeights(nxtOff int32) {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB128Ex(b.vPrefW0+0, b.vOff0, rsdSWRow0Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW0+4, b.vOff0, rsdSWRow0Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW1+0, b.vOff0, rsdSWRow1Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefW1+4, b.vOff0, rsdSWRow1Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
}

func (b *routerShDotRawBuilder) emitTokenStep(iter, t uint32, baseOff int32) {
	a := b.a
	curX, nxtX := b.vX1, b.vX0
	if t&1 == 0 {
		curX, nxtX = b.vX0, b.vX1
	}
	if t >= 2 {
		if iter < 9 && int(t) == b.batchT-1 {
			a.SWaitLoadCnt(4)
		} else {
			a.SWaitLoadCnt(0)
		}
	}
	if int(t+1) < b.batchT {
		tOff := baseOff + int32((t+1)*rsdD*4)
		a.SClause(1)
		a.GlobalLoadB128(nxtX+0, b.vOff0, rsdSXLo, tOff)
		a.GlobalLoadB128(nxtX+4, b.vOff0, rsdSXLo, tOff+512)
		if iter < 9 && int(t+1) == b.batchT-1 {
			b.emitPrefetchWeights(int32((iter + 1) * 1024))
		}
	}
	for k := range uint32(8) {
		a.VFmacF32(t, rdna4.VReg(b.vCurW0+k), curX+k)
		a.VFmacF32(uint32(b.batchT)+t, rdna4.VReg(b.vCurW1+k), curX+k)
	}
	a.SCmpEqU32(rsdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("skip_sh_%d_%d", iter, t))
	for k := range uint32(8) {
		a.VFmacF32(uint32(2*b.batchT)+t, rdna4.VReg(b.vShW+k), curX+k)
	}
	a.Label(fmt.Sprintf("skip_sh_%d_%d", iter, t))
}

func (b *routerShDotRawBuilder) emitEpilogue() {
	a := b.a
	for t := uint32(0); t < uint32(b.batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, b.vTmp0)
		rdna4.EmitWave32ReduceSumF32(a, uint32(b.batchT)+t, b.vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(rsdSTmp0, rsdSRow0, rdna4.SImm(2))
	a.VMovB32(b.vTmp0, rsdSTmp0)
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.GlobalStoreB32(b.vTmp0, t, rsdSRtrOutLo, int32(t*512*4))
		a.GlobalStoreB32(b.vTmp0, uint32(b.batchT)+t, rsdSRtrOutLo, int32(t*512*4+4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SCmpEqU32(rsdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("epilog_done")
	for t := uint32(0); t < uint32(b.batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, uint32(2*b.batchT)+t, b.vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(b.vTmp0, rdna4.SImm(0))
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.GlobalStoreB32(b.vTmp0, uint32(2*b.batchT)+t, rsdSShOutLo, int32(t*4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()
}

const (
	rs1SXLo      = 0
	rs1SWRtrLo   = 2
	rs1SWRtrHi   = 3
	rs1SRtrOutLo = 4
	rs1SWShLo    = 6
	rs1SShOutLo  = 8
	rs1SWRowLo   = 14
	rs1SWRowHi   = 15
	rs1SSubID    = 16
	rs1SRow      = 17
	rs1STmp0     = 18
	rs1SIsShWave = 19
	rs1SWg       = 20

	rs1VAccA   = 0
	rs1VAccB   = 1
	rs1VShAccB = 2
	rs1VShAccA = 3
	rs1VPrefW  = 4
	rs1VCurW   = 12
	rs1VX0     = 20
	rs1VShW    = 28
	rs1VLid    = 36
	rs1VOff0   = 37
	rs1VTmp0   = 38
)

// buildDecodeRouterShDotT1FastRawSpec emits a 4-wave/WG (1 row/wave, ZERO LDS, ZERO barriers)
// T=1 Router+SharedGateDot kernel using 2-accumulator VDualFmacF32 dual-issue and double-buffered
// THLoadNT weight prefetching. Grid = (128, 1, 1), localX = 128, VGPR = 40 (16 waves/SIMD!).
func buildDecodeRouterShDotT1FastRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitRouterShDotT1Prologue(a)
	for iter := range uint32(10) {
		emitRouterShDotT1Iter(a, iter)
	}
	emitRouterShDotT1Epilogue(a)

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("buildDecodeRouterShDotT1FastRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:           "decode_router_shdot_t1",
		VGPRCount:      40,
		SGPRCount:      32,
		LDSBytes:       0,
		KernargSize:    40,
		MaxWGSize:      128,
		WGPModeZero:    true,
		DirectUserSGPR: 10,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_router_shdot_t1): %v", err))
	}
	return spec
}

func emitRouterShDotT1Prologue(a *rdna4.Asm) {
	a.VMovB32(rs1VLid, rdna4.VReg(0))
	a.SMovB32(rs1SWg, rdna4.RegTTmp9)

	a.VLshrrevB32(rs1VTmp0, rdna4.SImm(5), rs1VLid)
	a.VReadFirstLaneB32(rs1SSubID, rs1VTmp0)
	a.VAndB32(rs1VTmp0, rdna4.SImm(31), rs1VLid)
	a.VLshlrevB32(rs1VOff0, rdna4.SImm(4), rs1VTmp0)

	a.SLshlB32(rs1SRow, rs1SWg, rdna4.SImm(2))
	a.SAddCoU32(rs1SRow, rs1SRow, rs1SSubID)
	a.SCmpEqU32(rs1SRow, rdna4.SImm(0))
	a.SCSelectB32(rs1SIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SMulI32Lit(rs1STmp0, rs1SRow, rsdD*4)
	a.SAddCoU32(rs1SWRowLo, rs1SWRtrLo, rs1STmp0)
	a.SAddCoCiU32(rs1SWRowHi, rs1SWRtrHi, rdna4.SImm(0))

	a.VDualMovB32(rs1VAccA, rdna4.SImm(0), rs1VAccB, rdna4.SImm(0))
	a.VDualMovB32(rs1VShAccA, rdna4.SImm(0), rs1VShAccB, rdna4.SImm(0))

	a.SClause(1)
	a.GlobalLoadB128Ex(rs1VPrefW+0, rs1VOff0, rs1SWRowLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(rs1VPrefW+4, rs1VOff0, rs1SWRowLo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
}

func emitRouterShDotT1Iter(a *rdna4.Asm, iter uint32) {
	baseOff := int32(iter * 1024)
	a.SWaitLoadCnt(0)
	for i := range uint32(8) {
		a.VMovB32(rs1VCurW+i, rdna4.VReg(rs1VPrefW+i))
	}

	a.SClause(1)
	a.GlobalLoadB128(rs1VX0+0, rs1VOff0, rs1SXLo, baseOff)
	a.GlobalLoadB128(rs1VX0+4, rs1VOff0, rs1SXLo, baseOff+512)

	a.SCmpEqU32(rs1SIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("t1_sk_shld_%d", iter))
	a.SClause(1)
	a.GlobalLoadB128(rs1VShW+0, rs1VOff0, rs1SWShLo, baseOff)
	a.GlobalLoadB128(rs1VShW+4, rs1VOff0, rs1SWShLo, baseOff+512)
	a.Label(fmt.Sprintf("t1_sk_shld_%d", iter))

	if iter < 9 {
		nxtOff := int32((iter + 1) * 1024)
		a.SClause(1)
		a.GlobalLoadB128Ex(rs1VPrefW+0, rs1VOff0, rs1SWRowLo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(rs1VPrefW+4, rs1VOff0, rs1SWRowLo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.SWaitLoadCnt(2)
	} else {
		a.SWaitLoadCnt(0)
	}

	for k := uint32(0); k < 8; k += 2 {
		a.VDualFmacF32(rs1VAccA, rdna4.VReg(rs1VCurW+k), rs1VX0+k, rs1VAccB, rdna4.VReg(rs1VCurW+k+1), rs1VX0+k+1)
	}
	a.SCmpEqU32(rs1SIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("t1_sk_sh_%d", iter))
	for k := uint32(0); k < 8; k += 2 {
		a.VDualFmacF32(rs1VShAccA, rdna4.VReg(rs1VShW+k), rs1VX0+k, rs1VShAccB, rdna4.VReg(rs1VShW+k+1), rs1VX0+k+1)
	}
	a.Label(fmt.Sprintf("t1_sk_sh_%d", iter))
}

func emitRouterShDotT1Epilogue(a *rdna4.Asm) {
	a.VDualAddF32(rs1VAccA, rdna4.VReg(rs1VAccA), rs1VAccB, rs1VShAccA, rdna4.VReg(rs1VShAccA), rs1VShAccB)
	rdna4.EmitWave32ReduceSumF32(a, rs1VAccA, rs1VTmp0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(rs1STmp0, rs1SRow, rdna4.SImm(2))
	a.VMovB32(rs1VTmp0, rs1STmp0)
	a.GlobalStoreB32(rs1VTmp0, rs1VAccA, rs1SRtrOutLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SCmpEqU32(rs1SIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("t1_epilog_done")
	rdna4.EmitWave32ReduceSumF32(a, rs1VShAccA, rs1VTmp0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(rs1VTmp0, rdna4.SImm(0))
	a.GlobalStoreB32(rs1VTmp0, rs1VShAccA, rs1SShOutLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("t1_epilog_done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()
}
