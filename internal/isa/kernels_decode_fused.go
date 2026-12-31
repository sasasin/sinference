package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// DecodeHCDownSiLUPushConst is the 32-byte kernarg for DecodeHCDownSiLUSpec.
type DecodeHCDownSiLUPushConst struct {
	WAddr uint64
	XAddr uint64
	YAddr uint64
	Rows  uint32 // 320
	Cols  uint32 // 10240
}

// DecodeHCUpMixPushConst is the 40-byte kernarg for DecodeHCUpMixSpec.
type DecodeHCUpMixPushConst struct {
	WUpAddr   uint64 // [10240, 320] Q8_0 SoA
	LoAddr    uint64 // [T, 320] F32
	XNAddr    uint64 // [T, 10240] F32
	XAddr     uint64 // [T, 2560] F32
	XHostAddr uint64 // [T, 2560] F32 (only written when writeHostX=true)
}

// DecodeRouterShDotPushConst is the 40-byte kernarg for DecodeRouterShDotSpec.
type DecodeRouterShDotPushConst struct {
	XAddr         uint64 // [T, 2560] F32
	WRouterAddr   uint64 // [512, 2560] F32
	RouterOutAddr uint64 // [T, 512] F32
	WShDotAddr    uint64 // [2560] F32
	ShDotOutAddr  uint64 // [T] F32
}

// DecodeHCUpMixDynPushConst is the 48-byte kernarg for DecodeHCUpMixWMMADynSpec (T=1..16).
type DecodeHCUpMixDynPushConst struct {
	WUpAddr   uint64 // [10240, 320] Q8_0 SoA
	LoAddr    uint64 // [T, 320] F32
	XNAddr    uint64 // [T, 10240] F32
	XAddr     uint64 // [T, 2560] F32
	XHostAddr uint64 // [T, 2560] F32 (only written when writeHostX=true)
	BatchT    uint32 // 1..16
	Pad       uint32
}

// DecodeRouterShDotDynPushConst is the 48-byte kernarg for DecodeRouterShDotDynSpec (T=1..16).
type DecodeRouterShDotDynPushConst struct {
	XAddr         uint64 // [T, 2560] F32
	WRouterAddr   uint64 // [512, 2560] F32
	RouterOutAddr uint64 // [T, 512] F32
	WShDotAddr    uint64 // [2560] F32
	ShDotOutAddr  uint64 // [T] F32
	BatchT        uint32 // 1..16
	Pad           uint32
}

// DecodeHCWriteNormDownDynPushConst is the 128-byte kernarg for single-dispatch T=1..16
// (optionally fused) HCWriteNorm + HCDownSiLU + optional HCInject.
type DecodeHCWriteNormDownDynPushConst struct {
	RAddr       uint64  // 0x00: [T, 10240] F32
	XNAddr      uint64  // 0x08: [T, 10240] F32
	NormWAddr   uint64  // 0x10: [10240] F32
	PrevOutAddr uint64  // 0x18: [T, 2560] F32
	PrevInjAddr uint64  // 0x20: [T, 4] F32
	ESPDirAddr  uint64  // 0x28: [2560] F32
	ESPFlagAddr uint64  // 0x30: [1] u32
	CPUMissAddr uint64  // 0x38: [T, 2560] F32
	MoEHdrAddr  uint64  // 0x40: MegaMoEHeader
	WDownAddr   uint64  // 0x48: [320, 10240] Q8_0 SoA
	YDownAddr   uint64  // 0x50: [T, 320] F32
	WInjAddr    uint64  // 0x58: [4, 10240] BF16 (0 = skip)
	YInjAddr    uint64  // 0x60: [T, 4] F32
	BarAddr     uint64  // 0x68: 64 B VRAM GlobalBarrier
	BatchT      uint32  // 0x70: 1..16
	HasPrev     uint32  // 0x74: bit0=hasPrev, bit1=addMiss, bit2=checkMoEHdr
	ESPScale    float32 // 0x78
	Pad         uint32  // 0x7C
}

// DecodeSharedGateUpDynPushConst is the 40-byte kernarg for dynamic-T SharedGate+Up+SwiGLU.
type DecodeSharedGateUpDynPushConst struct {
	XAddr        uint64 // 0x00: [T, 2560] F32
	WShGateAddr  uint64 // 0x08: [640, 2560] Q8_0 SoA
	WShUpAddr    uint64 // 0x10: [640, 2560] Q8_0 SoA
	ShHidOutAddr uint64 // 0x18: [T, 640] F32
	BatchT       uint32 // 0x20: 1..16
	Pad          uint32 // 0x24
}

// DecodeSharedGateUpPushConst is the 32-byte kernarg for DecodeSharedGateUpSwiGLUSpec.
type DecodeSharedGateUpPushConst struct {
	XAddr        uint64 // [T, 2560] F32
	WShGateAddr  uint64 // [640, 2560] Q8_0 SoA
	WShUpAddr    uint64 // [640, 2560] Q8_0 SoA
	ShHidOutAddr uint64 // [T, 640] F32
}

// DecodeHCDownSiLUSpec computes Y[t, r] = SiLU(0.25 * (W_q8_soa[r] . X[t])) for hc_*_down [320 x 10240].
// Grid = (320, 1, 1), local_size_x = 128.
func DecodeHCDownSiLUSpec(batchT int) rdna4.KernelSpec {
	return BuildDecodeHCDownSiLURawSpec(batchT)
}

// DecodeHCUpMixSpec fuses hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d] (and optionally XHost[t, d]).
// Grid = (640, 1, 1), local_size_x = 128.
func DecodeHCUpMixSpec(batchT int, writeHostX bool) rdna4.KernelSpec {
	return BuildDecodeHCUpMixRawSpec(batchT, writeHostX)
}

// DecodeRouterShDotSpec computes Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
// Grid = (512, 1, 1), local_size_x = 64.
func DecodeRouterShDotSpec(batchT int) rdna4.KernelSpec {
	return BuildDecodeRouterShDotRawSpec(batchT)
}

// DecodeHCUpMixWMMADynSpec returns the single-dispatch dynamic-T (T=1..16) WMMA HCUp+Mix raw ISA kernel.
// Grid = (160, 1, 1), local_size_x = 128.
func DecodeHCUpMixWMMADynSpec(writeHostX bool) rdna4.KernelSpec {
	return BuildDecodeHCUpMixWMMADynRawSpec(writeHostX)
}

// DecodeRouterShDotDynSpec returns the single-dispatch dynamic-T (T=1..16) Router+ShDot raw ISA kernel.
// Grid = (128, 1, 1), local_size_x = 256.
func DecodeRouterShDotDynSpec() rdna4.KernelSpec {
	return BuildDecodeRouterShDotDynRawSpec()
}

// DecodeHCWriteNormDownInjDynSpec returns the single-dispatch fused HCWriteNorm + HCDownSiLU + optional HCInject kernel.
// Grid = (64, 1, 1), local_size_x = 320 (uses GlobalBarrier on BarAddr).
func DecodeHCWriteNormDownInjDynSpec() rdna4.KernelSpec {
	return BuildDecodeHCWriteNormDownSiLUDynRawSpec(true)
}

// DecodeSharedGateUpSwiGLUDynSpec returns the single-dispatch dynamic-T (T=1..16) SharedGate+Up+SwiGLU raw ISA kernel.
// Grid = (160, 1, 1), local_size_x = 128.
func DecodeSharedGateUpSwiGLUDynSpec() rdna4.KernelSpec {
	return BuildDecodeSharedGateUpSwiGLUDynRawSpec()
}

// DecodeSharedGateUpSwiGLUSpec fuses SharedGate + SharedUp + SwiGLU (640 x 2560 Q8_0 SoA -> scShHid).
// Grid = (160, 1, 1), local_size_x = 128.
func DecodeSharedGateUpSwiGLUSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	pcOffs := []uint32{0, 8, 16, 24}
	kb := NewKB(fmt.Sprintf("decode_shared_gate_up_swiglu_t%d", batchT), 128, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()
	smemV4 := kb.DeclareSharedVec4F32(uint32(batchT * 64))

	xAddr := kb.ArgU64(0)
	wShGateAddr := kb.ArgU64(1)
	wShUpAddr := kb.ArgU64(2)
	shHidAddr := kb.ArgU64(3)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c10 := kb.U32(10)
	c24 := kb.U32(24)
	c63 := kb.U32(63)
	c128 := kb.U32(128)
	colsV4 := kb.U32(D / 4)
	tileV4Total := kb.U32(uint32(batchT * 64))
	rowBytesQ8 := kb.U64(uint64(D/32) * 34)
	scaleBytesQ8 := kb.U64(uint64(D/32) * 2)

	row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
	gBase := kb.IAddU64(wShGateAddr, rOff)
	uBase := kb.IAddU64(wShUpAddr, rOff)
	gQs := kb.IAddU64(gBase, scaleBytesQ8)
	uQs := kb.IAddU64(uBase, scaleBytesQ8)

	bLane := kb.Shr(lane, kb.C3)
	wInBlk := kb.BitAnd(lane, kb.C7)

	initAccs := make([]ir.Val, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}
	partials := kb.ForU32AccumN(kb.C0, c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
		tileBaseV4 := kb.Shl(tile, kb.C6)
		tileBaseB := kb.Shl(tile, kb.C3)
		kb.ForU32(lid, tileV4Total, c128, func(idx ir.Val) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreShared(smemV4, idx, kb.LoadVec4F32(xAddr, gIdx))
		})
		kb.WorkgroupBarrier()

		cur := make([]ir.Val, 2*batchT)
		copy(cur, accs)
		for bStep := range uint32(2) {
			locB := bLane
			if bStep == 1 {
				locB = kb.IAdd(bLane, kb.C4)
			}
			b := kb.IAdd(tileBaseB, locB)
			locIdx := kb.IAdd(kb.Shl(locB, kb.C3), wInBlk)
			gIdx := kb.IAdd(tileBaseV4, locIdx)
			decodeSharedGateUpStep(kb, smemV4, sguStepArgs{
				gBase: gBase, uBase: uBase, gQs: gQs, uQs: uQs,
				b: b, locIdx: locIdx, gIdx: gIdx, c24: c24, batchT: batchT,
			}, cur)
		}
		kb.WorkgroupBarrier()
		return cur
	})

	for t := 0; t < batchT; t++ {
		gSum := kb.SubgroupFAdd(partials[t])
		uSum := kb.SubgroupFAdd(partials[batchT+t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*640))
			}
			kb.StoreF32(shHidAddr, yIdx, kb.FMul(kb.SiLU(gSum), uSum))
		})
	}
	return kb.Build()
}

type sguStepArgs struct {
	gBase, uBase, gQs, uQs ir.Val
	b, locIdx, gIdx, c24   ir.Val
	batchT                 int
}

func decodeSharedGateUpStep(kb *KB, smemV4 ir.SharedArray, args sguStepArgs, cur []ir.Val) {
	rawDg := kb.LoadU16(args.gBase, args.b)
	rawDu := kb.LoadU16(args.uBase, args.b)
	gw := kb.LoadU32(args.gQs, args.gIdx)
	uw := kb.LoadU32(args.uQs, args.gIdx)
	dg := kb.UnpackFP16Low(rawDg)
	du := kb.UnpackFP16Low(rawDu)
	gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
	gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
	gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
	gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, args.c24, kb.C8))
	uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
	uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
	uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
	uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, args.c24, kb.C8))

	for t := 0; t < args.batchT; t++ {
		sIdx := args.locIdx
		if t > 0 {
			sIdx = kb.IAdd(args.locIdx, kb.U32(uint32(t*64)))
		}
		xv := kb.LoadShared(smemV4, sIdx)
		x0 := kb.Extract(xv, 0)
		x1 := kb.Extract(xv, 1)
		x2 := kb.Extract(xv, 2)
		x3 := kb.Extract(xv, 3)

		gs := kb.FMul(gq0, x0)
		gs = kb.FMA(gq1, x1, gs)
		gs = kb.FMA(gq2, x2, gs)
		gs = kb.FMA(gq3, x3, gs)
		cur[t] = kb.FMA(dg, gs, cur[t])

		us := kb.FMul(uq0, x0)
		us = kb.FMA(uq1, x1, us)
		us = kb.FMA(uq2, x2, us)
		us = kb.FMA(uq3, x3, us)
		cur[args.batchT+t] = kb.FMA(du, us, cur[args.batchT+t])
	}
}
