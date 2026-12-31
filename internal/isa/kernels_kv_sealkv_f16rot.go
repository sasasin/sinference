package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealAttnF16RotPushConst (72 bytes) for QSAPrefillAttnF16RotSpec.
type SealAttnF16RotPushConst struct {
	QFullAddr         uint64 // 0
	StageKAddr        uint64 // 8:  [capP, 2 kvh, 4 cells, 128 u32] exact rotated FP16 K'
	StageVAddr        uint64 // 16: [capP, 2 kvh, 4 cells, 128 u32] exact rotated FP16 V'
	SelAddr           uint64 // 24
	WidthsAddr        uint64 // 32
	OutAddr           uint64 // 40
	OutScaleAddr      uint64 // 48
	PageToStageAddr   uint64 // 56: optional [maxPages] u32 (0 = linear identity dstSlot = logPage)
	SelStrideAndFlags uint32 // 64: bits 0..15 = SelStride, bits 16..19 = PadMode (0=F32, 1=FP16, 2=S8)
	Pad               uint32 // 68
}

type sealAttnF16RotBuilder struct {
	kb *KB

	c16  ir.Val
	c18  ir.Val
	c132 ir.Val

	smemKV   ir.SharedArray
	smemPart ir.SharedArray
	smemP    ir.SharedArray
	smemSc   ir.SharedArray

	vCh      ir.LocalVar
	vEffPage ir.LocalVar
	vAcc     [2][8]ir.LocalVar

	kvh, tok, lid, lane, subID ir.Val

	qFullF32, stageKV4, stageVV4 ir.Val
	selBuf, widthsBuf            ir.Val
	outAddr, outScBuf            ir.Val
	p2StageAddr                  ir.Val
	selStride                    ir.Val
	outIsF16, outIsS8            ir.Val
	hasP2Stage                   ir.Val

	c12, c15, c32, c72, c256, c384, c512 ir.Val
	c6144, c12288, cFF                   ir.Val
	cf127, cfNeg127, cfInv127, cfTiny    ir.Val
	cfScaleLog2, cfNegInf                ir.Val

	qTokBase, kvhQStart, isEvenLane, halfLane ir.Val
	subN, subK, subKU32Off                    ir.Val
	mQ                                        [4]ir.Val
	width, selBase, tokJ, c                   ir.Val
	isTokLeader, laneGrpBase, smDstBase       ir.Val
	subNRowOff, rnLane, rmBase                ir.Val
	subPartBase, j32Wave                      ir.Val
}

func (b *sealAttnF16RotBuilder) init() {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKB("qsa_prefill_attn_f16_rot", localX, pcTypes, pcOffs)
	b.kb = kb

	b.c16 = kb.C16
	b.c18 = kb.U32(18)
	b.c132 = kb.U32(132)

	b.smemKV = kb.DeclareSharedU32(32 * 132)
	b.smemPart = kb.DeclareSharedF32(4 * 12 * 32)
	b.smemP = kb.DeclareSharedU32(16 * 18)
	b.smemSc = kb.DeclareSharedF32(64)

	b.vCh = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffPage = kb.DeclareLocal(ir.TU32, kb.C0)
	for tn := range 2 {
		for e := range 8 {
			b.vAcc[tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	b.kvh = kb.WGIdX()
	b.tok = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)

	b.qFullF32 = kb.ArgU64(0)
	b.stageKV4 = kb.ArgU64(1)
	b.stageVV4 = kb.ArgU64(2)
	b.selBuf = kb.ArgU64(3)
	b.widthsBuf = kb.ArgU64(4)
	b.outAddr = kb.ArgU64(5)
	b.outScBuf = kb.ArgU64(6)
	b.p2StageAddr = kb.ArgU64(7)
	strideFlags := kb.ArgU32(8)

	b.selStride = kb.BitAnd(strideFlags, kb.U32(0xFFFF))
	padMode := kb.BitAnd(kb.Shr(strideFlags, b.c16), kb.U32(0xF))
	b.outIsF16 = kb.IEq(padMode, kb.C1)
	b.outIsS8 = kb.IEq(padMode, kb.C2)
	b.hasP2Stage = kb.INeU64(b.p2StageAddr, kb.U64(0))

	b.c12 = kb.U32(12)
	b.c15 = kb.U32(15)
	b.c32 = kb.C32
	b.c72 = kb.U32(72)
	b.c256 = kb.U32(256)
	b.c384 = kb.U32(384)
	b.c512 = kb.U32(512)
	b.c6144 = kb.U32(24 * 256)
	b.c12288 = kb.U32(24 * 512)
	b.cFF = kb.U32(0xFF)
	b.cf127 = kb.F32(127.0)
	b.cfNeg127 = kb.F32(-127.0)
	b.cfInv127 = kb.F32(1.0 / 127.0)
	b.cfTiny = kb.F32(1e-30)
	b.cfScaleLog2 = kb.F32(float32(math.Log2E / math.Sqrt(256.0)))
	b.cfNegInf = kb.F32(-3.4028234e38)
}

func (b *sealAttnF16RotBuilder) initLDSAndLoadQ() {
	kb := b.kb
	kb.If(kb.ULt(b.lid, b.c16), func() {
		kb.StoreShared(b.smemSc, b.lid, b.cfNegInf)
		kb.StoreShared(b.smemSc, kb.IAdd(b.c16, b.lid), kb.CF0)
		kb.StoreShared(b.smemSc, kb.IAdd(b.c32, b.lid), kb.CF0)
	})
	kb.If(kb.ULt(b.lid, b.c72), func() {
		kb.StoreShared(b.smemP, kb.IAdd(kb.U32(12*18), b.lid), kb.C0)
	})
	qPadRow0 := kb.IAdd(b.c12, kb.Shr(b.lid, kb.C7))
	qPadCol := kb.BitAnd(b.lid, kb.U32(127))
	kb.StoreShared(b.smemKV, kb.IAdd(kb.IMul(qPadRow0, b.c132), qPadCol), kb.C0)
	kb.StoreShared(b.smemKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), b.c132), qPadCol), kb.C0)

	b.qTokBase = kb.IMul(b.tok, b.c12288)
	b.kvhQStart = kb.IMul(b.kvh, b.c12)
	b.isEvenLane = kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	b.halfLane = kb.Shr(b.lane, kb.C1)
	kb.If(kb.ULt(b.subID, kb.C6), func() {
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(b.subID, kb.C1), hi)
			qh := kb.IAdd(b.kvhQStart, hLocal)
			qHeadBase := kb.IAdd(b.qTokBase, kb.IMul(qh, b.c512))
			var qv [8]ir.Val
			for j := range uint32(8) {
				qv[j] = kb.LoadF32(b.qFullF32, kb.IAdd(qHeadBase, kb.IAdd(b.lane, kb.U32(j*32))))
			}
			qRot := emitSealRHT256Fwd(kb, b.lane, qv)
			rowBase := kb.IMul(hLocal, b.c132)
			for j := range uint32(8) {
				partner := kb.SubgroupShuffleXor(qRot[j], kb.C1)
				kb.If(b.isEvenLane, func() {
					kb.StoreShared(b.smemKV, kb.IAdd(rowBase, kb.IAdd(kb.U32(j*16), b.halfLane)), kb.PackHalf2x16(qRot[j], partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	b.subN = kb.Shr(b.subID, kb.C2)
	b.subK = kb.BitAnd(b.subID, kb.C3)
	b.subKU32Off = kb.Shl(b.subK, kb.C5)
	for ks := range uint32(4) {
		b.mQ[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemKV, kb.IAdd(b.subKU32Off, kb.U32(ks*8)), b.c132, ir.WMMARowMajor)
	}
	kb.WorkgroupBarrier()

	b.width = kb.LoadU32(b.widthsBuf, b.tok)
	b.selBase = kb.IMul(b.tok, b.selStride)
	b.tokJ = kb.Shr(b.lid, kb.C3)
	b.c = kb.BitAnd(b.lid, kb.C7)
	b.isTokLeader = kb.IEq(b.c, kb.C0)
	b.laneGrpBase = kb.BitAnd(b.lane, kb.U32(0xFFFFFFF8))
	b.smDstBase = kb.IAdd(kb.IMul(b.tokJ, b.c132), kb.Shl(b.c, kb.C4))
}

func (b *sealAttnF16RotBuilder) loadSideToLDS(jValid, cellHead, srcV4 ir.Val) {
	kb := b.kb
	kb.IfElse(jValid, func() {
		vecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(b.c, kb.C2))
		for vi := range uint32(4) {
			v4 := kb.LoadVec4U32(srcV4, kb.IAdd(vecBase, kb.U32(vi)))
			for wi := range uint32(4) {
				kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, kb.U32(vi*4+wi)), kb.Extract(v4, wi))
			}
		}
	}, func() {
		kb.ForU32(kb.C0, b.c16, kb.C1, func(wi ir.Val) {
			kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, wi), kb.C0)
		})
	})
}

func (b *sealAttnF16RotBuilder) emitOnlineSoftmax(b0 ir.Val) {
	kb := b.kb
	kb.If(kb.ULt(b.subID, kb.C6), func() {
		okJ := kb.ULt(kb.IAdd(b0, b.lane), b.width)
		for hi := range uint32(2) {
			h := kb.IAdd(kb.Shl(b.subID, kb.C1), kb.U32(hi))
			hOff := kb.IAdd(kb.Shl(h, kb.C5), b.lane)
			s0 := kb.LoadShared(b.smemPart, hOff)
			s1 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, b.c384))
			s2 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, kb.U32(768)))
			s3 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, kb.U32(1152)))
			dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
			lv := kb.Select(okJ, kb.FMul(dot, b.cfScaleLog2), b.cfNegInf)

			oldM := kb.LoadShared(b.smemSc, h)
			oldL := kb.LoadShared(b.smemSc, kb.IAdd(b.c16, h))
			newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
			alpha := kb.Exp2(kb.FSub(oldM, newM))
			p := kb.Select(okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
			newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

			kb.If(kb.IEq(b.lane, kb.C0), func() {
				kb.StoreShared(b.smemSc, h, newM)
				kb.StoreShared(b.smemSc, kb.IAdd(b.c16, h), newL)
				kb.StoreShared(b.smemSc, kb.IAdd(b.c32, h), alpha)
			})
			partnerP := kb.SubgroupShuffleXor(p, kb.C1)
			kb.If(b.isEvenLane, func() {
				kb.StoreShared(b.smemP, kb.IAdd(kb.IMul(h, b.c18), b.halfLane), kb.PackHalf2x16(p, partnerP))
			})
		}
	})
}

func (b *sealAttnF16RotBuilder) emitTileLoop() {
	kb := b.kb
	b.subNRowOff = kb.IMul(kb.Shl(b.subN, kb.C4), b.c132)
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.subPartBase = kb.IMul(b.subK, b.c384)
	b.j32Wave = kb.IAdd(kb.Shl(b.subN, kb.C4), b.rnLane)

	kb.ForU32(kb.C0, b.width, b.c32, func(b0 ir.Val) {
		si := kb.IAdd(b0, b.tokJ)
		jValid := kb.ULt(si, b.width)
		siSafe := kb.Select(jValid, si, kb.C0)
		kb.If(b.isTokLeader, func() {
			sl := kb.LoadU32NT(b.selBuf, kb.IAdd(b.selBase, siSafe))
			logPage := kb.Shr(sl, kb.C2)
			kb.StoreLocal(b.vEffPage, logPage)
			kb.If(b.hasP2Stage, func() {
				kb.StoreLocal(b.vEffPage, kb.LoadU32(b.p2StageAddr, logPage))
			})
			ep := kb.LoadLocal(b.vEffPage)
			kb.StoreLocal(b.vCh, kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), b.kvh), kb.C2), kb.BitAnd(sl, kb.C3)))
		})
		ch := kb.SubgroupShuffle(kb.LoadLocal(b.vCh), b.laneGrpBase)

		b.loadSideToLDS(jValid, ch, b.stageKV4)
		kb.WorkgroupBarrier()

		accQK := kb.WMMAZero(ir.TMatC_F32)
		for ks := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(b.subNRowOff, kb.IAdd(b.subKU32Off, kb.U32(ks*8))), b.c132, ir.WMMAColMajor)
			accQK = kb.WMMAMulAdd(b.mQ[ks], mB, accQK)
		}
		for e := range uint32(8) {
			h := kb.IAdd(b.rmBase, kb.U32(e))
			kb.If(kb.ULt(h, b.c12), func() {
				kb.StoreShared(b.smemPart, kb.IAdd(b.subPartBase, kb.IAdd(kb.Shl(h, kb.C5), b.j32Wave)), kb.WMMAExtract(accQK, e))
			})
		}
		kb.WorkgroupBarrier()

		b.loadSideToLDS(jValid, ch, b.stageVV4)
		b.emitOnlineSoftmax(b0)
		kb.WorkgroupBarrier()

		var accPV [2]ir.Val
		accPV[0] = kb.WMMAZero(ir.TMatC_F32)
		accPV[1] = kb.WMMAZero(ir.TMatC_F32)
		subDU32 := kb.Shl(b.subID, kb.C4)
		for ks := range uint32(2) {
			mP := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemP, kb.U32(ks*8), b.c18, ir.WMMARowMajor)
			vRowOff := kb.IMul(kb.U32(ks*16), b.c132)
			for tn := range uint32(2) {
				mV := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.U32(tn*8))), b.c132, ir.WMMARowMajor)
				accPV[tn] = kb.WMMAMulAdd(mP, mV, accPV[tn])
			}
		}
		for e := range uint32(8) {
			h := kb.IAdd(b.rmBase, kb.U32(e))
			al := kb.LoadShared(b.smemSc, kb.IAdd(b.c32, h))
			for tn := range uint32(2) {
				prev := kb.LoadLocal(b.vAcc[tn][e])
				kb.StoreLocal(b.vAcc[tn][e], kb.FMA(prev, al, kb.WMMAExtract(accPV[tn], e)))
			}
		}
		kb.WorkgroupBarrier()
	})
}

type sealEpilogueCtx struct {
	outTokBase   ir.Val
	outScTokBase ir.Val
	isS8Leader   ir.Val
	s8WordInGrp  ir.Val
}

func (b *sealAttnF16RotBuilder) emitEpilogueStore(ep sealEpilogueCtx, qh ir.Val, outV [8]ir.Val, maxPart ir.Val) {
	kb := b.kb
	outHeadBase := kb.IAdd(ep.outTokBase, kb.Shl(qh, kb.C8))
	kb.IfElse(b.outIsS8, func() {
		maxAbs := kb.SubgroupFMax(maxPart)
		scOut := kb.FMul(maxAbs, b.cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, b.cfTiny), kb.FDiv(b.cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreF32(b.outScBuf, kb.IAdd(ep.outScTokBase, qh), scOut)
		})
		outHeadU32 := kb.Shr(outHeadBase, kb.C2)
		for j := range uint32(8) {
			s := kb.F32ToClampedS8(kb.FMul(outV[j], invSc), b.cfNeg127, b.cf127)
			b0 := kb.BitAnd(kb.BitcastU32(s), b.cFF)
			b1 := kb.SubgroupShuffleXor(b0, kb.C1)
			b2 := kb.SubgroupShuffleXor(b0, kb.C2)
			b3 := kb.SubgroupShuffleXor(b0, kb.C3)
			pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, b.c16), kb.Shl(b3, kb.U32(24))))
			kb.If(ep.isS8Leader, func() {
				kb.StoreU32(b.outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*8), ep.s8WordInGrp)), pk)
			})
		}
	}, func() {
		kb.IfElse(b.outIsF16, func() {
			outHeadU32 := kb.Shr(outHeadBase, kb.C1)
			for j := range uint32(8) {
				partner := kb.SubgroupShuffleXor(outV[j], kb.C1)
				kb.If(b.isEvenLane, func() {
					kb.StoreU32(b.outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*16), b.halfLane)), kb.PackHalf2x16(outV[j], partner))
				})
			}
		}, func() {
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				kb.StoreF32(b.outAddr, kb.IAdd(outHeadBase, d), outV[j])
			}
		})
	})
}

func (b *sealAttnF16RotBuilder) emitEpilogue() {
	kb := b.kb
	for e := range uint32(8) {
		h := kb.IAdd(b.rmBase, kb.U32(e))
		kb.If(kb.ULt(h, b.c12), func() {
			totL := kb.LoadShared(b.smemSc, kb.IAdd(b.c16, h))
			invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8)
			for tn := range uint32(2) {
				a := kb.LoadLocal(b.vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(b.subID, kb.C5), kb.U32(tn*16)), b.rnLane)
				kb.StoreShared(b.smemKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(b.subID, kb.C6), func() {
		outTokBase := kb.IMul(b.tok, b.c6144)
		outScTokBase := kb.IMul(b.tok, kb.U32(24))
		isS8Leader := kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(b.lane, kb.C2)
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(b.subID, kb.C1), hi)
			qh := kb.IAdd(b.kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]ir.Val
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadShared(b.smemKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, b.lane, merged)

			gateBase := kb.IAdd(kb.IAdd(b.qTokBase, kb.IMul(qh, b.c512)), b.c256)
			var outV [8]ir.Val
			maxPart := kb.CF0
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				ov := kb.FMul(unrot[j], kb.Sigmoid(kb.LoadF32(b.qFullF32, kb.IAdd(gateBase, d))))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}
			b.emitEpilogueStore(sealEpilogueCtx{outTokBase, outScTokBase, isS8Leader, s8WordInGrp}, qh, outV, maxPart)
		})
	})
}

// QSAPrefillAttnF16RotSpec is an ultra-compact 12:1 GQA FP16-WMMA Prefill Attention kernel
// reading lossless rotated FP16 K'/V' directly from GDDR6/L3 staging (staged by SealStageToFP16Rot).
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnF16RotSpec() rdna4.KernelSpec {
	var b sealAttnF16RotBuilder
	b.init()
	b.initLDSAndLoadQ()
	b.emitTileLoop()
	b.emitEpilogue()
	return b.kb.Build()
}
