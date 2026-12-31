package ir

import "github.com/sasasin/sinference/internal/rdna4"

// emitUDivMod computes exact 32-bit unsigned q = a / b and r = a % b via FP64
// reciprocal + 1-step integer exactness correction (100% exact for all u32).
func (c *compiler) emitUDivMod(dstQ, dstR, va, vb uint32) {
	a := c.a
	da := c.vt(0)
	db := c.vt(2)
	rb := c.vt(4)
	tmp := c.vt(6)
	one := c.vt(10)

	a.VMovB32(one, rdna4.SImm(0))
	a.VMovB32Lit(one+1, 0x3FF00000)
	a.VCvtF64U32(da, rdna4.VReg(va))
	a.VCvtF64U32(db, rdna4.VReg(vb))
	a.VRcpF64(rb, rdna4.VReg(db))
	a.VFmaF64Mod(tmp, rdna4.VReg(db), rdna4.VReg(rb), rdna4.VReg(one), rdna4.NegSrc0)
	a.VFmaF64(rb, rdna4.VReg(tmp), rdna4.VReg(rb), rdna4.VReg(rb))
	a.VMulF64(tmp, rdna4.VReg(da), rb)
	q := c.vt(9)
	a.VCvtU32F64(q, rdna4.VReg(tmp))

	pLo, pHi := c.vt(0), c.vt(1)
	a.VMulLoU32(pLo, rdna4.VReg(q), rdna4.VReg(vb))
	a.VMulHiU32(pHi, rdna4.VReg(q), rdna4.VReg(vb))

	st0, st1 := c.st(0), c.st(1)
	a.VCmpE64(0x4D, st0, rdna4.VReg(pHi), rdna4.SImm(0))
	a.VCmpE64(0x4C, st1, rdna4.VReg(pLo), rdna4.VReg(va))
	a.SOrB32(st0, st0, st1)
	qDec, pDec := c.vt(2), c.vt(3)
	a.VSubRevNcU32(qDec, rdna4.SImm(1), q)
	a.VSubNcU32(pDec, rdna4.VReg(pLo), vb)
	a.VCndMaskB32E64(q, rdna4.VReg(q), rdna4.VReg(qDec), st0)
	a.VCndMaskB32E64(pLo, rdna4.VReg(pLo), rdna4.VReg(pDec), st0)

	rem := c.vt(4)
	a.VSubNcU32(rem, rdna4.VReg(va), pLo)

	a.VCmpE64(0x4E, st0, rdna4.VReg(rem), rdna4.VReg(vb))
	qInc, rDec := c.vt(2), c.vt(3)
	a.VAddNcU32(qInc, rdna4.SImm(1), q)
	a.VSubNcU32(rDec, rdna4.VReg(rem), vb)
	a.VCndMaskB32E64(dstQ, rdna4.VReg(q), rdna4.VReg(qInc), st0)
	a.VCndMaskB32E64(dstR, rdna4.VReg(rem), rdna4.VReg(rDec), st0)
}

func (c *compiler) emitSDiv(dst, va, vb uint32) {
	a := c.a
	signS := c.st(2)
	vtA, vtB, vtQ, vtR := c.vt(12), c.vt(13), c.vt(8), c.vt(7)
	a.VXorB32(vtA, rdna4.VReg(va), vb)
	a.VCmpE64(0x41, signS, rdna4.VReg(vtA), rdna4.SImm(0))
	st0 := c.st(0)
	a.VCmpE64(0x41, st0, rdna4.VReg(va), rdna4.SImm(0))
	a.VSubNcU32(vtB, rdna4.SImm(0), va)
	a.VCndMaskB32E64(vtA, rdna4.VReg(va), rdna4.VReg(vtB), st0)
	a.VCmpE64(0x41, st0, rdna4.VReg(vb), rdna4.SImm(0))
	a.VSubNcU32(vtR, rdna4.SImm(0), vb)
	a.VCndMaskB32E64(vtB, rdna4.VReg(vb), rdna4.VReg(vtR), st0)

	c.emitUDivMod(vtQ, vtR, vtA, vtB)
	a.VSubNcU32(vtR, rdna4.SImm(0), vtQ)
	a.VCndMaskB32E64(dst, rdna4.VReg(vtQ), rdna4.VReg(vtR), signS)
}

func (c *compiler) emitFDiv32(dst, va, vb uint32) {
	a := c.a
	r, errV, q := c.vt(0), c.vt(1), c.vt(2)
	a.VRcpF32(r, rdna4.VReg(vb))
	a.VFmaF32Mod(errV, rdna4.VReg(vb), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	a.VMulF32(q, rdna4.VReg(va), r)
	a.VFmaF32Mod(errV, rdna4.VReg(vb), rdna4.VReg(q), rdna4.VReg(va), rdna4.NegSrc0)
	a.VFmaF32(dst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

func (c *compiler) emitFDiv64(dst, va, vb uint32) {
	a := c.a
	r, errV, q, one := c.vt(0), c.vt(2), c.vt(4), c.vt(6)
	a.VMovB32(one, rdna4.SImm(0))
	a.VMovB32Lit(one+1, 0x3FF00000)
	a.VRcpF64(r, rdna4.VReg(vb))
	for range 2 {
		a.VFmaF64Mod(errV, rdna4.VReg(vb), rdna4.VReg(r), rdna4.VReg(one), rdna4.NegSrc0)
		a.VFmaF64(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	}
	a.VMulF64(q, rdna4.VReg(va), r)
	a.VFmaF64Mod(errV, rdna4.VReg(vb), rdna4.VReg(q), rdna4.VReg(va), rdna4.NegSrc0)
	a.VFmaF64(dst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

// emitWave32Scan computes a Wave32 prefix sum via 5-step Hillis-Steele ds_bpermute_b32.
func (c *compiler) emitWave32Scan(dst, src uint32, isF32, exclusive bool) {
	a := c.a
	lane, peerLane, peerVal, cur := c.vt(0), c.vt(1), c.vt(2), c.vt(3)
	st0 := c.st(0)
	a.VAndB32(lane, rdna4.SImm(31), 0)
	a.VMovB32(cur, rdna4.VReg(src))

	for _, d := range []uint32{1, 2, 4, 8, 16} {
		a.VSubRevNcU32(peerLane, rdna4.SImm(d), lane)
		a.VLshlrevB32(peerLane, rdna4.SImm(2), peerLane)
		a.DSBpermuteB32(peerVal, peerLane, cur)
		a.SWaitDSCnt(0)
		a.VCmpE64(0x4E, st0, rdna4.VReg(lane), rdna4.SImm(d))
		sumV := c.vt(4)
		if isF32 {
			a.VAddF32(sumV, rdna4.VReg(cur), peerVal)
		} else {
			a.VAddNcU32(sumV, rdna4.VReg(cur), peerVal)
		}
		a.VCndMaskB32E64(cur, rdna4.VReg(cur), rdna4.VReg(sumV), st0)
	}

	if exclusive {
		if isF32 {
			a.VSubF32(dst, rdna4.VReg(cur), src)
		} else {
			a.VSubNcU32(dst, rdna4.VReg(cur), src)
		}
	} else {
		a.VMovB32(dst, rdna4.VReg(cur))
	}
}

type wmmaLoadArgs struct {
	dst        uint32
	isShared   bool
	ldsBase    uint32
	baseVal    Val
	elemOffVal Val
	strideVal  Val
	elemBytes  uint32
	width      uint32
}

func (c *compiler) emitWMMALoad(in *Inst, isShared bool) {
	args := wmmaLoadArgs{dst: c.vr(in.Dst), isShared: isShared, width: uint32(in.Type.VGPRWidth())}
	var layout WMMALayout
	if isShared {
		args.ldsBase = in.ImmU32 & 0xFFFFFF
		layout = WMMALayout(in.ImmU32 >> 24)
		args.elemOffVal, args.strideVal = in.Args[0], in.Args[1]
	} else {
		layout = WMMALayout(in.ImmU32)
		args.baseVal, args.elemOffVal, args.strideVal = in.Args[0], in.Args[1], in.Args[2]
	}

	isB := in.Type == TMatB_S8 || in.Type == TMatB_F16 || in.Type == TMatB_BF16 || in.Type == TMatB_FP8
	args.elemBytes = 2
	if in.Type == TMatA_S8 || in.Type == TMatB_S8 || in.Type == TMatA_U8 || in.Type == TMatA_FP8 || in.Type == TMatB_FP8 {
		args.elemBytes = 1
	}
	contiguous := (!isB && layout == WMMARowMajor) || (isB && layout == WMMAColMajor)
	if contiguous {
		c.emitWMMALoadContiguous(args)
		return
	}
	c.emitWMMALoadTransposed(args)
}

func (c *compiler) emitWMMALoadContiguous(args wmmaLoadArgs) {
	a := c.a
	laneIdx, halfK := c.wmmaLaneV, c.wmmaHalfKV
	offE, byteOff := c.vt(0), c.vt(1)
	c.emitWMMALoadStrideMul(offE, laneIdx, args.strideVal)
	if ec, ok := c.tryConst32(args.elemOffVal); !ok || ec != 0 {
		a.VAddNcU32(offE, c.valSrc0(args.elemOffVal, 4), offE)
	}
	a.VAddNcU32(offE, rdna4.VReg(offE), halfK)
	if args.elemBytes == 2 {
		a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
	} else {
		byteOff = offE
	}
	if args.isShared {
		c.emitWMMASharedContigLoad(args, byteOff)
		return
	}
	c.emitWMMAGlobalContigLoad(args, byteOff)
}

func (c *compiler) emitWMMALoadStrideMul(offE, laneIdx uint32, strideVal Val) {
	a := c.a
	if sc, ok := c.tryConst32(strideVal); ok && sc > 0 && (sc&(sc-1)) == 0 {
		a.VLshlrevB32(offE, rdna4.SImm(pow2Shift(sc)), laneIdx)
	} else if enc, ok := c.tryInlineOrSGPR(strideVal); ok {
		a.VMulLoU32(offE, enc, rdna4.VReg(laneIdx))
	} else if sc, ok := c.tryConst32(strideVal); ok {
		a.VMulLoU32Lit(offE, rdna4.VReg(laneIdx), sc)
	} else {
		a.VMulLoU32(offE, rdna4.VReg(laneIdx), rdna4.VReg(c.valV(strideVal, 4)))
	}
}

func (c *compiler) emitWMMASharedContigLoad(args wmmaLoadArgs, byteOff uint32) {
	byteOff, lb := c.adjustSharedOffset(byteOff, args.ldsBase)
	if args.elemBytes == 1 {
		c.a.DSLoadB64(args.dst, byteOff, lb)
	} else {
		c.a.DSLoadB128(args.dst, byteOff, lb)
	}
	c.markDSDst(args.dst, args.width)
}

func (c *compiler) emitWMMAGlobalContigLoad(args wmmaLoadArgs, byteOff uint32) {
	var vAddr, sBase uint32
	if sr := c.argSReg[args.baseVal]; sr >= 0 {
		vAddr, sBase = byteOff, uint32(sr)
	} else {
		baseU64R := c.valV(args.baseVal, 4)
		addr := c.vt(2)
		c.a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
		c.a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
		vAddr, sBase = addr, rdna4.VGlobalSAddrOff
	}
	if args.elemBytes == 1 {
		c.a.GlobalLoadB64(args.dst, vAddr, sBase, 0)
	} else {
		c.a.GlobalLoadB128(args.dst, vAddr, sBase, 0)
	}
	c.markLoadDst(args.dst, args.width)
}

func (c *compiler) emitWMMALoadTransposed(args wmmaLoadArgs) {
	if args.isShared {
		c.flushDSWait()
	} else {
		c.flushLoadWait()
	}
	var baseU64R uint32
	if !args.isShared {
		baseU64R = c.valV(args.baseVal, 6)
	}
	elemOffR := c.valV(args.elemOffVal, 8)
	strideR := c.valV(args.strideVal, 10)
	if args.elemBytes == 1 {
		c.emitWMMAGatherPack(args, baseU64R, elemOffR, strideR, 2, 4)
		return
	}
	c.emitWMMAGatherPack(args, baseU64R, elemOffR, strideR, 4, 2)
}

func (c *compiler) emitWMMAGatherPack(args wmmaLoadArgs, baseU64R, elemOffR, strideR, words, lanesPerWord uint32) {
	a := c.a
	offE, byteOff, tmpE, tmpVal := c.vt(0), c.vt(1), c.vt(2), c.vt(3)
	laneIdx, halfK := c.wmmaLaneV, c.wmmaHalfKV
	for w := range words {
		a.VMovB32(args.dst+w, rdna4.SImm(0))
		for idx := range lanesPerWord {
			ki := w*lanesPerWord + idx
			a.VAddNcU32(tmpE, rdna4.SImm(ki), halfK)
			a.VMulLoU32(offE, rdna4.VReg(tmpE), rdna4.VReg(strideR))
			a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
			if args.elemBytes == 1 {
				a.VAddNcU32(byteOff, rdna4.VReg(offE), laneIdx)
			} else {
				a.VAddNcU32(offE, rdna4.VReg(offE), laneIdx)
				a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
			}
			c.emitWMMAScalarLoadWait(args, baseU64R, byteOff, tmpVal)
			if idx > 0 {
				a.VLshlrevB32(tmpVal, rdna4.SImm(idx*args.elemBytes*8), tmpVal)
			}
			a.VOrB32(args.dst+w, rdna4.VReg(args.dst+w), tmpVal)
		}
	}
}

func (c *compiler) emitWMMAScalarLoadWait(args wmmaLoadArgs, baseU64R, byteOff, tmpVal uint32) {
	a := c.a
	if args.isShared {
		offR, lb := c.adjustSharedOffset(byteOff, args.ldsBase)
		if args.elemBytes == 1 {
			a.DSLoadU8(tmpVal, offR, lb)
		} else {
			a.DSLoadU16(tmpVal, offR, lb)
		}
		a.SWaitDSCnt(0)
		return
	}
	addr := c.vt(4)
	a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
	a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
	if args.elemBytes == 1 {
		a.GlobalLoadU8(tmpVal, addr, rdna4.VGlobalSAddrOff, 0)
	} else {
		a.GlobalLoadU16(tmpVal, addr, rdna4.VGlobalSAddrOff, 0)
	}
	a.SWaitLoadCnt(0)
}

type wmmaStoreArgs struct {
	isShared bool
	ldsBase  uint32
	baseU64R uint32
	elemOffR uint32
	strideR  uint32
	matR     uint32
	layout   WMMALayout
	isF16    bool
}

func (c *compiler) emitWMMAStore(in *Inst, isShared bool) {
	st := wmmaStoreArgs{isShared: isShared}
	var matT Type
	if isShared {
		st.ldsBase = in.ImmU32 & 0xFFFFFF
		st.layout = WMMALayout(in.ImmU32 >> 24)
		st.elemOffR, st.strideR, st.matR = c.valV(in.Args[0], 6), c.valV(in.Args[1], 8), c.valV(in.Args[2], 10)
		matT = c.b.TypeOf(in.Args[2])
	} else {
		st.layout = WMMALayout(in.ImmU32)
		st.baseU64R, st.elemOffR, st.strideR, st.matR = c.valV(in.Args[0], 6), c.valV(in.Args[1], 8), c.valV(in.Args[2], 10), c.valV(in.Args[3], 12)
		matT = c.b.TypeOf(in.Args[3])
	}
	st.isF16 = matT == TMatC_F16
	for e := range uint32(8) {
		c.emitWMMAStoreElem(st, e)
	}
}

func (c *compiler) emitWMMAStoreElem(st wmmaStoreArgs, e uint32) {
	a := c.a
	col, rowBase := c.wmmaLaneV, c.wmmaHalfKV
	row, offE, byteOff := c.vt(0), c.vt(1), c.vt(2)
	if e == 0 {
		a.VMovB32(row, rdna4.VReg(rowBase))
	} else {
		a.VAddNcU32(row, rdna4.SImm(e), rowBase)
	}
	if st.layout == WMMARowMajor {
		a.VMulLoU32(offE, rdna4.VReg(row), rdna4.VReg(st.strideR))
		a.VAddNcU32(offE, rdna4.VReg(offE), st.elemOffR)
		a.VAddNcU32(offE, rdna4.VReg(offE), col)
	} else {
		a.VMulLoU32(offE, rdna4.VReg(col), rdna4.VReg(st.strideR))
		a.VAddNcU32(offE, rdna4.VReg(offE), st.elemOffR)
		a.VAddNcU32(offE, rdna4.VReg(offE), row)
	}

	valR := st.matR + e
	if st.isF16 {
		a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
		valR = c.vt(3)
		if (e & 1) == 0 {
			a.VMovB32(valR, rdna4.VReg(st.matR+(e>>1)))
		} else {
			a.VLshrrevB32(valR, rdna4.SImm(16), st.matR+(e>>1))
		}
	} else {
		a.VLshlrevB32(byteOff, rdna4.SImm(2), offE)
	}

	if st.isShared {
		offR, lb := c.adjustSharedOffset(byteOff, st.ldsBase)
		if st.isF16 {
			a.DSStoreB16(offR, valR, lb)
		} else {
			a.DSStoreB32(offR, valR, lb)
		}
		c.recordDSOp()
		return
	}
	addr := c.vt(4)
	a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(st.baseU64R), rdna4.VReg(byteOff))
	a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(st.baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
	if st.isF16 {
		a.GlobalStoreB16(addr, valR, rdna4.VGlobalSAddrOff, 0)
	} else {
		a.GlobalStoreB32(addr, valR, rdna4.VGlobalSAddrOff, 0)
	}
}
