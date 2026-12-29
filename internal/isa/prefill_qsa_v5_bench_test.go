package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func cpuSealRHT256Inv(in [256]float32) [256]float32 {
	var v [256]float32
	for j := 0; j < 8; j++ {
		m := sealSignMask[j]
		for lane := 0; lane < 32; lane++ {
			val := in[j*32+lane]
			if ((m >> lane) & 1) != 0 {
				val = -val
			}
			v[j*32+lane] = val
		}
	}
	// FWHT256 over 256 elements (bits 0..7)
	for step := 1; step < 256; step <<= 1 {
		for i := 0; i < 256; i += step * 2 {
			for k := 0; k < step; k++ {
				a := v[i+k]
				b := v[i+k+step]
				v[i+k] = a + b
				v[i+k+step] = a - b
			}
		}
	}
	const inv16 = float32(1.0 / 16.0)
	for i := 0; i < 256; i++ {
		v[i] *= inv16
	}
	return v
}

func TestQSAPrefillAttnV5RawAccuracy(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		QSAPrefillAttnV5Spec(),
		QSAPrefillAttnV5RotSpec(),
	}
	for _, sp := range specs {
		t.Logf("Spec %-28s VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code))
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	kV5, err := exe.ResolveKernel("qsa_prefill_attn_v5")
	if err != nil {
		t.Fatalf("ResolveKernel v5: %v", err)
	}
	kV5Rot, err := exe.ResolveKernel("qsa_prefill_attn_v5_rot")
	if err != nil {
		t.Fatalf("ResolveKernel v5_rot: %v", err)
	}

	allocHost := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(bytes)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	const (
		T        = 3 // tok0: width=0, tok1: width=97, tok2: width=128
		nLogP    = 40
		nVRAM    = 32
		nSys     = 16
		selStr   = 128
		resCells = nVRAM * 4
		sysCells = nSys * 4
	)
	widthsVals := [T]uint32{0, 97, 128}

	qFull := allocHost(uint64(T*24*512) * 4)
	kCache := allocHost(uint64(resCells * 2 * 256))
	vCache := allocHost(uint64(resCells * 2 * 256))
	kSc := allocHost(uint64(resCells*2) * 4)
	vSc := allocHost(uint64(resCells*2) * 4)
	sysK := allocHost(uint64(sysCells * 2 * 256))
	sysV := allocHost(uint64(sysCells * 2 * 256))
	sysKSc := allocHost(uint64(sysCells*2) * 4)
	sysVSc := allocHost(uint64(sysCells*2) * 4)
	p2s := allocHost(uint64(nLogP) * 4)
	sysDir := allocHost(uint64(4) * 32)
	sel := allocHost(uint64(T*selStr) * 4)
	widths := allocHost(uint64(T) * 4)
	outF32 := allocHost(uint64(T*24*256) * 4)
	outF16 := allocHost(uint64(T*24*256) * 2)
	outS8 := allocHost(uint64(T * 24 * 256))
	outS8Sc := allocHost(uint64(T*24) * 4)

	qF := qFull.F32Slice()
	for tok := 0; tok < T; tok++ {
		for h := 0; h < 24; h++ {
			base := tok*24*512 + h*512
			for d := 0; d < 256; d++ {
				qF[base+d] = float32(math.Sin(float64(tok*17+h*11+d*3))) * 0.55
				qF[base+256+d] = float32(math.Cos(float64(tok*5+h*7+d*2))) * 0.45
			}
		}
		widths.U32Slice()[tok] = widthsVals[tok]
		for j := 0; j < selStr; j++ {
			sel.U32Slice()[tok*selStr+j] = uint32(j)
		}
	}
	fillKV := func(kB, vB []int8, kS, vS []float32, cells int, seed int) {
		for ch := 0; ch < cells*2; ch++ {
			kS[ch] = 0.008 + float32((ch+seed)%7)*0.002
			vS[ch] = 0.010 + float32((ch+seed)%5)*0.003
			for d := 0; d < 256; d++ {
				kB[ch*256+d] = int8(math.Round(math.Sin(float64((ch+seed)*13+d*3)) * 100))
				vB[ch*256+d] = int8(math.Round(math.Cos(float64((ch+seed)*7+d*5)) * 100))
			}
		}
	}
	fillKV(unsafe.Slice((*int8)(kCache.Ptr), resCells*2*256), unsafe.Slice((*int8)(vCache.Ptr), resCells*2*256), kSc.F32Slice(), vSc.F32Slice(), resCells, 0)
	fillKV(unsafe.Slice((*int8)(sysK.Ptr), sysCells*2*256), unsafe.Slice((*int8)(sysV.Ptr), sysCells*2*256), sysKSc.F32Slice(), sysVSc.F32Slice(), sysCells, 100)

	// Seg 0 points to sysK/sysV/sysKSc/sysVSc for sysSeg mode.
	sysDirU64 := unsafe.Slice((*uint64)(sysDir.Ptr), 16)
	sysDirU64[0] = sysK.Addr
	sysDirU64[1] = sysV.Addr
	sysDirU64[2] = sysKSc.Addr
	sysDirU64[3] = sysVSc.Addr

	// Helper to run CPU reference matching exact paged/sys/rot resolution.
	cpuRef := func(hasSys, isRot bool, p2sMap []uint32) []float32 {
		vKB := unsafe.Slice((*int8)(kCache.Ptr), resCells*2*256)
		vVB := unsafe.Slice((*int8)(vCache.Ptr), resCells*2*256)
		vKS := kSc.F32Slice()
		vVS := vSc.F32Slice()
		sKB := unsafe.Slice((*int8)(sysK.Ptr), sysCells*2*256)
		sVB := unsafe.Slice((*int8)(sysV.Ptr), sysCells*2*256)
		sKS := sysKSc.F32Slice()
		sVS := sysVSc.F32Slice()

		ref := make([]float32, T*24*256)
		invSqrt256 := float32(1.0 / math.Sqrt(256.0))
		for tok := 0; tok < T; tok++ {
			w := int(widthsVals[tok])
			if w == 0 {
				continue
			}
			for h := 0; h < 24; h++ {
				kvh := h / 12
				qBase := tok*24*512 + h*512
				logits := make([]float64, w)
				maxL := -1e30
				chList := make([]int, w)
				useSys := make([]bool, w)
				for j := 0; j < w; j++ {
					slot := int(sel.U32Slice()[tok*selStr+j])
					lp := slot >> 2
					sub := slot & 3
					effP := lp
					inSys := false
					if p2sMap != nil {
						vp := p2sMap[lp]
						if isRot {
							effP = int(vp & 0x7FFFFFFF)
							if hasSys && (vp&0x80000000) != 0 {
								inSys = true
							}
						} else {
							if hasSys && vp == 0xFFFFFFFF {
								effP = lp & KVSysSegMask
								inSys = true
							} else {
								effP = int(vp)
							}
						}
					}
					ch := ((effP*2 + kvh) << 2) | sub
					chList[j] = ch
					useSys[j] = inSys
					kb, ks := vKB, vKS
					if inSys {
						kb, ks = sKB, sKS
					}
					var dot float64
					for d := 0; d < 256; d++ {
						dot += float64(qF[qBase+d]) * float64(kb[ch*256+d]) * float64(ks[ch])
					}
					logits[j] = dot * float64(invSqrt256)
					if logits[j] > maxL {
						maxL = logits[j]
					}
				}
				var sumP float64
				probs := make([]float64, w)
				for j := 0; j < w; j++ {
					probs[j] = math.Exp(logits[j] - maxL)
					sumP += probs[j]
				}
				var acc256 [256]float32
				for d := 0; d < 256; d++ {
					var acc float64
					for j := 0; j < w; j++ {
						ch := chList[j]
						vb, vs := vVB, vVS
						if useSys[j] {
							vb, vs = sVB, sVS
						}
						acc += (probs[j] / sumP) * float64(vb[ch*256+d]) * float64(vs[ch])
					}
					acc256[d] = float32(acc)
				}
				if isRot {
					acc256 = cpuSealRHT256Inv(acc256)
				}
				for d := 0; d < 256; d++ {
					gate := 1.0 / (1.0 + math.Exp(-float64(qF[qBase+256+d])))
					ref[tok*24*256+h*256+d] = acc256[d] * float32(gate)
				}
			}
		}
		return ref
	}

	cases := []struct {
		name   string
		k      *hsa.Kernel
		isRot  bool
		hasSys bool
	}{
		{"V5_hasSys0", kV5, false, false},
		{"V5_hasSys1_SysSeg", kV5, false, true},
		{"V5Rot_hasSys0", kV5Rot, true, false},
		{"V5Rot_hasSys1_Stage2", kV5Rot, true, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p2sU := p2s.U32Slice()
			for lp := 0; lp < nLogP; lp++ {
				if tc.hasSys && lp >= 20 {
					if tc.isRot {
						// Stage2 bit points to sysK/sysV at page (lp - 20)
						p2sU[lp] = 0x80000000 | uint32(lp-20)
					} else {
						// Unmapped VRAM page -> fallback to sysDir[0] using logPage & KVSysSegMask
						p2sU[lp] = 0xFFFFFFFF
					}
				} else {
					p2sU[lp] = uint32(lp % nVRAM)
				}
			}
			// For V5_hasSys1_SysSeg, ensure lp>=20 maps to valid indices inside sysK (0..sysCells/4-1)
			// Note: sysSeg uses effPage = lp & KVSysSegMask (= lp), so copy sysK/sysV layout accordingly:
			// Since lp=20..31 -> effPage=20..31 >= nSys(16), shift V5_hasSys1_SysSeg to use lp<16 or allocate 32 pages.
			// Actually check: we have nVRAM=32, nSys=16 -> so let's only set lp<16 to sys for V5_hasSys1_SysSeg!
			if tc.hasSys && !tc.isRot {
				for lp := 0; lp < nLogP; lp++ {
					if lp >= 4 && lp < 16 {
						p2sU[lp] = 0xFFFFFFFF
					} else {
						p2sU[lp] = uint32(lp % nVRAM)
					}
				}
			}

			ref := cpuRef(tc.hasSys, tc.isRot, p2sU)

			basePC := QSAAttentionBatchPushConst{
				QFullAddr:      qFull.Addr,
				KCacheAddr:     kCache.Addr,
				VCacheAddr:     vCache.Addr,
				KScaleAddr:     kSc.Addr,
				VScaleAddr:     vSc.Addr,
				SelAddr:        sel.Addr,
				WidthsAddr:     widths.Addr,
				SelStride:      selStr,
				PageToSlotAddr: p2s.Addr,
				KVFlags:        1, // paged
			}
			if tc.hasSys {
				if tc.isRot {
					basePC.SysKCacheAddr = sysK.Addr
					basePC.SysVCacheAddr = sysV.Addr
					basePC.SysKScaleAddr = sysKSc.Addr
					basePC.SysVScaleAddr = sysVSc.Addr
				} else {
					basePC.KVFlags = 1 | 8 // paged | sysSeg
					basePC.SysKCacheAddr = sysDir.Addr
				}
			}

			// Clear outputs (skip tok=0 check for garbage? Kernel skips width==0 leaving out untouched.)
			for _, pad := range []uint32{0, 1, 2} {
				pc := basePC
				pc.Pad = pad
				switch pad {
				case 0:
					pc.OutAddr = outF32.Addr
				case 1:
					pc.OutAddr = outF16.Addr
				case 2:
					pc.OutAddr = outS8.Addr
					pc.OutScaleAddr = outS8Sc.Addr
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(tc.k, 256, 1, 1, 2, T, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatalf("DispatchDirectArgs: %v", err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("SubmitAndWait pad=%d: %v", pad, err)
				}
			}

			gotF32 := outF32.F32Slice()
			gotF16 := unsafe.Slice((*uint16)(outF16.Ptr), T*24*256)
			gotS8 := unsafe.Slice((*int8)(outS8.Ptr), T*24*256)
			gotS8Sc := outS8Sc.F32Slice()

			var maxF32, maxF16, maxS8 float32
			for tok := 1; tok < T; tok++ { // tok=0 has width=0
				for h := 0; h < 24; h++ {
					for d := 0; d < 256; d++ {
						idx := tok*24*256 + h*256 + d
						want := ref[idx]
						g0 := gotF32[idx]
						g1 := f16BitsToF32(gotF16[idx])
						g2 := float32(gotS8[idx]) * gotS8Sc[tok*24+h]
						if math.IsNaN(float64(g0)) || math.IsInf(float64(g0), 0) {
							t.Fatalf("F32 non-finite tok=%d h=%d d=%d: %v", tok, h, d, g0)
						}
						if df := float32(math.Abs(float64(g0 - want))); df > maxF32 {
							maxF32 = df
						}
						if df := float32(math.Abs(float64(g1 - want))); df > maxF16 {
							maxF16 = df
						}
						if df := float32(math.Abs(float64(g2 - want))); df > maxS8 {
							maxS8 = df
						}
					}
				}
			}
			t.Logf("%-22s maxDiff: F32=%.5f F16=%.5f S8=%.5f", tc.name, maxF32, maxF16, maxS8)
			if maxF32 > 0.025 || maxF16 > 0.025 || maxS8 > 0.030 {
				t.Fatalf("%s diff too large: F32=%.5f F16=%.5f S8=%.5f", tc.name, maxF32, maxF16, maxS8)
			}
		})
	}
}

func TestBenchQSAPrefillAttnV5(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		QSAPrefillAttnV5Spec(),
		QSAPrefillAttnV5RotSpec(),
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	kV5, err := exe.ResolveKernel("qsa_prefill_attn_v5")
	if err != nil {
		t.Fatalf("ResolveKernel v5: %v", err)
	}
	kV5Rot, err := exe.ResolveKernel("qsa_prefill_attn_v5_rot")
	if err != nil {
		t.Fatalf("ResolveKernel v5_rot: %v", err)
	}

	allocVRAM := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(bytes)
		if err != nil {
			t.Fatalf("AllocVRAM(%d): %v", bytes, err)
		}
		if err := b.AllowCPUAccess(); err != nil {
			t.Fatalf("AllowCPUAccess(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocHost := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(bytes)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// Replicate real 18K Warm 1-layer workload:
	//   T=18432, NHeadKV=2, Grid=(2, 18432, 1), PadMode=2 (fused S8)
	//   width=2048 tokens/query (256 sink + 1792 recent/strided spanning 18432 KV tokens)
	const (
		T        = 18432
		nKVPages = T / 4 // 4608 pages = 18432 tokens
		resCells = nKVPages * 4
		width    = 2048
		selStr   = 2064 // matches prefill.QSASelStride
	)

	qFull := allocVRAM(uint64(T*24*512) * 4)
	kCache := allocVRAM(uint64(resCells * 2 * 256))
	vCache := allocVRAM(uint64(resCells * 2 * 256))
	kSc := allocVRAM(uint64(resCells*2) * 4)
	vSc := allocVRAM(uint64(resCells*2) * 4)
	sel := allocVRAM(uint64(T*selStr) * 4)
	widths := allocVRAM(uint64(T) * 4)
	outS8 := allocVRAM(uint64(T * 24 * 256))
	outS8Sc := allocVRAM(uint64(T*24) * 4)
	p2s := allocVRAM(uint64(nKVPages) * 4)

	// Host sysRAM fallback buffers for hasSys=1 (mostly VRAM hits matching 960K compact stage / SealKV!)
	sysK := allocHost(uint64(resCells * 2 * 256))
	sysV := allocHost(uint64(resCells * 2 * 256))
	sysKSc := allocHost(uint64(resCells*2) * 4)
	sysVSc := allocHost(uint64(resCells*2) * 4)
	sysDir := allocVRAM(4 * 32)
	sysDirU64 := unsafe.Slice((*uint64)(sysDir.Ptr), 16)
	sysDirU64[0] = sysK.Addr
	sysDirU64[1] = sysV.Addr
	sysDirU64[2] = sysKSc.Addr
	sysDirU64[3] = sysVSc.Addr

	// Initialize realistic non-zero inputs so FP math & exp2 aren't subnormal/zero
	qF := qFull.F32Slice()
	for i := 0; i < len(qF); i += 64 {
		v := float32((i%19)-9) * 0.05
		for j := 0; j < 64; j++ {
			qF[i+j] = v
		}
	}
	kScF := kSc.F32Slice()
	vScF := vSc.F32Slice()
	skScF := sysKSc.F32Slice()
	svScF := sysVSc.F32Slice()
	for i := 0; i < len(kScF); i++ {
		kScF[i] = 0.01
		vScF[i] = 0.01
		skScF[i] = 0.01
		svScF[i] = 0.01
	}
	// Realistic sink + sliding recent/strided selection spanning 18432 tokens
	selU := sel.U32Slice()
	wU := widths.U32Slice()
	for tok := 0; tok < T; tok++ {
		wU[tok] = width
		row := selU[tok*selStr : tok*selStr+width]
		// 256 sink tokens
		for j := 0; j < 256; j++ {
			row[j] = uint32(j)
		}
		// 1024 recent causal window (wrapping within [256..T-1] for uniform width=2048 load)
		recStart := tok - 1023
		if recStart < 256 {
			recStart = 256
		}
		if recStart+1024 > T {
			recStart = T - 1024
		}
		for j := 0; j < 1024; j++ {
			row[256+j] = uint32(recStart + j)
		}
		// 768 strided across [256..T-1]
		for j := 0; j < 768; j++ {
			row[1280+j] = uint32(256 + ((tok*7 + j*23) % (T - 256)))
		}
	}
	p2sU := p2s.U32Slice()
	for lp := 0; lp < nKVPages; lp++ {
		p2sU[lp] = uint32(lp)
	}

	benchCase := func(name string, k *hsa.Kernel, pc QSAAttentionBatchPushConst) {
		// Warmup
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, 256, 1, 1, 2, T, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatalf("DispatchDirectArgs(%s): %v", name, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait(%s warmup): %v", name, err)
		}
		const iters = 5
		var sumMs float64
		var minMs float64 = 1e9
		for i := 0; i < iters; i++ {
			rec.Reset()
			_ = rec.DispatchDirectArgs(k, 256, 1, 1, 2, T, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("SubmitAndWait(%s): %v", name, err)
			}
			ms := float64(time.Since(t0).Nanoseconds()) / 1e6
			sumMs += ms
			if ms < minMs {
				minMs = ms
			}
		}
		avgMs := sumMs / float64(iters)
		// Effective KV bytes read across 2 KV heads * T tokens * width * 2 (K+V) * 256 B
		kvBytes := float64(2*T*width*2*256)
		gbps := (kvBytes / (avgMs / 1000.0)) / 1e9
		// Hardware WMMA ops: 2*T WGs * (width/64) iters * 8 waves * (8 QK + 4 PV) WMMAs * 16*16*32*2 ops
		hwOps := float64(2*T) * float64(width/64) * 8.0 * 12.0 * float64(16*16*32*2)
		tops := (hwOps / (avgMs / 1000.0)) / 1e12
		t.Logf("[BENCH %-18s] avg=%6.3f ms  min=%6.3f ms  proj12L=%6.2f ms  effKV=%6.1f GB/s  hwWMMA=%5.1f TOPS",
			name, avgMs, minMs, avgMs*12.0, gbps, tops)
	}

	basePC := QSAAttentionBatchPushConst{
		QFullAddr:      qFull.Addr,
		KCacheAddr:     kCache.Addr,
		VCacheAddr:     vCache.Addr,
		KScaleAddr:     kSc.Addr,
		VScaleAddr:     vSc.Addr,
		SelAddr:        sel.Addr,
		WidthsAddr:     widths.Addr,
		OutAddr:        outS8.Addr,
		OutScaleAddr:   outS8Sc.Addr,
		SelStride:      selStr,
		Pad:            2,
		PageToSlotAddr: p2s.Addr,
		KVFlags:        1,
	}
	benchCase("V5_hasSys0", kV5, basePC)

	pcSys := basePC
	pcSys.KVFlags = 1 | 8
	pcSys.SysKCacheAddr = sysDir.Addr
	benchCase("V5_hasSys1_VRAM", kV5, pcSys)

	benchCase("V5Rot_hasSys0", kV5Rot, basePC)

	pcRotSys := basePC
	pcRotSys.SysKCacheAddr = sysK.Addr
	pcRotSys.SysVCacheAddr = sysV.Addr
	pcRotSys.SysKScaleAddr = sysKSc.Addr
	pcRotSys.SysVScaleAddr = sysVSc.Addr
	benchCase("V5Rot_hasSys1_VRAM", kV5Rot, pcRotSys)
}
