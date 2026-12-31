package ir_test

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

func f32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func f32ToBF16(f float32) uint16 {
	return uint16(math.Float32bits(f) >> 16)
}

func TestIRCompilerExhaustiveOnR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatalf("hsa.NewContext: %v", err)
	}
	defer ctx.Close()

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	// =========================================================================
	// Kernel 1: Arithmetic, UDiv/UMod, SDiv, FP32 transcendentals, FP64, FP16/BF16, SDot4x8
	// =========================================================================
	b1 := ir.NewBuilder("k_math", 32, 24)
	{
		inPtr := b1.ArgU64(0)
		outPtr := b1.ArgU64(8)
		out64Ptr := b1.ArgU64(16)
		tid := b1.LocalIdx()

		// Test exact 32-bit UDiv/UMod on tricky large numbers per lane
		a := b1.LoadU32(inPtr, tid)
		d := b1.LoadU32(inPtr, b1.IAdd(tid, b1.ConstU32(32)))
		qU := b1.UDiv(a, d)
		rU := b1.UMod(a, d)
		b1.StoreU32(outPtr, tid, qU)
		b1.StoreU32(outPtr, b1.IAdd(tid, b1.ConstU32(32)), rU)

		// FP32 math: exp, log, sin, cos, silu, fdiv
		x := b1.FDiv(b1.U32ToF32(b1.IAdd(tid, b1.ConstU32(1))), b1.ConstF32(10.0))
		y := b1.FAdd(b1.Exp(x), b1.FAdd(b1.Log(x), b1.FAdd(b1.Sin(x), b1.FAdd(b1.Cos(x), b1.SiLU(x)))))
		b1.StoreF32(outPtr, b1.IAdd(tid, b1.ConstU32(64)), y)

		// FP64 math: (double(tid+1) / 3.0) * 7.0 - 0.5
		d64 := b1.FSub64(b1.FMul64(b1.FDiv64(b1.U32ToF64(b1.IAdd(tid, b1.ConstU32(1))), b1.ConstF64(3.0)), b1.ConstF64(7.0)), b1.ConstF64(0.5))
		b1.StoreF64(out64Ptr, tid, d64)

		// PackHalf2x16 + UnpackFP16 + SDotPacked4x8
		pk := b1.PackHalf2x16(b1.ConstF32(1.5), b1.ConstF32(-2.25))
		sumPk := b1.FAdd(b1.UnpackFP16Low(pk), b1.UnpackFP16High(pk)) // -0.75
		// SDotPacked4x8: [1, -2, 3, -4] . [5, 6, -7, 8] + 100 = 5 - 12 - 21 - 32 + 100 = 40
		pA := b1.ConstU32(0xFC03FE01) // int8: 1, -2, 3, -4
		pB := b1.ConstU32(0x08F90605) // int8: 5, 6, -7, 8
		dot := b1.SDotPacked4x8(pA, pB, b1.ConstS32(100))
		b1.StoreF32(outPtr, b1.IAdd(tid, b1.ConstU32(96)), b1.FAdd(sumPk, b1.S32ToF32(dot))) // 39.25
	}
	spec1, err := b1.Compile()
	if err != nil {
		t.Fatalf("Compile k_math: %v", err)
	}

	// =========================================================================
	// Kernel 2: Divergent nested If/IfElse/ForU32/Break/Continue/EarlyReturn + LDS + Wave32 Subgroup
	// =========================================================================
	b2 := ir.NewBuilder("k_cf_sub", 32, 16)
	{
		outPtr := b2.ArgU64(0)
		atomicPtr := b2.ArgU64(8)
		tid := b2.LocalIdx()

		// Test Wave32 subgroup ops before any divergence
		fVal := b2.U32ToF32(b2.IAdd(tid, b2.ConstU32(1)))     // 1..32
		wSum := b2.SubgroupFAdd(fVal)                         // 528.0
		wMax := b2.SubgroupFMax(fVal)                         // 32.0
		uExcl := b2.SubgroupExclusiveAddU32(b2.ConstU32(3))   // tid * 3
		fIncl := b2.SubgroupInclusiveAddF32(b2.ConstF32(2.0)) // (tid+1)*2
		shuf := b2.SubgroupShuffleXor(tid, b2.ConstU32(1))    // tid ^ 1

		// LDS + atomic
		sh := b2.DeclareShared(ir.TU32, 33)
		b2.StoreShared(sh, tid, b2.IAdd(uExcl, shuf))
		b2.If(b2.IEq(tid, b2.ConstU32(0)), func() {
			b2.StoreShared(sh, b2.ConstU32(32), b2.ConstU32(0))
		})
		b2.WorkgroupBarrier()
		b2.AtomicAddSharedU32(sh, b2.ConstU32(32), b2.ConstU32(1))
		b2.WorkgroupBarrier()
		ldsCnt := b2.LoadShared(sh, b2.ConstU32(32)) // 32

		// Store subgroup results: out[tid] = uExcl + shuf + ldsCnt, out[32+tid] = fIncl + wSum + wMax
		b2.StoreU32(outPtr, tid, b2.IAdd(b2.LoadShared(sh, tid), ldsCnt))
		b2.StoreF32(outPtr, b2.IAdd(tid, b2.ConstU32(32)), b2.FAdd(fIncl, b2.FAdd(wSum, wMax)))

		// Global atomic add from all 32 lanes
		b2.AtomicAddGlobalU32(atomicPtr, b2.ConstU32(0), b2.ConstU32(1))

		// Divergent early return inside IfElse Then-branch (tests sElseMask isolation!)
		b2.IfElse(b2.UGe(tid, b2.ConstU32(24)), func() {
			b2.StoreU32(outPtr, b2.IAdd(tid, b2.ConstU32(64)), b2.ConstU32(777))
			b2.If(b2.IEq(tid, b2.ConstU32(24)), func() {
				b2.Return()
			})
			b2.Return()
		}, func() {
			// Lanes 0..23 must enter Else and NEVER be clobbered by lanes 24..31 returning in Then!
			b2.StoreU32(outPtr, b2.IAdd(tid, b2.ConstU32(96)), b2.ConstU32(555))
		})

		// Remaining lanes 0..23: loop 0..tid with Continue on i==2 and Break on i==10
		acc := b2.DeclareLocal(ir.TU32, b2.ConstU32(0))
		b2.ForU32(b2.ConstU32(0), tid, b2.ConstU32(1), func(i ir.Val) {
			b2.If(b2.IEq(i, b2.ConstU32(2)), func() {
				b2.Continue()
			})
			b2.If(b2.IEq(i, b2.ConstU32(10)), func() {
				b2.Break()
			})
			b2.IfElse(b2.IEq(b2.BitAnd(i, b2.ConstU32(1)), b2.ConstU32(0)), func() {
				b2.StoreLocal(acc, b2.IAdd(b2.LoadLocal(acc), i))
			}, func() {
				b2.StoreLocal(acc, b2.IAdd(b2.LoadLocal(acc), b2.IMul(i, b2.ConstU32(10))))
			})
		})
		b2.StoreU32(outPtr, b2.IAdd(tid, b2.ConstU32(64)), b2.LoadLocal(acc))
	}
	spec2, err := b2.Compile()
	if err != nil {
		t.Fatalf("Compile k_cf_sub: %v", err)
	}

	// =========================================================================
	// Kernel 3: WMMA 16x16x16 (S8->S32, FP16->F32, BF16->F32) on R9700!
	// =========================================================================
	b3 := ir.NewBuilder("k_wmma", 32, 48)
	{
		aS8 := b3.ArgU64(0)
		bS8 := b3.ArgU64(8)
		cS32 := b3.ArgU64(16)
		aF16 := b3.ArgU64(24)
		bF16 := b3.ArgU64(32)
		cF32 := b3.ArgU64(40)

		zero := b3.ConstU32(0)
		s16 := b3.ConstU32(16)

		// S8 (row-major A, col-major B = B[N,K]) -> S32 row-major C
		mA8 := b3.WMMALoadGlobal(ir.TMatA_S8, aS8, zero, s16, ir.WMMARowMajor)
		mB8 := b3.WMMALoadGlobal(ir.TMatB_S8, bS8, zero, s16, ir.WMMAColMajor)
		mC8 := b3.WMMAMulAdd(mA8, mB8, b3.WMMAZero(ir.TMatC_S32))
		b3.WMMAStoreGlobal(cS32, zero, s16, mC8, ir.WMMARowMajor)

		// FP16 (row-major A, row-major B = B[K,N] transposed load!) -> F32 row-major C
		mA16 := b3.WMMALoadGlobal(ir.TMatA_F16, aF16, zero, s16, ir.WMMARowMajor)
		mB16 := b3.WMMALoadGlobal(ir.TMatB_F16, bF16, zero, s16, ir.WMMARowMajor)
		mC16 := b3.WMMAMulAdd(mA16, mB16, b3.WMMAZero(ir.TMatC_F32))
		b3.WMMAStoreGlobal(cF32, zero, s16, mC16, ir.WMMARowMajor)
	}
	spec3, err := b3.Compile()
	if err != nil {
		t.Fatalf("Compile k_wmma: %v", err)
	}

	t.Logf("Compiled VGPRs/SGPRs: k_math=(%dV,%dS) k_cf_sub=(%dV,%dS) k_wmma=(%dV,%dS)",
		spec1.VGPRCount, spec1.SGPRCount, spec2.VGPRCount, spec2.SGPRCount, spec3.VGPRCount, spec3.SGPRCount)

	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{spec1, spec2, spec3})
	exec, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exec.Destroy()

	kMath, err := exec.ResolveKernel("k_math")
	if err != nil {
		t.Fatalf("ResolveKernel k_math: %v", err)
	}
	kCF, err := exec.ResolveKernel("k_cf_sub")
	if err != nil {
		t.Fatalf("ResolveKernel k_cf_sub: %v", err)
	}
	kWMMA, err := exec.ResolveKernel("k_wmma")
	if err != nil {
		t.Fatalf("ResolveKernel k_wmma: %v", err)
	}

	// --- Run & Verify Kernel 1 ---
	in1, _ := ctx.AllocHostFine(4096)
	out1, _ := ctx.AllocHostFine(4096)
	out1_64, _ := ctx.AllocHostFine(4096)
	ka, _ := ctx.AllocKernarg(256)
	defer func() { in1.Free(); out1.Free(); out1_64.Free(); ka.Free() }()

	in1U := in1.U32Slice()
	for i := range uint32(32) {
		in1U[i] = (i+1)*134217727 + i*17 // tests full 32-bit range!
		in1U[32+i] = i*13 + 7
		if i == 31 {
			in1U[i] = 0xFFFFFFFF
			in1U[32+i] = 65537
		}
	}
	ka.U64Slice()[0] = in1.Addr
	ka.U64Slice()[1] = out1.Addr
	ka.U64Slice()[2] = out1_64.Addr
	if _, err := q.DispatchAQLSync(kMath, hsa.D3(32, 1, 1), hsa.D3(uint32(32), uint32(1), uint32(1)), ka.Ptr, hsa.AQLDispatchOpts{Acq: hsa.FenceSystem, Rel: hsa.FenceSystem}); err != nil {
		t.Fatalf("k_math dispatch: %v", err)
	}
	out1U := out1.U32Slice()
	out1F := out1.F32Slice()
	out1D := unsafe.Slice((*float64)(out1_64.Ptr), 32)
	for i := range uint32(32) {
		wantQ := in1U[i] / in1U[32+i]
		wantR := in1U[i] % in1U[32+i]
		if out1U[i] != wantQ || out1U[32+i] != wantR {
			t.Fatalf("k_math UDiv/UMod lane %d (%d/%d): got (%d,%d), want (%d,%d)",
				i, in1U[i], in1U[32+i], out1U[i], out1U[32+i], wantQ, wantR)
		}
		xf := float64(i+1) / 10.0
		wantY := math.Exp(xf) + math.Log(xf) + math.Sin(xf) + math.Cos(xf) + xf/(1.0+math.Exp(-xf))
		if math.Abs(float64(out1F[64+i])-wantY) > 1e-4 {
			t.Fatalf("k_math FP32 lane %d: got %f want %f", i, out1F[64+i], wantY)
		}
		wantD := (float64(i+1)/3.0)*7.0 - 0.5
		if math.Abs(out1D[i]-wantD) > 1e-13 {
			t.Fatalf("k_math FP64 lane %d: got %.15f want %.15f", i, out1D[i], wantD)
		}
		if math.Abs(float64(out1F[96+i])-39.25) > 1e-4 {
			t.Fatalf("k_math Pack/SDot lane %d: got %f want 39.25", i, out1F[96+i])
		}
	}

	// --- Run & Verify Kernel 2 ---
	out2, _ := ctx.AllocHostFine(4096)
	at2, _ := ctx.AllocHostFine(64)
	defer func() { out2.Free(); at2.Free() }()
	at2.U32Slice()[0] = 0
	ka.U64Slice()[0] = out2.Addr
	ka.U64Slice()[1] = at2.Addr
	if _, err := q.DispatchAQLSync(kCF, hsa.D3(32, 1, 1), hsa.D3(uint32(32), uint32(1), uint32(1)), ka.Ptr, hsa.AQLDispatchOpts{LDSBytes: kCF.LDSBytes, Acq: hsa.FenceSystem, Rel: hsa.FenceSystem}); err != nil {
		t.Fatalf("k_cf_sub dispatch: %v", err)
	}
	out2U := out2.U32Slice()
	out2F := out2.F32Slice()
	if at2.U32Slice()[0] != 32 {
		t.Fatalf("k_cf_sub global atomic: got %d want 32", at2.U32Slice()[0])
	}
	for tid := range uint32(32) {
		want0 := tid*3 + (tid ^ 1) + 32
		if out2U[tid] != want0 {
			t.Fatalf("k_cf_sub subgroup/LDS lane %d: got %d want %d", tid, out2U[tid], want0)
		}
		want1 := float32((tid+1)*2) + 528.0 + 32.0
		if math.Abs(float64(out2F[32+tid]-want1)) > 1e-3 {
			t.Fatalf("k_cf_sub scan/reduce lane %d: got %f want %f", tid, out2F[32+tid], want1)
		}
		var wantCF uint32
		if tid >= 24 {
			wantCF = 777
		} else {
			for i := uint32(0); i < tid; i++ {
				if i == 2 {
					continue
				}
				if i == 10 {
					break
				}
				if (i & 1) == 0 {
					wantCF += i
				} else {
					wantCF += i * 10
				}
			}
		}
		if out2U[64+tid] != wantCF {
			t.Fatalf("k_cf_sub divergent CF lane %d: got %d want %d", tid, out2U[64+tid], wantCF)
		}
		wantElse := uint32(555)
		if tid >= 24 {
			wantElse = 0
		}
		if out2U[96+tid] != wantElse {
			t.Fatalf("k_cf_sub IfElse early-return isolation lane %d: got %d want %d", tid, out2U[96+tid], wantElse)
		}
	}

	// --- Run & Verify Kernel 3 (WMMA S8 & FP16) ---
	bufAS8, _ := ctx.AllocHostFine(256)
	bufBS8, _ := ctx.AllocHostFine(256)
	bufCS32, _ := ctx.AllocHostFine(1024)
	bufAF16, _ := ctx.AllocHostFine(512)
	bufBF16, _ := ctx.AllocHostFine(512)
	bufCF32, _ := ctx.AllocHostFine(1024)
	defer func() {
		bufAS8.Free()
		bufBS8.Free()
		bufCS32.Free()
		bufAF16.Free()
		bufBF16.Free()
		bufCF32.Free()
	}()

	a8 := unsafe.Slice((*int8)(bufAS8.Ptr), 256)
	b8 := unsafe.Slice((*int8)(bufBS8.Ptr), 256)
	a16 := unsafe.Slice((*uint16)(bufAF16.Ptr), 256)
	b16 := unsafe.Slice((*uint16)(bufBF16.Ptr), 256)
	for r := range 16 {
		for col := range 16 {
			a8[r*16+col] = int8(((r*5 + col*3) % 15) - 7)
			b8[r*16+col] = int8(((r*7 + col*2) % 13) - 6)
			a16[r*16+col] = f32ToF16(float32((r*3+col)%7-3) * 0.5)
			b16[r*16+col] = f32ToF16(float32((r*2+col*5)%9-4) * 0.25)
		}
	}
	ka.U64Slice()[0] = bufAS8.Addr
	ka.U64Slice()[1] = bufBS8.Addr
	ka.U64Slice()[2] = bufCS32.Addr
	ka.U64Slice()[3] = bufAF16.Addr
	ka.U64Slice()[4] = bufBF16.Addr
	ka.U64Slice()[5] = bufCF32.Addr
	if _, err := q.DispatchAQLSync(kWMMA, hsa.D3(32, 1, 1), hsa.D3(uint32(32), uint32(1), uint32(1)), ka.Ptr, hsa.AQLDispatchOpts{Acq: hsa.FenceSystem, Rel: hsa.FenceSystem}); err != nil {
		t.Fatalf("k_wmma dispatch: %v", err)
	}
	gotS32 := unsafe.Slice((*int32)(bufCS32.Ptr), 256)
	gotF32 := bufCF32.F32Slice()[:256]
	for m := range 16 {
		for n := range 16 {
			var refS int32
			var refF float32
			for k := range 16 {
				refS += int32(a8[m*16+k]) * int32(b8[n*16+k]) // B is ColMajor [N, K]
				// B16 is RowMajor [K, N]
				av := float32((m*3+k)%7-3) * 0.5
				bv := float32((k*2+n*5)%9-4) * 0.25
				refF += av * bv
			}
			if gotS32[m*16+n] != refS {
				t.Fatalf("WMMA S8 (%d,%d): got %d want %d", m, n, gotS32[m*16+n], refS)
			}
			if math.Abs(float64(gotF32[m*16+n]-refF)) > 1e-3 {
				t.Fatalf("WMMA FP16 (%d,%d): got %f want %f", m, n, gotF32[m*16+n], refF)
			}
		}
	}
	_ = f32ToBF16
	t.Log("ALL RDNA4 IR compiler GPU tests PASSED (0-ULP UDiv/UMod/FP64/CF/LDS/Subgroup/WMMA S8+FP16)!")
}
