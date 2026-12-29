package isa

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

func buildUserSGPRCheckKernel(n uint32) rdna4.KernelSpec {
	// Writes s[0..n-1] and ttmp9 (wgIdX) into the buffer pointed to by s[0:1] (uint64 outAddr).
	// Each workgroup writes (n+1) uint32s at outAddr + wgIdX * (n+1) * 4.
	a := rdna4.NewAsm()
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1)) // lane 0 only
	// Save wgIdX in s20 (above max direct user SGPR 16)
	a.SMovB32(20, rdna4.RegTTmp9)
	a.VMovB32(0, 20)
	a.VMulLoU32Lit(0, rdna4.VReg(0), (n+1)*4)
	for i := uint32(0); i < n; i++ {
		a.VMovB32(1, i)
		a.GlobalStoreB32Ex(0, 1, 0, int32(i*4), rdna4.THStoreNT, rdna4.ScopeSYS)
	}
	a.VMovB32(1, 20)
	a.GlobalStoreB32Ex(0, 1, 0, int32(n*4), rdna4.THStoreNT, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:           fmt.Sprintf("probe_user_sgpr_%d", n),
		VGPRCount:      8,
		SGPRCount:      32,
		KernargSize:    n * 4,
		MaxWGSize:      32,
		DirectUserSGPR: n,
		Code:           code,
	}
}

func buildTinyBenchKernel(n uint32, direct bool) rdna4.KernelSpec {
	// Minimal 1-load/1-store kernel simulating Decode tiny-kernel startup overhead.
	// Args:
	//   [0..1] uint64 srcAddr
	//   [2..3] uint64 dstAddr
	//   [4..n-1] uint32 aux constants (XOR-folded so compiler/HW sees real dependency on all args)
	a := rdna4.NewAsm()
	var sSrc, sDst, sAuxBase uint32
	if direct {
		sSrc, sDst, sAuxBase = 0, 2, 4
	} else {
		sSrc, sDst, sAuxBase = 4, 6, 8
		// Load all n dwords from kernarg ptr s[0:1]
		off := uint32(0)
		dst := uint32(4)
		rem := n
		for rem >= 4 {
			a.SLoadB128(dst, 0, off)
			dst += 4
			off += 16
			rem -= 4
		}
		for rem >= 2 {
			a.SLoadB64(dst, 0, off)
			dst += 2
			off += 8
			rem -= 2
		}
		if rem == 1 {
			a.SLoadB32(dst, 0, off)
		}
		a.SWaitKMCnt(0)
	}
	a.SMovB32(20, rdna4.RegTTmp9) // wgIdX
	a.VMovB32(0, 20)
	a.VLshlrevB32(0, rdna4.SImm(7), 0) // wg * 128 B
	a.VLshlrevB32(1, rdna4.SImm(2), rdna4.VReg(0))
	a.VAddNcU32(0, rdna4.VReg(0), 1)
	a.GlobalLoadB32(2, 0, sSrc, 0)
	a.SMovB32(21, rdna4.SImm(0))
	for i := uint32(4); i < n; i++ {
		a.SXorB32(21, 21, sAuxBase+(i-4))
	}
	a.SWaitLoadCnt(0)
	a.VAddNcU32(2, 21, 2)
	a.GlobalStoreB32(0, 2, sDst, 0)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	var directN uint32
	if direct {
		directN = n
	}
	return rdna4.KernelSpec{
		Name:           fmt.Sprintf("probe_tiny_%d_d%v", n, direct),
		VGPRCount:      8,
		SGPRCount:      32,
		KernargSize:    n * 4,
		MaxWGSize:      32,
		DirectUserSGPR: directN,
		Code:           code,
	}
}

func TestProbeIssue135Sub2_Correctness(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	outBuf, err := ctx.AllocHostFine(4096)
	if err != nil {
		t.Fatalf("AllocHostFine out: %v", err)
	}
	defer outBuf.Free()
	indBuf, err := ctx.AllocVRAM(4096)
	if err != nil {
		t.Fatalf("AllocVRAM ind: %v", err)
	}
	defer indBuf.Free()
	rec, err := ctx.NewPM4Recorder(16*1024, 16*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	const numWG = uint32(4)
	for _, n := range []uint32{4, 8, 10, 12, 14, 16} {
		k, err := ctx.LoadSpec(buildUserSGPRCheckKernel(n))
		if err != nil {
			t.Fatalf("LoadSpec USER_SGPR=%d FAILED: %v", n, err)
		}
		var args [16]uint32
		args[0] = uint32(outBuf.Addr & 0xFFFFFFFF)
		args[1] = uint32(outBuf.Addr >> 32)
		for i := uint32(2); i < n; i++ {
			args[i] = 0xA5000000 | (n << 8) | i
		}
		outU32 := outBuf.U32Slice()
		// Direct dispatch
		clear(outU32)
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, 32, 1, 1, numWG, 1, 1, unsafe.Pointer(&args[0]), uint64(n)*4); err != nil {
			k.Destroy()
			t.Fatalf("DispatchDirectArgs USER_SGPR=%d: %v", n, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			k.Destroy()
			t.Fatalf("SubmitAndWait direct USER_SGPR=%d: %v", n, err)
		}
		for wg := uint32(0); wg < numWG; wg++ {
			base := wg * (n + 1)
			for i := uint32(0); i < n; i++ {
				if got := outU32[base+i]; got != args[i] {
					k.Destroy()
					t.Fatalf("direct USER_SGPR=%d wg=%d s%d: got 0x%08x want 0x%08x", n, wg, i, got, args[i])
				}
			}
			if got := outU32[base+n]; got != wg {
				k.Destroy()
				t.Fatalf("direct USER_SGPR=%d wg=%d ttmp9: got %d want %d", n, wg, got, wg)
			}
		}

		// Indirect dispatch
		clear(outU32)
		rec.Reset()
		rec.WriteData32(indBuf.Addr, numWG)
		rec.WriteData32(indBuf.Addr+4, 1)
		rec.WriteData32(indBuf.Addr+8, 1)
		rec.BarrierCompute(true)
		if err := rec.DispatchIndirectArgs(k, 32, 1, 1, indBuf.Addr, unsafe.Pointer(&args[0]), uint64(n)*4); err != nil {
			k.Destroy()
			t.Fatalf("DispatchIndirectArgs USER_SGPR=%d: %v", n, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			k.Destroy()
			t.Fatalf("SubmitAndWait indirect USER_SGPR=%d: %v", n, err)
		}
		for wg := uint32(0); wg < numWG; wg++ {
			base := wg * (n + 1)
			for i := uint32(0); i < n; i++ {
				if got := outU32[base+i]; got != args[i] {
					k.Destroy()
					t.Fatalf("indirect USER_SGPR=%d wg=%d s%d: got 0x%08x want 0x%08x", n, wg, i, got, args[i])
				}
			}
			if got := outU32[base+n]; got != wg {
				k.Destroy()
				t.Fatalf("indirect USER_SGPR=%d wg=%d ttmp9: got %d want %d", n, wg, got, wg)
			}
		}
		k.Destroy()
		t.Logf("[Probe 2A Correctness] USER_SGPR=%2d direct+indirect PASS (4 WGs, exact s[0..%d]+ttmp9)", n, n-1)
	}
}

func TestProbeIssue135Sub2_Latency(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	srcBuf, _ := ctx.AllocVRAM(64 * 1024)
	defer srcBuf.Free()
	dstBuf, _ := ctx.AllocVRAM(64 * 1024)
	defer dstBuf.Free()
	tsPool, _ := ctx.NewTimestampPool(16)
	defer tsPool.Destroy()
	rec, _ := ctx.NewPM4Recorder(256*1024, 256*1024)
	defer rec.Free()

	const chainN = 256
	for _, n := range []uint32{8, 10, 14, 16} {
		kKA, err := ctx.LoadSpec(buildTinyBenchKernel(n, false))
		if err != nil {
			t.Fatalf("LoadSpec KA n=%d: %v", n, err)
		}
		kDir, err := ctx.LoadSpec(buildTinyBenchKernel(n, true))
		if err != nil {
			kKA.Destroy()
			t.Fatalf("LoadSpec Dir n=%d: %v", n, err)
		}
		var args [16]uint32
		args[0] = uint32(srcBuf.Addr & 0xFFFFFFFF)
		args[1] = uint32(srcBuf.Addr >> 32)
		args[2] = uint32(dstBuf.Addr & 0xFFFFFFFF)
		args[3] = uint32(dstBuf.Addr >> 32)
		for i := uint32(4); i < n; i++ {
			args[i] = i * 3
		}
		for _, gx := range []uint32{1, 30, 160} {
			// 5 interleaved rounds of 256-dispatch chains (with CSPartialFlush matching Decode layer chains)
			var kaVals, dirVals []float64
			for r := 0; r < 6; r++ {
				order := [2]bool{false, true}
				if r%2 == 1 {
					order = [2]bool{true, false}
				}
				for _, isDir := range order {
					k := kKA
					if isDir {
						k = kDir
					}
					rec.Reset()
					ctx.RecordWriteTimestamp(rec, tsPool, 0)
					for i := 0; i < chainN; i++ {
						_ = ctx.RecordDispatch(rec, k, unsafe.Pointer(&args[0]), uint64(n)*4, gx, 1, 1)
						rec.CSPartialFlush()
					}
					ctx.RecordWriteTimestamp(rec, tsPool, 1)
					if _, err := rec.SubmitAndWait(q); err != nil {
						t.Fatalf("SubmitAndWait n=%d gx=%d dir=%v: %v", n, gx, isDir, err)
					}
					if r == 0 {
						continue
					}
					ts := tsPool.Read(0, 2)
					usPer := hsa.PM4TicksToUS(ts[1]-ts[0]) / float64(chainN)
					if isDir {
						dirVals = append(dirVals, usPer)
					} else {
						kaVals = append(kaVals, usPer)
					}
				}
			}
			_, kaMed := medianFloat64(kaVals)
			_, dirMed := medianFloat64(dirVals)
			t.Logf("[Probe 2B 256x] n=%2d dw (%2d B) gx=%3d | KA=%.3f us/disp | Direct=%.3f us/disp | delta=%+.3f us (%+.2f%%)",
				n, n*4, gx, kaMed, dirMed, dirMed-kaMed, (dirMed-kaMed)/kaMed*100)
		}
		kKA.Destroy()
		kDir.Destroy()
	}
}

func TestProbeIssue135Sub2_IRDirectMultiHSACO(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 GPU probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue: %v", err)
	}

	b := ir.NewBuilder("ir_direct_wgy", 32, 32)
	b.DirectUserSGPR = true
	b.EnableWGIdY = true
	src := b.ArgU64(0)
	dst := b.ArgU64(8)
	stride := b.ArgU32(16)
	bias := b.ArgU32(20)
	// Test s[0:1] & s[2:3] direct pointer args, s[4..5] scalars, and wgIdX/wgIdY shifted to s[8..9].
	idx := b.IAdd(b.GIdX(), b.IMul(b.WGIdY(), stride))
	val := b.IAdd(b.LoadU32(src, idx), bias)
	b.StoreU32(dst, idx, val)
	spec, err := b.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}

	// Specifically exercise BuildMultiHSACO + ResolveKernel (not just LoadSpec!).
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO([]rdna4.KernelSpec{spec}))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	k, err := exe.ResolveKernel("ir_direct_wgy")
	if err != nil {
		t.Fatalf("ResolveKernel: %v", err)
	}
	if k.DirectUserSGPR != 8 {
		t.Fatalf("expected DirectUserSGPR=8 from ResolveKernel, got %d", k.DirectUserSGPR)
	}

	const gx, gy, wgX = 2, 3, 32
	const strideVal = uint32(gx * wgX)
	const n = gx * gy * wgX
	const biasVal = uint32(0x12340000)

	srcBuf, err := ctx.AllocHostFine(uint64(n * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer srcBuf.Free()
	dstBuf, err := ctx.AllocHostFine(uint64(n * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer dstBuf.Free()

	srcS := unsafe.Slice((*uint32)(srcBuf.Ptr), n)
	dstS := unsafe.Slice((*uint32)(dstBuf.Ptr), n)
	for i := range srcS {
		srcS[i] = uint32(i*7 + 3)
		dstS[i] = 0
	}

	var pc struct {
		Src    uint64
		Dst    uint64
		Stride uint32
		Bias   uint32
		Pad0   uint32
		Pad1   uint32
	}
	pc.Src = srcBuf.Addr
	pc.Dst = dstBuf.Addr
	pc.Stride = strideVal
	pc.Bias = biasVal

	rec, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.DispatchDirectArgs(k, wgX, 1, 1, gx, gy, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
		t.Fatalf("DispatchDirectArgs: %v", err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("SubmitAndWait: %v", err)
	}
	for i := 0; i < n; i++ {
		want := srcS[i] + biasVal
		if dstS[i] != want {
			t.Fatalf("mismatch at %d: got 0x%x want 0x%x", i, dstS[i], want)
		}
	}
}
