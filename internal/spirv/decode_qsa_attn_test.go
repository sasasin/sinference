package spirv

import (
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestDecodeQSAAttnGQASplitKVR9700(t *testing.T) {
	spvS1 := QSAAttentionGQASplitKVStage1Shader()
	spvS2 := QSAAttentionGQASplitKVReduceShader()
	spvV2 := QSAAttentionBatchV2Shader()

	if _, err := exec.LookPath("spirv-val"); err == nil {
		for name, words := range map[string][]uint32{
			"QSAAttentionGQASplitKVStage1": spvS1,
			"QSAAttentionGQASplitKVReduce": spvS2,
		} {
			f, err := os.CreateTemp("", name+"-*.spv")
			if err != nil {
				t.Fatal(err)
			}
			buf := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(buf[i*4:], w)
			}
			_, _ = f.Write(buf)
			f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val %s failed: %v\n%s", name, err, string(out))
			}
		}
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	pV2, err := ctx.CreateComputePipeline(spvV2, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("pipe V2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pV2)
	pS1, err := ctx.CreateComputePipeline(spvS1, uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
	if err != nil {
		t.Fatalf("pipe S1: %v", err)
	}
	defer ctx.DestroyComputePipeline(pS1)
	pS2, err := ctx.CreateComputePipeline(spvS2, uint32(unsafe.Sizeof(QSAAttentionSplitReducePushConst{})), 32)
	if err != nil {
		t.Fatalf("pipe S2: %v", err)
	}
	defer ctx.DestroyComputePipeline(pS2)

	for _, item := range []struct {
		name string
		pipe *vk.ComputePipeline
	}{
		{"QSAAttentionBatchV2", pV2},
		{"QSAAttentionGQASplitKVStage1", pS1},
		{"QSAAttentionGQASplitKVReduce", pS2},
	} {
		stats, _, err := ctx.GetPipelineStats(item.pipe)
		if err == nil && len(stats) > 0 {
			var vgpr, sgpr, spill, codeB, wsm float64
			for _, st := range stats {
				switch st.Name {
				case "VGPRs":
					vgpr = st.ValueFloat()
				case "SGPRs":
					sgpr = st.ValueFloat()
				case "Spilled VGPRs", "Scratch size":
					if v := st.ValueFloat(); v > spill {
						spill = v
					}
				case "Code size":
					codeB = st.ValueFloat()
				case "Subgroups per SIMD", "Max Waves":
					if v := st.ValueFloat(); v > wsm {
						wsm = v
					}
				}
			}
			t.Logf("[Stats %-28s] VGPR=%2.0f SGPR=%3.0f Spill=%.0f CodeB=%5.0f W/SM=%2.0f",
				item.name, vgpr, sgpr, spill, codeB, wsm)
			if spill > 0 {
				t.Fatalf("%s spilled %.0f VGPRs/bytes!", item.name, spill)
			}
		}
	}

	const (
		maxT       = 16
		nHead      = 24
		nHeadKV    = 2
		headDim    = 256
		selStride  = 2064
		resPages   = 8192 // 32,768 tokens VRAM KV cache
		sysPages   = 8192 // 32,768 tokens SysRAM GTT KV cache (2 segments of 4096 pages)
		maxLogPage = 16384
		maxSplits  = 32
	)

	mkBuf := func(sz uint64, props uint32) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, props, 0)
		if err != nil {
			t.Fatalf("CreateBuffer(%d): %v", sz, err)
		}
		var ptr unsafe.Pointer
		if props&vk.MemPropHostVisible != 0 {
			ptr, err = ctx.MapBuffer(b)
			if err != nil {
				t.Fatalf("MapBuffer: %v", err)
			}
		}
		return b, ptr
	}

	rebar := vk.MemPropDeviceLocal | vk.MemPropHostVisible | vk.MemPropHostCoherent
	gtt := vk.MemPropHostVisible | vk.MemPropHostCoherent | vk.MemPropHostCached
	dev := vk.MemPropDeviceLocal

	qFullBuf, qFullPtr := mkBuf(uint64(maxT*nHead*512)*4, rebar)
	defer ctx.DestroyBuffer(qFullBuf)
	kVBuf, kVPtr := mkBuf(uint64(resPages*4*nHeadKV*headDim), rebar)
	defer ctx.DestroyBuffer(kVBuf)
	vVBuf, vVPtr := mkBuf(uint64(resPages*4*nHeadKV*headDim), rebar)
	defer ctx.DestroyBuffer(vVBuf)
	kScVBuf, kScVPtr := mkBuf(uint64(resPages*4*nHeadKV)*4, rebar)
	defer ctx.DestroyBuffer(kScVBuf)
	vScVBuf, vScVPtr := mkBuf(uint64(resPages*4*nHeadKV)*4, rebar)
	defer ctx.DestroyBuffer(vScVBuf)

	kSysBuf, kSysPtr := mkBuf(uint64(sysPages*4*nHeadKV*headDim), gtt)
	defer ctx.DestroyBuffer(kSysBuf)
	vSysBuf, vSysPtr := mkBuf(uint64(sysPages*4*nHeadKV*headDim), gtt)
	defer ctx.DestroyBuffer(vSysBuf)
	kScSysBuf, kScSysPtr := mkBuf(uint64(sysPages*4*nHeadKV)*4, gtt)
	defer ctx.DestroyBuffer(kScSysBuf)
	vScSysBuf, vScSysPtr := mkBuf(uint64(sysPages*4*nHeadKV)*4, gtt)
	defer ctx.DestroyBuffer(vScSysBuf)

	// Segmented sys directory (KVSysSegShift = 12 => 4096 pages/seg)
	nSegs := maxLogPage >> KVSysSegShift
	sysDirBuf, sysDirPtr := mkBuf(uint64(nSegs*4)*8, rebar)
	defer ctx.DestroyBuffer(sysDirBuf)
	sysDir := unsafe.Slice((*uint64)(sysDirPtr), nSegs*4)
	for s := 0; s < nSegs; s++ {
		segOffKV := uint64((s%2)*4096*4*nHeadKV*headDim)
		segOffSc := uint64((s%2)*4096*4*nHeadKV) * 4
		sysDir[s*4+0] = kSysBuf.BDA + segOffKV
		sysDir[s*4+1] = vSysBuf.BDA + segOffKV
		sysDir[s*4+2] = kScSysBuf.BDA + segOffSc
		sysDir[s*4+3] = vScSysBuf.BDA + segOffSc
	}

	p2sBuf, p2sPtr := mkBuf(uint64(maxLogPage)*4, rebar)
	defer ctx.DestroyBuffer(p2sBuf)
	selBuf, selPtr := mkBuf(uint64(maxT*selStride)*4, rebar)
	defer ctx.DestroyBuffer(selBuf)
	widBuf, widPtr := mkBuf(uint64(maxT)*4, rebar)
	defer ctx.DestroyBuffer(widBuf)
	outRefBuf, outRefPtr := mkBuf(uint64(maxT*nHead*headDim)*4, gtt)
	defer ctx.DestroyBuffer(outRefBuf)
	outNewBuf, outNewPtr := mkBuf(uint64(maxT*nHead*headDim)*4, gtt)
	defer ctx.DestroyBuffer(outNewBuf)
	partBuf, _ := mkBuf(uint64(maxT*nHead*maxSplits*QSAAttentionSplitPartStrideF32)*4, dev)
	defer ctx.DestroyBuffer(partBuf)

	// Deterministic PRNG fill
	rng := uint64(0x123456789abcdef1)
	nextF32 := func() float32 {
		rng ^= rng << 13
		rng ^= rng >> 7
		rng ^= rng << 17
		return (float32(rng&0xFFFF)/32768.0 - 1.0)
	}
	nextS8 := func() int8 {
		rng ^= rng << 13
		rng ^= rng >> 7
		rng ^= rng << 17
		return int8(int(rng%255) - 127)
	}

	qFull := unsafe.Slice((*float32)(qFullPtr), maxT*nHead*512)
	for i := range qFull {
		qFull[i] = nextF32() * 0.75
	}
	fillKV := func(kP, vP, ksP, vsP unsafe.Pointer, pages int) {
		kS := unsafe.Slice((*int8)(kP), pages*4*nHeadKV*headDim)
		vS := unsafe.Slice((*int8)(vP), pages*4*nHeadKV*headDim)
		ksS := unsafe.Slice((*float32)(ksP), pages*4*nHeadKV)
		vsS := unsafe.Slice((*float32)(vsP), pages*4*nHeadKV)
		// Fill first 512 pages + strided sample so init stays <20 ms
		for p := 0; p < pages; p++ {
			if p >= 256 && (p&7) != 0 {
				continue
			}
			base := p * 4 * nHeadKV
			for c := 0; c < 4*nHeadKV; c++ {
				ksS[base+c] = 0.015 + float32((p+c)%13)*0.002
				vsS[base+c] = 0.02 + float32((p*3+c)%11)*0.003
			}
			kvBase := p * 4 * nHeadKV * headDim
			for i := 0; i < 4*nHeadKV*headDim; i++ {
				kS[kvBase+i] = nextS8()
				vS[kvBase+i] = nextS8()
			}
		}
	}
	fillKV(kVPtr, vVPtr, kScVPtr, vScVPtr, resPages)
	fillKV(kSysPtr, vSysPtr, kScSysPtr, vScSysPtr, sysPages)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	p2s := unsafe.Slice((*uint32)(p2sPtr), maxLogPage)
	sel := unsafe.Slice((*uint32)(selPtr), maxT*selStride)
	wid := unsafe.Slice((*uint32)(widPtr), maxT)
	outRef := unsafe.Slice((*float32)(outRefPtr), maxT*nHead*headDim)
	outNew := unsafe.Slice((*float32)(outNewPtr), maxT*nHead*headDim)

	// 1. Accuracy sweep: flat, paged, paged+P2S+SysRAM segmented misses, and tricky widths!
	type accCase struct {
		name      string
		T         int
		widths    []uint32
		numSplits uint32
		paged     bool
		useSys    bool
	}
	cases := []accCase{
		{"Flat_EdgeWidths_S32", 4, []uint32{1, 3, 11, 13}, 32, false, false},
		{"Paged_MidWidths_S16", 4, []uint32{12, 64, 512, 2051}, 16, true, false},
		{"Paged_SysMiss25_S32", 4, []uint32{2048, 2049, 2050, 2051}, 32, true, true},
		{"Paged_SysMiss25_T1_S32", 1, []uint32{2051}, 32, true, true},
		{"Paged_SysMiss25_T12_S16", 12, []uint32{1, 4, 12, 13, 47, 128, 513, 1024, 1537, 2048, 2049, 2051}, 16, true, true},
	}

	for _, tc := range cases {
		for p := 0; p < maxLogPage; p++ {
			if tc.useSys && (p%4 == 1) {
				p2s[p] = 0xFFFFFFFF // 25% SysRAM GTT miss!
			} else {
				p2s[p] = uint32((p * 7) % resPages)
			}
		}
		for ti := 0; ti < tc.T; ti++ {
			wid[ti] = tc.widths[ti]
			for s := uint32(0); s < tc.widths[ti]; s++ {
				// Mix 4-token aligned blocks and arbitrary scattered pages
				blk := (s/4)*3 + uint32(ti*17)
				if blk >= maxLogPage {
					blk %= maxLogPage
				}
				sel[ti*selStride+int(s)] = blk*4 + (s & 3)
			}
		}

		var kvFlags uint32
		var p2sAddr, sysK, sysV, sysKSc, sysVSc uint64
		if tc.paged {
			kvFlags |= 1
		}
		if tc.useSys {
			kvFlags |= 8 // segmented sysDir
			p2sAddr = p2sBuf.BDA
			sysK = sysDirBuf.BDA
		} else if tc.paged {
			p2sAddr = p2sBuf.BDA
		}

		pcRef := QSAAttentionBatchPushConst{
			QFullAddr: qFullBuf.BDA, KCacheAddr: kVBuf.BDA, VCacheAddr: vVBuf.BDA,
			KScaleAddr: kScVBuf.BDA, VScaleAddr: vScVBuf.BDA,
			SelAddr: selBuf.BDA, WidthsAddr: widBuf.BDA, OutAddr: outRefBuf.BDA,
			SelStride: selStride, PageToSlotAddr: p2sAddr, KVFlags: kvFlags,
			SysKCacheAddr: sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
		}
		pcS1 := pcRef
		pcS1.OutAddr = partBuf.BDA
		pcS1.Pad = tc.numSplits
		pcS2 := QSAAttentionSplitReducePushConst{
			PartAddr: partBuf.BDA, QFullAddr: qFullBuf.BDA, OutAddr: outNewBuf.BDA,
			NumSplits: tc.numSplits,
		}

		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		ctx.CmdBindDispatch(cb, pV2, unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), nHead, uint32(tc.T), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), nHeadKV, uint32(tc.T), tc.numSplits)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), nHead, uint32(tc.T), 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		maxDiff := float64(0)
		maxRef := float64(0)
		nElem := tc.T * nHead * headDim
		for i := 0; i < nElem; i++ {
			if math.IsNaN(float64(outNew[i])) || math.IsInf(float64(outNew[i]), 0) {
				t.Fatalf("%s: NaN/Inf at idx=%d", tc.name, i)
			}
			d := math.Abs(float64(outNew[i] - outRef[i]))
			if d > maxDiff {
				maxDiff = d
			}
			if a := math.Abs(float64(outRef[i])); a > maxRef {
				maxRef = a
			}
		}
		t.Logf("[Accuracy %-24s] maxDiff=%.3e (maxRef=%.3f)", tc.name, maxDiff, maxRef)
		if maxDiff > 1e-4 {
			t.Fatalf("%s: maxDiff %.3e > 1e-4", tc.name, maxDiff)
		}
	}

	// 2. Microbenchmark on R9700: width=2048, T=1,4,12,16 at 0% and 25% GTT miss rate across NumSplits=16,32.
	for _, missPct := range []int{0, 25} {
		for p := 0; p < maxLogPage; p++ {
			if missPct > 0 && (p%4 == 1) {
				p2s[p] = 0xFFFFFFFF
			} else {
				p2s[p] = uint32((p * 13) % resPages)
			}
		}
		for ti := 0; ti < maxT; ti++ {
			wid[ti] = 2048
			for s := 0; s < 2048; s++ {
				blk := (s/4)*19 + ti*7
				if blk >= maxLogPage {
					blk %= maxLogPage
				}
				sel[ti*selStride+s] = uint32(blk*4 + (s & 3))
			}
		}
		kvFlags := uint32(1 | 8)
		for _, T := range []int{1, 4, 12, 16} {
			pcV2 := QSAAttentionBatchPushConst{
				QFullAddr: qFullBuf.BDA, KCacheAddr: kVBuf.BDA, VCacheAddr: vVBuf.BDA,
				KScaleAddr: kScVBuf.BDA, VScaleAddr: vScVBuf.BDA,
				SelAddr: selBuf.BDA, WidthsAddr: widBuf.BDA, OutAddr: outRefBuf.BDA,
				SelStride: selStride, PageToSlotAddr: p2sBuf.BDA, KVFlags: kvFlags,
				SysKCacheAddr: sysDirBuf.BDA,
			}
			const reps = 40
			runV2 := func() float64 {
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				for r := 0; r < reps; r++ {
					ctx.CmdBindDispatch(cb, pV2, unsafe.Pointer(&pcV2), uint32(unsafe.Sizeof(pcV2)), nHead, uint32(T), 1)
					ctx.CmdBarrierCompute(cb)
				}
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb) // warmup
				t0 := time.Now()
				_ = ctx.SubmitAndWait(0, cb)
				return float64(time.Since(t0).Nanoseconds()) / float64(reps) / 1000.0
			}
			v2Us := runV2()

			for _, ns := range []uint32{16, 32} {
				pcS1 := pcV2
				pcS1.OutAddr = partBuf.BDA
				pcS1.Pad = ns
				pcS2 := QSAAttentionSplitReducePushConst{
					PartAddr: partBuf.BDA, QFullAddr: qFullBuf.BDA, OutAddr: outNewBuf.BDA,
					NumSplits: ns,
				}
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				for r := 0; r < reps; r++ {
					ctx.CmdBindDispatch(cb, pS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), nHeadKV, uint32(T), ns)
					ctx.CmdBarrierCompute(cb)
					ctx.CmdBindDispatch(cb, pS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), nHead, uint32(T), 1)
					ctx.CmdBarrierCompute(cb)
				}
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb) // warmup
				t0 := time.Now()
				_ = ctx.SubmitAndWait(0, cb)
				splitUs := float64(time.Since(t0).Nanoseconds()) / float64(reps) / 1000.0
				t.Logf("[Bench miss=%2d%% T=%2d S=%2d] V2=%6.1f us -> SplitKV=%6.1f us (%.2fx, 12-layer: %.2f -> %.2f ms)",
					missPct, T, ns, v2Us, splitUs, v2Us/splitUs, v2Us*12/1000.0, splitUs*12/1000.0)
			}
		}
	}
}
