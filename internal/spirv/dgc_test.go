package spirv_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"os/exec"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// dgcOpPushConst is the 16-byte push constant dynamically swapped per DGC sequence.
type dgcOpPushConst struct {
	OutAddr uint64
	Val     float32
	Idx     uint32
}

// dgcSeqRecord is the 32-byte per-sequence indirect command record:
//   offset  0: ExecSetIdx (uint32)
//   offset  4: PushConst  (dgcOpPushConst, 16B)
//   offset 20: Dispatch   (gx, gy, gz uint32, 12B)
type dgcSeqRecord struct {
	PipeIdx uint32
	OutLo   uint32
	OutHi   uint32
	ValBits uint32
	Idx     uint32
	Gx      uint32
	Gy      uint32
	Gz      uint32
}

// dgcProducerPushConst is used by the GPU producer shader that builds DGC token records directly on GPU.
type dgcProducerPushConst struct {
	CmdBufAddr  uint64
	SeqCntAddr  uint64
	OutBufAddr  uint64
	SeqCount    uint32
	Pad         uint32
}

// buildDGCOpShader builds a tiny compute shader (local_size_x=64) that writes:
//   isMul=false: out[pc.Idx*64 + lid] = float(lid) + pc.Val
//   isMul=true : out[pc.Idx*64 + lid] = float(lid) * pc.Val
func buildDGCOpShader(isMul bool) []uint32 {
	kb := spirv.NewKernelBuilder(64, []uint32{spirv.PCTypeU64, spirv.PCTypeF32, spirv.PCTypeU32}, []uint32{0, 8, 12}, true)
	kb.BeginMain(64)
	lid := kb.LocalIdx()
	outF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	val := kb.LoadPC(1, kb.TF32)
	idx := kb.LoadPC(2, kb.TU32)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	dst := kb.IAdd(kb.IMul(idx, c64), lid)
	fLid := kb.U32ToF32(lid)
	var res uint32
	if isMul {
		res = kb.FMul(fLid, val)
	} else {
		res = kb.FAdd(fLid, val)
	}
	kb.StoreF32(outF32, dst, res)
	return kb.EndMain()
}

// buildDGCProducerShader writes SeqCount DGC records on GPU:
//   even seq i: PipeIdx=0 (Add), Val = float(i+1), Idx = i, Dispatch={1,1,1}
//   odd  seq i: PipeIdx=1 (Mul), Val = float(i+1), Idx = i, Dispatch={1,1,1}
func buildDGCProducerShader() []uint32 {
	kb := spirv.NewKernelBuilder(64, []uint32{spirv.PCTypeU64, spirv.PCTypeU64, spirv.PCTypeU64, spirv.PCTypeU32, spirv.PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(64)
	lid := kb.LocalIdx()
	cmdU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	cntU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	outAddr := kb.LoadPC(2, kb.TU64)
	seqCnt := kb.LoadPC(3, kb.TU32)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreU32(cntU32, kb.C0, seqCnt)
	})
	kb.If(kb.ULt(lid, seqCnt), func() {
		base := kb.Shl(lid, kb.C3) // 8 uint32s (32 bytes) per record
		pipeIdx := kb.BitAnd(lid, kb.C1)
		outLo := kb.M.NewID()
		kb.M.Op(spirv.OpUConvert, kb.TU32, outLo, outAddr)
		c32u64 := kb.M.ConstantU64(kb.TU64, 32)
		outHi64 := kb.M.NewID()
		kb.M.Op(spirv.OpShiftRightLogical, kb.TU64, outHi64, outAddr, c32u64)
		outHi := kb.M.NewID()
		kb.M.Op(spirv.OpUConvert, kb.TU32, outHi, outHi64)

		valF := kb.U32ToF32(kb.IAdd(lid, kb.C1))
		valBits := kb.M.NewID()
		kb.M.Op(spirv.OpBitcast, kb.TU32, valBits, valF)

		kb.StoreU32(cmdU32, base, pipeIdx)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C1), outLo)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C2), outHi)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C3), valBits)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C4), lid)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.M.ConstantU32(kb.TU32, 5)), kb.C1)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C6), kb.C1)
		kb.StoreU32(cmdU32, kb.IAdd(base, kb.C7), kb.C1)
	})
	return kb.EndMain()
}

func TestDGCComputeExecutionAndMicrobenchR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	if !ctx.Info.HasDeviceGeneratedCommands || !ctx.Info.DGCPipelineBindCompute {
		t.Skipf("VK_EXT_device_generated_commands compute pipeline binding unavailable on %s", ctx.Info.Name)
	}
	t.Logf("DGC enabled on %s: maxPipes=%d maxSeq=%d maxTok=%d stride=%d dynLayout=%v",
		ctx.Info.Name, ctx.Info.DGCMaxIndirectPipelines, ctx.Info.DGCMaxIndirectSequences,
		ctx.Info.DGCMaxIndirectTokens, ctx.Info.DGCMaxIndirectStride, ctx.Info.HasDynamicGeneratedPipeLayout)

	addSPV := buildDGCOpShader(false)
	mulSPV := buildDGCOpShader(true)
	prodSPV := buildDGCProducerShader()
	valSPV := func(name string, words []uint32) {
		if path, err := exec.LookPath("spirv-val"); err == nil {
			var b bytes.Buffer
			_ = binary.Write(&b, binary.LittleEndian, words)
			cmd := exec.Command(path, "--target-env", "vulkan1.4")
			cmd.Stdin = &b
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}
	valSPV("dgc_add", addSPV)
	valSPV("dgc_mul", mulSPV)
	valSPV("dgc_producer", prodSPV)

	pipeAdd, err := ctx.CreateComputePipelineIndirectBindable(addSPV, uint32(unsafe.Sizeof(dgcOpPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipelineIndirectBindable(add): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeAdd)
	pipeMul, err := ctx.CreateComputePipelineIndirectBindable(mulSPV, uint32(unsafe.Sizeof(dgcOpPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipelineIndirectBindable(mul): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeMul)
	pipeProd, err := ctx.CreateComputePipeline(prodSPV, uint32(unsafe.Sizeof(dgcProducerPushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(prod): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeProd)

	execSet, err := ctx.CreateIndirectExecutionSet(pipeAdd, 4)
	if err != nil {
		t.Fatalf("CreateIndirectExecutionSet: %v", err)
	}
	defer ctx.DestroyIndirectExecutionSet(execSet)
	ctx.UpdateIndirectExecutionSetPipelines(execSet, []uint32{0, 1}, []*vk.ComputePipeline{pipeAdd, pipeMul})

	stride := uint32(unsafe.Sizeof(dgcSeqRecord{}))
	tokens := []vk.IndirectCommandsToken{
		{Type: vk.DGCTokenExecutionSet, Offset: 0},
		{Type: vk.DGCTokenPushConstant, Offset: 4, PCOffset: 0, PCSize: uint32(unsafe.Sizeof(dgcOpPushConst{}))},
		{Type: vk.DGCTokenDispatch, Offset: 20},
	}
	cmdLayout, err := ctx.CreateIndirectCommandsLayout(0, stride, pipeAdd, tokens)
	if err != nil {
		t.Fatalf("CreateIndirectCommandsLayout: %v", err)
	}
	defer ctx.DestroyIndirectCommandsLayout(cmdLayout)

	const maxSeq = 64
	preSize, preAlign := ctx.GetGeneratedCommandsMemoryRequirements(execSet, nil, cmdLayout, maxSeq)
	t.Logf("DGC preprocess mem req (maxSeq=%d): size=%d B align=%d B", maxSeq, preSize, preAlign)
	if preSize < 64 {
		preSize = 64
	}
	if preAlign > 0 {
		preSize = (preSize + preAlign - 1) &^ (preAlign - 1)
	}

	preBuf, err := ctx.CreateBuffer(preSize, vk.BufUsagePreprocess|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer(preprocess): %v", err)
	}
	defer ctx.DestroyBuffer(preBuf)

	cmdBuf, err := ctx.CreateBuffer(uint64(maxSeq)*uint64(stride), vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer(cmdBuf): %v", err)
	}
	defer ctx.DestroyBuffer(cmdBuf)

	seqCntBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer(seqCnt): %v", err)
	}
	defer ctx.DestroyBuffer(seqCntBuf)

	outBuf, err := ctx.CreateBuffer(maxSeq*64*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatalf("CreateBuffer(out): %v", err)
	}
	defer ctx.DestroyBuffer(outBuf)
	outPtr, err := ctx.MapBuffer(outBuf)
	if err != nil {
		t.Fatal(err)
	}
	hOut := unsafe.Slice((*float32)(outPtr), maxSeq*64)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Functional tests: (a) N=16 dynamic pipeline switch + dynamic PC, (b) N=0 sequenceCount skip!
	for _, tc := range []struct {
		name   string
		seqCnt uint32
	}{
		{"dynamic_switch_16", 16},
		{"zero_skip_0", 0},
		{"dynamic_switch_64", 64},
	} {
		for i := range hOut {
			hOut[i] = -777.0
		}
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		ctx.CmdBarrierHostToCompute(cb)
		pcProd := dgcProducerPushConst{
			CmdBufAddr: cmdBuf.BDA,
			SeqCntAddr: seqCntBuf.BDA,
			OutBufAddr: outBuf.BDA,
			SeqCount:   tc.seqCnt,
		}
		ctx.CmdBindDispatch(cb, pipeProd, unsafe.Pointer(&pcProd), uint32(unsafe.Sizeof(pcProd)), 1, 1, 1)
		ctx.CmdBarrierComputeToDGC(cb)
		ctx.CmdExecuteGeneratedCommands(cb, false, vk.GeneratedCommandsInfo{
			ExecSet:           execSet,
			Layout:            cmdLayout,
			IndirectAddr:      cmdBuf.BDA,
			IndirectSize:      uint64(maxSeq) * uint64(stride),
			PreprocessAddr:    preBuf.BDA,
			PreprocessSize:    preSize,
			MaxSequenceCount:  maxSeq,
			SequenceCountAddr: seqCntBuf.BDA,
		})
		ctx.CmdBarrierCompute(cb)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("%s SubmitAndWait: %v", tc.name, err)
		}

		for s := uint32(0); s < maxSeq; s++ {
			for lane := 0; lane < 64; lane++ {
				got := hOut[int(s)*64+lane]
				var want float32
				if s >= tc.seqCnt {
					want = -777.0
				} else if s&1 == 0 {
					want = float32(lane) + float32(s+1)
				} else {
					want = float32(lane) * float32(s+1)
				}
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%s seq=%d lane=%d: got=%g want=%g", tc.name, s, lane, got, want)
				}
			}
		}
		t.Logf("DGC functional [%s]: PASS 0-ULP (%d sequences verified, skipped tail untouched)", tc.name, tc.seqCnt)
	}

	// 2. Microbenchmark (10ns GPU timestamps): Direct Dispatch vs DispatchIndirect vs DGC (1, 4, 16, 64 seqs)
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)

	indBuf, err := ctx.CreateBuffer(64, vk.BufUsageIndirect|vk.BufUsageStorage, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(indBuf)
	indPtr, err := ctx.MapBuffer(indBuf)
	if err != nil {
		t.Fatal(err)
	}
	hInd := unsafe.Slice((*uint32)(indPtr), 4)
	hInd[0], hInd[1], hInd[2] = 1, 1, 1

	var tlSeq uint64
	const iters = 200
	measureCB := func(rec func(c *vk.CommandBuffer)) float64 {
		c, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.BeginCmd(c, vk.CmdUsageSimultaneous); err != nil {
			t.Fatal(err)
		}
		ctx.CmdResetQueries(c, qp, 0, 2)
		ctx.CmdWriteTimestamp(c, vk.StageCompute, qp, 0)
		rec(c)
		ctx.CmdWriteTimestamp(c, vk.StageCompute, qp, 1)
		if err := ctx.EndCmd(c); err != nil {
			t.Fatal(err)
		}
		var sumNS float64
		for i := 0; i < iters+20; i++ {
			tlSeq++
			if err := ctx.SubmitTimeline(0, c, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
				t.Fatal(err)
			}
			if err := ctx.WaitTimeline(sem, tlSeq, uint64(2*time.Second)); err != nil {
				t.Fatal(err)
			}
			if i >= 20 {
				ts, err := ctx.GetTimestamps(qp, 0, 2)
				if err != nil {
					t.Fatal(err)
				}
				sumNS += float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS)
			}
		}
		return sumNS / float64(iters) / 1000.0
	}

	// Pre-populate cmdBuf once for each N so we measure pure execution latency!
	for _, n := range []uint32{1, 4, 16, 64} {
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		pcProd := dgcProducerPushConst{CmdBufAddr: cmdBuf.BDA, SeqCntAddr: seqCntBuf.BDA, OutBufAddr: outBuf.BDA, SeqCount: n}
		ctx.CmdBindDispatch(cb, pipeProd, unsafe.Pointer(&pcProd), uint32(unsafe.Sizeof(pcProd)), 1, 1, 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		directUs := measureCB(func(c *vk.CommandBuffer) {
			for s := uint32(0); s < n; s++ {
				p := pipeAdd
				if s&1 == 1 {
					p = pipeMul
				}
				pc := dgcOpPushConst{OutAddr: outBuf.BDA, Val: float32(s + 1), Idx: s}
				ctx.CmdBindDispatch(c, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			}
		})
		indUs := measureCB(func(c *vk.CommandBuffer) {
			for s := uint32(0); s < n; s++ {
				p := pipeAdd
				if s&1 == 1 {
					p = pipeMul
				}
				pc := dgcOpPushConst{OutAddr: outBuf.BDA, Val: float32(s + 1), Idx: s}
				ctx.CmdBindDispatchIndirect(c, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), indBuf, 0, 1, 1, 1)
			}
		})
		dgcUs := measureCB(func(c *vk.CommandBuffer) {
			ctx.CmdExecuteGeneratedCommands(c, false, vk.GeneratedCommandsInfo{
				ExecSet:           execSet,
				Layout:            cmdLayout,
				IndirectAddr:      cmdBuf.BDA,
				IndirectSize:      uint64(maxSeq) * uint64(stride),
				PreprocessAddr:    preBuf.BDA,
				PreprocessSize:    preSize,
				MaxSequenceCount:  n,
				SequenceCountAddr: seqCntBuf.BDA,
			})
		})
		t.Logf("Microbench N=%2d seqs: Direct=%.2f us | DispatchIndirect=%.2f us | DGC(inline)=%.2f us", n, directUs, indUs, dgcUs)
	}
}
