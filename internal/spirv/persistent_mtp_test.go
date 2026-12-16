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

// TestPersistentMTPPrototypeR9700 evaluates Issue #25 Step 3:
// Producer-WG (WG 0) + Consumer-WGs (WG 1..191) resident persistent megakernel prototype
// for an MTP 1-layer multi-step loop (5 steps x 12 stages/step) on R9700 + Mesa RADV 26.2.4:
//   1. spirv-val Vulkan 1.4 validation & RADV ACO static stats (VGPR, Spill, W/SM, CodeB, LDSB).
//   2. 500-iteration deadlock & 0-ULP correctness stress test across varying early-stop depths (1..5).
//   3. 10ns GPU timestamp benchmark vs Pre-recorded CB (+ CmdBarrierCompute) and #23 0-WG Indirect skip
//      in BOTH control-bound (0 B/stage) and realistic MTP VRAM-bandwidth-bound (~18 MiB/stage) regimes.
func TestPersistentMTPPrototypeR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)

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

	const (
		numWGs        = 192 // 64 CUs x 3 resident WGs/CU on R9700 (1 Producer + 191 Consumers)
		numWorkers    = numWGs - 1
		maxSteps      = 5
		stagesPerStep = 12
	)

	// Test two regimes:
	//   (A) control_only: 0 weight loads/stage -> isolates pure Producer/Consumer dispatch & barrier latency
	//   (B) mtp_bw_scale: 24,576 float32/WG (~18.8 MiB/stage across 191 WGs, matching MTP QKV+MoE+LMHead VRAM scale)
	regimes := []struct {
		name           string
		workElemsPerWG uint32
	}{
		{"control_only_0B", 0},
		{"mtp_bw_18MiB_stage", 24576},
	}

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	sem, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroySemaphore(sem)
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	ctrlBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(ctrlBuf)
	ctrlPtr, err := ctx.MapBuffer(ctrlBuf)
	if err != nil {
		t.Fatal(err)
	}
	clear(unsafe.Slice((*byte)(ctrlPtr), 64))

	workBuf, err := ctx.CreateBuffer(numWGs*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(workBuf)
	workPtr, err := ctx.MapBuffer(workBuf)
	if err != nil {
		t.Fatal(err)
	}
	hWork := unsafe.Slice((*float32)(workPtr), numWGs)

	outBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(outBuf)
	outPtr, err := ctx.MapBuffer(outBuf)
	if err != nil {
		t.Fatal(err)
	}
	hOut := unsafe.Slice((*uint32)(outPtr), 16)

	weightBytes := uint64(numWorkers) * 24576 * 4 // ~18.8 MiB in pure DEVICE_LOCAL GDDR6
	weightBuf, err := ctx.CreateBuffer(weightBytes, vk.BufUsageStorage|vk.BufUsageBDA|vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(weightBuf)

	// Zero weightBuf cleanly via ZeroBufShader
	pipeZero, err := ctx.CreateComputePipeline(spirv.ZeroBufShader(), 16, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pipeZero)
	cbInit, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	if err := ctx.BeginCmd(cbInit, vk.CmdUsageOneTime); err != nil {
		t.Fatal(err)
	}
	var pcZero struct {
		Dst   uint64
		Count uint32
		Pad   uint32
	}
	pcZero.Dst = weightBuf.BDA
	pcZero.Count = uint32(weightBytes / 4)
	ctx.CmdBindDispatch(cbInit, pipeZero, unsafe.Pointer(&pcZero), 16, (pcZero.Count+255)/256, 1, 1)
	if err := ctx.EndCmd(cbInit); err != nil {
		t.Fatal(err)
	}
	if err := ctx.SubmitAndWait(0, cbInit); err != nil {
		t.Fatal(err)
	}

	// Indirect grids buffer for #23-style 0-WG skipped tail comparison
	indBuf, err := ctx.CreateBuffer(64, vk.BufUsageIndirect|vk.BufUsageStorage, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(indBuf)
	indPtr, err := ctx.MapBuffer(indBuf)
	if err != nil {
		t.Fatal(err)
	}
	hInd := unsafe.Slice((*uint32)(indPtr), 8)
	hInd[0], hInd[1], hInd[2] = numWorkers, 1, 1 // active slot
	hInd[4], hInd[5], hInd[6] = 0, 1, 1          // 0-WG skipped slot

	var tlSeq uint64
	for rIdx, reg := range regimes {
		persSPV := spirv.PersistentMTPProtoShader(reg.workElemsPerWG)
		baseSPV := spirv.PersistentMTPBaselineStageShader(reg.workElemsPerWG)
		valSPV("persistent_"+reg.name, persSPV)
		valSPV("baseline_"+reg.name, baseSPV)

		pipePers, err := ctx.CreateComputePipeline(persSPV, uint32(unsafe.Sizeof(spirv.PersistentMTPProtoPushConst{})), 32)
		if err != nil {
			t.Fatalf("CreateComputePipeline(pers %s): %v", reg.name, err)
		}
		defer ctx.DestroyComputePipeline(pipePers)

		pipeBase, err := ctx.CreateComputePipeline(baseSPV, 24, 32)
		if err != nil {
			t.Fatalf("CreateComputePipeline(base %s): %v", reg.name, err)
		}
		defer ctx.DestroyComputePipeline(pipeBase)

		// 1. Report exact RADV ACO static pipeline stats!
		if stats, sg, err := ctx.GetPipelineStats(pipePers); err == nil {
			var sgpr, vgpr, spill, codeB, ldsB, wsm int64
			for _, st := range stats {
				v := int64(st.ValueFloat())
				switch st.Name {
				case "SGPRs":
					sgpr = v
				case "VGPRs":
					vgpr = v
				case "Spilled VGPRs", "Scratch size":
					if v > spill {
						spill = v
					}
				case "Code size":
					codeB = v
				case "LDS size":
					ldsB = v
				case "Subgroups per SIMD", "Max Waves":
					wsm = v
				}
			}
			t.Logf("ACO Stats [Persistent_%s]: wave=%d SGPR=%d VGPR=%d Spill=%d CodeB=%d LDSB=%d W/SM=%d",
				reg.name, sg, sgpr, vgpr, spill, codeB, ldsB, wsm)
		}

		// 2. 500-iteration deadlock & 0-ULP correctness stress test (only on control_only for speed)
		if rIdx == 0 {
			cbStress, err := ctx.AllocCommandBuffer(pool)
			if err != nil {
				t.Fatal(err)
			}
			for iter := 0; iter < 500; iter++ {
				stopAt := uint32((iter % maxSteps) + 1)
				clear(hWork)
				clear(hOut)
				if err := ctx.BeginCmd(cbStress, vk.CmdUsageOneTime); err != nil {
					t.Fatal(err)
				}
				ctx.CmdBarrierHostToCompute(cbStress)
				pc := spirv.PersistentMTPProtoPushConst{
					CtrlAddr: ctrlBuf.BDA, WorkAddr: workBuf.BDA, WeightAddr: weightBuf.BDA, OutAddr: outBuf.BDA,
					NumWGs: numWGs, MaxSteps: maxSteps, StagesPerStep: stagesPerStep, StopAfterStep: stopAt,
				}
				ctx.CmdBindDispatch(cbStress, pipePers, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), numWGs, 1, 1)
				if err := ctx.EndCmd(cbStress); err != nil {
					t.Fatal(err)
				}
				tlSeq++
				if err := ctx.SubmitTimeline(0, cbStress, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
					t.Fatal(err)
				}
				if err := ctx.WaitTimeline(sem, tlSeq, uint64(2*time.Second)); err != nil {
					t.Fatalf("DEADLOCK at iter=%d stopAt=%d: %v", iter, stopAt, err)
				}
				if hOut[0] != stopAt {
					t.Fatalf("iter=%d: execSteps=%d want %d", iter, hOut[0], stopAt)
				}
				var want float32
				for s := uint32(0); s < stopAt; s++ {
					for st := uint32(0); st < stagesPerStep; st++ {
						want += float32(s*100 + st + 1)
					}
					gotStep := math.Float32frombits(hOut[2+s])
					if math.Float32bits(gotStep) != math.Float32bits(want) {
						t.Fatalf("iter=%d stopAt=%d step=%d: got=%g want=%g", iter, stopAt, s, gotStep, want)
					}
				}
				for w := 0; w < numWorkers; w++ {
					if math.Float32bits(hWork[w]) != math.Float32bits(want) {
						t.Fatalf("iter=%d worker=%d: got=%g want=%g", iter, w, hWork[w], want)
					}
				}
			}
			t.Logf("Persistent Producer/Consumer Stress: 500/500 iterations (stopAt=1..5, 192 WGs) -> 0 deadlocks, 0-ULP 100%% EXACT!")
		}

		// 3. 10ns GPU timestamp benchmark: Full 5 steps vs Early-Stop at 2/5 steps
		iters := 100
		if reg.workElemsPerWG > 0 {
			iters = 40
		}
		benchCB := func(rec func(c *vk.CommandBuffer)) float64 {
			cb, err := ctx.AllocCommandBuffer(pool)
			if err != nil {
				t.Fatal(err)
			}
			if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				t.Fatal(err)
			}
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageCompute, qp, 0)
			rec(cb)
			ctx.CmdWriteTimestamp(cb, vk.StageCompute, qp, 1)
			if err := ctx.EndCmd(cb); err != nil {
				t.Fatal(err)
			}
			var sumNS float64
			for i := 0; i < iters+10; i++ {
				tlSeq++
				if err := ctx.SubmitTimeline(0, cb, nil, 0, 0, sem, tlSeq, vk.StageAllCommands); err != nil {
					t.Fatal(err)
				}
				if err := ctx.WaitTimeline(sem, tlSeq, uint64(3*time.Second)); err != nil {
					t.Fatal(err)
				}
				if i >= 10 {
					ts, err := ctx.GetTimestamps(qp, 0, 2)
					if err != nil {
						t.Fatal(err)
					}
					sumNS += float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS)
				}
			}
			return sumNS / float64(iters) / 1000.0
		}

		for _, stopAt := range []uint32{5, 2} {
			persUs := benchCB(func(cb *vk.CommandBuffer) {
				pc := spirv.PersistentMTPProtoPushConst{
					CtrlAddr: ctrlBuf.BDA, WorkAddr: workBuf.BDA, WeightAddr: weightBuf.BDA, OutAddr: outBuf.BDA,
					NumWGs: numWGs, MaxSteps: maxSteps, StagesPerStep: stagesPerStep, StopAfterStep: stopAt,
				}
				ctx.CmdBindDispatch(cb, pipePers, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), numWGs, 1, 1)
			})
			prerecExactUs := benchCB(func(cb *vk.CommandBuffer) {
				for s := uint32(0); s < stopAt; s++ {
					for st := uint32(0); st < stagesPerStep; st++ {
						var pc struct {
							WorkAddr, WeightAddr uint64
							Step, Stage          uint32
						}
						pc.WorkAddr, pc.WeightAddr, pc.Step, pc.Stage = workBuf.BDA, weightBuf.BDA, s, st
						ctx.CmdBindDispatch(cb, pipeBase, unsafe.Pointer(&pc), 24, numWorkers, 1, 1)
						ctx.CmdBarrierCompute(cb)
					}
				}
			})
			indirectZeroWGUs := benchCB(func(cb *vk.CommandBuffer) {
				for s := uint32(0); s < maxSteps; s++ {
					off := uint64(0)
					if s >= stopAt {
						off = 16 // 0-WG skipped slot (#23 model)
					}
					for st := uint32(0); st < stagesPerStep; st++ {
						var pc struct {
							WorkAddr, WeightAddr uint64
							Step, Stage          uint32
						}
						pc.WorkAddr, pc.WeightAddr, pc.Step, pc.Stage = workBuf.BDA, weightBuf.BDA, s, st
						ctx.CmdBindDispatchIndirect(cb, pipeBase, unsafe.Pointer(&pc), 24, indBuf, off, numWorkers, 1, 1)
						ctx.CmdBarrierCompute(cb)
					}
				}
			})
			t.Logf("Bench [%-18s] active=%d/%d steps (%2d stages): Persistent=%.1f us | PreRecDirect=%.1f us | #23_Indirect0WG=%.1f us (Pers vs #23: %+.1f us, %.2fx)",
				reg.name, stopAt, maxSteps, stopAt*stagesPerStep, persUs, prerecExactUs, indirectZeroWGUs,
				persUs-indirectZeroWGUs, indirectZeroWGUs/persUs)
		}
	}
}
