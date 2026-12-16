package spirv

// PersistentMTPProtoPushConst is the 48-byte push constant for the Step-3 Producer/Consumer
// persistent megakernel prototype (WG 0 = virtual controller/producer, WG 1..NumWGs-1 = compute workers).
type PersistentMTPProtoPushConst struct {
	CtrlAddr       uint64 // [16] uint32 control queue in DEVICE_LOCAL VRAM (zero-init once)
	WorkAddr       uint64 // [WorkSize] float32 ping-pong activation/logits scratch
	WeightAddr     uint64 // [WeightSize] float32 synthetic weight buffer (VRAM bandwidth probe)
	OutAddr        uint64 // [16] uint32 output: [0]=execSteps, [1]=cumProbBits, [2..6]=topIDs[0..4]
	NumWGs         uint32 // total resident WGs (e.g. 192 on R9700 64 CUs = 1 Producer + 191 Consumers)
	MaxSteps       uint32 // max MTP draft steps (e.g. 5)
	StagesPerStep  uint32 // dependent compute stages per MTP step (e.g. 12)
	StopAfterStep  uint32 // simulated early-stop step (1..MaxSteps; triggers WG-0 autonomous exit)
}

const (
	persistentOpCompute uint32 = 1
	persistentOpExit    uint32 = 2
)

// PersistentMTPProtoShader implements a Producer-WG (WG 0) + Consumer-WGs (WG 1..N-1) resident
// persistent megakernel prototype on Vulkan 1.4 Memory Model (ScopeDevice).
//
// Architecture:
//   - WG 0 (Producer / virtual microcontroller): drives a multi-step MTP loop (MaxSteps x StagesPerStep),
//     dispatches work descriptors to ctrl[0..4], waits for (NumWGs-1) consumers on ctrl[5], evaluates
//     per-step confidence/early-stop directly on GPU, and broadcasts persistentOpExit without returning to CPU.
//   - WG 1..NumWGs-1 (Consumers): spin on ctrl[0] (Acquire), execute assigned stage work (or realistic
//     strided VRAM reduction/matvec), flush writes (Release|MakeAvailable), and signal ctrl[5] (AtomicIAdd).
//
// Grid = (NumWGs, 1, 1) with NumWGs <= resident hardware limit (192 on R9700 64 CUs), local_size_x = 128.
func PersistentMTPProtoShader(workElemsPerWG uint32) []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36, 40, 44},
		true,
	)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	shCmd, ptrShCmd := kb.DeclareWorkgroupU32(4) // [0]=op, [1]=step, [2]=stage, [3]=nextSeq
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vSeq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSeq, StorageFunction)
	vExecSteps := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vExecSteps, StorageFunction)
	vStopped := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vStopped, StorageFunction)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vAcc, StorageFunction)

	ctrlU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	workF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	weightF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	outU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	numWGs := kb.LoadPC(4, kb.TU32)
	maxSteps := kb.LoadPC(5, kb.TU32)
	stagesPerStep := kb.LoadPC(6, kb.TU32)
	stopAfter := kb.LoadPC(7, kb.TU32)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	numWorkers := kb.ISub(numWGs, kb.C1)

	cScopeDev := kb.M.ConstantU32(kb.TU32, ScopeDevice)
	cSemRelMake := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable)
	cSemAcqVis := kb.M.ConstantU32(kb.TU32, MemSemAcquire|MemSemUniformMemory|MemSemMakeVisible)
	cSemAcq := kb.M.ConstantU32(kb.TU32, MemSemAcquire|MemSemUniformMemory)
	cSemRel := kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory)
	cSemAcqRel := kb.M.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemUniformMemory)

	cOpComp := kb.M.ConstantU32(kb.TU32, persistentOpCompute)
	cOpExit := kb.M.ConstantU32(kb.TU32, persistentOpExit)
	c5 := kb.M.ConstantU32(kb.TU32, 5)
	cLocalX := kb.M.ConstantU32(kb.TU32, localX)
	cWorkPerWG := kb.M.ConstantU32(kb.TU32, workElemsPerWG)

	pSeq := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, pSeq, ctrlU32, kb.C0, kb.C0)
	pDone := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, pDone, ctrlU32, kb.C0, c5)

	// Read initial ctrl[0] so repeated dispatches reuse ctrlBuf with zero host reset!
	kb.If(kb.IEq(lid, kb.C0), func() {
		initSeq := kb.M.NewID()
		kb.M.Op(OpAtomicLoad, kb.TU32, initSeq, pSeq, cScopeDev, cSemAcq)
		kb.StoreSharedU32(shCmd, ptrShCmd, kb.C3, initSeq)
	})
	kb.WorkgroupBarrier()
	kb.M.Op(OpStore, vSeq, kb.LoadSharedU32(shCmd, ptrShCmd, kb.C3))

	isProducer := kb.IEq(wg, kb.C0)
	kb.IfElse(isProducer, func() {
		// ================= WG 0: VIRTUAL MICROCONTROLLER (PRODUCER) =================
		kb.If(kb.IEq(lid, kb.C0), func() {
			// Startup rendezvous: wait until all (NumWGs-1) consumers have read initSeq before advancing ctrl[0]!
			lblRH := kb.M.NewID()
			lblRB := kb.M.NewID()
			lblRC := kb.M.NewID()
			lblRE := kb.M.NewID()
			kb.M.Op(OpBranch, lblRH)
			kb.Label(lblRH)
			rSeen := kb.M.NewID()
			kb.M.Op(OpAtomicLoad, kb.TU32, rSeen, pDone, cScopeDev, cSemAcq)
			stillInit := kb.ULt(rSeen, numWorkers)
			kb.M.Op(OpLoopMerge, lblRE, lblRC, LoopControlNone)
			kb.M.Op(OpBranchConditional, stillInit, lblRB, lblRE)
			kb.Label(lblRB)
			kb.ForU32(kb.C0, kb.C8, kb.C1, func(_ uint32) {})
			kb.M.Op(OpBranch, lblRC)
			kb.Label(lblRC)
			kb.M.Op(OpBranch, lblRH)
			kb.Label(lblRE)
			kb.M.Op(OpAtomicStore, pDone, cScopeDev, kb.C0, kb.C0)

			kb.M.Op(OpStore, vExecSteps, kb.C0)
			kb.M.Op(OpStore, vStopped, kb.C0)

			kb.ForU32DontUnroll(kb.C0, maxSteps, kb.C1, func(step uint32) {
				stopped := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, stopped, vStopped)
				kb.If(kb.IEq(stopped, kb.C0), func() {
					kb.ForU32DontUnroll(kb.C0, stagesPerStep, kb.C1, func(st uint32) {
						// 1. Publish stage command descriptor {op=COMPUTE, step, stage}
						kb.StoreU32NP(ctrlU32, kb.C1, cOpComp)
						kb.StoreU32NP(ctrlU32, kb.C2, step)
						kb.StoreU32NP(ctrlU32, kb.C3, st)
						kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)

						// 2. Advance cmdSeq (Release) -> wakes all 191 Consumer WGs!
						curS := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, curS, vSeq)
						nxtS := kb.IAdd(curS, kb.C1)
						kb.M.Op(OpStore, vSeq, nxtS)
						kb.M.Op(OpAtomicStore, pSeq, cScopeDev, cSemRel, nxtS)

						// 3. Wait for all (NumWGs-1) Consumer WGs to complete this stage
						lblWH := kb.M.NewID()
						lblWB := kb.M.NewID()
						lblWC := kb.M.NewID()
						lblWE := kb.M.NewID()
						kb.M.Op(OpBranch, lblWH)
						kb.Label(lblWH)
						dSeen := kb.M.NewID()
						kb.M.Op(OpAtomicLoad, kb.TU32, dSeen, pDone, cScopeDev, cSemAcq)
						stillWaitDone := kb.ULt(dSeen, numWorkers)
						kb.M.Op(OpLoopMerge, lblWE, lblWC, LoopControlNone)
						kb.M.Op(OpBranchConditional, stillWaitDone, lblWB, lblWE)
						kb.Label(lblWB)
						kb.ForU32(kb.C0, kb.C8, kb.C1, func(_ uint32) {})
						kb.M.Op(OpBranch, lblWC)
						kb.Label(lblWC)
						kb.M.Op(OpBranch, lblWH)
						kb.Label(lblWE)

						// Reset doneCount for next stage (all consumers are idle waiting on next cmdSeq!)
						kb.M.Op(OpAtomicStore, pDone, cScopeDev, kb.C0, kb.C0)
						kb.M.Op(OpMemoryBarrier, cScopeDev, cSemAcqVis)
					})

					// End-of-step GPU-autonomous confidence/early-stop evaluation inside WG 0!
					// Read worker 1's output summary and record step token output.
					summaryF := kb.LoadF32NP(workF32, kb.C0)
					summaryBits := kb.M.NewID()
					kb.M.Op(OpBitcast, kb.TU32, summaryBits, summaryF)
					kb.StoreU32(outU32, kb.IAdd(kb.C2, step), summaryBits)

					nextExec := kb.IAdd(step, kb.C1)
					kb.M.Op(OpStore, vExecSteps, nextExec)
					kb.If(kb.UGe(nextExec, stopAfter), func() {
						kb.M.Op(OpStore, vStopped, kb.C1)
					})
				})
			})

			// Record executed step count and broadcast EXIT command to all Consumer WGs!
			finalSteps := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, finalSteps, vExecSteps)
			kb.StoreU32(outU32, kb.C0, finalSteps)

			kb.StoreU32NP(ctrlU32, kb.C1, cOpExit)
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
			curS := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, curS, vSeq)
			nxtS := kb.IAdd(curS, kb.C1)
			kb.M.Op(OpStore, vSeq, nxtS)
			kb.M.Op(OpAtomicStore, pSeq, cScopeDev, cSemRel, nxtS)
		})
	}, func() {
		// ================= WG 1..NumWGs-1: COMPUTE WORKERS (CONSUMERS) =================
		workerID := kb.ISub(wg, kb.C1)
		// Signal startup rendezvous arrival (after initSeq was captured above) so WG 0 can safely begin!
		kb.If(kb.IEq(lid, kb.C0), func() {
			oldR := kb.M.NewID()
			kb.M.Op(OpAtomicIAdd, kb.TU32, oldR, pDone, cScopeDev, cSemAcqRel, kb.C1)
		})
		lblLoop := kb.M.NewID()
		lblFetch := kb.M.NewID()
		lblBody := kb.M.NewID()
		lblCont := kb.M.NewID()
		lblExit := kb.M.NewID()
		kb.M.Op(OpBranch, lblLoop)
		kb.Label(lblLoop)
		// Advance expected cmdSeq and emit structured OpLoopMerge at loop header!
		curS := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, curS, vSeq)
		wantS := kb.IAdd(curS, kb.C1)
		kb.M.Op(OpStore, vSeq, wantS)
		kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
		kb.M.Op(OpBranch, lblFetch)

		kb.Label(lblFetch)
		// Thread 0 spins for Producer's next command & broadcasts via LDS
		kb.If(kb.IEq(lid, kb.C0), func() {
			lblSH := kb.M.NewID()
			lblSB := kb.M.NewID()
			lblSC := kb.M.NewID()
			lblSE := kb.M.NewID()
			kb.M.Op(OpBranch, lblSH)
			kb.Label(lblSH)
			sSeen := kb.M.NewID()
			kb.M.Op(OpAtomicLoad, kb.TU32, sSeen, pSeq, cScopeDev, cSemAcq)
			stillW := kb.ULt(sSeen, wantS)
			kb.M.Op(OpLoopMerge, lblSE, lblSC, LoopControlNone)
			kb.M.Op(OpBranchConditional, stillW, lblSB, lblSE)
			kb.Label(lblSB)
			kb.ForU32(kb.C0, kb.C8, kb.C1, func(_ uint32) {})
			kb.M.Op(OpBranch, lblSC)
			kb.Label(lblSC)
			kb.M.Op(OpBranch, lblSH)
			kb.Label(lblSE)
			kb.M.Op(OpMemoryBarrier, cScopeDev, cSemAcqVis)
			kb.StoreSharedU32(shCmd, ptrShCmd, kb.C0, kb.LoadU32NP(ctrlU32, kb.C1))
			kb.StoreSharedU32(shCmd, ptrShCmd, kb.C1, kb.LoadU32NP(ctrlU32, kb.C2))
			kb.StoreSharedU32(shCmd, ptrShCmd, kb.C2, kb.LoadU32NP(ctrlU32, kb.C3))
		})
		kb.WorkgroupBarrier()

		op := kb.LoadSharedU32(shCmd, ptrShCmd, kb.C0)
		isDone := kb.IEq(op, cOpExit)
		kb.M.Op(OpBranchConditional, isDone, lblExit, lblBody)

		kb.Label(lblBody)
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemAcqVis)
		stepVal := kb.LoadSharedU32(shCmd, ptrShCmd, kb.C1)
		stageVal := kb.LoadSharedU32(shCmd, ptrShCmd, kb.C2)

		// Execute per-WG compute tile: read prior stage value + stream workElemsPerWG floats from VRAM weights
		baseOff := kb.IMul(workerID, cWorkPerWG)
		kb.M.Op(OpStore, vAcc, kb.CF0)
		if workElemsPerWG > 0 {
			kb.ForU32(lid, cWorkPerWG, cLocalX, func(i uint32) {
				idx := kb.IAdd(baseOff, i)
				wVal := kb.LoadF32NP(weightF32, idx)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc)
				kb.M.Op(OpStore, vAcc, kb.FAdd(curA, wVal))
			})
		}
		acc := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, acc, vAcc)
		subSum := kb.SubgroupFAdd(acc)
		kb.If(kb.IEq(lid, kb.C0), func() {
			// Chain cross-stage value: work[workerID] = prev + subSum + float(step*100 + stage + 1)
			c100 := kb.M.ConstantU32(kb.TU32, 100)
			tag := kb.U32ToF32(kb.IAdd(kb.IAdd(kb.IMul(stepVal, c100), stageVal), kb.C1))
			prev := kb.LoadF32NP(workF32, workerID)
			kb.StoreF32NP(workF32, workerID, kb.FAdd(kb.FAdd(prev, subSum), tag))
		})

		// Publish worker writes (Release|MakeAvailable) and increment doneCount!
		kb.M.Op(OpMemoryBarrier, cScopeDev, cSemRelMake)
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			oldD := kb.M.NewID()
			kb.M.Op(OpAtomicIAdd, kb.TU32, oldD, pDone, cScopeDev, cSemAcqRel, kb.C1)
		})
		kb.M.Op(OpBranch, lblCont)

		kb.Label(lblCont)
		kb.M.Op(OpBranch, lblLoop)
		kb.Label(lblExit)
	})

	return kb.EndMain()
}

// PersistentMTPBaselineStageShader executes the exact same per-stage worker computation as
// PersistentMTPProtoShader, but as a normal per-stage Vulkan compute dispatch (for apples-to-apples
// latency comparison: Persistent Producer/Consumer vs Pre-recorded CB + CmdBarrierCompute).
func PersistentMTPBaselineStageShader(workElemsPerWG uint32) []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32},
		[]uint32{0, 8, 16, 20},
		true,
	)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vAcc, StorageFunction)

	workF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	weightF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	stepVal := kb.LoadPC(2, kb.TU32)
	stageVal := kb.LoadPC(3, kb.TU32)

	workerID := kb.WGIdX()
	lid := kb.LocalIdx()
	cLocalX := kb.M.ConstantU32(kb.TU32, localX)
	cWorkPerWG := kb.M.ConstantU32(kb.TU32, workElemsPerWG)
	baseOff := kb.IMul(workerID, cWorkPerWG)

	kb.M.Op(OpStore, vAcc, kb.CF0)
	if workElemsPerWG > 0 {
		kb.ForU32(lid, cWorkPerWG, cLocalX, func(i uint32) {
			idx := kb.IAdd(baseOff, i)
			wVal := kb.LoadF32(weightF32, idx)
			curA := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, curA, vAcc)
			kb.M.Op(OpStore, vAcc, kb.FAdd(curA, wVal))
		})
	}
	acc := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, acc, vAcc)
	subSum := kb.SubgroupFAdd(acc)
	kb.If(kb.IEq(lid, kb.C0), func() {
		c100 := kb.M.ConstantU32(kb.TU32, 100)
		tag := kb.U32ToF32(kb.IAdd(kb.IAdd(kb.IMul(stepVal, c100), stageVal), kb.C1))
		prev := kb.LoadF32(workF32, workerID)
		kb.StoreF32(workF32, workerID, kb.FAdd(kb.FAdd(prev, subSum), tag))
	})
	return kb.EndMain()
}
