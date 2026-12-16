package engine

import (
	"fmt"
	"os"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// DGCPipelineSet bundles a reusable VK_EXT_device_generated_commands execution set,
// indirect commands layout, and preprocess scratch buffer for multi-pipeline dynamic
// dispatch on GPU (used by CommitBatch and designed to be reused by future dynamic
// routing such as #18 short/long-context QSA switching).
type DGCPipelineSet struct {
	ExecSet   *vk.IndirectExecutionSet
	CmdLayout *vk.IndirectCommandsLayout
	PreBuf    *vk.Buffer
	PreSize   uint64
	MaxSeqs   uint32
	Stride    uint32
}

// NewDGCPipelineSet builds a compute DGC execution set and layout for pipelines sharing
// a unified push-constant size pcSize:
//   offset 0           : ExecSetIdx (uint32)
//   offset 4           : PushConstant (pcSize bytes)
//   offset 4 + pcSize  : Dispatch {gx, gy, gz} (12 bytes)
func NewDGCPipelineSet(ctx *vk.Context, pipes []*vk.ComputePipeline, pcSize uint32, maxSeqs uint32) (*DGCPipelineSet, error) {
	if !ctx.Info.HasDeviceGeneratedCommands || !ctx.Info.DGCPipelineBindCompute {
		return nil, fmt.Errorf("DGC compute pipeline binding unavailable")
	}
	if len(pipes) == 0 {
		return nil, fmt.Errorf("empty DGC pipeline list")
	}
	execSet, err := ctx.CreateIndirectExecutionSet(pipes[0], uint32(len(pipes)))
	if err != nil {
		return nil, err
	}
	indices := make([]uint32, len(pipes))
	for i := range pipes {
		indices[i] = uint32(i)
	}
	ctx.UpdateIndirectExecutionSetPipelines(execSet, indices, pipes)

	stride := 4 + pcSize + 12
	tokens := []vk.IndirectCommandsToken{
		{Type: vk.DGCTokenExecutionSet, Offset: 0},
		{Type: vk.DGCTokenPushConstant, Offset: 4, PCOffset: 0, PCSize: pcSize},
		{Type: vk.DGCTokenDispatch, Offset: 4 + pcSize},
	}
	cmdLayout, err := ctx.CreateIndirectCommandsLayout(0, stride, pipes[0], tokens)
	if err != nil {
		ctx.DestroyIndirectExecutionSet(execSet)
		return nil, err
	}

	preSize, preAlign := ctx.GetGeneratedCommandsMemoryRequirements(execSet, nil, cmdLayout, maxSeqs)
	if preSize < 64 {
		preSize = 64
	}
	if preAlign > 0 {
		preSize = (preSize + preAlign - 1) &^ (preAlign - 1)
	}
	preBuf, err := ctx.CreateBuffer(preSize, vk.BufUsagePreprocess|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		ctx.DestroyIndirectCommandsLayout(cmdLayout)
		ctx.DestroyIndirectExecutionSet(execSet)
		return nil, err
	}
	return &DGCPipelineSet{
		ExecSet:   execSet,
		CmdLayout: cmdLayout,
		PreBuf:    preBuf,
		PreSize:   preSize,
		MaxSeqs:   maxSeqs,
		Stride:    stride,
	}, nil
}

func (s *DGCPipelineSet) Destroy(ctx *vk.Context) {
	if s == nil {
		return
	}
	ctx.DestroyBuffer(s.PreBuf)
	ctx.DestroyIndirectCommandsLayout(s.CmdLayout)
	ctx.DestroyIndirectExecutionSet(s.ExecSet)
}

// dgcCommitState holds pre-recorded VK_EXT_device_generated_commands state for CommitBatch
// (1 PLECommit + 36 GDNConvCommit + 36 GDNStateCommit = 73 sequences in 1 static CB,
// with zero per-window CPU command buffer recording).
type dgcCommitState struct {
	set           *DGCPipelineSet
	pipePLE       *vk.ComputePipeline
	pipeConv      *vk.ComputePipeline
	pipeState     *vk.ComputePipeline
	pipePatchK    *vk.ComputePipeline
	cmdBuf        *vk.Buffer // [73 * 96B] DEVICE_LOCAL|HOST_VISIBLE (or HOST_CACHED) DGC command stream
	hCmdBytes     []byte
	seqCntBuf     *vk.Buffer // [64B] DEVICE_LOCAL sequenceCount written by DGCPatchCommitKShader
	kBuf          *vk.Buffer // [64B] HOST_CACHED scalar acceptedK written by CPU
	hK            []uint32
	cbCommitDGC   *vk.CommandBuffer
	boundPLEBDA   uint64
	boundGDN0BDA  uint64
	numSeqs       uint32
}

func (e *Engine) useDGCCommit() bool {
	if e.dgcCommit == nil || e.GPUProf != nil {
		return false
	}
	if os.Getenv("SINFERENCE_DGC") == "0" {
		return false
	}
	return true
}

func (e *Engine) initDGCCommit() error {
	if !e.vkCtx.Info.HasDeviceGeneratedCommands || !e.vkCtx.Info.DGCPipelineBindCompute {
		return nil
	}
	const unifiedPCSize = uint32(unsafe.Sizeof(spirv.PLEBatchPushConst{})) // 80 bytes >= 48B (Conv) and 24B (State)
	d := &dgcCommitState{}
	var err error
	cleanup := func() {
		e.dgcCommit = d
		e.closeDGCCommit()
	}

	if d.pipePLE, err = e.vkCtx.CreateComputePipelineIndirectBindable(spirv.PLECommitShader(), unifiedPCSize, 32); err != nil {
		cleanup()
		return fmt.Errorf("DGC PLECommit: %w", err)
	}
	e.registerPipeline(d.pipePLE, "DGC_PLECommit")
	if d.pipeConv, err = e.vkCtx.CreateComputePipelineIndirectBindable(spirv.GDNConvCommitShader(), unifiedPCSize, 32); err != nil {
		cleanup()
		return fmt.Errorf("DGC GDNConvCommit: %w", err)
	}
	e.registerPipeline(d.pipeConv, "DGC_GDNConvCommit")
	if d.pipeState, err = e.vkCtx.CreateComputePipelineIndirectBindable(spirv.GDNStateCommitShader(), unifiedPCSize, 32); err != nil {
		cleanup()
		return fmt.Errorf("DGC GDNStateCommit: %w", err)
	}
	e.registerPipeline(d.pipeState, "DGC_GDNStateCommit")
	if d.pipePatchK, err = e.vkCtx.CreateComputePipeline(spirv.DGCPatchCommitKShader(), uint32(unsafe.Sizeof(spirv.DGCPatchCommitKPushConst{})), 32); err != nil {
		cleanup()
		return fmt.Errorf("DGC PatchCommitK: %w", err)
	}
	e.registerPipeline(d.pipePatchK, "DGC_PatchCommitK")

	numSeqs := uint32(1) // PLECommit
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.gdnLayerIdx[l] >= 0 {
			numSeqs += 2 // GDNConvCommit + GDNStateCommit
		}
	}
	d.numSeqs = numSeqs

	if d.set, err = NewDGCPipelineSet(e.vkCtx, []*vk.ComputePipeline{d.pipePLE, d.pipeConv, d.pipeState}, unifiedPCSize, numSeqs); err != nil {
		cleanup()
		return fmt.Errorf("DGC CommitPipelineSet: %w", err)
	}

	cmdBytes := uint64(numSeqs) * uint64(spirv.DGCCommitStride)
	// Prefer ReBAR DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT so GPU reads at full VRAM speed and CPU initializes once directly.
	d.cmdBuf, err = e.vkCtx.CreateBuffer(cmdBytes, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		d.cmdBuf, err = e.vkCtx.CreateBuffer(cmdBytes, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			cleanup()
			return fmt.Errorf("DGC cmdBuf: %w", err)
		}
	}
	cmdPtr, err := e.vkCtx.MapBuffer(d.cmdBuf)
	if err != nil {
		cleanup()
		return fmt.Errorf("DGC map cmdBuf: %w", err)
	}
	d.hCmdBytes = unsafe.Slice((*byte)(cmdPtr), int(cmdBytes))
	clear(d.hCmdBytes)

	if d.seqCntBuf, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		cleanup()
		return fmt.Errorf("DGC seqCntBuf: %w", err)
	}
	if d.kBuf, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		cleanup()
		return fmt.Errorf("DGC kBuf: %w", err)
	}
	kPtr, err := e.vkCtx.MapBuffer(d.kBuf)
	if err != nil {
		cleanup()
		return fmt.Errorf("DGC map kBuf: %w", err)
	}
	d.hK = unsafe.Slice((*uint32)(kPtr), 16)
	clear(d.hK)

	if d.cbCommitDGC, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
		cleanup()
		return fmt.Errorf("DGC alloc cbCommitDGC: %w", err)
	}
	if err := e.vkCtx.BeginCmd(d.cbCommitDGC, vk.CmdUsageSimultaneous); err != nil {
		cleanup()
		return fmt.Errorf("DGC begin cbCommitDGC: %w", err)
	}
	e.vkCtx.CmdBarrierHostToCompute(d.cbCommitDGC)
	pcPatch := spirv.DGCPatchCommitKPushConst{
		CmdBufAddr: d.cmdBuf.BDA,
		SeqCntAddr: d.seqCntBuf.BDA,
		KAddr:      d.kBuf.BDA,
		NumSeqs:    numSeqs,
	}
	e.vkCtx.CmdBindDispatch(d.cbCommitDGC, d.pipePatchK, unsafe.Pointer(&pcPatch), uint32(unsafe.Sizeof(pcPatch)), 1, 1, 1)
	e.vkCtx.CmdBarrierComputeToDGC(d.cbCommitDGC)
	e.vkCtx.CmdExecuteGeneratedCommands(d.cbCommitDGC, false, vk.GeneratedCommandsInfo{
		ExecSet:           d.set.ExecSet,
		Layout:            d.set.CmdLayout,
		IndirectAddr:      d.cmdBuf.BDA,
		IndirectSize:      cmdBytes,
		PreprocessAddr:    d.set.PreBuf.BDA,
		PreprocessSize:    d.set.PreSize,
		MaxSequenceCount:  numSeqs,
		SequenceCountAddr: d.seqCntBuf.BDA,
	})
	if err := e.vkCtx.EndCmd(d.cbCommitDGC); err != nil {
		cleanup()
		return fmt.Errorf("DGC end cbCommitDGC: %w", err)
	}

	e.dgcCommit = d
	return nil
}

func (e *Engine) closeDGCCommit() {
	d := e.dgcCommit
	if d == nil {
		return
	}
	e.dgcCommit = nil
	if d.set != nil {
		d.set.Destroy(e.vkCtx)
	}
	e.vkCtx.DestroyBuffer(d.cmdBuf)
	e.vkCtx.DestroyBuffer(d.seqCntBuf)
	e.vkCtx.DestroyBuffer(d.kBuf)
	e.vkCtx.DestroyComputePipeline(d.pipePLE)
	e.vkCtx.DestroyComputePipeline(d.pipeConv)
	e.vkCtx.DestroyComputePipeline(d.pipeState)
	e.vkCtx.DestroyComputePipeline(d.pipePatchK)
}

// ensureDGCCommitSession populates the 73 static DGC sequence templates once per SessionState.
func (e *Engine) ensureDGCCommitSession(st *SessionState) {
	d := e.dgcCommit
	if d == nil {
		return
	}
	gdn0BDA := uint64(0)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.gdnLayerIdx[l] >= 0 {
			gdn0BDA = st.gdnStateBufs[l].BDA
			break
		}
	}
	if d.boundPLEBDA == st.pleConvHistBuf.BDA && d.boundGDN0BDA == gdn0BDA {
		return
	}
	cfg := &e.Cfg
	writeRec := func(seqIdx int, pipeIdx uint32, pcPtr unsafe.Pointer, pcLen int, gx, gy, gz uint32) {
		off := seqIdx * spirv.DGCCommitStride
		rec := d.hCmdBytes[off : off+spirv.DGCCommitStride]
		clear(rec)
		*(*uint32)(unsafe.Pointer(&rec[0])) = pipeIdx
		copy(rec[4:4+pcLen], unsafe.Slice((*byte)(pcPtr), pcLen))
		*(*uint32)(unsafe.Pointer(&rec[84])) = gx
		*(*uint32)(unsafe.Pointer(&rec[88])) = gy
		*(*uint32)(unsafe.Pointer(&rec[92])) = gz
	}

	seq := 0
	pcPLE := spirv.PLEBatchPushConst{
		HistAddr:    st.pleConvHistBuf.BDA,
		PendingAddr: st.plePendingBuf.BDA,
		BatchT:      1,
	}
	writeRec(seq, spirv.DGCCommitPipePLE, unsafe.Pointer(&pcPLE), int(unsafe.Sizeof(pcPLE)), uint32(cfg.HCD/128), 1, 1)
	seq++

	for l := 0; l < cfg.BlockCount; l++ {
		gIdx := e.gdnLayerIdx[l]
		if gIdx < 0 {
			continue
		}
		pcConv := spirv.GDNConvBatchPushConst{
			QKVInAddr: e.scGDNQKV[gIdx].BDA,
			HistAddr:  st.gdnHistBufs[l].BDA,
			Channels:  uint32(cfg.HCD),
			BatchT:    1,
		}
		writeRec(seq, spirv.DGCCommitPipeConv, unsafe.Pointer(&pcConv), int(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
		seq++

		var pcCom struct {
			StateAddr uint64
			LogAddr   uint64
			AcceptedK uint32
			Pad       uint32
		}
		pcCom.StateAddr = st.gdnStateBufs[l].BDA
		pcCom.LogAddr = e.scGDNLog[gIdx].BDA
		pcCom.AcceptedK = 1
		writeRec(seq, spirv.DGCCommitPipeState, unsafe.Pointer(&pcCom), 24, uint32(cfg.SSMTimeRank), 4, 1)
		seq++
	}
	d.boundPLEBDA = st.pleConvHistBuf.BDA
	d.boundGDN0BDA = gdn0BDA
}
