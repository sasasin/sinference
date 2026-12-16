package spirv

// DGCCommitStride is the byte stride of one DGC sequence record for CommitBatch:
//   offset  0.. 3: ExecSetIdx (uint32: 0=PLECommit, 1=GDNConvCommit, 2=GDNStateCommit)
//   offset  4..83: PushConst payload (80 bytes = 20 x uint32)
//   offset 84..95: Dispatch {gx, gy, gz} (12 bytes = 3 x uint32)
const (
	DGCCommitStride     = 96 // 24 uint32s
	DGCCommitMaxSeqs    = 73 // 1 PLE + 36 GDNConv + 36 GDNState
	DGCCommitPipePLE    = 0
	DGCCommitPipeConv   = 1
	DGCCommitPipeState  = 2
	DGCCommitOffPLEK    = 19 // (4 + 72) / 4 -> PLEBatchPushConst.BatchT
	DGCCommitOffConvK   = 10 // (4 + 36) / 4 -> GDNConvBatchPushConst.BatchT
	DGCCommitOffStateK  = 5  // (4 + 16) / 4 -> GDNStateCommit.AcceptedK
)

// DGCPatchCommitKPushConst is the 32-byte push constant for DGCPatchCommitKShader.
type DGCPatchCommitKPushConst struct {
	CmdBufAddr  uint64 // [NumSeqs] 96-byte DGC sequence records
	SeqCntAddr  uint64 // [1] uint32 output sequence count (NumSeqs if k>0, else 0)
	KAddr       uint64 // [1] uint32 live acceptedK (host scalar or GPU verify output)
	NumSeqs     uint32 // typically 73 (1 PLE + 36 GDNConv + 36 GDNState)
	Pad         uint32
}

// DGCPatchCommitKShader patches the BatchT / AcceptedK push-constant field inside all
// NumSeqs (73) DGC CommitBatch sequence records directly on GPU in 1 workgroup (<1 us),
// eliminating per-window CPU command-buffer recording in CommitBatch.
// Grid = (1, 1, 1), local_size_x = 128.
func DGCPatchCommitKShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.BeginMain(localX)

	lid := kb.LocalIdx()
	cmdU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	cntU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	kU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	numSeqs := kb.LoadPC(3, kb.TU32)

	kVal := kb.LoadU32(kU32, kb.C0)
	kb.If(kb.IEq(lid, kb.C0), func() {
		outCnt := kb.Select(kb.TU32, kb.UGt(kVal, kb.C0), numSeqs, kb.C0)
		kb.StoreU32(cntU32, kb.C0, outCnt)
	})

	kb.If(kb.ULt(lid, numSeqs), func() {
		c24 := kb.M.ConstantU32(kb.TU32, DGCCommitStride/4)
		cOffPLE := kb.M.ConstantU32(kb.TU32, DGCCommitOffPLEK)
		cOffConv := kb.M.ConstantU32(kb.TU32, DGCCommitOffConvK)
		cOffState := kb.M.ConstantU32(kb.TU32, DGCCommitOffStateK)

		base := kb.IMul(lid, c24)
		pipeIdx := kb.LoadU32(cmdU32, base)
		isPLE := kb.IEq(pipeIdx, kb.C0)
		isConv := kb.IEq(pipeIdx, kb.C1)
		kOff := kb.Select(kb.TU32, isPLE, cOffPLE, kb.Select(kb.TU32, isConv, cOffConv, cOffState))
		kb.StoreU32(cmdU32, kb.IAdd(base, kOff), kVal)
	})

	return kb.EndMain()
}
