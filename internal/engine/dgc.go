package engine

import (
	"fmt"
	"os"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// dgcCommitState holds a pre-recorded static PM4_IB for CommitBatch
// (1 PLECommit + 36 GDNConvCommit + 36 GDNStateCommit = 73 dispatches in 1 static PM4_IB).
// Because PM4_IB kernargs live directly in host-accessible memory, acceptedK is patched
// in-place across the 73 uint32 slots in ~100 ns with ZERO command-buffer re-recording.
type dgcCommitState struct {
	cbCommitDGC  *hsa.PM4Recorder
	kPatchPtrs   []*uint32
	boundPLEBDA  uint64
	boundGDN0BDA uint64
	numSeqs      uint32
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
	d := &dgcCommitState{}
	numSeqs := uint32(1) // PLECommit
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.gdnLayerIdx[l] >= 0 {
			numSeqs += 2 // GDNConvCommit + GDNStateCommit
		}
	}
	d.numSeqs = numSeqs
	var err error
	if d.cbCommitDGC, err = e.hsaCtx.NewPM4Recorder(64*1024, 32*1024); err != nil {
		return fmt.Errorf("static CommitBatch PM4Recorder: %w", err)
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
	if d.cbCommitDGC != nil {
		d.cbCommitDGC.Free()
		d.cbCommitDGC = nil
	}
	d.kPatchPtrs = nil
}

// patchCommitK writes acceptedK directly into the 73 pre-recorded kernarg slots.
func (d *dgcCommitState) patchCommitK(acceptedK uint32) {
	for _, p := range d.kPatchPtrs {
		*p = acceptedK
	}
}

// ensureDGCCommitSession pre-records the 73 CommitBatch dispatches into one static PM4_IB once per SessionState.
func (e *Engine) ensureDGCCommitSession(st *SessionState) {
	d := e.dgcCommit
	if d == nil {
		return
	}
	gdn0BDA := uint64(0)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.gdnLayerIdx[l] >= 0 {
			gdn0BDA = st.gdnStateBufs[l].Addr
			break
		}
	}
	if d.boundPLEBDA == st.pleConvHistBuf.Addr && d.boundGDN0BDA == gdn0BDA && len(d.kPatchPtrs) > 0 {
		return
	}
	cfg := &e.Cfg
	rec := d.cbCommitDGC
	rec.Reset()
	d.kPatchPtrs = d.kPatchPtrs[:0]

	pcPLE := isa.PLEBatchPushConst{
		HistAddr:    st.pleConvHistBuf.Addr,
		PendingAddr: st.plePendingBuf.Addr,
		BatchT:      1,
	}
	if ptr, err := rec.DispatchDirectArgsPtr(e.pipePLECommit, hsa.D3(e.pipePLECommit.LocalX, 1, 1), hsa.D3(uint32(cfg.HCD/128), 1, 1), unsafe.Pointer(&pcPLE), uint64(unsafe.Sizeof(pcPLE))); err == nil {
		d.kPatchPtrs = append(d.kPatchPtrs, (*uint32)(unsafe.Add(ptr, unsafe.Offsetof(pcPLE.BatchT))))
	}

	for l := 0; l < cfg.BlockCount; l++ {
		gIdx := e.gdnLayerIdx[l]
		if gIdx < 0 {
			continue
		}
		pcConv := isa.GDNConvBatchPushConst{
			QKVInAddr: e.scGDNQKV[gIdx].Addr,
			HistAddr:  st.gdnHistBufs[l].Addr,
			Channels:  uint32(cfg.HCD),
			BatchT:    1,
		}
		if ptr, err := rec.DispatchDirectArgsPtr(e.pipeGDNConvCom, hsa.D3(e.pipeGDNConvCom.LocalX, 1, 1), hsa.D3(uint32(cfg.HCD/128), 1, 1), unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv))); err == nil {
			d.kPatchPtrs = append(d.kPatchPtrs, (*uint32)(unsafe.Add(ptr, unsafe.Offsetof(pcConv.BatchT))))
		}

		var pcCom struct {
			StateAddr uint64
			LogAddr   uint64
			AcceptedK uint32
			Pad       uint32
		}
		pcCom.StateAddr = st.gdnStateBufs[l].Addr
		pcCom.LogAddr = e.scGDNLog[gIdx].Addr
		pcCom.AcceptedK = 1
		if ptr, err := rec.DispatchDirectArgsPtr(e.pipeGDNStateCom, hsa.D3(e.pipeGDNStateCom.LocalX, 1, 1), hsa.D3(uint32(cfg.SSMTimeRank), 4, 1), unsafe.Pointer(&pcCom), 24); err == nil {
			d.kPatchPtrs = append(d.kPatchPtrs, (*uint32)(unsafe.Add(ptr, unsafe.Offsetof(pcCom.AcceptedK))))
		}
	}
	_ = rec.Upload()
	d.boundPLEBDA = st.pleConvHistBuf.Addr
	d.boundGDN0BDA = gdn0BDA
}
