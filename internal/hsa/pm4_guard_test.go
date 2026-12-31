package hsa

import (
	"testing"
	"unsafe"
)

func TestPM4DispatchArgGuards(t *testing.T) {
	rec := &PM4Recorder{}
	k := &Kernel{
		Name:           "guard_test_kernel",
		KernargSize:    32,
		MinKernargSize: 24,
		LocalX:         128,
	}
	var buf [64]byte

	// Nil kernel
	if _, err := rec.DispatchDirectArgsPtr(nil, D3(128, 1, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for nil kernel")
	}
	// Invalid workgroup dims (0 and > 1024)
	if _, err := rec.DispatchDirectArgsPtr(k, D3(0, 1, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for wgX=0")
	}
	if _, err := rec.DispatchDirectArgsPtr(k, D3(128, 16, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for wgX*wgY > 1024")
	}
	// Mismatched LocalX
	if _, err := rec.DispatchDirectArgsPtr(k, D3(64, 1, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for mismatched wgX=64 vs LocalX=128")
	}
	// Nil argsPtr with non-zero argsSize
	if _, err := rec.DispatchDirectArgsPtr(k, D3(128, 1, 1), D3(1, 1, 1), nil, 24); err == nil {
		t.Fatalf("expected error for nil argsPtr")
	}
	// Oversized argsSize > KernargSize
	if _, err := rec.DispatchDirectArgsPtr(k, D3(128, 1, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 40); err == nil {
		t.Fatalf("expected error for argsSize=40 > KernargSize=32")
	}
	// Undersized argsSize < MinKernargSize
	if _, err := rec.DispatchDirectArgsPtr(k, D3(128, 1, 1), D3(1, 1, 1), unsafe.Pointer(&buf[0]), 16); err == nil {
		t.Fatalf("expected error for argsSize=16 < MinKernargSize=24")
	}
	// Indirect zero address
	if err := rec.DispatchIndirectArgs(k, D3(128, 1, 1), 0, unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for indirectBufAddr=0")
	}
}

func TestPM4ResourceLimitsAndDispatchInterleave(t *testing.T) {
	k := &Kernel{
		Name:         "interleave_test",
		EntryVA:      0x10000,
		Rsrc1:        0xE00C0001,
		Rsrc2WithLDS: 0x00000084,
		Rsrc3:        0x00000010,
		LocalX:       256,
	}

	// 1. Default mode must NOT emit shComputeDispatchInterleave and must use default initiator & limits=0.
	rec := &PM4Recorder{
		seMask:            [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
		dispatchInitiator: computeDispatchInitiatorW32,
	}
	rec.DispatchDirect(k, D3(256, 1, 1), D3(8, 4, 1), 0x20000)
	// First SH reg write is shComputeResourceLimits = 0
	if rec.dw[1] != shComputeResourceLimits || rec.dw[2] != 0 {
		t.Fatalf("default resourceLimits mismatch: off=0x%x val=0x%x", rec.dw[1], rec.dw[2])
	}
	for i := 0; i < len(rec.dw)-1; i++ {
		if rec.dw[i] == pm4Pkt3Compute(pkt3SetSHReg, 2) && rec.dw[i+1] == shComputeDispatchInterleave {
			t.Fatalf("default mode unexpectedly emitted shComputeDispatchInterleave at dword %d", i)
		}
	}
	if got := rec.dw[len(rec.dw)-1]; got != computeDispatchInitiatorW32 {
		t.Fatalf("default initiator=0x%08x want 0x%08x", got, computeDispatchInitiatorW32)
	}

	// 2. Pack helpers
	if got := MakeResourceLimits(16, 2); got != (16 | (2 << 12)) {
		t.Fatalf("MakeResourceLimits(16,2)=0x%08x", got)
	}
	if got := MakeDispatchInterleave1D(32); got != 32 {
		t.Fatalf("MakeDispatchInterleave1D(32)=0x%08x", got)
	}
	if got := MakeDispatchInterleave2D(2, 3); got != ((2 << 16) | (3 << 24)) {
		t.Fatalf("MakeDispatchInterleave2D(2,3)=0x%08x", got)
	}

	// 3. Configure before first dispatch -> emitted during ensureStaticSHRegs.
	rec2 := &PM4Recorder{
		seMask:            [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
		dispatchInitiator: computeDispatchInitiatorW32,
	}
	lim := MakeResourceLimits(12, 3)
	ilv := MakeDispatchInterleave2D(2, 2)
	rec2.SetResourceLimits(lim)
	rec2.SetDispatchInterleave(ilv, true, true)
	rec2.DispatchDirect(k, D3(256, 1, 1), D3(8, 4, 1), 0x20000)

	if rec2.dw[1] != shComputeResourceLimits || rec2.dw[2] != lim {
		t.Fatalf("configured resourceLimits mismatch: off=0x%x val=0x%x want 0x%x", rec2.dw[1], rec2.dw[2], lim)
	}
	foundIlv := false
	for i := 0; i < len(rec2.dw)-2; i++ {
		if rec2.dw[i] == pm4Pkt3Compute(pkt3SetSHReg, 2) && rec2.dw[i+1] == shComputeDispatchInterleave && rec2.dw[i+2] == ilv {
			foundIlv = true
			break
		}
	}
	if !foundIlv {
		t.Fatalf("missing shComputeDispatchInterleave=0x%08x in %x", ilv, rec2.dw)
	}
	wantInit := computeDispatchInitiatorW32 | computeDispatchInterleave2DEn | computeDispatchOrderMode
	if got := rec2.dw[len(rec2.dw)-1]; got != wantInit {
		t.Fatalf("configured initiator=0x%08x want 0x%08x", got, wantInit)
	}

	// 4. Reset mid-stream restores default initiator and INTERLEAVE_1D=0x40.
	startLen := len(rec2.dw)
	rec2.SetResourceLimits(0)
	rec2.ResetDispatchInterleave()
	rec2.DispatchDirect(k, D3(256, 1, 1), D3(8, 4, 1), 0x20000)
	tail := rec2.dw[startLen:]
	if tail[0] != pm4Pkt3Compute(pkt3SetSHReg, 2) || tail[1] != shComputeResourceLimits || tail[2] != 0 {
		t.Fatalf("mid-stream reset resourceLimits mismatch: %x", tail[:3])
	}
	if tail[3] != pm4Pkt3Compute(pkt3SetSHReg, 2) || tail[4] != shComputeDispatchInterleave || tail[5] != defaultDispatchInterleave1D {
		t.Fatalf("mid-stream reset dispatchInterleave mismatch: %x", tail[3:6])
	}
	if got := tail[len(tail)-1]; got != computeDispatchInitiatorW32 {
		t.Fatalf("reset initiator=0x%08x want 0x%08x", got, computeDispatchInitiatorW32)
	}
}

func TestPM4DirectUserSGPR(t *testing.T) {
	rec := &PM4Recorder{
		seMask:            [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
		dispatchInitiator: computeDispatchInitiatorW32,
	}
	k := &Kernel{
		Name:           "direct_sgpr_8",
		EntryVA:        0x20000,
		Rsrc1:          0xE00C0001,
		Rsrc2WithLDS:   (8 << 1) | 0x80,
		Rsrc3:          0x00000010,
		KernargSize:    32,
		LocalX:         256,
		DirectUserSGPR: 8,
	}
	args := [8]uint32{0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0x66666666, 0x77777777, 0x88888888}

	// DispatchDirectArgsPtr must reject DirectUserSGPR kernels.
	if _, err := rec.DispatchDirectArgsPtr(k, D3(256, 1, 1), D3(4, 1, 1), unsafe.Pointer(&args[0]), 32); err == nil {
		t.Fatalf("expected error from DispatchDirectArgsPtr on DirectUserSGPR kernel")
	}

	// DispatchDirectArgs must emit SET_SH_REG(shComputeUserData0, args[0..7]) with nil Arena!
	if err := rec.DispatchDirectArgs(k, D3(256, 1, 1), D3(4, 1, 1), unsafe.Pointer(&args[0]), 32); err != nil {
		t.Fatalf("DispatchDirectArgs direct8: %v", err)
	}
	wantPkt := pm4Pkt3Compute(pkt3SetSHReg, 9) // offset + 8 dwords
	found := false
	for i := 0; i < len(rec.dw)-9; i++ {
		if rec.dw[i] == wantPkt && rec.dw[i+1] == shComputeUserData0 {
			for j := range 8 {
				if rec.dw[i+2+j] != args[j] {
					t.Fatalf("user data [%d] = 0x%08x want 0x%08x", j, rec.dw[i+2+j], args[j])
				}
			}
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("missing SET_SH_REG(USER_DATA_0, 8 dwords) in %x", rec.dw)
	}

	// Partial copy zero-pads trailing user SGPRs up to 16.
	k16 := *k
	k16.DirectUserSGPR = 16
	k16.KernargSize = 64
	startLen := len(rec.dw)
	shortArgs := [3]uint32{0xAAAAAAAA, 0xBBBBBBBB, 0xCCCCCCCC}
	if err := rec.DispatchDirectArgs(&k16, D3(256, 1, 1), D3(2, 1, 1), unsafe.Pointer(&shortArgs[0]), 12); err != nil {
		t.Fatalf("DispatchDirectArgs direct16 short: %v", err)
	}
	tail := rec.dw[startLen:]
	wantPkt16 := pm4Pkt3Compute(pkt3SetSHReg, 17)
	if tail[0] != wantPkt16 || tail[1] != shComputeUserData0 {
		t.Fatalf("unexpected direct16 header: %x", tail[:2])
	}
	for j := range 16 {
		var want uint32
		if j < 3 {
			want = shortArgs[j]
		}
		if tail[2+j] != want {
			t.Fatalf("direct16 dw[%d] = 0x%08x want 0x%08x", j, tail[2+j], want)
		}
	}
}

func TestPM4RecorderCopyData64(t *testing.T) {
	rec := &PM4Recorder{}
	const (
		src uint64 = 0x0000_0001_2345_6780
		dst uint64 = 0x0000_0009_8765_4320
	)
	rec.CopyData64(dst, src)
	if len(rec.dw) != 6 {
		t.Fatalf("CopyData64 emitted %d dwords, want 6", len(rec.dw))
	}
	wantHdr := pm4Pkt3(pkt3CopyData, 5)
	wantCtrl := uint32(2<<0) | uint32(2<<8) | uint32(1<<16) | uint32(1<<20)
	if rec.dw[0] != wantHdr {
		t.Errorf("header = 0x%08x, want 0x%08x", rec.dw[0], wantHdr)
	}
	if rec.dw[1] != wantCtrl {
		t.Errorf("ctrl = 0x%08x, want 0x%08x", rec.dw[1], wantCtrl)
	}
	if uint64(rec.dw[2]) != src&0xFFFFFFFF || uint64(rec.dw[3]) != src>>32 {
		t.Errorf("src = 0x%08x%08x, want 0x%016x", rec.dw[3], rec.dw[2], src)
	}
	if uint64(rec.dw[4]) != dst&0xFFFFFFFF || uint64(rec.dw[5]) != dst>>32 {
		t.Errorf("dst = 0x%08x%08x, want 0x%016x", rec.dw[5], rec.dw[4], dst)
	}
}
