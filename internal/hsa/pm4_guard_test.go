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
	if _, err := rec.DispatchDirectArgsPtr(nil, 128, 1, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for nil kernel")
	}
	// Invalid workgroup dims (0 and > 1024)
	if _, err := rec.DispatchDirectArgsPtr(k, 0, 1, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for wgX=0")
	}
	if _, err := rec.DispatchDirectArgsPtr(k, 128, 16, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for wgX*wgY > 1024")
	}
	// Mismatched LocalX
	if _, err := rec.DispatchDirectArgsPtr(k, 64, 1, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 24); err == nil {
		t.Fatalf("expected error for mismatched wgX=64 vs LocalX=128")
	}
	// Nil argsPtr with non-zero argsSize
	if _, err := rec.DispatchDirectArgsPtr(k, 128, 1, 1, 1, 1, 1, nil, 24); err == nil {
		t.Fatalf("expected error for nil argsPtr")
	}
	// Oversized argsSize > KernargSize
	if _, err := rec.DispatchDirectArgsPtr(k, 128, 1, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 40); err == nil {
		t.Fatalf("expected error for argsSize=40 > KernargSize=32")
	}
	// Undersized argsSize < MinKernargSize
	if _, err := rec.DispatchDirectArgsPtr(k, 128, 1, 1, 1, 1, 1, unsafe.Pointer(&buf[0]), 16); err == nil {
		t.Fatalf("expected error for argsSize=16 < MinKernargSize=24")
	}
	// Indirect zero address
	if err := rec.DispatchIndirectArgs(k, 128, 1, 1, 0, unsafe.Pointer(&buf[0]), 24); err == nil {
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
	rec.DispatchDirect(k, 256, 1, 1, 8, 4, 1, 0x20000)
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
	rec2.DispatchDirect(k, 256, 1, 1, 8, 4, 1, 0x20000)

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
	rec2.DispatchDirect(k, 256, 1, 1, 8, 4, 1, 0x20000)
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
