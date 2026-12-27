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
