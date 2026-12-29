package ir

import (
	"strings"
	"testing"
)

func TestIRVerifierRejectsInvalidIR(t *testing.T) {
	// 1. WorkgroupBarrier inside a thread-dependent (non-uniform) If -> MUST fail!
	t.Run("non_uniform_if_barrier", func(t *testing.T) {
		b := NewBuilder("bad_nu_barrier", 64, 16)
		lid := b.LocalIdx()
		b.If(b.ULt(lid, b.ConstU32(32)), func() {
			b.WorkgroupBarrier()
		})
		err := b.Verify()
		if err == nil || !strings.Contains(err.Error(), "non-uniform") {
			t.Fatalf("expected non-uniform barrier error, got: %v", err)
		}
		if _, err2 := b.Compile(); err2 == nil {
			t.Fatalf("Compile() should also reject non-uniform barrier")
		}
	})

	// 2. WorkgroupBarrier inside a thread-dependent loop -> MUST fail!
	t.Run("non_uniform_loop_barrier", func(t *testing.T) {
		b := NewBuilder("bad_nu_loop_barrier", 64, 16)
		lid := b.LocalIdx()
		b.ForU32(b.ConstU32(0), lid, b.ConstU32(1), func(_ Val) {
			b.WorkgroupBarrier()
		})
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "non-uniform") {
			t.Fatalf("expected non-uniform loop barrier error, got: %v", err)
		}
	})

	// 3. WorkgroupBarrier inside a UNIFORM If (depends only on WGIdY & ArgU32) -> MUST pass!
	t.Run("uniform_if_barrier_ok", func(t *testing.T) {
		b := NewBuilder("ok_uniform_barrier", 64, 16)
		n := b.ArgU32(0)
		b.If(b.ULt(b.WGIdY(), n), func() {
			b.WorkgroupBarrier()
		})
		if err := b.Verify(); err != nil {
			t.Fatalf("expected uniform barrier to pass, got: %v", err)
		}
	})

	// 4. Undefined / out-of-scope SSA Val reference
	t.Run("undefined_val", func(t *testing.T) {
		b := NewBuilder("bad_undef", 64, 16)
		var inner Val
		b.If(b.ULt(b.WGIdX(), b.ConstU32(4)), func() {
			inner = b.ConstU32(42)
		})
		_ = b.IAdd(inner, b.ConstU32(1))
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "undefined or out-of-scope") {
			t.Fatalf("expected out-of-scope Val error, got: %v", err)
		}
	})

	// 5. Type mismatch (TF32 passed to integer IAdd)
	t.Run("type_mismatch", func(t *testing.T) {
		b := NewBuilder("bad_type", 64, 16)
		_ = b.IAdd(b.ConstF32(1.0), b.ConstU32(2))
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "type mismatch") {
			t.Fatalf("expected type mismatch error, got: %v", err)
		}
	})

	// 6. Uninitialized local variable read
	t.Run("uninit_local", func(t *testing.T) {
		b := NewBuilder("bad_local", 64, 16)
		lv := b.DeclareLocal(TU32, 0)
		_ = b.LoadLocal(lv)
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "uninitialized") {
			t.Fatalf("expected uninitialized local error, got: %v", err)
		}
	})

	// 7. OpArgLoad out of KernargSize bounds
	t.Run("arg_oob", func(t *testing.T) {
		b := NewBuilder("bad_arg_oob", 64, 16)
		_ = b.ArgU64(16)
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "exceeds KernargSize") {
			t.Fatalf("expected KernargSize error, got: %v", err)
		}
	})

	// 8. Break outside loop
	t.Run("break_outside_loop", func(t *testing.T) {
		b := NewBuilder("bad_break", 64, 16)
		b.Break()
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "outside loop") {
			t.Fatalf("expected break outside loop error, got: %v", err)
		}
	})
}

func TestIRDirectUserSGPR(t *testing.T) {
	t.Run("valid_direct_no_sload", func(t *testing.T) {
		b := NewBuilder("direct_ok", 64, 24)
		b.DirectUserSGPR = true
		b.EnableWGIdY = true
		src := b.ArgU64(0)
		dst := b.ArgU64(8)
		n := b.ArgU32(16)
		idx := b.IAdd(b.GIdX(), b.IMul(b.WGIdY(), n))
		v := b.LoadU32(src, idx)
		b.StoreU32(dst, idx, v)
		spec, err := b.Compile()
		if err != nil {
			t.Fatalf("Compile direct_ok: %v", err)
		}
		if spec.DirectUserSGPR != 6 {
			t.Fatalf("expected DirectUserSGPR=6, got %d", spec.DirectUserSGPR)
		}
		if spec.SGPRCount < 6 {
			t.Fatalf("expected SGPRCount >= 6, got %d", spec.SGPRCount)
		}
		// Ensure zero SMEM s_load instructions were emitted (SMEM encoding top 6 bits = 111101 => 0xF4xxxxxx).
		for i, w := range spec.Code {
			if (w & 0xFC000000) == 0xF4000000 {
				t.Fatalf("unexpected SMEM instruction at word %d: 0x%08x", i, w)
			}
		}
	})

	t.Run("reject_over_64B", func(t *testing.T) {
		b := NewBuilder("direct_big", 64, 72)
		b.DirectUserSGPR = true
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "KernargSize <= 64") {
			t.Fatalf("expected >64B error, got: %v", err)
		}
	})

	t.Run("reject_unaligned_u64", func(t *testing.T) {
		b := NewBuilder("direct_unaligned", 64, 16)
		b.DirectUserSGPR = true
		_ = b.ArgU64(4)
		if err := b.Verify(); err == nil || !strings.Contains(err.Error(), "8-byte aligned") {
			t.Fatalf("expected 8-byte alignment error, got: %v", err)
		}
	})
}
