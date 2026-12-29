package rdna4

import (
	"strings"
	"testing"
)

func TestValidateKernelSpecHardwareLimits(t *testing.T) {
	validCode := []uint32{0xBFB00000} // s_endpgm

	// Valid baseline
	base := KernelSpec{
		Name: "ok_kern", VGPRCount: 64, SGPRCount: 32, LDSBytes: 32768,
		KernargSize: 32, MaxWGSize: 256, WGPModeZero: true, Code: validCode,
	}
	if err := ValidateKernelSpec(base); err != nil {
		t.Fatalf("expected valid spec to pass, got: %v", err)
	}
	if elf, err := BuildHSACOSafe(base); err != nil || len(elf) < 256 {
		t.Fatalf("BuildHSACOSafe valid failed: err=%v len=%d", err, len(elf))
	}

	// Valid WGP mode with high VGPR & >64 KiB LDS (e.g. localX=512, VGPR=216 -> 4 waves/SIMD * 216 = 864 <= 1536)
	wgpOK := base
	wgpOK.Name = "ok_wgp_512"
	wgpOK.MaxWGSize = 512
	wgpOK.VGPRCount = 216
	wgpOK.LDSBytes = 98304
	wgpOK.WGPModeZero = false
	if err := ValidateKernelSpec(wgpOK); err != nil {
		t.Fatalf("expected valid WGP spec to pass, got: %v", err)
	}

	cases := []struct {
		name    string
		mutate  func(*KernelSpec)
		wantSub string
	}{
		{"empty_name", func(s *KernelSpec) { s.Name = "" }, "empty kernel name"},
		{"space_name", func(s *KernelSpec) { s.Name = "bad name" }, "invalid whitespace"},
		{"empty_code", func(s *KernelSpec) { s.Code = nil }, "empty machine code"},
		{"wg_too_big", func(s *KernelSpec) { s.MaxWGSize = 1056 }, "MaxWGSize"},
		{"vgpr_gt_256", func(s *KernelSpec) { s.VGPRCount = 264 }, "VGPRCount"},
		{"sgpr_gt_106", func(s *KernelSpec) { s.SGPRCount = 112 }, "SGPRCount"},
		{"cu_simd_vgpr_deadlock", func(s *KernelSpec) {
			// 512 threads = 16 waves -> CU mode (2 SIMDs) = 8 waves/SIMD * 208 = 1664 > 1536!
			s.MaxWGSize = 512
			s.VGPRCount = 208
			s.WGPModeZero = true
		}, "CU mode"},
		{"wgp_simd_vgpr_overflow", func(s *KernelSpec) {
			// 1024 threads = 32 waves -> WGP mode (4 SIMDs) = 8 waves/SIMD * 200 = 1600 > 1536!
			s.MaxWGSize = 1024
			s.VGPRCount = 200
			s.WGPModeZero = false
		}, "WGP mode"},
		{"cu_lds_overflow", func(s *KernelSpec) {
			s.LDSBytes = 65536 + 512
			s.WGPModeZero = true
		}, "CU mode LDSBytes"},
		{"wgp_lds_overflow", func(s *KernelSpec) {
			s.LDSBytes = 131072 + 512
			s.WGPModeZero = false
		}, "WGP mode LDSBytes"},
		{"kernarg_unaligned", func(s *KernelSpec) { s.KernargSize = 18 }, "4-byte aligned"},
		{"kernarg_huge", func(s *KernelSpec) { s.KernargSize = 70000 }, "KernargSize"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := base
			tc.mutate(&s)
			err := ValidateKernelSpec(s)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got: %v", tc.wantSub, err)
			}
			if _, err2 := BuildHSACOSafe(s); err2 == nil {
				t.Fatalf("BuildHSACOSafe should reject %s", tc.name)
			}
		})
	}

	// Duplicate kernel name in BuildMultiHSACOSafe
	if _, err := BuildMultiHSACOSafe([]KernelSpec{base, base}); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("expected duplicate kernel name error, got: %v", err)
	}

	// Standard spec must keep DirectUserSGPR == 0 in InspectKD.
	elfStd, err := BuildHSACOSafe(base)
	if err != nil {
		t.Fatalf("BuildHSACOSafe std failed: %v", err)
	}
	kdStd, err := InspectKD(elfStd, base.Name+".kd")
	if err != nil {
		t.Fatalf("InspectKD std failed: %v", err)
	}
	if kdStd.DirectUserSGPR != 0 || kdStd.UserSGPRCount != 2 {
		t.Fatalf("unexpected std DirectUserSGPR=%d UserSGPRCount=%d", kdStd.DirectUserSGPR, kdStd.UserSGPRCount)
	}

	// DirectUserSGPR validation and KD encoding
	direct := base
	direct.Name = "ok_direct_8"
	direct.DirectUserSGPR = 8
	direct.KernargSize = 32
	elfDirect, err := BuildHSACOSafe(direct)
	if err != nil {
		t.Fatalf("BuildHSACOSafe direct failed: %v", err)
	}
	kd, err := InspectKD(elfDirect, "ok_direct_8.kd")
	if err != nil {
		t.Fatalf("InspectKD direct failed: %v", err)
	}
	if kd.UserSGPRCount != 8 || kd.DirectUserSGPR != 8 || (kd.Rsrc2&0x3E) != (8<<1) {
		t.Fatalf("unexpected direct UserSGPRCount=%d DirectUserSGPR=%d Rsrc2=0x%08x", kd.UserSGPRCount, kd.DirectUserSGPR, kd.Rsrc2)
	}
	if kd.Rsrc2&0x80 == 0 {
		t.Fatalf("expected TGID_X_EN set in Rsrc2=0x%08x", kd.Rsrc2)
	}

	// DirectUserSGPR > 16 must fail
	badDirect := direct
	badDirect.DirectUserSGPR = 17
	if err := ValidateKernelSpec(badDirect); err == nil || !strings.Contains(err.Error(), "DirectUserSGPR") {
		t.Fatalf("expected DirectUserSGPR > 16 error, got: %v", err)
	}
	// KernargSize > DirectUserSGPR*4 must fail
	badSize := direct
	badSize.KernargSize = 40
	if err := ValidateKernelSpec(badSize); err == nil || !strings.Contains(err.Error(), "DirectUserSGPR*4") {
		t.Fatalf("expected KernargSize > DirectUserSGPR*4 error, got: %v", err)
	}
	// SGPRCount < DirectUserSGPR must fail
	badSGPR := direct
	badSGPR.SGPRCount = 6
	if err := ValidateKernelSpec(badSGPR); err == nil || !strings.Contains(err.Error(), "SGPRCount") {
		t.Fatalf("expected SGPRCount < DirectUserSGPR error, got: %v", err)
	}
}
