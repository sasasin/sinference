package envcheck

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestCollectFingerprintLive(t *testing.T) {
	fp := CollectFingerprint("", "", "")
	t.Logf("Fingerprint: kernel=%s rocm=%s go=%s gcc=%q mec=%s rebar=%v pcie=%s x%d hsa_sha=%s",
		fp.KernelRelease, fp.ROCmVersion, fp.GoVersion, fp.GCCVersion, fp.Firmware.MEC,
		fp.ReBAREnabled, fp.PCIeLinkSpeed, fp.PCIeLinkWidth, fp.HSASoSHA256)
	if fp.KernelRelease == "" {
		t.Fatalf("expected non-empty KernelRelease")
	}
	if fp.GoVersion == "" {
		t.Fatalf("expected non-empty GoVersion")
	}
	if fp.ROCmVersion != "" && fp.HSASoSHA256 == "" {
		t.Fatalf("expected HSASoSHA256 when ROCmVersion=%s is present", fp.ROCmVersion)
	}
}

func TestDiffAndVerifiedEnvRoundTrip(t *testing.T) {
	base := Fingerprint{
		KernelRelease: "6.14.0-generic",
		GPUName:       "gfx1201",
		Firmware: hsa.GPUFirmwareVersions{
			MEC:  "0x00000da2",
			MES:  "0x00000097",
			SDMA: "0x00798e96",
			SMC:  "0x00685000",
		},
		HSASoPath:     "/opt/rocm/core-10.2/lib/libhsa-runtime64.so.1.18.0",
		HSASoSHA256:   strings.Repeat("a", 64),
		ROCmVersion:   "10.2.0",
		GoVersion:     "go1.27.5",
		GCCVersion:    "gcc 14.2.0",
		ReBAREnabled:  true,
		PCIeLinkSpeed: "32.0 GT/s PCIe",
		PCIeLinkWidth: 16,
	}

	if d := DiffFingerprints(base, base); len(d) != 0 {
		t.Fatalf("expected 0 diffs for identical fingerprint, got %+v", d)
	}

	path := filepath.Join(t.TempDir(), "last_verified_env.json")
	if st, _, _ := CheckVerifiedEnv(path, base); st != "NO_BASELINE" {
		t.Fatalf("expected NO_BASELINE, got %s", st)
	}
	if err := SaveVerifiedEnv(path, VerifiedEnvStamp{
		VerifiedAt:  "2026-12-29T19:00:00Z",
		GitCommit:   "abc1234",
		Mode:        "gate-env-check",
		Fingerprint: base,
	}); err != nil {
		t.Fatal(err)
	}
	if st, diffs, _ := CheckVerifiedEnv(path, base); st != "MATCH" || len(diffs) != 0 {
		t.Fatalf("expected MATCH, got %s (%+v)", st, diffs)
	}

	changed := base
	changed.Firmware.MEC = "0x00000db0"
	changed.ROCmVersion = "10.3.0"
	changed.ReBAREnabled = false
	st, diffs, _ := CheckVerifiedEnv(path, changed)
	if st != "STALE" || len(diffs) != 3 {
		t.Fatalf("expected STALE with 3 diffs, got %s (%+v)", st, diffs)
	}
	formatted := FormatDiffs(diffs)
	for _, want := range []string{"firmware.mec:0x00000da2->0x00000db0", "rocm_version:10.2.0->10.3.0", "rebar_enabled:true->false"} {
		if !strings.Contains(formatted, want) {
			t.Errorf("formatted diff missing %q: %s", want, formatted)
		}
	}
}
