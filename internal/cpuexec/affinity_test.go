package cpuexec

import (
	"runtime"
	"testing"
)

func TestParseAuxCPUsAndAffinityPinning(t *testing.T) {
	ncpu := runtime.NumCPU()

	// Empty / off / none
	for _, spec := range []string{"", "off", "none", "OFF"} {
		got, err := ParseAuxCPUs(spec, 11)
		if err != nil || len(got) != 0 {
			t.Fatalf("ParseAuxCPUs(%q) = (%v, %v), want (nil, nil)", spec, got, err)
		}
	}

	// "auto" on SMT CPU (e.g. Ryzen 9 3900XT 12c/24t -> [12..23])
	autoCPUs, err := ParseAuxCPUs("auto", 11)
	if err != nil {
		t.Fatalf("ParseAuxCPUs(auto) err: %v", err)
	}
	t.Logf("ncpu=%d -> auto auxCPUs=%v", ncpu, autoCPUs)
	if ncpu >= 24 {
		if len(autoCPUs) != 12 || autoCPUs[0] != 12 || autoCPUs[len(autoCPUs)-1] != 23 {
			t.Fatalf("expected [12..23] on 24-thread CPU, got %v", autoCPUs)
		}
	}

	// Explicit range + list
	if ncpu >= 4 {
		got, err := ParseAuxCPUs("1-2,3,2", 1)
		if err != nil {
			t.Fatalf("ParseAuxCPUs explicit err: %v", err)
		}
		if len(got) != 3 || got[0] != 1 || got[1] != 2 || got[2] != 3 {
			t.Fatalf("got %v, want [1 2 3]", got)
		}
	}

	// Invalid specs
	for _, bad := range []string{"abc", "5-2", "-1", "9999"} {
		if _, err := ParseAuxCPUs(bad, 1); err == nil {
			t.Fatalf("expected error for invalid spec %q", bad)
		}
	}

	// Verify actual Linux sched_setaffinity / sched_getaffinity round-trip for core 0 and auxCPUs!
	orig, err := schedGetAffinity()
	if err != nil {
		t.Fatalf("schedGetAffinity failed: %v", err)
	}
	restore0 := PinCurrentThreadToCore(0)
	m0, err := schedGetAffinity()
	if err != nil {
		restore0()
		t.Fatalf("schedGetAffinity after pin0 failed: %v", err)
	}
	if m0[0] != 1 {
		restore0()
		t.Fatalf("expected mask[0]=0x1 for core 0, got 0x%x", m0[0])
	}
	restore0()
	after0, err := schedGetAffinity()
	if err != nil {
		t.Fatalf("schedGetAffinity after restore0 failed: %v", err)
	}
	if after0 != orig {
		t.Fatalf("affinity mask not restored after PinCurrentThreadToCore: got %x want %x", after0[0], orig[0])
	}

	if len(autoCPUs) > 0 {
		restoreAux := PinCurrentThreadToCPUs(autoCPUs)
		mAux, err := schedGetAffinity()
		if err != nil {
			restoreAux()
			t.Fatalf("schedGetAffinity after pinAux failed: %v", err)
		}
		var want cpuSet
		for _, c := range autoCPUs {
			want.set(c)
		}
		if mAux != want {
			restoreAux()
			t.Fatalf("aux affinity mismatch: got %x want %x", mAux[0], want[0])
		}
		restoreAux()
	}
}
