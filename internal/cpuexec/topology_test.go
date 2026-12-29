package cpuexec

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func writeMockSiblings(t *testing.T, root string, cpu int, siblings string) {
	t.Helper()
	dir := filepath.Join(root, fmt.Sprintf("cpu%d", cpu), "topology")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "thread_siblings_list"), []byte(siblings+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestParseCPUList(t *testing.T) {
	tests := []struct {
		in   string
		want []int
		ok   bool
	}{
		{"0,12", []int{0, 12}, true},
		{"0-1", []int{0, 1}, true},
		{"0-1,8-9", []int{0, 1, 8, 9}, true},
		{"12,0,12", []int{0, 12}, true},
		{"", nil, false},
		{"5-2", nil, false},
		{"abc", nil, false},
	}
	for _, tc := range tests {
		got, ok := parseCPUList(tc.in)
		if ok != tc.ok || !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("parseCPUList(%q) = (%v, %v), want (%v, %v)", tc.in, got, ok, tc.want, tc.ok)
		}
	}
}

func TestDetectCPUTopologyFromMockSysfs(t *testing.T) {
	t.Run("AMDSplitSMT", func(t *testing.T) {
		root := t.TempDir()
		for c := 0; c < 12; c++ {
			s := fmt.Sprintf("%d,%d", c, c+12)
			writeMockSiblings(t, root, c, s)
			writeMockSiblings(t, root, c+12, s)
		}
		topo := detectCPUTopologyFromSysfs(root, 24)
		if !topo.FromSysfs {
			t.Fatalf("expected FromSysfs=true")
		}
		wantPhys := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
		wantSMT := []int{12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
		if !reflect.DeepEqual(topo.PhysicalCores, wantPhys) || !reflect.DeepEqual(topo.SMTSiblings, wantSMT) {
			t.Fatalf("got phys=%v smt=%v, want phys=%v smt=%v", topo.PhysicalCores, topo.SMTSiblings, wantPhys, wantSMT)
		}
		wantWorkers := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
		if got := selectWorkerCores(topo, 0, 24); !reflect.DeepEqual(got, wantWorkers) {
			t.Fatalf("selectWorkerCores = %v, want %v", got, wantWorkers)
		}
		if got := selectAutoAuxCPUs(topo, 11); !reflect.DeepEqual(got, wantSMT) {
			t.Fatalf("selectAutoAuxCPUs = %v, want %v", got, wantSMT)
		}
	})

	t.Run("AdjacentSMT", func(t *testing.T) {
		root := t.TempDir()
		for p := 0; p < 4; p++ {
			s := fmt.Sprintf("%d-%d", p*2, p*2+1)
			writeMockSiblings(t, root, p*2, s)
			writeMockSiblings(t, root, p*2+1, s)
		}
		topo := detectCPUTopologyFromSysfs(root, 8)
		if !topo.FromSysfs {
			t.Fatalf("expected FromSysfs=true")
		}
		wantPhys := []int{0, 2, 4, 6}
		wantSMT := []int{1, 3, 5, 7}
		if !reflect.DeepEqual(topo.PhysicalCores, wantPhys) || !reflect.DeepEqual(topo.SMTSiblings, wantSMT) {
			t.Fatalf("got phys=%v smt=%v, want phys=%v smt=%v", topo.PhysicalCores, topo.SMTSiblings, wantPhys, wantSMT)
		}
		wantWorkers := []int{2, 4, 6}
		if got := selectWorkerCores(topo, 0, 8); !reflect.DeepEqual(got, wantWorkers) {
			t.Fatalf("selectWorkerCores = %v, want %v", got, wantWorkers)
		}
		if got := selectAutoAuxCPUs(topo, 3); !reflect.DeepEqual(got, wantSMT) {
			t.Fatalf("selectAutoAuxCPUs = %v, want %v", got, wantSMT)
		}
	})

	t.Run("NoSMT", func(t *testing.T) {
		root := t.TempDir()
		for c := 0; c < 4; c++ {
			writeMockSiblings(t, root, c, fmt.Sprintf("%d", c))
		}
		topo := detectCPUTopologyFromSysfs(root, 4)
		if !topo.FromSysfs {
			t.Fatalf("expected FromSysfs=true")
		}
		wantPhys := []int{0, 1, 2, 3}
		if !reflect.DeepEqual(topo.PhysicalCores, wantPhys) || len(topo.SMTSiblings) != 0 {
			t.Fatalf("got phys=%v smt=%v, want phys=%v smt=[]", topo.PhysicalCores, topo.SMTSiblings, wantPhys)
		}
		if got := selectAutoAuxCPUs(topo, 3); got != nil {
			t.Fatalf("expected nil aux CPUs without SMT, got %v", got)
		}
	})

	t.Run("MissingSysfsFallback", func(t *testing.T) {
		topo := detectCPUTopologyFromSysfs(filepath.Join(t.TempDir(), "nonexistent"), 8)
		if topo.FromSysfs {
			t.Fatalf("expected FromSysfs=false on missing sysfs")
		}
		wantPhys := []int{0, 1, 2, 3}
		wantSMT := []int{4, 5, 6, 7}
		if !reflect.DeepEqual(topo.PhysicalCores, wantPhys) || !reflect.DeepEqual(topo.SMTSiblings, wantSMT) {
			t.Fatalf("got phys=%v smt=%v, want phys=%v smt=%v", topo.PhysicalCores, topo.SMTSiblings, wantPhys, wantSMT)
		}
	})
}

func TestDetectCPUTopologyLiveHost(t *testing.T) {
	topo := DetectCPUTopology()
	if !topo.FromSysfs {
		t.Fatalf("expected live Linux sysfs CPU topology to be detected")
	}
	seen := make(map[int]bool)
	for _, c := range topo.PhysicalCores {
		if seen[c] {
			t.Fatalf("duplicate CPU %d in PhysicalCores", c)
		}
		seen[c] = true
	}
	for _, c := range topo.SMTSiblings {
		if seen[c] {
			t.Fatalf("duplicate CPU %d in SMTSiblings", c)
		}
		seen[c] = true
	}
	if len(topo.PhysicalCores) == 0 {
		t.Fatalf("no physical cores detected")
	}

	physSet := make(map[int]bool, len(topo.PhysicalCores))
	for _, c := range topo.PhysicalCores {
		physSet[c] = true
	}
	pool := NewPool(0)
	defer pool.Close()
	hostCore := topo.PhysicalCores[0]
	for _, c := range pool.CoreIDs() {
		if !physSet[c] {
			t.Fatalf("worker core %d is not a physical core representative (%v)", c, topo.PhysicalCores)
		}
		if len(topo.PhysicalCores) > 1 && c == hostCore {
			t.Fatalf("worker pool unexpectedly claimed host core %d", hostCore)
		}
	}
}
