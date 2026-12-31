package cpuexec

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// CPUTopology holds physical-core representatives and SMT sibling logical CPUs.
type CPUTopology struct {
	PhysicalCores []int // representative (lowest) logical CPU per physical core, ascending
	SMTSiblings   []int // remaining SMT sibling logical CPUs, ascending
	FromSysfs     bool  // true when populated from sysfs thread_siblings_list
}

var (
	topoOnce   sync.Once
	cachedTopo CPUTopology
)

// DetectCPUTopology inspects /sys/devices/system/cpu once per process to separate
// physical cores from SMT siblings, falling back to half-split heuristics if unavailable.
func DetectCPUTopology() CPUTopology {
	topoOnce.Do(func() {
		cachedTopo = detectCPUTopologyFromSysfs("/sys/devices/system/cpu", runtime.NumCPU())
	})
	return cachedTopo
}

func parseCPUListPart(part string) (int, int, bool) {
	if dash := strings.IndexByte(part, '-'); dash >= 0 {
		a, err1 := strconv.Atoi(strings.TrimSpace(part[:dash]))
		b, err2 := strconv.Atoi(strings.TrimSpace(part[dash+1:]))
		if err1 != nil || err2 != nil || a < 0 || b < a {
			return 0, 0, false
		}
		return a, b, true
	}
	c, err := strconv.Atoi(part)
	if err != nil || c < 0 {
		return 0, 0, false
	}
	return c, c, true
}

func parseCPUList(s string) ([]int, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, false
	}
	seen := make(map[int]struct{})
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		lo, hi, ok := parseCPUListPart(part)
		if !ok {
			return nil, false
		}
		for c := lo; c <= hi; c++ {
			if _, dup := seen[c]; !dup {
				seen[c] = struct{}{}
				out = append(out, c)
			}
		}
	}
	if len(out) == 0 {
		return nil, false
	}
	sort.Ints(out)
	return out, true
}

func fallbackCPUTopology(numCPU int) CPUTopology {
	if numCPU <= 0 {
		return CPUTopology{}
	}
	if numCPU < 2 {
		return CPUTopology{PhysicalCores: []int{0}}
	}
	phys := numCPU / 2
	pCores := make([]int, phys)
	for i := range phys {
		pCores[i] = i
	}
	sCores := make([]int, numCPU-phys)
	for i := phys; i < numCPU; i++ {
		sCores[i-phys] = i
	}
	return CPUTopology{
		PhysicalCores: pCores,
		SMTSiblings:   sCores,
		FromSysfs:     false,
	}
}

func collectSysfsSiblingGroups(sysfsCPURoot string, numCPU int) map[int]map[int]struct{} {
	groups := make(map[int]map[int]struct{})
	for cpu := range numCPU {
		p := filepath.Join(sysfsCPURoot, fmt.Sprintf("cpu%d", cpu), "topology", "thread_siblings_list")
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		sibs, ok := parseCPUList(string(data))
		if !ok {
			continue
		}
		rep := sibs[0]
		g := groups[rep]
		if g == nil {
			g = make(map[int]struct{}, len(sibs))
			groups[rep] = g
		}
		for _, id := range sibs {
			if id >= 0 && id < numCPU {
				g[id] = struct{}{}
			}
		}
		g[cpu] = struct{}{}
	}
	return groups
}

func detectCPUTopologyFromSysfs(sysfsCPURoot string, numCPU int) CPUTopology {
	if numCPU <= 0 {
		return CPUTopology{}
	}
	groups := collectSysfsSiblingGroups(sysfsCPURoot, numCPU)
	if len(groups) == 0 {
		return fallbackCPUTopology(numCPU)
	}

	var phys, smt []int
	seenPhys := make(map[int]struct{}, len(groups))
	seenSMT := make(map[int]struct{})
	for _, g := range groups {
		ids := make([]int, 0, len(g))
		for id := range g {
			ids = append(ids, id)
		}
		sort.Ints(ids)
		if _, ok := seenPhys[ids[0]]; !ok {
			seenPhys[ids[0]] = struct{}{}
			phys = append(phys, ids[0])
		}
		for _, id := range ids[1:] {
			if _, ok := seenSMT[id]; !ok {
				seenSMT[id] = struct{}{}
				smt = append(smt, id)
			}
		}
	}
	sort.Ints(phys)
	sort.Ints(smt)
	if len(phys) == 0 {
		return fallbackCPUTopology(numCPU)
	}
	return CPUTopology{
		PhysicalCores: phys,
		SMTSiblings:   smt,
		FromSysfs:     true,
	}
}

func selectWorkerCores(topo CPUTopology, numWorkers int, numCPU int) []int {
	hostCore := 0
	if len(topo.PhysicalCores) > 0 {
		hostCore = topo.PhysicalCores[0]
	}
	var candidates []int
	if len(topo.PhysicalCores) > 1 {
		candidates = append(candidates, topo.PhysicalCores[1:]...)
	} else {
		candidates = []int{hostCore}
	}

	if numWorkers <= 0 {
		numWorkers = max(len(candidates), 1)
		if numWorkers > 11 {
			numWorkers = 11
		}
	}

	out := make([]int, 0, numWorkers)
	used := make(map[int]struct{}, numWorkers)
	appendUnique := func(ids []int) {
		for _, id := range ids {
			if len(out) >= numWorkers {
				return
			}
			if _, ok := used[id]; !ok {
				used[id] = struct{}{}
				out = append(out, id)
			}
		}
	}
	appendUnique(candidates)
	appendUnique(topo.SMTSiblings)
	for i := 0; len(out) < numWorkers; i++ {
		if numCPU > 0 {
			out = append(out, i%numCPU)
		} else {
			out = append(out, i)
		}
	}
	return out
}

func selectAutoAuxCPUs(topo CPUTopology, numWorkers int) []int {
	if len(topo.PhysicalCores) < 2 || len(topo.SMTSiblings) == 0 {
		return nil
	}
	used := make(map[int]struct{}, numWorkers+1)
	used[topo.PhysicalCores[0]] = struct{}{}
	for _, c := range selectWorkerCores(topo, numWorkers, 0) {
		used[c] = struct{}{}
	}
	var out []int
	for _, c := range topo.SMTSiblings {
		if _, ok := used[c]; !ok {
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		return nil
	}
	sort.Ints(out)
	return out
}
