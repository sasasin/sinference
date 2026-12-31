package cpuexec

import (
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

const (
	sysSchedSetaffinity = 203
	sysSchedGetaffinity = 204
)

type cpuSet [16]uint64 // supports up to 1024 logical CPUs (128 bytes)

func (s *cpuSet) set(cpu int) {
	if cpu >= 0 && cpu < 1024 {
		s[cpu/64] |= 1 << (uint(cpu) % 64)
	}
}

func schedSetAffinity(mask *cpuSet) error {
	_, _, errno := syscall.RawSyscall(sysSchedSetaffinity, 0, unsafe.Sizeof(*mask), uintptr(unsafe.Pointer(mask)))
	if errno != 0 {
		return errno
	}
	return nil
}

func schedGetAffinity() (cpuSet, error) {
	var mask cpuSet
	_, _, errno := syscall.RawSyscall(sysSchedGetaffinity, 0, unsafe.Sizeof(mask), uintptr(unsafe.Pointer(&mask)))
	if errno != 0 {
		return mask, errno
	}
	return mask, nil
}

// ParseAuxCPUs parses --aux-cpus (<empty>|auto|<comma/range list like 12-23 or 12,13,14>).
// For "auto" on SMT CPUs (e.g. Ryzen 9 3900XT 12c/24t), returns the spare logical SMT sibling cores [phys..ncpu-1]
// so physical core 0 (GPU host thread) and physical cores 1..11 (AVX2 miss workers) stay 100% isolated (Spec §6.2 #6 / §8.2).
func ParseAuxCPUs(spec string, numWorkers int) ([]int, error) {
	s := strings.TrimSpace(spec)
	if s == "" || strings.EqualFold(s, "off") || strings.EqualFold(s, "none") {
		return nil, nil
	}
	ncpu := runtime.NumCPU()
	if strings.EqualFold(s, "auto") {
		return selectAutoAuxCPUs(DetectCPUTopology(), numWorkers), nil
	}
	var out []int
	seen := make(map[int]bool)
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		lo, hi, err := parseAuxCPUPart(part, ncpu)
		if err != nil {
			return nil, err
		}
		for c := lo; c <= hi; c++ {
			if !seen[c] {
				seen[c] = true
				out = append(out, c)
			}
		}
	}
	return out, nil
}

func parseAuxCPUPart(part string, ncpu int) (int, int, error) {
	if dash := strings.IndexByte(part, '-'); dash >= 0 {
		a, err1 := strconv.Atoi(strings.TrimSpace(part[:dash]))
		b, err2 := strconv.Atoi(strings.TrimSpace(part[dash+1:]))
		if err1 != nil || err2 != nil || a < 0 || b < a || b >= ncpu {
			return 0, 0, fmt.Errorf("invalid --aux-cpus range %q (available 0..%d)", part, ncpu-1)
		}
		return a, b, nil
	}
	c, err := strconv.Atoi(part)
	if err != nil || c < 0 || c >= ncpu {
		return 0, 0, fmt.Errorf("invalid --aux-cpus entry %q (available 0..%d)", part, ncpu-1)
	}
	return c, c, nil
}

// PinCurrentThreadToCore locks the calling goroutine to its OS thread and pins it to a single physical core
// (e.g. core 0 for the GPU host driver / doorbell spin thread). Call the returned restore func on defer!
func PinCurrentThreadToCore(core int) func() {
	if core < 0 || core >= runtime.NumCPU() {
		return func() {}
	}
	runtime.LockOSThread()
	origMask, origErr := schedGetAffinity()
	var m cpuSet
	m.set(core)
	_ = schedSetAffinity(&m)
	return func() {
		if origErr == nil {
			_ = schedSetAffinity(&origMask)
		}
		runtime.UnlockOSThread()
	}
}

// PinCurrentThreadToCPUs pins the calling goroutine's OS thread to the auxiliary logical CPU set (e.g. SMT cores 12..23).
func PinCurrentThreadToCPUs(cpus []int) func() {
	if len(cpus) == 0 {
		return func() {}
	}
	runtime.LockOSThread()
	origMask, origErr := schedGetAffinity()
	var m cpuSet
	for _, c := range cpus {
		m.set(c)
	}
	_ = schedSetAffinity(&m)
	return func() {
		if origErr == nil {
			_ = schedSetAffinity(&origMask)
		}
		runtime.UnlockOSThread()
	}
}
