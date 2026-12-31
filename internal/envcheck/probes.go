package envcheck

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

// ProbeResult records the outcome of one side-effect / behavior probe.
type ProbeResult struct {
	Name     string        `json:"name"`
	Passed   bool          `json:"passed"`
	Skipped  bool          `json:"skipped,omitempty"`
	Detail   string        `json:"detail"`
	Duration time.Duration `json:"duration_ns"`
}

const (
	sysFadvise64      = 221
	posixFadvDontNeed = 4
)

func parseSmapsRollupLine(line string) (key string, val uint64, ok bool) {
	if !strings.HasPrefix(line, "Rss:") && !strings.HasPrefix(line, "AnonHugePages:") {
		return "", 0, false
	}
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return "", 0, false
	}
	v, err := strconv.ParseUint(fields[1], 10, 64)
	if err != nil {
		return "", 0, false
	}
	return fields[0], v, true
}

func probeTHPMadvise(hugeBefore uint64) string {
	const (
		thpRawBytes   = 6 << 20
		hugeAlign     = 2 << 20
		thpAlignedLen = 2 << 20
	)
	thpRaw, err := syscall.Mmap(-1, 0, thpRawBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return "thp=unknown"
	}
	defer func() { _ = syscall.Munmap(thpRaw) }()
	baseAddr := uintptr(unsafe.Pointer(&thpRaw[0]))
	alignedAddr := (baseAddr + hugeAlign - 1) &^ (hugeAlign - 1)
	shift := int(alignedAddr - baseAddr)
	if shift+thpAlignedLen > len(thpRaw) {
		return "thp=unknown"
	}
	region := thpRaw[shift : shift+thpAlignedLen]
	_ = syscall.Madvise(region, syscall.MADV_HUGEPAGE)
	for off := 0; off < len(region); off += 4096 {
		region[off] = 1
	}
	_, hugeAfter, err2 := ReadSelfSmapsRollup()
	if err2 != nil {
		return "thp=unknown"
	}
	if delta := int64(hugeAfter) - int64(hugeBefore); delta > 0 {
		return fmt.Sprintf("AnonHugePages+%dKiB", delta)
	}
	return "AnonHugePages+0KiB(note)"
}

// ReadSelfSmapsRollup parses Rss and AnonHugePages (in KiB) from /proc/self/smaps_rollup.
func ReadSelfSmapsRollup() (rssKB, anonHugeKB uint64, err error) {
	b, err := os.ReadFile("/proc/self/smaps_rollup")
	if err != nil {
		return 0, 0, err
	}
	var gotRSS bool
	for _, line := range strings.Split(string(b), "\n") {
		k, v, ok := parseSmapsRollupLine(line)
		if !ok {
			continue
		}
		switch k {
		case "Rss:":
			rssKB = v
			gotRSS = true
		case "AnonHugePages:":
			anonHugeKB = v
		}
	}
	if !gotRSS {
		return 0, 0, fmt.Errorf("Rss field not found in /proc/self/smaps_rollup")
	}
	return rssKB, anonHugeKB, nil
}

// ProbeMadviseEffects verifies that madvise(MADV_DONTNEED) actually drops resident memory
// in /proc/self/smaps_rollup and records whether madvise(MADV_HUGEPAGE) allocates AnonHugePages.
func ProbeMadviseEffects() ProbeResult {
	t0 := time.Now()
	const (
		dontNeedBytes = 8 << 20
		minDropKB     = 4096 // expect at least 4 MiB drop after releasing 8 MiB
		thpRawBytes   = 6 << 20
		thpAlignedLen = 4 << 20
		hugeAlign     = 2 << 20
	)
	res := ProbeResult{Name: "madvise_effects"}

	buf, err := syscall.Mmap(-1, 0, dontNeedBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		res.Detail = fmt.Sprintf("mmap failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	for off := 0; off < len(buf); off += 4096 {
		buf[off] = byte(off >> 12)
	}
	rssBefore, _, err := ReadSelfSmapsRollup()
	if err != nil {
		_ = syscall.Munmap(buf)
		res.Detail = fmt.Sprintf("smaps_rollup before failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	if err := syscall.Madvise(buf, syscall.MADV_DONTNEED); err != nil {
		_ = syscall.Munmap(buf)
		res.Detail = fmt.Sprintf("MADV_DONTNEED failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	rssAfter, hugeBefore, err := ReadSelfSmapsRollup()
	_ = syscall.Munmap(buf)
	if err != nil {
		res.Detail = fmt.Sprintf("smaps_rollup after failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	dropKB := int64(rssBefore) - int64(rssAfter)

	// Measure MADV_HUGEPAGE allocation side effect (informational on fragmented/never hosts).
	hugeNote := probeTHPMadvise(hugeBefore)

	res.Duration = time.Since(t0)
	if dropKB < minDropKB {
		res.Passed = false
		res.Detail = fmt.Sprintf("MADV_DONTNEED dropped only %d KiB (before=%d after=%d, want >= %d KiB); %s",
			dropKB, rssBefore, rssAfter, minDropKB, hugeNote)
		return res
	}
	res.Passed = true
	res.Detail = fmt.Sprintf("MADV_DONTNEED dropped %d KiB (before=%d after=%d); %s", dropKB, rssBefore, rssAfter, hugeNote)
	return res
}

// ProbeODirectNoPageCache verifies via mincore(2) that an O_DIRECT pread does not populate
// the OS page cache for the read file range.
func ProbeODirectNoPageCache(dir string) ProbeResult {
	t0 := time.Now()
	const (
		fileBytes = 64 << 10
		pageSize  = 4096
		numPages  = fileBytes / pageSize
	)
	res := ProbeResult{Name: "odirect_no_pagecache"}

	targetDir := dir
	if targetDir == "" {
		targetDir = "."
	}
	f, err := os.CreateTemp(targetDir, ".sinference-odirect-probe-*")
	if err != nil && dir == "" {
		f, err = os.CreateTemp(os.TempDir(), ".sinference-odirect-probe-*")
	}
	if err != nil {
		res.Detail = fmt.Sprintf("create temp file failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	path := filepath.Clean(f.Name())
	defer func() { _ = os.Remove(path) }()

	data := make([]byte, fileBytes)
	for i := range data {
		data[i] = byte(i*13 + 7)
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		res.Detail = fmt.Sprintf("write temp file failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		res.Detail = fmt.Sprintf("sync temp file failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	// Evict written pages from OS page cache before O_DIRECT probe.
	_, _, _ = syscall.Syscall6(sysFadvise64, f.Fd(), 0, fileBytes, posixFadvDontNeed, 0, 0)
	_ = f.Close()

	df, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err != nil {
		res.Duration = time.Since(t0)
		if errors.Is(err, syscall.EINVAL) {
			res.Skipped = true
			res.Passed = true
			res.Detail = fmt.Sprintf("O_DIRECT unsupported on filesystem (%s): %v", targetDir, err)
			return res
		}
		res.Detail = fmt.Sprintf("open O_DIRECT failed: %v", err)
		return res
	}
	defer func() { _ = df.Close() }()

	bounce, err := syscall.Mmap(-1, 0, fileBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		res.Detail = fmt.Sprintf("mmap bounce failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	defer func() { _ = syscall.Munmap(bounce) }()

	n, err := syscall.Pread(int(df.Fd()), bounce, 0)
	if err != nil || n != fileBytes {
		res.Detail = fmt.Sprintf("O_DIRECT pread failed: n=%d err=%v", n, err)
		res.Duration = time.Since(t0)
		return res
	}

	// Verify file contents and inspect page-cache residency via mincore(2).
	if bounce[0] != data[0] || bounce[fileBytes-1] != data[fileBytes-1] {
		res.Detail = "O_DIRECT pread returned unexpected bytes"
		res.Duration = time.Since(t0)
		return res
	}

	mapped, err := syscall.Mmap(int(df.Fd()), 0, fileBytes, syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		res.Detail = fmt.Sprintf("mmap file for mincore failed: %v", err)
		res.Duration = time.Since(t0)
		return res
	}
	defer func() { _ = syscall.Munmap(mapped) }()

	var vec [numPages]byte
	_, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&mapped[0])), fileBytes, uintptr(unsafe.Pointer(&vec[0])))
	if errno != 0 {
		res.Detail = fmt.Sprintf("mincore syscall failed: %v", errno)
		res.Duration = time.Since(t0)
		return res
	}
	resident := 0
	for _, v := range vec {
		if v&1 != 0 {
			resident++
		}
	}
	res.Duration = time.Since(t0)
	if resident > 0 {
		res.Passed = false
		res.Detail = fmt.Sprintf("page cache polluted: %d/%d pages resident after O_DIRECT pread", resident, numPages)
		return res
	}
	res.Passed = true
	res.Detail = fmt.Sprintf("0/%d pages resident in page cache after O_DIRECT pread", numPages)
	return res
}
