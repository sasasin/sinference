package modelpath

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func isolateEnv(t *testing.T) (tmp, hfHub, xdgCache, xdgData string) {
	t.Helper()
	tmp = t.TempDir()
	hfHome := filepath.Join(tmp, "hf")
	hfHub = filepath.Join(hfHome, "hub")
	xdgCache = filepath.Join(tmp, "cache")
	xdgData = filepath.Join(tmp, "data")
	t.Setenv("HOME", tmp)
	t.Setenv("HF_HOME", hfHome)
	t.Setenv("XDG_CACHE_HOME", xdgCache)
	t.Setenv("XDG_DATA_HOME", xdgData)
	t.Setenv("SINFERENCE_MODELS_DIR", "")
	return tmp, hfHub, xdgCache, xdgData
}

func writeFile(t *testing.T, path string, data string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestHFCacheRefsMainAndSplitSnapshots(t *testing.T) {
	_, hfHub, _, _ := isolateEnv(t)
	repoBase := filepath.Join(hfHub, RepoCacheDir)

	s1Old := filepath.Join(repoBase, "snapshots", "aaa", filepath.FromSlash(RelShard1))
	s1Main := filepath.Join(repoBase, "snapshots", "bbb", filepath.FromSlash(RelShard1))
	s2Other := filepath.Join(repoBase, "snapshots", "ccc", filepath.FromSlash(RelShard2))
	s2Older := filepath.Join(repoBase, "snapshots", "aaa", filepath.FromSlash(RelShard2))
	writeFile(t, s1Old, "old")
	writeFile(t, s1Main, "main")
	writeFile(t, s2Older, "older")
	writeFile(t, s2Other, "newer")
	now := time.Now()
	if err := os.Chtimes(s2Older, now.Add(-time.Hour), now.Add(-time.Hour)); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(s2Other, now, now); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(repoBase, "refs", "main"), "bbb\n")

	got1, err := ResolveShard1("", "")
	if err != nil || got1 != s1Main {
		t.Fatalf("ResolveShard1 = (%q, %v), want %q", got1, err, s1Main)
	}
	got2, err := ResolveShard2("", "")
	if err != nil || got2 != s2Other {
		t.Fatalf("ResolveShard2 = (%q, %v), want %q", got2, err, s2Other)
	}
}

func TestNoImplicitModelsDirAndPrecedence(t *testing.T) {
	tmp, hfHub, _, _ := isolateEnv(t)
	cwd := filepath.Join(tmp, "work")
	if err := os.MkdirAll(cwd, 0o755); err != nil {
		t.Fatal(err)
	}
	// Create ./models in cwd; must NOT be discovered implicitly.
	localS1 := filepath.Join(cwd, "models", filepath.FromSlash(RelShard1))
	writeFile(t, localS1, "cwd-models")
	t.Chdir(cwd)

	if _, err := ResolveShard1("", ""); err == nil || !strings.Contains(err.Error(), "uvx hf download") {
		t.Fatalf("expected download hint when only ./models exists, got %v", err)
	}

	// HF cache is discovered when present.
	hfS1 := filepath.Join(hfHub, RepoCacheDir, "snapshots", "rev1", filepath.FromSlash(RelShard1))
	writeFile(t, hfS1, "hf")
	writeFile(t, filepath.Join(hfHub, RepoCacheDir, "refs", "main"), "rev1\n")
	got, err := ResolveShard1("", "")
	if err != nil || got != hfS1 {
		t.Fatalf("ResolveShard1(HF) = (%q, %v), want %q", got, err, hfS1)
	}

	// SINFERENCE_MODELS_DIR overrides HF cache.
	envDir := filepath.Join(tmp, "envmodels")
	envS1 := filepath.Join(envDir, filepath.FromSlash(RelShard1))
	writeFile(t, envS1, "env")
	t.Setenv("SINFERENCE_MODELS_DIR", envDir)
	got, err = ResolveShard1("", "")
	if err != nil || got != envS1 {
		t.Fatalf("ResolveShard1(env) = (%q, %v), want %q", got, err, envS1)
	}

	// Explicit -model-dir overrides SINFERENCE_MODELS_DIR.
	got, err = ResolveShard1(filepath.Join(cwd, "models"), "")
	if err != nil || got != localS1 {
		t.Fatalf("ResolveShard1(modelDir) = (%q, %v), want %q", got, err, localS1)
	}

	// Explicit file overrides -model-dir.
	expFile := filepath.Join(tmp, "custom.gguf")
	writeFile(t, expFile, "explicit")
	got, err = ResolveShard1(filepath.Join(cwd, "models"), expFile)
	if err != nil || got != expFile {
		t.Fatalf("ResolveShard1(explicit) = (%q, %v), want %q", got, err, expFile)
	}

	// Directory passed as explicit file fails.
	if _, err := ResolveShard1("", envDir); err == nil || !strings.Contains(err.Error(), "is a directory") {
		t.Fatalf("expected directory error, got %v", err)
	}
}

func TestResolvePLEPriorityAndShorthand(t *testing.T) {
	_, hfHub, _, _ := isolateEnv(t)
	repoBase := filepath.Join(hfHub, RepoCacheDir)
	writeFile(t, filepath.Join(repoBase, "refs", "main"), "r1\n")

	relBF16, _ := RelPLE("BF16")
	relQ8, _ := RelPLE("Q8_0")
	relIQ4, _ := RelPLE("IQ4_NL")
	pBF16 := filepath.Join(repoBase, "snapshots", "r1", filepath.FromSlash(relBF16))
	pQ8 := filepath.Join(repoBase, "snapshots", "r1", filepath.FromSlash(relQ8))
	pIQ4 := filepath.Join(repoBase, "snapshots", "r1", filepath.FromSlash(relIQ4))

	writeFile(t, pBF16, "bf16")
	got, q, err := ResolvePLE("", "")
	if err != nil || got != pBF16 || q != "BF16" {
		t.Fatalf("ResolvePLE(only BF16) = (%q, %q, %v)", got, q, err)
	}

	writeFile(t, pQ8, "q8")
	got, q, err = ResolvePLE("", "")
	if err != nil || got != pQ8 || q != "Q8_0" {
		t.Fatalf("ResolvePLE(Q8+BF16) = (%q, %q, %v)", got, q, err)
	}

	writeFile(t, pIQ4, "iq4")
	got, q, err = ResolvePLE("", "")
	if err != nil || got != pIQ4 || q != "IQ4_NL" {
		t.Fatalf("ResolvePLE(all) = (%q, %q, %v)", got, q, err)
	}

	got, q, err = ResolvePLE("", "q8_0")
	if err != nil || got != pQ8 || q != "Q8_0" {
		t.Fatalf("ResolvePLE(shorthand q8_0) = (%q, %q, %v)", got, q, err)
	}
	got, q, err = ResolvePLE("", "BF16")
	if err != nil || got != pBF16 || q != "BF16" {
		t.Fatalf("ResolvePLE(shorthand BF16) = (%q, %q, %v)", got, q, err)
	}
}

func TestResolveMTPAndDefaultOutput(t *testing.T) {
	tmp, _, xdgCache, _ := isolateEnv(t)

	// Nothing present -> needsConvert=true, default iq4_nl.
	p, mt, needConv, err := ResolveMTP("", "")
	if err != nil || !needConv || p != "" || mt != "iq4_nl" {
		t.Fatalf("ResolveMTP(empty) = (%q, %q, %v, %v)", p, mt, needConv, err)
	}

	// Shorthand when absent -> needsConvert=true with requested type.
	p, mt, needConv, err = ResolveMTP("", "q2_0")
	if err != nil || !needConv || p != "" || mt != "q2_0" {
		t.Fatalf("ResolveMTP(q2_0 missing) = (%q, %q, %v, %v)", p, mt, needConv, err)
	}

	// Populate XDG cache with q8_0 and iq4_nl.
	q8Path := filepath.Join(xdgCache, "sinference", "mtp", "mtp-q8_0.gguf")
	iq4Path := filepath.Join(xdgCache, "sinference", "mtp", "mtp-iq4_nl.gguf")
	writeFile(t, q8Path, "q8")
	p, mt, needConv, err = ResolveMTP("", "")
	if err != nil || needConv || p != q8Path || mt != "q8_0" {
		t.Fatalf("ResolveMTP(only q8) = (%q, %q, %v, %v)", p, mt, needConv, err)
	}
	writeFile(t, iq4Path, "iq4")
	p, mt, needConv, err = ResolveMTP("", "")
	if err != nil || needConv || p != iq4Path || mt != "iq4_nl" {
		t.Fatalf("ResolveMTP(iq4+q8) = (%q, %q, %v, %v)", p, mt, needConv, err)
	}

	// ModelDir takes precedence over XDG cache for the same type.
	dir := filepath.Join(tmp, "local")
	localIQ4 := filepath.Join(dir, "mtp-iq4_nl.gguf")
	writeFile(t, localIQ4, "local-iq4")
	p, mt, needConv, err = ResolveMTP(dir, "iq4_nl")
	if err != nil || needConv || p != localIQ4 || mt != "iq4_nl" {
		t.Fatalf("ResolveMTP(modelDir) = (%q, %q, %v, %v)", p, mt, needConv, err)
	}

	outSame, err := DefaultMTPOutputPath("iq4_nl", "iq4_nl")
	if err != nil || outSame != iq4Path {
		t.Fatalf("DefaultMTPOutputPath(same) = (%q, %v), want %q", outSame, err, iq4Path)
	}
	outSplit, err := DefaultMTPOutputPath("q8_0", "q2_0")
	wantSplit := filepath.Join(xdgCache, "sinference", "mtp", "mtp-q8_0-q2_0.gguf")
	if err != nil || outSplit != wantSplit {
		t.Fatalf("DefaultMTPOutputPath(split) = (%q, %v), want %q", outSplit, err, wantSplit)
	}
}

func TestInspectInventory(t *testing.T) {
	_, hfHub, _, _ := isolateEnv(t)
	repoBase := filepath.Join(hfHub, RepoCacheDir)
	writeFile(t, filepath.Join(repoBase, "refs", "main"), "r1\n")
	writeFile(t, filepath.Join(repoBase, "snapshots", "r1", filepath.FromSlash(RelMTPBF16)), "bf16")

	inv := Inspect("")
	if !inv.MTPAutoConvertReady {
		t.Fatalf("expected MTPAutoConvertReady=true when BF16 MTP exists")
	}
	if len(inv.MissingDownloads) != 4 {
		t.Fatalf("expected 4 missing downloads (s1,s2,mmproj,ple), got %v", inv.MissingDownloads)
	}
	hint := DownloadHint(inv.MissingDownloads)
	if !strings.HasPrefix(hint, "uvx hf download "+RepoID+" ") {
		t.Fatalf("unexpected DownloadHint: %q", hint)
	}
}
