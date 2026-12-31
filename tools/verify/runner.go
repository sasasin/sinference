package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/sasasin/sinference/internal/envcheck"
)

// RunMeta captures environment and step execution metadata persisted in meta.json.
type RunMeta struct {
	Mode            string               `json:"mode"`
	GPUProf         bool                 `json:"gpu_prof"`
	Commit          string               `json:"commit"`
	Branch          string               `json:"branch"`
	Dirty           bool                 `json:"dirty"`
	PowerCapUW      string               `json:"power_cap_uw,omitempty"`
	PowerCapDefault string               `json:"power_cap_default_uw,omitempty"`
	ROCmVersion     string               `json:"rocm_version,omitempty"`
	EnvFingerprint  envcheck.Fingerprint `json:"env_fingerprint"`
	StartedAt       string               `json:"started_at"`
	FinishedAt      string               `json:"finished_at"`
	DurationSec     float64              `json:"duration_sec"`
	Steps           []StepMeta           `json:"steps"`
}

// StepMeta records the result of a single executed step.
type StepMeta struct {
	ID          string   `json:"id"`
	Kind        string   `json:"kind"`
	Tier        string   `json:"tier"`
	KVQuant     string   `json:"kv_quant,omitempty"`
	Cmd         string   `json:"cmd"`
	Args        []string `json:"args"`
	Env         []string `json:"env,omitempty"`
	Note        string   `json:"note,omitempty"`
	LogFile     string   `json:"log_file"`
	Status      string   `json:"status"` // "PASS", "FAIL"
	ExitCode    int      `json:"exit_code"`
	DurationSec float64  `json:"duration_sec"`
	Error       string   `json:"error,omitempty"`
}

func findRepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", errors.New("could not find go.mod in parent directories")
		}
		dir = parent
	}
}

func acquireLock(logsRoot string) (*os.File, error) {
	if err := os.MkdirAll(logsRoot, 0o755); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(logsRoot, ".lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return nil, fmt.Errorf("another verify run holds lock %s (GPU tests must run strictly sequentially)", lockPath)
		}
		return nil, fmt.Errorf("flock %s: %w", lockPath, err)
	}
	return f, nil
}

func releaseLock(f *os.File) {
	if f == nil {
		return
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	_ = f.Close()
}

func collectEnvMeta(repoRoot string) (commit, branch string, dirty bool, powerCap, powerDef, rocmVer string) {
	gitOut := func(args ...string) string {
		cmd := exec.CommandContext(context.Background(), "git", args...)
		cmd.Dir = repoRoot
		b, err := cmd.Output()
		if err != nil {
			return "unknown"
		}
		return strings.TrimSpace(string(b))
	}
	commit = gitOut("rev-parse", "--short", "HEAD")
	branch = gitOut("branch", "--show-current")
	if status := gitOut("status", "--porcelain"); status != "" && status != "unknown" {
		dirty = true
	}

	readFirst := func(glob string) string {
		matches, _ := filepath.Glob(glob)
		sort.Strings(matches)
		for _, m := range matches {
			if b, err := os.ReadFile(m); err == nil {
				if v := strings.TrimSpace(string(b)); v != "" {
					return v
				}
			}
		}
		return ""
	}
	powerCap = readFirst("/sys/class/drm/card*/device/hwmon/hwmon*/power1_cap")
	powerDef = readFirst("/sys/class/drm/card*/device/hwmon/hwmon*/power1_cap_default")
	rocmVer = readFirst("/opt/rocm/.info/version")
	if rocmVer == "" {
		rocmVer = readFirst("/opt/rocm/core-*/.info/version")
	}
	return
}

func updateLatestSymlink(logsRoot, runDir string) error {
	latest := filepath.Join(logsRoot, "latest")
	_ = os.Remove(latest)
	target := runDir
	if rel, err := filepath.Rel(logsRoot, runDir); err == nil && !strings.HasPrefix(rel, "..") {
		target = rel
	}
	return os.Symlink(target, latest)
}

func printDryRunPlan(mode string, gpuProf bool, steps []Step) {
	fmt.Printf("[dry-run] mode=%s gpu_prof=%v steps=%d\n", mode, gpuProf, len(steps))
	for i, s := range steps {
		envPrefix := ""
		if len(s.Env) > 0 {
			envPrefix = strings.Join(s.Env, " ") + " "
		}
		fmt.Printf("  %02d  %-28s  %s%s %s\n", i+1, s.ID, envPrefix, s.Cmd, strings.Join(s.Args, " "))
		if s.Note != "" {
			fmt.Printf("      # %s\n", s.Note)
		}
	}
}

func runSingleStep(repoRoot, outDir string, idx, total int, step Step) (StepMeta, error) {
	logName := fmt.Sprintf("%02d_%s.log", idx+1, step.ID)
	logFile, err := os.Create(filepath.Join(outDir, logName))
	if err != nil {
		return StepMeta{}, err
	}

	envPrefix := ""
	if len(step.Env) > 0 {
		envPrefix = strings.Join(step.Env, " ") + " "
	}
	fmt.Printf("\n[%02d/%02d] %s: %s%s %s\n", idx+1, total, step.ID, envPrefix, step.Cmd, strings.Join(step.Args, " "))
	if step.Note != "" {
		fmt.Printf("        # %s\n", step.Note)
	}

	t0 := time.Now()
	ctx := context.Background()
	var cancel context.CancelFunc
	if step.TimeoutSec > 0 {
		ctx, cancel = context.WithTimeout(ctx, time.Duration(step.TimeoutSec)*time.Second)
	}
	cmd := exec.CommandContext(ctx, step.Cmd, step.Args...)
	cmd.Dir = repoRoot
	cmd.Env = append(os.Environ(), step.Env...)
	mw := io.MultiWriter(os.Stdout, logFile)
	cmd.Stdout = mw
	cmd.Stderr = mw
	runErr := cmd.Run()
	if cancel != nil {
		cancel()
	}
	dur := time.Since(t0).Seconds()
	_ = logFile.Close()

	sm := StepMeta{
		ID:          step.ID,
		Kind:        step.Kind,
		Tier:        step.Tier,
		KVQuant:     step.KVQuant,
		Cmd:         step.Cmd,
		Args:        step.Args,
		Env:         step.Env,
		Note:        step.Note,
		LogFile:     logName,
		Status:      "PASS",
		DurationSec: dur,
	}
	if runErr != nil {
		sm.Status = "FAIL"
		sm.Error = runErr.Error()
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			sm.ExitCode = exitErr.ExitCode()
		} else {
			sm.ExitCode = -1
		}
		fmt.Printf("==> %s FAIL (%.1fs): %v\n", step.ID, dur, runErr)
	} else {
		fmt.Printf("==> %s PASS (%.1fs)\n", step.ID, dur)
	}
	return sm, nil
}

func resolveRunOutDir(repoRoot, logsRoot, outDir, mode, commit string, start time.Time) (string, error) {
	if outDir == "" {
		dirName := fmt.Sprintf("%s_%s_%s", start.Format("20060102_150405"), commit, sanitizeMode(mode))
		outDir = filepath.Join(logsRoot, dirName)
	} else if !filepath.IsAbs(outDir) {
		outDir = filepath.Join(repoRoot, outDir)
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	if err := updateLatestSymlink(logsRoot, outDir); err != nil {
		fmt.Fprintf(os.Stderr, "warning: could not update verifylogs/latest: %v\n", err)
	}
	return outDir, nil
}

func runPlan(mode string, gpuProf bool, steps []Step, outDir string, failFast, dryRun bool) (int, error) {
	repoRoot, err := findRepoRoot()
	if err != nil {
		return 1, err
	}
	if dryRun {
		printDryRunPlan(mode, gpuProf, steps)
		return 0, nil
	}

	logsRoot := filepath.Join(repoRoot, "verifylogs")
	lockFile, err := acquireLock(logsRoot)
	if err != nil {
		return 1, err
	}
	defer releaseLock(lockFile)

	commit, branch, dirty, powerCap, powerDef, rocmVer := collectEnvMeta(repoRoot)
	start := time.Now()
	outDir, err = resolveRunOutDir(repoRoot, logsRoot, outDir, mode, commit, start)
	if err != nil {
		return 1, err
	}

	meta := RunMeta{
		Mode:            mode,
		GPUProf:         gpuProf,
		Commit:          commit,
		Branch:          branch,
		Dirty:           dirty,
		PowerCapUW:      powerCap,
		PowerCapDefault: powerDef,
		ROCmVersion:     rocmVer,
		EnvFingerprint:  envcheck.CollectFingerprint("", "", ""),
		StartedAt:       start.Format(time.RFC3339),
	}

	fmt.Printf("==> verify mode=%s gpu_prof=%v commit=%s branch=%s dirty=%v power_cap=%s\n",
		mode, gpuProf, commit, branch, dirty, powerCap)
	fmt.Printf("==> logs: %s\n", outDir)

	anyFail := false
	for i, step := range steps {
		sm, err := runSingleStep(repoRoot, outDir, i, len(steps), step)
		if err != nil {
			return 1, err
		}
		if sm.Status == "FAIL" {
			anyFail = true
		}
		meta.Steps = append(meta.Steps, sm)
		if anyFail && failFast {
			break
		}
	}

	end := time.Now()
	meta.FinishedAt = end.Format(time.RFC3339)
	meta.DurationSec = end.Sub(start).Seconds()
	if err := writeMeta(outDir, meta); err != nil {
		return 1, err
	}
	if !anyFail && (mode == "gate-env-check" || mode == "gate-standard" || mode == "gate-full" || mode == "all") {
		stampPath := envcheck.DefaultVerifiedEnvPath(repoRoot)
		if err := envcheck.SaveVerifiedEnv(stampPath, envcheck.VerifiedEnvStamp{
			VerifiedAt:  meta.FinishedAt,
			GitCommit:   meta.Commit,
			Mode:        mode,
			RunDir:      outDir,
			Fingerprint: meta.EnvFingerprint,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "warning: could not save verified env stamp: %v\n", err)
		} else {
			fmt.Printf("==> Verified env stamp updated: %s\n", stampPath)
		}
	}

	summary, err := GenerateSummary(outDir)
	if err != nil {
		return 1, err
	}
	fmt.Printf("\n==> Summary written to %s\n", filepath.Join(outDir, "summary.md"))
	fmt.Print(summary)

	if anyFail {
		return 1, nil
	}
	return 0, nil
}

func sanitizeMode(mode string) string {
	r := strings.NewReplacer("/", "-", " ", "-", ":", "-")
	return r.Replace(mode)
}

func writeMeta(runDir string, meta RunMeta) error {
	b, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(runDir, "meta.json"), append(b, '\n'), 0o644)
}

func loadMeta(runDir string) (RunMeta, error) {
	var meta RunMeta
	b, err := os.ReadFile(filepath.Join(runDir, "meta.json"))
	if err != nil {
		return meta, err
	}
	if err := json.Unmarshal(b, &meta); err != nil {
		return meta, err
	}
	return meta, nil
}
