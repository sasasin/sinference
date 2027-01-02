package main

import (
	"fmt"

	coreverify "github.com/sasasin/sinference-core/verify"
	"github.com/sasasin/sinference-rdna4/hsacheck"
)

type Step = coreverify.Step

func runPlan(mode string, gpuProf bool, steps []Step, outDir string, failFast, dryRun bool) (int, error) {
	return coreverify.RunPlan(coreverify.RunOptions{
		Mode:     mode,
		GPUProf:  gpuProf,
		Steps:    steps,
		OutDir:   outDir,
		FailFast: failFast,
		DryRun:   dryRun,
		CollectFingerprint: func() any {
			return hsacheck.CollectFingerprint("", "", "")
		},
		OnStamp: func(repoRoot, runDir, mode, finishedAt, commit string, fp any) error {
			typedFP, ok := fp.(hsacheck.Fingerprint)
			if !ok {
				return nil
			}
			stampPath := hsacheck.DefaultVerifiedEnvPath(repoRoot)
			if err := hsacheck.SaveVerifiedEnv(stampPath, hsacheck.VerifiedEnvStamp{
				VerifiedAt:  finishedAt,
				GitCommit:   commit,
				Mode:        mode,
				RunDir:      runDir,
				Fingerprint: typedFP,
			}); err != nil {
				return err
			}
			fmt.Printf("==> Verified env stamp updated: %s\n", stampPath)
			return nil
		},
	})
}

func findRepoRoot() (string, error) { return coreverify.FindRepoRoot() }
func loadDotEnv(path string) error  { return coreverify.LoadDotEnv(path) }

func GenerateSummary(runDir string) (string, error) {
	return coreverify.GenerateSummary(runDir)
}

func RenderDiff(baseDir, targetDir string) (string, error) {
	return coreverify.RenderDiff(baseDir, targetDir)
}
