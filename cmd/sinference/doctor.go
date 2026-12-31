package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/sasasin/sinference/internal/envcheck"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
)

type doctorOutput struct {
	Env            envcheck.Report            `json:"env"`
	Fingerprint    envcheck.Fingerprint       `json:"fingerprint"`
	VerifiedStatus string                     `json:"verified_status"`
	VerifiedDiffs  []envcheck.FingerprintDiff `json:"verified_diffs,omitempty"`
	Probes         []envcheck.ProbeResult     `json:"probes"`
	ReBAR          *hsa.ReBARProbeResult      `json:"rebar_probe,omitempty"`
	GPUPost        *isa.GPUPOSTReport         `json:"gpu_post,omitempty"`
	OK             bool                       `json:"ok"`
}

func runDoctor(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference doctor", flag.ContinueOnError)
	fs.SetOutput(errOut)
	asJSON := fs.Bool("json", false, "output JSON report")
	strict := fs.Bool("strict", false, "exit non-zero on warnings/degraded states as well as errors")
	odirectDir := fs.String("odirect-dir", ".", "directory for temporary O_DIRECT mincore probe file")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference doctor [flags]\n\n")
		_, _ = fmt.Fprintf(errOut, "Inspect OS, BIOS, firmware, io_uring, THP, ReBAR, and side-effect health.\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "HSA init failed: %v\n", err)
		return 1
	}
	defer ctx.Close()

	rep := envcheck.Inspect(envcheck.InspectOptions{HSAInfo: &ctx.Info})
	fp := envcheck.CollectFingerprint(ctx.Info.DRMCardSysfsDir, ctx.Info.GPUName, ctx.Info.HSASoPath)
	verStatus, verDiffs, verStamp := envcheck.CheckVerifiedEnv("verifylogs/last_verified_env.json", fp)
	probes := []envcheck.ProbeResult{
		envcheck.ProbeMadviseEffects(),
		envcheck.ProbeODirectNoPageCache(*odirectDir),
	}

	rebarRes, rebarErr := ctx.ProbeReBARAccess()
	var rebarPtr *hsa.ReBARProbeResult
	if rebarErr != nil {
		probes = append(probes, envcheck.ProbeResult{
			Name:   "rebar_access",
			Passed: false,
			Detail: rebarErr.Error(),
		})
	} else {
		rebarPtr = &rebarRes
		probes = append(probes, envcheck.ProbeResult{
			Name:   "rebar_access",
			Passed: rebarRes.Passed,
			Detail: rebarRes.Detail,
		})
	}

	postRep := isa.RunGPUPOST(ctx, isa.GPUPOSTOptions{Full: true})

	allProbesOK := true
	for _, p := range probes {
		if !p.Passed && !p.Skipped {
			allProbesOK = false
		}
	}
	ok := !rep.HasErrors() && allProbesOK && postRep.Passed
	if *strict && rep.Degraded() {
		ok = false
	}

	out := doctorOutput{
		Env:            rep,
		Fingerprint:    fp,
		VerifiedStatus: verStatus,
		VerifiedDiffs:  verDiffs,
		Probes:         probes,
		ReBAR:          rebarPtr,
		GPUPost:        &postRep,
		OK:             ok,
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(out)
	} else {
		printDoctorSummary(out, verStamp)
	}
	if !ok {
		return 1
	}
	return 0
}

func printDoctorSummary(out doctorOutput, verStamp envcheck.VerifiedEnvStamp) {
	for _, line := range out.Env.SummaryLines() {
		fmt.Println(line)
	}
	switch out.VerifiedStatus {
	case "STALE":
		fmt.Printf("[envfp] STALE | changes: %s (last verified: %s, commit=%s; recommend: go run ./tools/verify gate --env-check)\n",
			envcheck.FormatDiffs(out.VerifiedDiffs), verStamp.VerifiedAt, verStamp.GitCommit)
	case "MATCH":
		fmt.Printf("[envfp] MATCH | last verified: %s (mode=%s, commit=%s)\n",
			verStamp.VerifiedAt, verStamp.Mode, verStamp.GitCommit)
	default:
		fmt.Printf("[envfp] NO_BASELINE | run `go run ./tools/verify gate --env-check` to record baseline\n")
	}
	for _, p := range out.Probes {
		st := "PASS"
		if p.Skipped {
			st = "SKIP"
		} else if !p.Passed {
			st = "FAIL"
		}
		fmt.Printf("[doctor] %-22s %s | %s\n", p.Name, st, p.Detail)
	}
	if out.GPUPost != nil {
		for _, line := range out.GPUPost.SummaryLines() {
			fmt.Println(line)
		}
	}
	if out.OK {
		fmt.Println("DOCTOR PASS")
	} else {
		fmt.Println("DOCTOR FAIL")
	}
}
