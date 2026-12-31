package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/sasasin/sinference/internal/envcheck"
)

// Snapshot is saved as snapshot.json under verifylogs/rdna4audit/<run>/.
type Snapshot struct {
	GeneratedAt string               `json:"generated_at"`
	GitCommit   string               `json:"git_commit"`
	GitBranch   string               `json:"git_branch"`
	GitDirty    bool                 `json:"git_dirty"`
	ROCmVersion string               `json:"rocm_version"`
	Env         envcheck.Fingerprint `json:"env"`
	Unused      UnusedReport         `json:"unused"`
	ROCm        ROCmDiffReport       `json:"rocm"`
	ABI         ABICheckReport       `json:"abi"`
	Boundary    BoundaryReport       `json:"boundary"`
}

func gitInfo(repoRoot string) (commit, branch string, dirty bool) {
	run := func(args ...string) string {
		cmd := exec.CommandContext(context.Background(), "git", args...)
		cmd.Dir = repoRoot
		b, err := cmd.Output()
		if err != nil {
			return "unknown"
		}
		return strings.TrimSpace(string(b))
	}
	commit = run("rev-parse", "--short", "HEAD")
	branch = run("branch", "--show-current")
	if st := run("status", "--porcelain"); st != "" && st != "unknown" {
		dirty = true
	}
	return commit, branch, dirty
}

func buildSnapshot(repoRoot string, opts ROCmOptions) (Snapshot, error) {
	unused, err := scanUnused(repoRoot)
	if err != nil {
		return Snapshot{}, err
	}
	rocm, err := scanROCmDiff(repoRoot, opts)
	if err != nil {
		return Snapshot{}, err
	}
	abi, err := checkABI(repoRoot, opts.ROCmDir)
	if err != nil {
		return Snapshot{}, err
	}
	commit, branch, dirty := gitInfo(repoRoot)
	fp := envcheck.CollectFingerprint("", "", "")
	boundary, err := scanBoundary(repoRoot, BoundaryOptions{
		ROCmDir: opts.ROCmDir,
		Env:     &fp,
	})
	if err != nil {
		return Snapshot{}, err
	}
	return Snapshot{
		GeneratedAt: time.Now().Format(time.RFC3339),
		GitCommit:   commit,
		GitBranch:   branch,
		GitDirty:    dirty,
		ROCmVersion: rocm.ROCmVersion,
		Env:         fp,
		Unused:      unused,
		ROCm:        rocm,
		ABI:         abi,
		Boundary:    boundary,
	}, nil
}

func renderROCmDiffMD(r ROCmDiffReport, top int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "## ROCm 差分 (`gfx1201`, ROCm `%s`)\n\n", r.ROCmVersion)
	fmt.Fprintf(&b, "- ROCm: `%s`\n", r.ROCmDir)
	fmt.Fprintf(&b, "- 走査 `.hsaco`: `%d` 本（総命令数 `%d`, ユニーク `%d`, 実装済み照合語彙 `%d`）\n",
		len(r.HSACOs), r.TotalInsts, r.UniqueMnemonics, r.ImplementedCount)
	fmt.Fprintf(&b, "- HSA API: 使用中 `%d` / 総数 `%d`（未ロード `%d`）\n",
		r.HSAUsedCount, r.HSATotalCount, len(r.HSAUnusedSymbols))
	if r.NVDPath != "" {
		fmt.Fprintf(&b, "- PM4 (`%s`): 使用中 `%d` / 総数 `%d`（未使用 `%d`）\n",
			r.NVDPath, r.PM4UsedCount, r.PM4TotalCount, len(r.PM4UnusedPackets))
	} else {
		fmt.Fprintln(&b, "- PM4: `nvd.h` が見つからないためスキップ")
	}
	fmt.Fprintln(&b)

	limit := top
	if limit <= 0 || limit > len(r.UnmatchedMnemonics) {
		limit = len(r.UnmatchedMnemonics)
	}
	fmt.Fprintf(&b, "### 未照合ニーモニック上位 %d / %d\n\n", limit, len(r.UnmatchedMnemonics))
	if limit == 0 {
		fmt.Fprintln(&b, "なし。")
	} else {
		fmt.Fprintln(&b, "| 順位 | ニーモニック | 出現回数 |")
		fmt.Fprintln(&b, "|---:|---|---:|")
		for i := 0; i < limit; i++ {
			mc := r.UnmatchedMnemonics[i]
			fmt.Fprintf(&b, "| %d | `%s` | %d |\n", i+1, mc.Mnemonic, mc.Count)
		}
	}
	fmt.Fprintln(&b)
	return b.String()
}

func renderReportMD(s Snapshot, top int) string {
	var b strings.Builder
	fmt.Fprintln(&b, "# RDNA 4 (`gfx1201`) 棚卸しレポート")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- 生成日時: `%s`\n", s.GeneratedAt)
	fmt.Fprintf(&b, "- コミット: `%s`（branch: `%s`, dirty: `%v`）\n", s.GitCommit, s.GitBranch, s.GitDirty)
	fmt.Fprintf(&b, "- ROCm: `%s`\n", s.ROCmVersion)
	if s.Env.KernelRelease != "" || s.Env.Firmware.MEC != "" {
		fmt.Fprintf(&b, "- 環境: kernel=`%s`, go=`%s`, mec=`%s`, mes=`%s`, sdma=`%s`, smc=`%s`, ReBAR=`%v`, PCIe=`%s x%d`\n",
			s.Env.KernelRelease, s.Env.GoVersion, s.Env.Firmware.MEC, s.Env.Firmware.MES,
			s.Env.Firmware.SDMA, s.Env.Firmware.SMC, s.Env.ReBAREnabled, s.Env.PCIeLinkSpeed, s.Env.PCIeLinkWidth)
	}
	fmt.Fprintln(&b)

	fmt.Fprintln(&b, "## 1. 3 層デッドコード・棚卸し (`unused`)")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- 公開 `*Asm` メソッド総数: `%d`（本番 0 回: `%d` [待機登録: `%d`], 本番 1〜3 回: `%d`）\n",
		s.Unused.TotalMethods, s.Unused.ZeroProdCount, s.Unused.ParkedCount, s.Unused.LowProdCount)
	fmt.Fprintf(&b, "- `internal/isa` `*Spec`: 総数 `%d`（dead: `%d`, test-only: `%d`, diff-ref: `%d`）\n",
		s.Unused.TotalISASpecs, s.Unused.DeadISASpecCount, s.Unused.TestOnlyISASpecs, s.Unused.DiffRefISASpecs)
	fmt.Fprintf(&b, "- 未使用 `*hsa.Kernel` フィールド: `%d`\n", len(s.Unused.UnusedKernelFields))
	fmt.Fprintf(&b, "- 本番 `os.Getenv`: `%d` 箇所（ユニーク `%d` 種）\n\n", len(s.Unused.ProdEnvVars), s.Unused.UniqueProdEnvCount)
	fmt.Fprintln(&b, "| メソッド | 本番合計 | `isa/` | `ir/` | テスト | 状態 |")
	fmt.Fprintln(&b, "|---|---:|---:|---:|---:|---|")
	for _, m := range s.Unused.Methods {
		if m.ProdTotal > 3 {
			continue
		}
		st := ""
		if m.ProdTotal == 0 {
			if m.Parked {
				st = "parked"
			} else {
				st = "unclassified"
			}
		}
		fmt.Fprintf(&b, "| `%s` | %d | %d | %d | %d | %s |\n", m.Name, m.ProdTotal, m.ISAProdCalls, m.IRProdCalls, m.ISATestCalls, st)
	}
	fmt.Fprintln(&b)
	fmt.Fprint(&b, renderROCmDiffMD(s.ROCm, top))
	fmt.Fprint(&b, renderABICheckMD(s.ABI))
	if len(s.Boundary.Categories) > 0 {
		fmt.Fprint(&b, renderBoundaryMD(s.Boundary))
	}
	return b.String()
}

func sanitizeTag(s string) string {
	s = strings.ReplaceAll(s, "/", "_")
	s = strings.ReplaceAll(s, " ", "_")
	return s
}

func writeSnapshot(repoRoot string, snap Snapshot, outDirOverride string, top int) (string, error) {
	baseDir := filepath.Join(repoRoot, "verifylogs", "rdna4audit")
	dir := outDirOverride
	if dir == "" {
		name := fmt.Sprintf("%s_%s_rocm%s",
			time.Now().Format("20060102_150405"),
			sanitizeTag(snap.GitCommit),
			sanitizeTag(snap.ROCmVersion),
		)
		dir = filepath.Join(baseDir, name)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	jsonBytes, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "snapshot.json"), jsonBytes, 0o644); err != nil {
		return "", err
	}
	md := renderReportMD(snap, top)
	if err := os.WriteFile(filepath.Join(dir, "report.md"), []byte(md), 0o644); err != nil {
		return "", err
	}
	if outDirOverride == "" {
		latest := filepath.Join(baseDir, "latest")
		_ = os.Remove(latest)
		_ = os.Symlink(filepath.Base(dir), latest)
	}
	return dir, nil
}

func loadSnapshot(path string) (Snapshot, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return Snapshot{}, err
	}
	if fi.IsDir() {
		path = filepath.Join(path, "snapshot.json")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	if err := json.Unmarshal(b, &snap); err != nil {
		return Snapshot{}, err
	}
	return snap, nil
}

func diffStringSlices(base, target []string) (added, removed []string) {
	bSet := make(map[string]bool, len(base))
	tSet := make(map[string]bool, len(target))
	for _, s := range base {
		bSet[s] = true
	}
	for _, s := range target {
		tSet[s] = true
		if !bSet[s] {
			added = append(added, s)
		}
	}
	for _, s := range base {
		if !tSet[s] {
			removed = append(removed, s)
		}
	}
	sort.Strings(added)
	sort.Strings(removed)
	return added, removed
}

func diffSnapshots(base, target Snapshot) string {
	var b strings.Builder
	fmt.Fprintln(&b, "# RDNA 4 Audit Diff")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- Base: `%s` (ROCm `%s`, `%s`)\n", base.GitCommit, base.ROCmVersion, base.GeneratedAt)
	fmt.Fprintf(&b, "- Target: `%s` (ROCm `%s`, `%s`)\n", target.GitCommit, target.ROCmVersion, target.GeneratedAt)
	fmt.Fprintf(&b, "- `asm.go` ISA メソッド: `%d` → `%d`（本番 0 回: `%d` → `%d`）\n",
		base.Unused.TotalMethods, target.Unused.TotalMethods, base.Unused.ZeroProdCount, target.Unused.ZeroProdCount)
	fmt.Fprintf(&b, "- HSA 使用中 / 総数: `%d/%d` → `%d/%d`\n",
		base.ROCm.HSAUsedCount, base.ROCm.HSATotalCount, target.ROCm.HSAUsedCount, target.ROCm.HSATotalCount)
	fmt.Fprintf(&b, "- PM4 使用中 / 総数: `%d/%d` → `%d/%d`\n",
		base.ROCm.PM4UsedCount, base.ROCm.PM4TotalCount, target.ROCm.PM4UsedCount, target.ROCm.PM4TotalCount)
	fmt.Fprintf(&b, "- HSA ABI 突合: `%d/%d` (mismatches `%d`) → `%d/%d` (mismatches `%d`)\n",
		base.ABI.PassedChecks, base.ABI.TotalChecks, len(base.ABI.Mismatches),
		target.ABI.PassedChecks, target.ABI.TotalChecks, len(target.ABI.Mismatches))
	if base.Boundary.TotalUsed > 0 || target.Boundary.TotalUsed > 0 {
		fmt.Fprintf(&b, "- 外界接点カバレッジ: `%d/%d (%.1f%%, %s)` → `%d/%d (%.1f%%, %s)`\n",
			base.Boundary.TotalDefined, base.Boundary.TotalUsed, base.Boundary.TotalDefPct, base.Boundary.VerifiedStatus,
			target.Boundary.TotalDefined, target.Boundary.TotalUsed, target.Boundary.TotalDefPct, target.Boundary.VerifiedStatus)
	}
	envDiffs := envcheck.DiffFingerprints(base.Env, target.Env)
	fmt.Fprintf(&b, "- 環境フィンガープリント差分: `%s`\n", envcheck.FormatDiffs(envDiffs))
	fmt.Fprintln(&b)

	// Zero-prod asm.go diff
	var bZero, tZero []string
	for _, m := range base.Unused.Methods {
		if m.ProdTotal == 0 {
			bZero = append(bZero, m.Name)
		}
	}
	for _, m := range target.Unused.Methods {
		if m.ProdTotal == 0 {
			tZero = append(tZero, m.Name)
		}
	}
	zAdd, zRem := diffStringSlices(bZero, tZero)
	fmt.Fprintf(&b, "## 本番 0 回メソッド差分（追加 %d / 解消 %d）\n\n", len(zAdd), len(zRem))
	if len(zAdd) > 0 {
		fmt.Fprintf(&b, "- 新規に本番 0 回: `%s`\n", strings.Join(zAdd, "`, `"))
	}
	if len(zRem) > 0 {
		fmt.Fprintf(&b, "- 解消または削除: `%s`\n", strings.Join(zRem, "`, `"))
	}
	if len(zAdd) == 0 && len(zRem) == 0 {
		fmt.Fprintln(&b, "- 差分なし")
	}
	fmt.Fprintln(&b)

	// Unmatched AMD mnemonics diff
	bMn := make(map[string]int, len(base.ROCm.UnmatchedMnemonics))
	tMn := make(map[string]int, len(target.ROCm.UnmatchedMnemonics))
	for _, mc := range base.ROCm.UnmatchedMnemonics {
		bMn[mc.Mnemonic] = mc.Count
	}
	for _, mc := range target.ROCm.UnmatchedMnemonics {
		tMn[mc.Mnemonic] = mc.Count
	}
	var mnAdded, mnRemoved []MnemonicCount
	for mn, c := range tMn {
		if _, ok := bMn[mn]; !ok {
			mnAdded = append(mnAdded, MnemonicCount{Mnemonic: mn, Count: c})
		}
	}
	for mn, c := range bMn {
		if _, ok := tMn[mn]; !ok {
			mnRemoved = append(mnRemoved, MnemonicCount{Mnemonic: mn, Count: c})
		}
	}
	sort.Slice(mnAdded, func(i, j int) bool { return mnAdded[i].Count > mnAdded[j].Count })
	sort.Slice(mnRemoved, func(i, j int) bool { return mnRemoved[i].Count > mnRemoved[j].Count })
	fmt.Fprintf(&b, "## 未照合 AMD ニーモニック差分（追加 %d / 消滅 %d）\n\n", len(mnAdded), len(mnRemoved))
	if len(mnAdded) > 0 {
		fmt.Fprintln(&b, "| 区分 | ニーモニック | 出現回数 |")
		fmt.Fprintln(&b, "|---|---|---:|")
		for _, mc := range mnAdded {
			fmt.Fprintf(&b, "| 追加 | `%s` | %d |\n", mc.Mnemonic, mc.Count)
		}
	}
	if len(mnRemoved) > 0 {
		if len(mnAdded) == 0 {
			fmt.Fprintln(&b, "| 区分 | ニーモニック | 出現回数 |")
			fmt.Fprintln(&b, "|---|---|---:|")
		}
		for _, mc := range mnRemoved {
			fmt.Fprintf(&b, "| 消滅 | `%s` | %d |\n", mc.Mnemonic, mc.Count)
		}
	}
	if len(mnAdded) == 0 && len(mnRemoved) == 0 {
		fmt.Fprintln(&b, "- 差分なし")
	}
	fmt.Fprintln(&b)

	// HSA unused API diff
	hAdd, hRem := diffStringSlices(base.ROCm.HSAUnusedSymbols, target.ROCm.HSAUnusedSymbols)
	fmt.Fprintf(&b, "## 未ロード HSA API 差分（追加 %d / 解消 %d）\n\n", len(hAdd), len(hRem))
	if len(hAdd) > 0 {
		fmt.Fprintf(&b, "- 追加: `%s`\n", strings.Join(hAdd, "`, `"))
	}
	if len(hRem) > 0 {
		fmt.Fprintf(&b, "- 解消/削除: `%s`\n", strings.Join(hRem, "`, `"))
	}
	if len(hAdd) == 0 && len(hRem) == 0 {
		fmt.Fprintln(&b, "- 差分なし")
	}
	fmt.Fprintln(&b)

	// PM4 unused packet diff
	var bPM4, tPM4 []string
	for _, p := range base.ROCm.PM4UnusedPackets {
		bPM4 = append(bPM4, p.Name+"("+p.Opcode+")")
	}
	for _, p := range target.ROCm.PM4UnusedPackets {
		tPM4 = append(tPM4, p.Name+"("+p.Opcode+")")
	}
	pAdd, pRem := diffStringSlices(bPM4, tPM4)
	fmt.Fprintf(&b, "## 未使用 PM4 パケット差分（追加 %d / 解消 %d）\n\n", len(pAdd), len(pRem))
	if len(pAdd) > 0 {
		fmt.Fprintf(&b, "- 追加: `%s`\n", strings.Join(pAdd, "`, `"))
	}
	if len(pRem) > 0 {
		fmt.Fprintf(&b, "- 解消/削除: `%s`\n", strings.Join(pRem, "`, `"))
	}
	if len(pAdd) == 0 && len(pRem) == 0 {
		fmt.Fprintln(&b, "- 差分なし")
	}
	return b.String()
}
