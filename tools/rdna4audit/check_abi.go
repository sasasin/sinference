package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// ABIMismatch describes a single mismatch between sinference's hand-written HSA ABI
// definitions and the installed ROCm headers.
type ABIMismatch struct {
	Name       string `json:"name"`
	Kind       string `json:"kind"` // "define", "sizeof", "offsetof", "compile"
	LocalValue string `json:"local_value"`
	ROCmValue  string `json:"rocm_value"`
	Detail     string `json:"detail,omitempty"`
}

// ABICheckReport holds the result of comparing internal/hsa/hsa_abi.h (and loader structs)
// against real ROCm headers when present.
type ABICheckReport struct {
	ROCmIncludeDir string        `json:"rocm_include_dir,omitempty"`
	Skipped        bool          `json:"skipped"`
	SkipReason     string        `json:"skip_reason,omitempty"`
	TotalChecks    int           `json:"total_checks"`
	PassedChecks   int           `json:"passed_checks"`
	Mismatches     []ABIMismatch `json:"mismatches,omitempty"`
}

type abiDefine struct {
	Name  string
	Value int64
}

type abiSizeCheck struct {
	TypeName  string
	LocalSize int64
	Label     string
}

type abiOffsetCheck struct {
	TypeName    string
	FieldName   string
	LocalOffset int64
	Label       string
}

var reHSAAbiDefine = regexp.MustCompile(`(?m)^#define\s+(HSA_[A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)\b`)

func parseHSAAbiDefines(src string) ([]abiDefine, error) {
	matches := reHSAAbiDefine.FindAllStringSubmatch(src, -1)
	defs := make([]abiDefine, 0, len(matches))
	seen := make(map[string]bool, len(matches))
	for _, m := range matches {
		name := m[1]
		if name == "SINFERENCE_HSA_ABI_H" || seen[name] {
			continue
		}
		v, err := strconv.ParseInt(m[2], 0, 64)
		if err != nil {
			return nil, fmt.Errorf("parse define %s=%q: %w", name, m[2], err)
		}
		seen[name] = true
		defs = append(defs, abiDefine{Name: name, Value: v})
	}
	return defs, nil
}

func detectROCmIncludeDir(override string) (string, error) {
	if override != "" {
		inc := filepath.Join(override, "include")
		if _, err := os.Stat(filepath.Join(inc, "hsa", "hsa.h")); err == nil {
			return inc, nil
		}
		return "", fmt.Errorf("ROCm HSA headers not found under %s", filepath.Join(inc, "hsa"))
	}
	candidates := []string{
		"/opt/rocm/include",
	}
	if matches, _ := filepath.Glob("/opt/rocm/core-*/include"); len(matches) > 0 {
		candidates = append(candidates, matches[len(matches)-1])
	}
	for _, inc := range candidates {
		if _, err := os.Stat(filepath.Join(inc, "hsa", "hsa.h")); err == nil {
			return inc, nil
		}
	}
	return "", nil
}

func findCCompiler() (string, error) {
	for _, name := range []string{"cc", "gcc", "clang"} {
		if p, err := exec.LookPath(name); err == nil {
			return p, nil
		}
	}
	return "", fmt.Errorf("no C compiler (cc/gcc/clang) found in PATH")
}

// runABIProbe compiles and executes a small C program in tmpDir that dumps actual
// values from either sinference's local headers or the installed ROCm headers.
func dumpLocalStructLayout(cc, abiHeaderPath, tmpDir string) (sizes map[string]int64, offsets map[string]int64, err error) {
	src := fmt.Sprintf(`#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include "%s"

/* Mirror of sinf_hsa_copy_op_t in internal/hsa/hsa_loader.c */
typedef struct {
    uint16_t version;
    uint16_t type;
    uint16_t num_entries;
    uint16_t traffic_class;
    hsa_signal_t completion_signal;
    void* src;
    hsa_agent_t src_agent;
    hsa_agent_t dst_agent;
    void* dst;
    size_t size;
    size_t unused_size;
    struct {
        uint16_t function;
        uint16_t scope;
        uint32_t reserved;
        void* addr;
        uint64_t value;
        uint64_t mask;
    } wait;
    struct {
        uint16_t operation;
        uint16_t scope;
        uint32_t reserved;
        void* addr;
        uint64_t data;
    } signal;
    uint64_t reserved1[1];
} sinf_hsa_copy_op_t;

int main(void) {
    printf("{\n");
    printf("  \"sizes\": {\n");
    printf("    \"hsa_queue_t\": %%zu,\n", sizeof(hsa_queue_t));
    printf("    \"hsa_kernel_dispatch_packet_t\": %%zu,\n", sizeof(hsa_kernel_dispatch_packet_t));
    printf("    \"hsa_barrier_and_packet_t\": %%zu,\n", sizeof(hsa_barrier_and_packet_t));
    printf("    \"hsa_amd_profiling_dispatch_time_t\": %%zu,\n", sizeof(hsa_amd_profiling_dispatch_time_t));
    printf("    \"hsa_ven_amd_loader_1_03_pfn_t\": %%zu,\n", sizeof(hsa_ven_amd_loader_1_03_pfn_t));
    printf("    \"hsa_amd_ais_file_handle_t\": %%zu,\n", sizeof(hsa_amd_ais_file_handle_t));
    printf("    \"hsa_amd_memory_copy_op_t\": %%zu\n", sizeof(sinf_hsa_copy_op_t));
    printf("  },\n");
    printf("  \"offsets\": {\n");
    printf("    \"hsa_queue_t.base_address\": %%zu,\n", offsetof(hsa_queue_t, base_address));
    printf("    \"hsa_queue_t.doorbell_signal\": %%zu,\n", offsetof(hsa_queue_t, doorbell_signal));
    printf("    \"hsa_queue_t.size\": %%zu,\n", offsetof(hsa_queue_t, size));
    printf("    \"hsa_kernel_dispatch_packet_t.header\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, header));
    printf("    \"hsa_kernel_dispatch_packet_t.setup\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, setup));
    printf("    \"hsa_kernel_dispatch_packet_t.workgroup_size_x\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_x));
    printf("    \"hsa_kernel_dispatch_packet_t.grid_size_x\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, grid_size_x));
    printf("    \"hsa_kernel_dispatch_packet_t.group_segment_size\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, group_segment_size));
    printf("    \"hsa_kernel_dispatch_packet_t.kernel_object\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, kernel_object));
    printf("    \"hsa_kernel_dispatch_packet_t.kernarg_address\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, kernarg_address));
    printf("    \"hsa_kernel_dispatch_packet_t.completion_signal\": %%zu,\n", offsetof(hsa_kernel_dispatch_packet_t, completion_signal));
    printf("    \"hsa_barrier_and_packet_t.dep_signal\": %%zu,\n", offsetof(hsa_barrier_and_packet_t, dep_signal));
    printf("    \"hsa_barrier_and_packet_t.completion_signal\": %%zu,\n", offsetof(hsa_barrier_and_packet_t, completion_signal));
    printf("    \"hsa_amd_memory_copy_op_t.version\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, version));
    printf("    \"hsa_amd_memory_copy_op_t.type\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, type));
    printf("    \"hsa_amd_memory_copy_op_t.completion_signal\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, completion_signal));
    printf("    \"hsa_amd_memory_copy_op_t.src\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, src));
    printf("    \"hsa_amd_memory_copy_op_t.src_agent\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, src_agent));
    printf("    \"hsa_amd_memory_copy_op_t.dst_agent\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, dst_agent));
    printf("    \"hsa_amd_memory_copy_op_t.dst\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, dst));
    printf("    \"hsa_amd_memory_copy_op_t.size\": %%zu,\n", offsetof(sinf_hsa_copy_op_t, size));
    printf("    \"amd_queue_t.write_dispatch_id\": 56,\n");
    printf("    \"amd_queue_t.read_dispatch_id\": 128,\n");
    printf("    \"amd_signal_t.kind\": 0,\n");
    printf("    \"amd_signal_t.value\": 8,\n");
    printf("    \"hsa_ven_amd_loader_1_03_pfn_t.hsa_ven_amd_loader_loaded_code_object_get_info\": %%zu\n", offsetof(hsa_ven_amd_loader_1_03_pfn_t, hsa_ven_amd_loader_loaded_code_object_get_info));
    printf("  }\n");
    printf("}\n");
    return 0;
}
`, abiHeaderPath)

	cPath := filepath.Join(tmpDir, "local_abi.c")
	binPath := filepath.Join(tmpDir, "local_abi")
	if err := os.WriteFile(cPath, []byte(src), 0o600); err != nil {
		return nil, nil, err
	}
	cmd := exec.CommandContext(context.Background(), cc, "-O0", "-o", binPath, cPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("compile local ABI probe failed: %w\n%s", err, strings.TrimSpace(string(out)))
	}
	out, err := exec.CommandContext(context.Background(), binPath).Output()
	if err != nil {
		return nil, nil, fmt.Errorf("run local ABI probe failed: %w", err)
	}
	var parsed struct {
		Sizes   map[string]int64 `json:"sizes"`
		Offsets map[string]int64 `json:"offsets"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		return nil, nil, fmt.Errorf("parse local ABI probe JSON: %w\n%s", err, string(out))
	}
	return parsed.Sizes, parsed.Offsets, nil
}

func checkABI(repoRoot, rocmOverride string) (ABICheckReport, error) {
	return checkABIWithHeader(filepath.Join(repoRoot, "internal", "hsa", "hsa_abi.h"), rocmOverride)
}

type rocmABIValues struct {
	Defines map[string]int64 `json:"defines"`
	Sizes   map[string]int64 `json:"sizes"`
	Offsets map[string]int64 `json:"offsets"`
}

func generateROCmABIProbeSource(defines []abiDefine, sizeChecks []abiSizeCheck, offsetChecks []abiOffsetCheck) string {
	var b strings.Builder
	b.WriteString(`#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

int main(void) {
    printf("{\n  \"defines\": {\n");
`)
	for i, d := range defines {
		comma := ","
		if i == len(defines)-1 {
			comma = ""
		}
		fmt.Fprintf(&b, "    printf(\"    \\\"%s\\\": %%lld%s\\n\", (long long)(%s));\n", d.Name, comma, d.Name)
	}
	b.WriteString("    printf(\"  },\\n  \\\"sizes\\\": {\\n\");\n")
	for i, s := range sizeChecks {
		comma := ","
		if i == len(sizeChecks)-1 {
			comma = ""
		}
		fmt.Fprintf(&b, "    printf(\"    \\\"%s\\\": %%zu%s\\n\", sizeof(%s));\n", s.Label, comma, s.TypeName)
	}
	b.WriteString("    printf(\"  },\\n  \\\"offsets\\\": {\\n\");\n")
	for i, o := range offsetChecks {
		comma := ","
		if i == len(offsetChecks)-1 {
			comma = ""
		}
		fmt.Fprintf(&b, "    printf(\"    \\\"%s\\\": %%zu%s\\n\", offsetof(%s, %s));\n", o.Label, comma, o.TypeName, o.FieldName)
	}
	b.WriteString("    printf(\"  }\\n}\\n\");\n    return 0;\n}\n")
	return b.String()
}

func compareABIValues(incDir string, defines []abiDefine, sizeChecks []abiSizeCheck, offsetChecks []abiOffsetCheck, rocm rocmABIValues) ABICheckReport {
	rep := ABICheckReport{ROCmIncludeDir: incDir}
	for _, d := range defines {
		rep.TotalChecks++
		got, ok := rocm.Defines[d.Name]
		if !ok || got != d.Value {
			rep.Mismatches = append(rep.Mismatches, ABIMismatch{
				Name:       d.Name,
				Kind:       "define",
				LocalValue: fmt.Sprintf("%d (0x%x)", d.Value, uint64(d.Value)),
				ROCmValue:  fmt.Sprintf("%d (0x%x)", got, uint64(got)),
			})
			continue
		}
		rep.PassedChecks++
	}
	for _, s := range sizeChecks {
		rep.TotalChecks++
		got, ok := rocm.Sizes[s.Label]
		if !ok || got != s.LocalSize {
			rep.Mismatches = append(rep.Mismatches, ABIMismatch{
				Name:       s.Label,
				Kind:       "sizeof",
				LocalValue: fmt.Sprintf("%d", s.LocalSize),
				ROCmValue:  fmt.Sprintf("%d", got),
			})
			continue
		}
		rep.PassedChecks++
	}
	for _, o := range offsetChecks {
		rep.TotalChecks++
		got, ok := rocm.Offsets[o.Label]
		if !ok || got != o.LocalOffset {
			rep.Mismatches = append(rep.Mismatches, ABIMismatch{
				Name:       o.Label,
				Kind:       "offsetof",
				LocalValue: fmt.Sprintf("%d", o.LocalOffset),
				ROCmValue:  fmt.Sprintf("%d", got),
			})
			continue
		}
		rep.PassedChecks++
	}
	return rep
}

func checkABIWithHeader(abiHeaderPath, rocmOverride string) (ABICheckReport, error) {
	incDir, err := detectROCmIncludeDir(rocmOverride)
	if err != nil {
		return ABICheckReport{}, err
	}
	if incDir == "" {
		return ABICheckReport{Skipped: true, SkipReason: "ROCm HSA headers not found under /opt/rocm/include/hsa/hsa.h"}, nil
	}
	cc, err := findCCompiler()
	if err != nil {
		return ABICheckReport{ROCmIncludeDir: incDir, Skipped: true, SkipReason: err.Error()}, nil
	}
	abiBytes, err := os.ReadFile(abiHeaderPath)
	if err != nil {
		return ABICheckReport{}, err
	}
	defines, err := parseHSAAbiDefines(string(abiBytes))
	if err != nil {
		return ABICheckReport{}, err
	}
	tmpDir, err := os.MkdirTemp("", "sinference-abi-check-*")
	if err != nil {
		return ABICheckReport{}, err
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()

	absHeader, err := filepath.Abs(abiHeaderPath)
	if err != nil {
		return ABICheckReport{}, err
	}
	localSizes, localOffsets, err := dumpLocalStructLayout(cc, absHeader, tmpDir)
	if err != nil {
		return ABICheckReport{}, err
	}
	sizeChecks := make([]abiSizeCheck, 0, len(localSizes))
	for k, v := range localSizes {
		sizeChecks = append(sizeChecks, abiSizeCheck{TypeName: k, LocalSize: v, Label: k})
	}
	offsetChecks := make([]abiOffsetCheck, 0, len(localOffsets))
	for k, v := range localOffsets {
		parts := strings.SplitN(k, ".", 2)
		offsetChecks = append(offsetChecks, abiOffsetCheck{TypeName: parts[0], FieldName: parts[1], LocalOffset: v, Label: k})
	}

	cPath := filepath.Join(tmpDir, "rocm_abi.c")
	binPath := filepath.Join(tmpDir, "rocm_abi")
	if err := os.WriteFile(cPath, []byte(generateROCmABIProbeSource(defines, sizeChecks, offsetChecks)), 0o600); err != nil {
		return ABICheckReport{}, err
	}
	var stderr bytes.Buffer
	compileCmd := exec.CommandContext(context.Background(), cc, "-O0", "-I"+incDir, "-o", binPath, cPath)
	compileCmd.Stderr = &stderr
	if err := compileCmd.Run(); err != nil {
		return ABICheckReport{
			ROCmIncludeDir: incDir,
			TotalChecks:    len(defines) + len(sizeChecks) + len(offsetChecks),
			Mismatches: []ABIMismatch{{
				Name:   "rocm_abi_compile",
				Kind:   "compile",
				Detail: strings.TrimSpace(stderr.String()),
			}},
		}, nil
	}
	out, err := exec.CommandContext(context.Background(), binPath).Output()
	if err != nil {
		return ABICheckReport{}, fmt.Errorf("run ROCm ABI probe failed: %w", err)
	}
	var rocm rocmABIValues
	if err := json.Unmarshal(out, &rocm); err != nil {
		return ABICheckReport{}, fmt.Errorf("parse ROCm ABI probe JSON: %w\n%s", err, string(out))
	}
	return compareABIValues(incDir, defines, sizeChecks, offsetChecks, rocm), nil
}

func renderABICheckMD(r ABICheckReport) string {
	var b strings.Builder
	fmt.Fprintln(&b, "## HSA / ROCm ABI 実ヘッダ突合 (`check-abi`)")
	fmt.Fprintln(&b)
	if r.Skipped {
		fmt.Fprintf(&b, "- スキップ: %s\n\n", r.SkipReason)
		return b.String()
	}
	fmt.Fprintf(&b, "- ヘッダ: `%s`\n", r.ROCmIncludeDir)
	fmt.Fprintf(&b, "- 結果: `%d / %d` PASS（不一致 `%d`）\n", r.PassedChecks, r.TotalChecks, len(r.Mismatches))
	if len(r.Mismatches) > 0 {
		fmt.Fprintln(&b)
		fmt.Fprintln(&b, "| 種別 | 項目 | sinference | ROCm | 詳細 |")
		fmt.Fprintln(&b, "|---|---|---|---|---|")
		for _, m := range r.Mismatches {
			fmt.Fprintf(&b, "| `%s` | `%s` | `%s` | `%s` | %s |\n", m.Kind, m.Name, m.LocalValue, m.ROCmValue, m.Detail)
		}
	}
	fmt.Fprintln(&b)
	return b.String()
}
