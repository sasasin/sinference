package modelpath

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/sasasin/sinference-core/hfcache"
)

const (
	// RepoID is the canonical Hugging Face repository for Qwen3.8-Flash-Next GGUF artifacts.
	RepoID = "unsloth/Qwen3.8-Flash-Next-GGUF"
	// RepoCacheDir is the Hugging Face hub cache folder name for RepoID.
	RepoCacheDir = "models--unsloth--Qwen3.8-Flash-Next-GGUF"

	// Canonical repository-relative paths.
	RelShard1  = "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
	RelShard2  = "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	RelMMProj  = "mmproj-BF16.gguf"
	RelMTPBF16 = "MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf"
	RelESP     = "Qwen3.8-Flash-Next-experimental-speed-projection.gguf"

	// DefaultMTPType is the default quantized MTP expert type.
	DefaultMTPType = "iq4_nl"
)

// PLEQuants lists supported PLE (Engram) quantization formats in auto-selection priority order.
var PLEQuants = []string{"IQ4_NL", "Q8_0", "BF16"}

// MTPTypes lists supported quantized MTP expert types in auto-selection priority order.
var MTPTypes = []string{"iq4_nl", "q2_0", "q8_0"}

// VariantEntry records a discovered quantization variant and its resolved path.
type VariantEntry struct {
	Name string `json:"name"`
	Path string `json:"path"`
}

// Inventory summarizes model artifact discovery for diagnostics (`sinference-qwen38fn-r9700 doctor`).
type Inventory struct {
	ModelDir            string         `json:"model_dir,omitempty"`
	Shard1              string         `json:"shard1,omitempty"`
	Shard2              string         `json:"shard2,omitempty"`
	MMProj              string         `json:"mmproj,omitempty"`
	PLE                 string         `json:"ple,omitempty"`
	PLEQuant            string         `json:"ple_quant,omitempty"`
	PLEVariants         []VariantEntry `json:"ple_variants,omitempty"`
	MTPBF16             string         `json:"mtp_bf16,omitempty"`
	MTP                 string         `json:"mtp,omitempty"`
	MTPType             string         `json:"mtp_type,omitempty"`
	MTPVariants         []VariantEntry `json:"mtp_variants,omitempty"`
	MTPAutoConvertReady bool           `json:"mtp_auto_convert_ready"`
	MissingDownloads    []string       `json:"missing_downloads,omitempty"`
}

// NormalizePLEQuant converts a PLE quantization name (case-insensitive) to canonical uppercase form.
func NormalizePLEQuant(s string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "iq4_nl":
		return "IQ4_NL", true
	case "q8_0":
		return "Q8_0", true
	case "bf16":
		return "BF16", true
	default:
		return "", false
	}
}

// RelPLE returns the repository-relative path for a supported PLE quantization format.
func RelPLE(quant string) (string, error) {
	canon, ok := NormalizePLEQuant(quant)
	if !ok {
		return "", fmt.Errorf("unsupported PLE quant %q (want one of: %s)", quant, strings.Join(PLEQuants, ", "))
	}
	return "engram/Qwen3.8-Flash-Next-engram-" + canon + ".gguf_file", nil
}

// NormalizeMTPType converts an MTP expert quantization name (case-insensitive) to canonical lowercase form.
func NormalizeMTPType(s string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "iq4_nl":
		return "iq4_nl", true
	case "q2_0":
		return "q2_0", true
	case "q8_0":
		return "q8_0", true
	default:
		return "", false
	}
}

// MTPFilename returns the canonical converted MTP GGUF filename for expertType.
func MTPFilename(expertType string) (string, error) {
	norm, ok := NormalizeMTPType(expertType)
	if !ok {
		return "", fmt.Errorf("unsupported MTP expert type %q (want one of: %s)", expertType, strings.Join(MTPTypes, ", "))
	}
	return "mtp-" + norm + ".gguf", nil
}

// MTPFilenameForSplit returns the canonical converted MTP filename for gate_up/down types.
func MTPFilenameForSplit(gateUp, down string) string {
	gu := strings.ToLower(strings.TrimSpace(gateUp))
	dn := strings.ToLower(strings.TrimSpace(down))
	if gu == dn {
		return "mtp-" + gu + ".gguf"
	}
	return "mtp-" + gu + "-" + dn + ".gguf"
}

// EffectiveModelDir returns flagDir if non-empty, otherwise SINFERENCE_MODELS_DIR.
// No implicit ./models fallback is performed.
func EffectiveModelDir(flagDir string) string {
	if d := strings.TrimSpace(flagDir); d != "" {
		return d
	}
	return strings.TrimSpace(os.Getenv("SINFERENCE_MODELS_DIR"))
}

// HFCacheHubDirs returns candidate Hugging Face hub cache directories in search order.
func HFCacheHubDirs() []string { return hfcache.HFCacheHubDirs() }

// MTPCacheDir returns the default directory for converted quantized MTP GGUFs ($XDG_CACHE_HOME/sinference/mtp).
func MTPCacheDir() (string, error) {
	dir, err := hfcache.CacheDir("sinference")
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "mtp"), nil
}

// DefaultMTPOutputPath returns the default output path for a converted MTP GGUF.
func DefaultMTPOutputPath(gateUp, down string) (string, error) {
	dir, err := MTPCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, MTPFilenameForSplit(gateUp, down)), nil
}

// DataDir returns the default directory for user-generated optional files ($XDG_DATA_HOME/sinference).
func DataDir() string { return hfcache.DataDir("sinference") }

// DownloadHint formats a copy-pasteable `uvx hf download` command for relPaths.
func DownloadHint(relPaths []string) string { return hfcache.DownloadHint(RepoID, relPaths) }

func fileExists(path string) bool { return hfcache.FileExists(path) }

func findInHFCache(relPath string, hubDirs []string) (string, bool) {
	return hfcache.FindInHFCache(RepoCacheDir, relPath, hubDirs)
}

// ResolveRepoFile locates a repository-relative file using EffectiveModelDir(modelDir),
// falling back to the Hugging Face hub cache when no model directory is specified.
func ResolveRepoFile(modelDir, relPath string) (string, error) {
	return hfcache.ResolveRepoFile(EffectiveModelDir(modelDir), RepoID, relPath)
}

// ResolveExplicitOrRepo validates an explicit file path when provided, or calls ResolveRepoFile.
func ResolveExplicitOrRepo(flagName, explicit, modelDir, relPath string) (string, error) {
	return hfcache.ResolveExplicitOrRepo(flagName, explicit, EffectiveModelDir(modelDir), RepoID, relPath)
}

// ResolveShard1 resolves shard 1 GGUF path.
func ResolveShard1(modelDir, explicit string) (string, error) {
	return ResolveExplicitOrRepo("-shard1", explicit, modelDir, RelShard1)
}

// ResolveShard2 resolves shard 2 GGUF path.
func ResolveShard2(modelDir, explicit string) (string, error) {
	return ResolveExplicitOrRepo("-shard2", explicit, modelDir, RelShard2)
}

// ResolveMMProj resolves the Vision mmproj-BF16.gguf path.
func ResolveMMProj(modelDir, explicit string) (string, error) {
	return ResolveExplicitOrRepo("-mmproj", explicit, modelDir, RelMMProj)
}

// ResolveMTPBF16 resolves the Unsloth shared-BF16 MTP GGUF path.
func ResolveMTPBF16(modelDir, explicit string) (string, error) {
	return ResolveExplicitOrRepo("-in", explicit, modelDir, RelMTPBF16)
}

func inferPLEQuant(path string) string {
	upper := strings.ToUpper(filepath.Base(path))
	for _, q := range PLEQuants {
		if strings.Contains(upper, q) {
			return q
		}
	}
	return ""
}

func inferMTPType(path string) string {
	lower := strings.ToLower(filepath.Base(path))
	for _, t := range MTPTypes {
		if strings.Contains(lower, t) {
			return t
		}
	}
	return ""
}

func resolveExplicitPLE(modelDir, p string) (path string, quant string, err error) {
	if st, statErr := os.Stat(p); statErr == nil {
		if st.IsDir() {
			return "", "", fmt.Errorf("-ple: %q is a directory, expected a file", p)
		}
		return p, inferPLEQuant(p), nil
	}
	q, ok := NormalizePLEQuant(p)
	if !ok {
		return "", "", fmt.Errorf("-ple: %q not accessible: file not found", p)
	}
	rel, _ := RelPLE(q)
	resolved, rErr := ResolveRepoFile(modelDir, rel)
	if rErr != nil {
		return "", "", rErr
	}
	return resolved, q, nil
}

// ResolvePLE locates a PLE (Engram) GGUF file.
// explicit may be empty (auto-select IQ4_NL > Q8_0 > BF16), a file path, or a quant shorthand.
func ResolvePLE(modelDir, explicit string) (path string, quant string, err error) {
	if p := strings.TrimSpace(explicit); p != "" {
		return resolveExplicitPLE(modelDir, p)
	}

	dir := EffectiveModelDir(modelDir)
	for _, q := range PLEQuants {
		rel, _ := RelPLE(q)
		if dir != "" {
			cand := filepath.Join(dir, filepath.FromSlash(rel))
			if fileExists(cand) {
				return cand, q, nil
			}
			continue
		}
		if cand, ok := findInHFCache(rel, HFCacheHubDirs()); ok {
			return cand, q, nil
		}
	}
	defaultRel, _ := RelPLE("IQ4_NL")
	if dir != "" {
		return "", "", fmt.Errorf("PLE model not found in %s (expected one of: IQ4_NL, Q8_0, BF16 under engram/)", dir)
	}
	return "", "", fmt.Errorf("PLE model not found; download with: %s", DownloadHint([]string{defaultRel}))
}

func findConvertedMTP(modelDir, expertType string) (string, bool) {
	fname, err := MTPFilename(expertType)
	if err != nil {
		return "", false
	}
	if dir := EffectiveModelDir(modelDir); dir != "" {
		cand := filepath.Join(dir, fname)
		if fileExists(cand) {
			return cand, true
		}
	}
	if cacheDir, err := MTPCacheDir(); err == nil {
		cand := filepath.Join(cacheDir, fname)
		if fileExists(cand) {
			return cand, true
		}
	}
	return "", false
}

func resolveExplicitMTP(modelDir, p string) (path string, mtpType string, needsConvert bool, err error) {
	if st, statErr := os.Stat(p); statErr == nil {
		if st.IsDir() {
			return "", "", false, fmt.Errorf("-mtp: %q is a directory, expected a file", p)
		}
		return p, inferMTPType(p), false, nil
	}
	t, ok := NormalizeMTPType(p)
	if !ok {
		return "", "", false, fmt.Errorf("-mtp: %q not accessible: file not found", p)
	}
	if cand, found := findConvertedMTP(modelDir, t); found {
		return cand, t, false, nil
	}
	return "", t, true, nil
}

// ResolveMTP locates a quantized MTP GGUF file.
// explicit may be empty (auto-select iq4_nl > q2_0 > q8_0), a file path, or a type shorthand.
// When explicit is empty or a valid shorthand and no converted file exists yet, needsConvert is true.
func ResolveMTP(modelDir, explicit string) (path string, mtpType string, needsConvert bool, err error) {
	if p := strings.TrimSpace(explicit); p != "" {
		return resolveExplicitMTP(modelDir, p)
	}
	for _, t := range MTPTypes {
		if cand, found := findConvertedMTP(modelDir, t); found {
			return cand, t, false, nil
		}
	}
	return "", DefaultMTPType, true, nil
}

// Inspect gathers the current resolution status of all core model files for diagnostics.
func Inspect(modelDir string) Inventory {
	inv := Inventory{ModelDir: EffectiveModelDir(modelDir)}
	if p, err := ResolveShard1(modelDir, ""); err == nil {
		inv.Shard1 = p
	} else {
		inv.MissingDownloads = append(inv.MissingDownloads, RelShard1)
	}
	if p, err := ResolveShard2(modelDir, ""); err == nil {
		inv.Shard2 = p
	} else {
		inv.MissingDownloads = append(inv.MissingDownloads, RelShard2)
	}
	if p, err := ResolveMMProj(modelDir, ""); err == nil {
		inv.MMProj = p
	} else {
		inv.MissingDownloads = append(inv.MissingDownloads, RelMMProj)
	}
	inspectPLE(&inv, modelDir)
	inspectMTP(&inv, modelDir)
	return inv
}

func inspectPLE(inv *Inventory, modelDir string) {
	for _, q := range PLEQuants {
		rel, _ := RelPLE(q)
		if p, err := ResolveRepoFile(modelDir, rel); err == nil {
			inv.PLEVariants = append(inv.PLEVariants, VariantEntry{Name: q, Path: p})
		}
	}
	if p, q, err := ResolvePLE(modelDir, ""); err == nil {
		inv.PLE = p
		inv.PLEQuant = q
	} else {
		defaultRel, _ := RelPLE("IQ4_NL")
		inv.MissingDownloads = append(inv.MissingDownloads, defaultRel)
	}
}

func inspectMTP(inv *Inventory, modelDir string) {
	if p, err := ResolveMTPBF16(modelDir, ""); err == nil {
		inv.MTPBF16 = p
	}
	for _, t := range MTPTypes {
		if p, ok := findConvertedMTP(modelDir, t); ok {
			inv.MTPVariants = append(inv.MTPVariants, VariantEntry{Name: t, Path: p})
		}
	}
	if p, t, needsConvert, err := ResolveMTP(modelDir, ""); err == nil {
		inv.MTP = p
		inv.MTPType = t
		if needsConvert {
			if inv.MTPBF16 != "" {
				inv.MTPAutoConvertReady = true
			} else {
				inv.MissingDownloads = append(inv.MissingDownloads, RelMTPBF16)
			}
		}
	}
}
