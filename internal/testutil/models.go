package testutil

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/modelpath"
)

func fileExists(path string) bool {
	if path == "" {
		return false
	}
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

// ModelsDir returns SINFERENCE_MODELS_DIR when explicitly set, or empty string otherwise.
// No implicit ./models fallback is performed.
func ModelsDir() string {
	return modelpath.EffectiveModelDir("")
}

// ModelPath resolves rel under ModelsDir() if set, or from the Hugging Face cache otherwise.
func ModelPath(rel string) string {
	if dir := ModelsDir(); dir != "" {
		return filepath.Join(dir, filepath.FromSlash(rel))
	}
	p, err := modelpath.ResolveRepoFile("", rel)
	if err != nil {
		return ""
	}
	return p
}

func Shard1() string {
	p, err := modelpath.ResolveShard1("", "")
	if err != nil {
		return ""
	}
	return p
}

func Shard2() string {
	p, err := modelpath.ResolveShard2("", "")
	if err != nil {
		return ""
	}
	return p
}

// PLE returns SINFERENCE_TEST_PLE if set, otherwise resolves the highest-priority PLE
// (IQ4_NL > Q8_0 > BF16) from SINFERENCE_MODELS_DIR or the Hugging Face cache.
func PLE() string {
	if p := strings.TrimSpace(os.Getenv("SINFERENCE_TEST_PLE")); p != "" {
		return p
	}
	p, _, err := modelpath.ResolvePLE("", "")
	if err != nil {
		return ""
	}
	return p
}

// PLEForQuant returns the resolved path to engram/Qwen3.8-Flash-Next-engram-<quant>.gguf_file
// where quant is one of "IQ4_NL", "Q8_0", or "BF16".
func PLEForQuant(quant string) string {
	p, _, err := modelpath.ResolvePLE("", quant)
	if err != nil {
		return ""
	}
	return p
}

func MMProj() string {
	p, err := modelpath.ResolveMMProj("", "")
	if err != nil {
		return ""
	}
	return p
}

// MTP returns SINFERENCE_TEST_MTP if set, otherwise resolves a converted quantized MTP
// (iq4_nl > q2_0 > q8_0) from SINFERENCE_MODELS_DIR or $XDG_CACHE_HOME/sinference/mtp.
func MTP() string {
	if p := strings.TrimSpace(os.Getenv("SINFERENCE_TEST_MTP")); p != "" {
		return p
	}
	p, _, needConv, err := modelpath.ResolveMTP("", "")
	if err != nil || needConv {
		return ""
	}
	return p
}

func resolveOptionalDataFile(name string) string {
	if dir := ModelsDir(); dir != "" {
		cand := filepath.Join(dir, name)
		if fileExists(cand) {
			return cand
		}
	}
	if dataDir := modelpath.DataDir(); dataDir != "" {
		cand := filepath.Join(dataDir, name)
		if fileExists(cand) {
			return cand
		}
	}
	return ""
}

func DraftVocab() string {
	return resolveOptionalDataFile("draft_vocab_ja_en_code.bin")
}

func Profile() string {
	return resolveOptionalDataFile("expert-profile.bin")
}

func ESP() string {
	if dir := ModelsDir(); dir != "" {
		cand := filepath.Join(dir, modelpath.RelESP)
		if fileExists(cand) {
			return cand
		}
	}
	if p, err := modelpath.ResolveRepoFile("", modelpath.RelESP); err == nil {
		return p
	}
	if dataDir := modelpath.DataDir(); dataDir != "" {
		cand := filepath.Join(dataDir, modelpath.RelESP)
		if fileExists(cand) {
			return cand
		}
	}
	return ""
}
