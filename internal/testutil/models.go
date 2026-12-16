package testutil

import (
	"os"
	"path/filepath"
	"runtime"
)

// ModelsDir returns the repository's ./models directory (overridable via SINFERENCE_MODELS_DIR).
// Using runtime.Caller ensures paths resolve reliably from any package subdirectory during `go test ./...`.
func ModelsDir() string {
	if p := os.Getenv("SINFERENCE_MODELS_DIR"); p != "" {
		return p
	}
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		return "models"
	}
	repoRoot := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "..", ".."))
	return filepath.Join(repoRoot, "models")
}

// ModelPath joins rel under ModelsDir().
func ModelPath(rel string) string {
	return filepath.Join(ModelsDir(), rel)
}

func Shard1() string {
	return ModelPath(filepath.Join("UD-IQ2_XS", "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"))
}

func Shard2() string {
	return ModelPath(filepath.Join("UD-IQ2_XS", "Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"))
}

// PLE returns SINFERENCE_TEST_PLE if set, otherwise ./models/engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file
// if present, falling back to the legacy ./models/UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf.
func PLE() string {
	if p := os.Getenv("SINFERENCE_TEST_PLE"); p != "" {
		return p
	}
	engramIQ4 := PLEForQuant("IQ4_NL")
	if _, err := os.Stat(engramIQ4); err == nil {
		return engramIQ4
	}
	return ModelPath(filepath.Join("UD-IQ2_XS", "Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"))
}

// PLEForQuant returns the path to ./models/engram/Qwen3.8-Flash-Next-engram-<quant>.gguf_file
// where quant is one of "IQ4_NL", "Q8_0", or "BF16".
func PLEForQuant(quant string) string {
	return ModelPath(filepath.Join("engram", "Qwen3.8-Flash-Next-engram-"+quant+".gguf_file"))
}

func MMProj() string {
	return ModelPath("mmproj-BF16.gguf")
}

// MTP returns SINFERENCE_TEST_MTP if set, otherwise ./models/mtp-iq4_nl.gguf if present,
// falling back to ./models/mtp-q2_0.gguf.
func MTP() string {
	if p := os.Getenv("SINFERENCE_TEST_MTP"); p != "" {
		return p
	}
	iq4 := ModelPath("mtp-iq4_nl.gguf")
	if _, err := os.Stat(iq4); err == nil {
		return iq4
	}
	return ModelPath("mtp-q2_0.gguf")
}

func DraftVocab() string {
	return ModelPath("draft_vocab_ja_en_code.bin")
}

func Profile() string {
	return ModelPath("expert-profile.bin")
}

func ESP() string {
	return ModelPath("Qwen3.8-Flash-Next-experimental-speed-projection.gguf")
}
