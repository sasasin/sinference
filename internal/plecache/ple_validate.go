package plecache

import (
	"fmt"

	"github.com/sasasin/sinference-core/gguf"
)

// SupportedPLETypes lists the quantization formats supported for per_layer_token_embd.weight (-ple).
// Note: 5-bit formats (Q5_0 / Q5_1) are intentionally unsupported.
const SupportedPLETypesDesc = "IQ4_NL, Q8_0, BF16"

// IsSupportedPLEType reports whether t is a supported PLE table tensor type.
func IsSupportedPLEType(t gguf.TensorType) bool {
	switch t {
	case gguf.TypeIQ4_NL, gguf.TypeQ8_0, gguf.TypeBF16:
		return true
	default:
		return false
	}
}

// ValidatePLETensor verifies that ti is a valid per_layer_token_embd.weight tensor
// with a supported quantization type (IQ4_NL, Q8_0, BF16) and returns its row byte stride.
func ValidatePLETensor(ti *gguf.TensorInfo) (uint64, error) {
	if ti == nil {
		return 0, fmt.Errorf("missing per_layer_token_embd.weight in PLE GGUF")
	}
	if !IsSupportedPLEType(ti.Type) {
		return 0, fmt.Errorf("unsupported PLE tensor type %s for %s (supported: %s)", ti.Type, ti.Name, SupportedPLETypesDesc)
	}
	if len(ti.Dims) < 2 || ti.Dims[0] != 160 {
		return 0, fmt.Errorf("unexpected PLE tensor shape %v for %s (expected dims[0]=160)", ti.Dims, ti.Name)
	}
	rb, err := ti.RowBytes()
	if err != nil {
		return 0, fmt.Errorf("compute PLE row bytes (%s): %w", ti.Type, err)
	}
	return rb, nil
}
