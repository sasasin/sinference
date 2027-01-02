package plecache

import (
	"strings"
	"testing"

	"github.com/sasasin/sinference-core/gguf"
)

func TestValidatePLETensor(t *testing.T) {
	validCases := []struct {
		typ     gguf.TensorType
		wantRow uint64
	}{
		{gguf.TypeIQ4_NL, 90},
		{gguf.TypeQ8_0, 170},
		{gguf.TypeBF16, 320},
	}
	for _, tc := range validCases {
		ti := &gguf.TensorInfo{
			Name: "per_layer_token_embd.weight",
			Dims: []uint64{160, 320001536},
			Type: tc.typ,
		}
		got, err := ValidatePLETensor(ti)
		if err != nil {
			t.Fatalf("ValidatePLETensor(%s) unexpected error: %v", tc.typ, err)
		}
		if got != tc.wantRow {
			t.Fatalf("ValidatePLETensor(%s) rowBytes=%d, want %d", tc.typ, got, tc.wantRow)
		}
	}

	invalidCases := []struct {
		name string
		ti   *gguf.TensorInfo
		want string
	}{
		{"nil", nil, "missing per_layer_token_embd.weight"},
		{"Q5_1 unsupported", &gguf.TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: gguf.TypeQ5_1}, "unsupported PLE tensor type Q5_1"},
		{"Q5_0 unsupported", &gguf.TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: gguf.TypeQ5_0}, "unsupported PLE tensor type Q5_0"},
		{"Q4_0 unsupported", &gguf.TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: gguf.TypeQ4_0}, "unsupported PLE tensor type Q4_0"},
		{"wrong dim0", &gguf.TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{128, 1024}, Type: gguf.TypeBF16}, "unexpected PLE tensor shape"},
	}
	for _, tc := range invalidCases {
		_, err := ValidatePLETensor(tc.ti)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: expected error containing %q, got %v", tc.name, tc.want, err)
		}
	}
}
