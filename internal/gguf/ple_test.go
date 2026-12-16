package gguf

import (
	"strings"
	"testing"
)

func TestValidatePLETensor(t *testing.T) {
	validCases := []struct {
		typ     TensorType
		wantRow uint64
	}{
		{TypeIQ4_NL, 90},
		{TypeQ8_0, 170},
		{TypeBF16, 320},
	}
	for _, tc := range validCases {
		ti := &TensorInfo{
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
		ti   *TensorInfo
		want string
	}{
		{"nil", nil, "missing per_layer_token_embd.weight"},
		{"Q5_1 unsupported", &TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: TypeQ5_1}, "unsupported PLE tensor type Q5_1"},
		{"Q5_0 unsupported", &TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: TypeQ5_0}, "unsupported PLE tensor type Q5_0"},
		{"Q4_0 unsupported", &TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{160, 1024}, Type: TypeQ4_0}, "unsupported PLE tensor type Q4_0"},
		{"wrong dim0", &TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{128, 1024}, Type: TypeBF16}, "unexpected PLE tensor shape"},
	}
	for _, tc := range invalidCases {
		_, err := ValidatePLETensor(tc.ti)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: expected error containing %q, got %v", tc.name, tc.want, err)
		}
	}
}
