package testutil

import (
	"reflect"
	"testing"
)

func TestBenchKVQuant(t *testing.T) {
	t.Setenv("SINFERENCE_KV_QUANT", "")
	if got := BenchKVQuant(); got != "int8" {
		t.Fatalf("empty: got %q, want %q", got, "int8")
	}
	t.Setenv("SINFERENCE_KV_QUANT", "  sealkv42  ")
	if got := BenchKVQuant(); got != "sealkv42" {
		t.Fatalf("trimmed: got %q, want %q", got, "sealkv42")
	}
}

func TestBenchGPUProf(t *testing.T) {
	cases := []struct {
		val  string
		want bool
	}{
		{"", false},
		{"0", false},
		{"false", false},
		{"no", false},
		{"off", false},
		{"random", false},
		{"1", true},
		{"true", true},
		{"TRUE", true},
		{" yes ", true},
		{"On", true},
	}
	for _, tc := range cases {
		t.Setenv("SINFERENCE_GPUPROF", tc.val)
		if got := BenchGPUProf(); got != tc.want {
			t.Errorf("SINFERENCE_GPUPROF=%q: got %v, want %v", tc.val, got, tc.want)
		}
	}
}

func TestBenchDepths(t *testing.T) {
	defs := []int{0, 14336, 983040}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", "")
	got := BenchDepths(defs)
	if !reflect.DeepEqual(got, defs) {
		t.Fatalf("default: got %v, want %v", got, defs)
	}
	got[0] = 999
	if defs[0] != 0 {
		t.Fatal("BenchDepths mutated defaults slice")
	}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", " 0, 4096, bad, -5, 983040 , ")
	want := []int{0, 4096, 983040}
	if got := BenchDepths(defs); !reflect.DeepEqual(got, want) {
		t.Fatalf("mixed: got %v, want %v", got, want)
	}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", "bad,-1,  ")
	if got := BenchDepths(defs); !reflect.DeepEqual(got, defs) {
		t.Fatalf("all invalid: got %v, want %v", got, defs)
	}
}

func TestBenchDepthStrings(t *testing.T) {
	defs := []string{"16384", "983040"}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", "")
	got := BenchDepthStrings(defs)
	if !reflect.DeepEqual(got, defs) {
		t.Fatalf("default: got %v, want %v", got, defs)
	}
	got[0] = "123"
	if defs[0] != "16384" {
		t.Fatal("BenchDepthStrings mutated defaults slice")
	}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", " 004096, foo, -1, 983040 ")
	want := []string{"4096", "983040"}
	if got := BenchDepthStrings(defs); !reflect.DeepEqual(got, want) {
		t.Fatalf("mixed: got %v, want %v", got, want)
	}

	t.Setenv("SINFERENCE_BENCH_DEPTHS", "foo,-10")
	if got := BenchDepthStrings(defs); !reflect.DeepEqual(got, defs) {
		t.Fatalf("all invalid: got %v, want %v", got, defs)
	}
}
