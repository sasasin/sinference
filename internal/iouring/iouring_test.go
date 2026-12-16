package iouring

import (
	"bytes"
	"os"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/testutil"
)

func TestPLEReaderDirectIO(t *testing.T) {
	cases := []struct {
		name string
		path string
		typ  gguf.TensorType
	}{
		{"IQ4_NL", testutil.PLEForQuant("IQ4_NL"), gguf.TypeIQ4_NL},
		{"Q8_0", testutil.PLEForQuant("Q8_0"), gguf.TypeQ8_0},
		{"BF16", testutil.PLEForQuant("BF16"), gguf.TypeBF16},
	}

	tested := 0
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.path
			if _, err := os.Stat(p); err != nil {
				if tc.name == "IQ4_NL" {
					p = testutil.PLE()
					if _, err2 := os.Stat(p); err2 != nil {
						t.Skipf("PLE %s not present: %v", tc.name, err)
					}
				} else {
					t.Skipf("PLE %s not present: %v", tc.name, err)
				}
			}
			tested++
			gf, err := gguf.Open(p, gguf.OpenOptions{SkipLargeArrays: true})
			if err != nil {
				t.Fatal(err)
			}
			defer gf.Close()
			ti := gf.TensorMap["per_layer_token_embd.weight"]
			rb, err := gguf.ValidatePLETensor(ti)
			if err != nil {
				t.Fatalf("ValidatePLETensor: %v", err)
			}
			if ti.Type != tc.typ {
				t.Fatalf("PLE type=%s, want %s", ti.Type, tc.typ)
			}

			pr, err := NewPLEReader(p, ti.FileOffset, rb, 64)
			if err != nil {
				t.Fatalf("NewPLEReader: %v", err)
			}
			defer pr.Close()
			t.Logf("PLEReader(%s) O_DIRECT=%v baseOffset=%d rowBytes=%d", tc.name, pr.IsDirect(), ti.FileOffset, rb)

			rows := []uint64{0, 1, 45, 46, 1234567, 20000003, 1234567, 319999999}
			got := make([]byte, len(rows)*int(rb))
			if err := pr.ReadRows(rows, got); err != nil {
				t.Fatalf("ReadRows: %v", err)
			}

			ref := make([]byte, rb)
			for i, r := range rows {
				off := int64(ti.FileOffset + r*rb)
				if _, err := gf.ReadAt(ref, off); err != nil {
					t.Fatalf("ReadAt(%d): %v", r, err)
				}
				if !bytes.Equal(got[i*int(rb):(i+1)*int(rb)], ref) {
					t.Fatalf("row %d (id=%d) mismatch between io_uring O_DIRECT and pread", i, r)
				}
			}

			// Verify ReadRowsCompact as well (used by Prefill GPU path)
			uRaw, mapIdx, uCnt, err := pr.ReadRowsCompact(rows)
			if err != nil {
				t.Fatalf("ReadRowsCompact: %v", err)
			}
			if uCnt != len(rows)-1 {
				t.Fatalf("ReadRowsCompact uniqCount=%d, want %d", uCnt, len(rows)-1)
			}
			for i := range rows {
				u := int(mapIdx[i])
				if !bytes.Equal(uRaw[u*int(rb):(u+1)*int(rb)], got[i*int(rb):(i+1)*int(rb)]) {
					t.Fatalf("ReadRowsCompact row %d mismatch", i)
				}
			}
		})
	}
	if tested == 0 {
		t.Skip("no PLE files present")
	}
}
