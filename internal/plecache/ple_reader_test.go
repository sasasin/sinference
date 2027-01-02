package plecache

import (
	"bytes"
	"os"
	"testing"
	"time"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/testutil"
)

func TestPLEReaderDirectIO(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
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
			defer func() { _ = gf.Close() }()
			ti := gf.TensorMap["per_layer_token_embd.weight"]
			rb, err := ValidatePLETensor(ti)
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

func TestPLEReaderCompactLargeBatchAccuracyAndSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	p := testutil.PLEForQuant("BF16")
	if _, err := os.Stat(p); err != nil {
		p = testutil.PLE()
		if _, err2 := os.Stat(p); err2 != nil {
			t.Skipf("PLE not present: %v", err)
		}
	}
	gf, err := gguf.Open(p, gguf.OpenOptions{SkipLargeArrays: true})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gf.Close() }()
	ti := gf.TensorMap["per_layer_token_embd.weight"]
	rb, err := ValidatePLETensor(ti)
	if err != nil {
		t.Fatalf("ValidatePLETensor: %v", err)
	}
	numRows := ti.Dims[1]

	pr, err := NewPLEReader(p, ti.FileOffset, rb, 64)
	if err != nil {
		t.Fatalf("NewPLEReader: %v", err)
	}
	defer pr.Close()

	// Simulate 16,384-token chunk (262,144 rows, ~180K unique rows + adjacent/same-page hits)
	const nRows = 16384 * 16
	rows := make([]uint64, nRows)
	state := uint64(0x123456789abcdef0)
	for i := range nRows {
		if i%5 == 0 {
			// Inject frequent/repeated rows + adjacent rows sharing 4 KiB pages
			rows[i] = uint64((i * 7) % 16384)
		} else {
			state = state*6364136223846793005 + 1442695040888963407
			rows[i] = (state >> 16) % numRows
		}
	}

	// Warmup + timed run
	var uRaw []byte
	var mapIdx []uint32
	var uCnt int
	for run := range 2 {
		t0 := time.Now()
		uRaw, mapIdx, uCnt, err = pr.ReadRowsCompact(rows)
		if err != nil {
			t.Fatalf("run %d ReadRowsCompact: %v", run, err)
		}
		t.Logf("run %d: nRows=%d uniq=%d elapsed=%.1f ms", run, nRows, uCnt, float64(time.Since(t0).Microseconds())/1000.0)
	}

	// Spot-check 64 rows across boundaries and coalesced pages against pread
	ref := make([]byte, rb)
	for k := range 64 {
		idx := (k * 4093) % nRows
		u := int(mapIdx[idx])
		off := int64(ti.FileOffset + rows[idx]*rb)
		if _, err := gf.ReadAt(ref, off); err != nil {
			t.Fatalf("ReadAt(%d): %v", rows[idx], err)
		}
		got := uRaw[u*int(rb) : (u+1)*int(rb)]
		if !bytes.Equal(got, ref) {
			t.Fatalf("row[%d] (id=%d) mismatch against pread", idx, rows[idx])
		}
	}
}
