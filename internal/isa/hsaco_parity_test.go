package isa

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/sasasin/sinference/internal/rdna4"
)

func hashKernelSpec(spec rdna4.KernelSpec) string {
	h := sha256.New()
	writeU32 := func(v uint32) {
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], v)
		h.Write(buf[:])
	}
	writeBool := func(b bool) {
		if b {
			h.Write([]byte{1})
		} else {
			h.Write([]byte{0})
		}
	}
	writeU32(uint32(len(spec.Name)))
	h.Write([]byte(spec.Name))
	writeU32(spec.VGPRCount)
	writeU32(spec.SGPRCount)
	writeU32(spec.LDSBytes)
	writeU32(spec.KernargSize)
	writeU32(spec.MaxWGSize)
	writeBool(spec.EnableWGIdY)
	writeBool(spec.EnableWGIdZ)
	writeBool(spec.WGPModeZero)
	writeU32(spec.DirectUserSGPR)
	writeU32(uint32(len(spec.Code)))
	for _, w := range spec.Code {
		writeU32(w)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestKernelHSACOBinaryParity(t *testing.T) {
	entries := allProdKernelEntries()
	got := make(map[string]string, len(entries))
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		name := e.spec.Name
		if _, dup := got[name]; dup {
			t.Fatalf("duplicate kernel name in allProdKernelEntries: %q", name)
		}
		got[name] = hashKernelSpec(e.spec)
		names = append(names, name)
	}
	sort.Strings(names)

	if os.Getenv("SINFERENCE_UPDATE_HSACO_GOLDEN") == "1" {
		var sb strings.Builder
		sb.WriteString("package isa\n\n")
		sb.WriteString("// hsacoParityGolden stores SHA-256 digests of all production kernel specs.\n")
		sb.WriteString("// Regenerate only for intentional kernel changes with:\n")
		sb.WriteString("//   SINFERENCE_UPDATE_HSACO_GOLDEN=1 go test -run ^TestKernelHSACOBinaryParity$ ./internal/isa\n")
		sb.WriteString("var hsacoParityGolden = map[string]string{\n")
		for _, name := range names {
			_, _ = fmt.Fprintf(&sb, "\t%q: %q,\n", name, got[name])
		}
		sb.WriteString("}\n")
		if err := os.WriteFile("hsaco_parity_golden_test.go", []byte(sb.String()), 0o644); err != nil {
			t.Fatalf("write hsaco_parity_golden_test.go: %v", err)
		}
		t.Logf("Updated hsaco_parity_golden_test.go with %d kernel digests", len(names))
		return
	}

	for _, name := range names {
		want, ok := hsacoParityGolden[name]
		if !ok {
			t.Errorf("kernel %q missing from hsacoParityGolden (got %s)", name, got[name])
			continue
		}
		if got[name] != want {
			t.Errorf("kernel %q binary changed: got %s, want %s", name, got[name], want)
		}
	}
	for name := range hsacoParityGolden {
		if _, ok := got[name]; !ok {
			t.Errorf("stale entry in hsacoParityGolden: %q", name)
		}
	}
	t.Logf("Verified SHA-256 binary parity across %d production kernel specs", len(names))
}
