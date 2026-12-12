package main

import (
	"strings"
	"testing"
)

func TestValidateElasticFlagsMutualExclusion(t *testing.T) {
	// Valid: purely static flags
	if err := validateElasticFlags(map[string]bool{"vram-keep-mib": true, "max-vram-segs": true}, 0, 0, 30); err != nil {
		t.Fatalf("static-only flags rejected: %v", err)
	}
	// Valid: purely elastic flags
	if err := validateElasticFlags(map[string]bool{"elastic-vram-keep-mib": true, "elastic-sysram-keep-mib": true}, 1280, 4096, 30); err != nil {
		t.Fatalf("elastic-only flags rejected: %v", err)
	}
	// Invalid: elastic + --vram-keep-mib
	err := validateElasticFlags(map[string]bool{"elastic-vram-keep-mib": true, "vram-keep-mib": true}, 1280, 0, 30)
	if err == nil || !strings.Contains(err.Error(), "--vram-keep-mib") {
		t.Fatalf("expected mutual exclusion error for --vram-keep-mib, got %v", err)
	}
	// Invalid: elastic + --max-vram-segs
	err = validateElasticFlags(map[string]bool{"elastic-sysram-keep-mib": true, "max-vram-segs": true}, 0, 4096, 30)
	if err == nil || !strings.Contains(err.Error(), "--max-vram-segs") {
		t.Fatalf("expected mutual exclusion error for --max-vram-segs, got %v", err)
	}
	// Invalid: negative pressure unload seconds
	if err := validateElasticFlags(map[string]bool{}, 0, 0, -1); err == nil {
		t.Fatalf("expected error for negative pressure-unload-s")
	}
}
