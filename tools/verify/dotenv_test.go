package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadDotEnvRespectsExistingEnv(t *testing.T) {
	dir := t.TempDir()
	envPath := filepath.Join(dir, ".env")
	content := `
# comment line
VERIFY_DOTENV_NEW=from_file
export VERIFY_DOTENV_QUOTED="quoted value"
VERIFY_DOTENV_SINGLE='single value'
VERIFY_DOTENV_EXISTING=from_file
`
	if err := os.WriteFile(envPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Setenv("VERIFY_DOTENV_EXISTING", "already_set")
	for _, k := range []string{"VERIFY_DOTENV_NEW", "VERIFY_DOTENV_QUOTED", "VERIFY_DOTENV_SINGLE"} {
		_ = os.Unsetenv(k)
		t.Cleanup(func(key string) func() {
			return func() { _ = os.Unsetenv(key) }
		}(k))
	}

	if err := loadDotEnv(envPath); err != nil {
		t.Fatalf("loadDotEnv: %v", err)
	}
	if got := os.Getenv("VERIFY_DOTENV_NEW"); got != "from_file" {
		t.Errorf("VERIFY_DOTENV_NEW = %q, want %q", got, "from_file")
	}
	if got := os.Getenv("VERIFY_DOTENV_QUOTED"); got != "quoted value" {
		t.Errorf("VERIFY_DOTENV_QUOTED = %q, want %q", got, "quoted value")
	}
	if got := os.Getenv("VERIFY_DOTENV_SINGLE"); got != "single value" {
		t.Errorf("VERIFY_DOTENV_SINGLE = %q, want %q", got, "single value")
	}
	if got := os.Getenv("VERIFY_DOTENV_EXISTING"); got != "already_set" {
		t.Errorf("VERIFY_DOTENV_EXISTING = %q, want %q (must not override)", got, "already_set")
	}

	// Missing .env must be ignored without error.
	if err := loadDotEnv(filepath.Join(dir, "missing.env")); err != nil {
		t.Errorf("loadDotEnv(missing) returned error: %v", err)
	}
}
