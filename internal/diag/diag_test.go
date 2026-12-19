package diag

import (
	"bytes"
	"log"
	"strings"
	"testing"
)

func TestParseAndString(t *testing.T) {
	valid := []struct {
		in      string
		want    Category
		wantStr string
	}{
		{"", None, "off"},
		{"off", None, "off"},
		{"none", None, "off"},
		{"OFF", None, "off"},
		{"all", All, "all"},
		{"ALL", All, "all"},
		{"req", Req, "req"},
		{"elastic", Elastic, "elastic"},
		{"lifecycle", Lifecycle, "lifecycle"},
		{"vulkan", Vulkan, "vulkan"},
		{"req,elastic", Req | Elastic, "req,elastic"},
		{"lifecycle, req", Req | Lifecycle, "req,lifecycle"},
		{"vulkan,req", Req | Vulkan, "req,vulkan"},
		{"req,elastic,lifecycle", Req | Elastic | Lifecycle, "req,elastic,lifecycle"},
		{"req,elastic,lifecycle,vulkan", All, "all"},
		{"req,req", Req, "req"},
		{"all,req", All, "all"},
	}
	for _, tc := range valid {
		got, err := Parse(tc.in)
		if err != nil {
			t.Fatalf("Parse(%q) unexpected error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("Parse(%q) = %v, want %v", tc.in, got, tc.want)
		}
		if got.String() != tc.wantStr {
			t.Fatalf("Parse(%q).String() = %q, want %q", tc.in, got.String(), tc.wantStr)
		}
	}

	invalid := []string{
		"bogus",
		"req,bogus",
		"req,",
		",req",
		"req,off",
		"all,none",
		"off,lifecycle",
	}
	for _, in := range invalid {
		if got, err := Parse(in); err == nil {
			t.Fatalf("Parse(%q) = %v, want error", in, got)
		}
	}
}

func TestSetEnabledAndPrintf(t *testing.T) {
	var buf bytes.Buffer
	origOut := log.Writer()
	origFlags := log.Flags()
	log.SetOutput(&buf)
	log.SetFlags(0)
	defer func() {
		log.SetOutput(origOut)
		log.SetFlags(origFlags)
	}()

	prev := Set(None)
	defer Set(prev)

	if Enabled(None) || Enabled(Req) || Enabled(Elastic) || Enabled(Lifecycle) {
		t.Fatalf("expected all disabled for None, mask=%v", Mask())
	}
	Printf(Req, "[req] suppressed")
	Printf(Elastic, "[elastic] suppressed")
	Printf(Lifecycle, "[lifecycle] suppressed")
	if buf.Len() != 0 {
		t.Fatalf("expected no output when None, got %q", buf.String())
	}

	Set(Req | Lifecycle)
	if !Enabled(Req) || Enabled(Elastic) || !Enabled(Lifecycle) {
		t.Fatalf("unexpected enabled state for req,lifecycle: mask=%v", Mask())
	}
	Printf(Req, "[req] ok=%d", 1)
	Printf(Elastic, "[elastic] suppressed")
	Printf(Lifecycle, "[lifecycle] ok=%d", 2)

	out := buf.String()
	if !strings.Contains(out, "[req] ok=1") || !strings.Contains(out, "[lifecycle] ok=2") || strings.Contains(out, "[elastic]") {
		t.Fatalf("unexpected filtered output:\n%s", out)
	}
}
