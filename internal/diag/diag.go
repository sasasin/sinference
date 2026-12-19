package diag

import (
	"fmt"
	"log"
	"strings"
	"sync/atomic"
)

// Category is a bitmask of diagnostic log categories controlled by -diag.
type Category uint32

const None Category = 0

const (
	// Req enables per-request [req] completion diagnostic logs.
	Req Category = 1 << iota
	// Elastic enables [elastic] memory arbitration movement and pressure-unload logs.
	Elastic
	// Lifecycle enables [lifecycle] model load/ready/failed and idle-unload logs.
	Lifecycle
	// Vulkan enables Vulkan driver diagnostic warnings (e.g. Mesa conformance warnings).
	Vulkan

	All Category = Req | Elastic | Lifecycle | Vulkan
)

var enabledMask atomic.Uint32

// Set replaces the active diagnostic log mask and returns the previous mask.
func Set(mask Category) Category {
	return Category(enabledMask.Swap(uint32(mask & All)))
}

// Mask returns the currently active diagnostic log mask.
func Mask() Category {
	return Category(enabledMask.Load())
}

// Enabled reports whether every category bit in cat is enabled.
func Enabled(cat Category) bool {
	if cat == None {
		return false
	}
	return Category(enabledMask.Load())&cat == cat
}

// Printf writes a formatted log line via the standard logger if cat is enabled.
func Printf(cat Category, format string, args ...any) {
	if !Enabled(cat) {
		return
	}
	log.Printf(format, args...)
}

// Parse parses a comma-separated -diag value:
// "", "off", "none", "all", or any combination of "req", "elastic", "lifecycle", "vulkan".
func Parse(spec string) (Category, error) {
	s := strings.TrimSpace(spec)
	if s == "" {
		return None, nil
	}
	parts := strings.Split(s, ",")
	var mask Category
	var sawOff, sawOn bool
	for _, raw := range parts {
		tok := strings.ToLower(strings.TrimSpace(raw))
		if tok == "" {
			return None, fmt.Errorf("empty category in -diag %q (valid: all, req, elastic, lifecycle, vulkan, off)", spec)
		}
		switch tok {
		case "off", "none":
			sawOff = true
		case "all":
			mask |= All
			sawOn = true
		case "req":
			mask |= Req
			sawOn = true
		case "elastic":
			mask |= Elastic
			sawOn = true
		case "lifecycle":
			mask |= Lifecycle
			sawOn = true
		case "vulkan":
			mask |= Vulkan
			sawOn = true
		default:
			return None, fmt.Errorf("unknown -diag category %q (valid: all, req, elastic, lifecycle, vulkan, off)", tok)
		}
	}
	if sawOff && sawOn {
		return None, fmt.Errorf("cannot combine off/none with active categories in -diag %q", spec)
	}
	if sawOff {
		return None, nil
	}
	return mask, nil
}

// String formats a Category bitmask canonically ("off", "all", or comma-separated names).
func (c Category) String() string {
	c &= All
	if c == None {
		return "off"
	}
	if c == All {
		return "all"
	}
	var names []string
	if c&Req != 0 {
		names = append(names, "req")
	}
	if c&Elastic != 0 {
		names = append(names, "elastic")
	}
	if c&Lifecycle != 0 {
		names = append(names, "lifecycle")
	}
	if c&Vulkan != 0 {
		names = append(names, "vulkan")
	}
	return strings.Join(names, ",")
}
