package rdna4

import (
	"encoding/binary"
	"fmt"
)

// KernelSpec describes a single RDNA4 (gfx1201) Wave32 compute kernel to be
// packaged into an AMDHSA Code Object v6 ELF64 (.hsaco) binary.
type KernelSpec struct {
	Name           string
	VGPRCount      uint32 // rounded up to multiple of 8 (min 8); gfx1201 gran = (vgpr/8) - 1
	SGPRCount      uint32 // defaults to 32 if 0
	LDSBytes       uint32 // static workgroup LDS allocation in bytes
	KernargSize    uint32 // kernarg struct size in bytes (defaults to 16 if 0)
	MaxWGSize      uint32 // max flat workgroup size (defaults to 256 if 0)
	EnableWGIdY    bool   // enables hardware workgroup_id_y (ttmp7 on gfx1201)
	EnableWGIdZ    bool   // enables hardware workgroup_id_z (ttmp7 high 16 bits on gfx1201)
	WGPModeZero    bool   // clears WGP_MODE (CU mode: single-CU LDS, zero cross-CU barriers)
	DirectUserSGPR uint32 // 0 = kernarg ptr in s[0:1]; 1..16 = args passed directly in s[0..N-1] via COMPUTE_USER_DATA_0..15 (PM4_IB only)
	Code           []uint32
	KernargFields  []KernargField // optional field metadata for static PushConst verification
}

// KernelDescriptorInfo holds the parsed hardware register values from a kernel
// descriptor (.rodata), used by PM4_IB direct/indirect dispatch.
type KernelDescriptorInfo struct {
	EntryOffset    int64  // signed byte offset from kernel descriptor VA to .text entry
	Rsrc1          uint32 // COMPUTE_PGM_RSRC1
	Rsrc2          uint32 // COMPUTE_PGM_RSRC2 (without LDS_SIZE; PM4 adds LDS_SIZE bits [23:15])
	Rsrc3          uint32 // COMPUTE_PGM_RSRC3 (INST_PREF_SIZE)
	UserSGPRCount  uint32 // COMPUTE_PGM_RSRC2 USER_SGPR_COUNT bits [5:1]
	DirectUserSGPR uint32 // >0 when ENABLE_SGPR_KERNARG_SEGMENT_PTR == 0 (PM4_IB direct user data)
	LDSBytes       uint32
	KernargSize    uint32
	CodeSize       uint32
}

// Minimal MessagePack helpers for the AMDGPU metadata .note section.
func mpMap(b []byte, n int) []byte {
	if n < 16 {
		return append(b, byte(0x80|n))
	}
	return append(b, 0xde, byte(n>>8), byte(n))
}

func mpArray(b []byte, n int) []byte {
	if n < 16 {
		return append(b, byte(0x90|n))
	}
	return append(b, 0xdc, byte(n>>8), byte(n))
}

func mpStr(b []byte, s string) []byte {
	switch {
	case len(s) < 32:
		b = append(b, byte(0xa0|len(s)))
	case len(s) < 256:
		b = append(b, 0xd9, byte(len(s)))
	default:
		b = append(b, 0xda, byte(len(s)>>8), byte(len(s)))
	}
	return append(b, s...)
}

func mpUint(b []byte, v uint32) []byte {
	switch {
	case v < 128:
		return append(b, byte(v))
	case v < 256:
		return append(b, 0xcc, byte(v))
	case v < 65536:
		return append(b, 0xcd, byte(v>>8), byte(v))
	default:
		return append(b, 0xce, byte(v>>24), byte(v>>16), byte(v>>8), byte(v))
	}
}

func normalizeSpec(spec KernelSpec) KernelSpec {
	if spec.MaxWGSize == 0 {
		spec.MaxWGSize = 256
	}
	if spec.SGPRCount == 0 {
		spec.SGPRCount = 32
	}
	if spec.KernargSize == 0 {
		if spec.DirectUserSGPR > 0 {
			spec.KernargSize = spec.DirectUserSGPR * 4
		} else {
			spec.KernargSize = 16
		}
	}
	if spec.VGPRCount < 8 {
		spec.VGPRCount = 8
	} else {
		spec.VGPRCount = (spec.VGPRCount + 7) &^ 7
	}
	return spec
}

func buildAMDHSAKernelNote(specs []KernelSpec) []byte {
	var mp []byte
	mp = mpMap(mp, 3)
	mp = mpStr(mp, "amdhsa.kernels")
	mp = mpArray(mp, len(specs))
	for _, spec := range specs {
		mp = mpMap(mp, 11)
		mp = mpStr(mp, ".args")
		mp = mpArray(mp, 1)
		mp = mpMap(mp, 3)
		mp = mpStr(mp, ".offset")
		mp = mpUint(mp, 0)
		mp = mpStr(mp, ".size")
		mp = mpUint(mp, spec.KernargSize)
		mp = mpStr(mp, ".value_kind")
		mp = mpStr(mp, "by_value")

		mp = mpStr(mp, ".group_segment_fixed_size")
		mp = mpUint(mp, spec.LDSBytes)
		mp = mpStr(mp, ".kernarg_segment_align")
		mp = mpUint(mp, 8)
		mp = mpStr(mp, ".kernarg_segment_size")
		mp = mpUint(mp, spec.KernargSize)
		mp = mpStr(mp, ".max_flat_workgroup_size")
		mp = mpUint(mp, spec.MaxWGSize)
		mp = mpStr(mp, ".name")
		mp = mpStr(mp, spec.Name)
		mp = mpStr(mp, ".private_segment_fixed_size")
		mp = mpUint(mp, 0)
		mp = mpStr(mp, ".sgpr_count")
		mp = mpUint(mp, spec.SGPRCount)
		mp = mpStr(mp, ".symbol")
		mp = mpStr(mp, spec.Name+".kd")
		mp = mpStr(mp, ".vgpr_count")
		mp = mpUint(mp, spec.VGPRCount)
		mp = mpStr(mp, ".wavefront_size")
		mp = mpUint(mp, 32)
	}

	mp = mpStr(mp, "amdhsa.target")
	mp = mpStr(mp, "amdgcn-amd-amdhsa--gfx1201")
	mp = mpStr(mp, "amdhsa.version")
	mp = mpArray(mp, 2)
	mp = mpUint(mp, 1)
	mp = mpUint(mp, 2)

	// Wrap in ELF64 Note: namesz=7 ("AMDGPU\0"), descsz=len(mp), type=32 (NT_AMDGPU_METADATA)
	var note []byte
	note = binary.LittleEndian.AppendUint32(note, 7)
	note = binary.LittleEndian.AppendUint32(note, uint32(len(mp)))
	note = binary.LittleEndian.AppendUint32(note, 32)
	note = append(note, 'A', 'M', 'D', 'G', 'P', 'U', 0, 0)
	note = append(note, mp...)
	for len(note)%4 != 0 {
		note = append(note, 0)
	}
	return note
}

func buildKernelDescriptor(spec KernelSpec, entryByteOffset int64) [64]byte {
	var kd [64]byte
	binary.LittleEndian.PutUint32(kd[0:4], spec.LDSBytes)
	binary.LittleEndian.PutUint32(kd[4:8], 0) // private_segment_fixed_size
	binary.LittleEndian.PutUint32(kd[8:12], spec.KernargSize)
	binary.LittleEndian.PutUint64(kd[16:24], uint64(entryByteOffset))

	// COMPUTE_PGM_RSRC3 (offset 44..48):
	//   bits [11:4] = INST_PREF_SIZE in 128-byte cache lines (clamped 1..15)
	prefLines := min(uint32((len(spec.Code)*4+127)/128), 15)
	if prefLines < 1 {
		prefLines = 1
	}
	binary.LittleEndian.PutUint32(kd[44:48], prefLines<<4)

	// COMPUTE_PGM_RSRC1 (offset 48..52):
	//   bits [5:0]   = GRANULATED_WORKITEM_VGPR_COUNT = (vgpr/8) - 1 on gfx1201 Wave32
	//   bits [19:18] = FLOAT_DENORM_MODE_16_64 = 3 (NO_FLUSH) -> 0x000c0000
	//   bits [29]    = WGP_MODE = 1 -> 0x20000000 (cleared when WGPModeZero)
	//   bits [30]    = MEM_ORDERED = 1 -> 0x40000000
	//   bits [31]    = FWD_PROGRESS = 1 -> 0x80000000
	granVGPR := ((spec.VGPRCount + 7) / 8) - 1
	rsrc1 := (granVGPR & 0x3f) | 0xe00c0000
	if spec.WGPModeZero {
		rsrc1 &^= 0x20000000
	}
	binary.LittleEndian.PutUint32(kd[48:52], rsrc1)

	// COMPUTE_PGM_RSRC2 (offset 52..56):
	//   USER_SGPR_COUNT = 2 (s[0:1] = kernarg_segment_ptr) or spec.DirectUserSGPR (1..16)
	//   ENABLE_SGPR_WORKGROUP_ID_X = 1 -> (1 << 7) = 0x80
	//   ENABLE_SGPR_WORKGROUP_ID_Y = 1 -> (1 << 8)
	//   ENABLE_SGPR_WORKGROUP_ID_Z = 1 -> (1 << 9)
	userSGPR := uint32(2)
	if spec.DirectUserSGPR > 0 {
		userSGPR = spec.DirectUserSGPR
	}
	rsrc2 := ((userSGPR & 0x1F) << 1) | 0x00000080
	if spec.EnableWGIdY {
		rsrc2 |= (1 << 8)
	}
	if spec.EnableWGIdZ {
		rsrc2 |= (1 << 9)
	}
	binary.LittleEndian.PutUint32(kd[52:56], rsrc2)

	// KERNEL_CODE_PROPERTIES (offset 56..60):
	//   ENABLE_SGPR_KERNARG_SEGMENT_PTR = 1 (bit 3 = 0x0008) when DirectUserSGPR == 0
	//   ENABLE_WAVEFRONT_SIZE32 = 1 (bit 10 = 0x0400)
	props := uint32(0x00000408)
	if spec.DirectUserSGPR > 0 {
		props = 0x00000400
	}
	binary.LittleEndian.PutUint32(kd[56:60], props)
	return kd
}

// Hardware resource limits for AMD RDNA4 (gfx1201, Wave32).
const (
	MaxVGPRPerLane   uint32 = 256
	MaxSGPRPerWave   uint32 = 106
	MaxVGPRPerSIMD   uint32 = 1536 // physical VGPR file per SIMD32 on gfx1201
	MaxLDSBytesCU    uint32 = 65536
	MaxLDSBytesWGP   uint32 = 131072
	MaxWorkgroupSize uint32 = 1024
	MaxKernargBytes  uint32 = 65536
)

// ValidateKernelSpec statically checks a KernelSpec against gfx1201 hardware limits
// (MaxWGSize, VGPR/SGPR bounds, per-SIMD physical VGPR budget in CU vs WGP mode,
// LDS capacity, KernargSize alignment, and kernel descriptor bitfield bounds).
func ValidateKernelSpec(raw KernelSpec) error {
	if raw.Name == "" {
		return fmt.Errorf("rdna4.ValidateKernelSpec: empty kernel name")
	}
	for i := 0; i < len(raw.Name); i++ {
		if raw.Name[i] == 0 || raw.Name[i] == ' ' || raw.Name[i] == '\t' || raw.Name[i] == '\n' {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%q): invalid whitespace/NUL in kernel name", raw.Name)
		}
	}
	if len(raw.Code) == 0 {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): empty machine code", raw.Name)
	}
	if raw.MaxWGSize > MaxWorkgroupSize {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): MaxWGSize=%d exceeds gfx1201 limit %d", raw.Name, raw.MaxWGSize, MaxWorkgroupSize)
	}
	if raw.KernargSize%4 != 0 {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): KernargSize=%d must be 4-byte aligned", raw.Name, raw.KernargSize)
	}
	if raw.KernargSize > MaxKernargBytes {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): KernargSize=%d exceeds limit %d", raw.Name, raw.KernargSize, MaxKernargBytes)
	}
	if raw.SGPRCount > MaxSGPRPerWave {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): SGPRCount=%d exceeds gfx1201 limit %d", raw.Name, raw.SGPRCount, MaxSGPRPerWave)
	}
	if raw.VGPRCount > MaxVGPRPerLane {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): VGPRCount=%d exceeds gfx1201 limit %d", raw.Name, raw.VGPRCount, MaxVGPRPerLane)
	}
	if raw.DirectUserSGPR > 16 {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): DirectUserSGPR=%d exceeds hardware limit 16", raw.Name, raw.DirectUserSGPR)
	}
	if raw.DirectUserSGPR > 0 {
		if raw.KernargSize > raw.DirectUserSGPR*4 {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): KernargSize=%d exceeds DirectUserSGPR*4=%d", raw.Name, raw.KernargSize, raw.DirectUserSGPR*4)
		}
		sgpr := raw.SGPRCount
		if sgpr == 0 {
			sgpr = 32
		}
		if sgpr < raw.DirectUserSGPR {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): SGPRCount=%d smaller than DirectUserSGPR=%d", raw.Name, sgpr, raw.DirectUserSGPR)
		}
	}

	spec := normalizeSpec(raw)
	if spec.VGPRCount > MaxVGPRPerLane {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): normalized VGPRCount=%d exceeds gfx1201 limit %d", spec.Name, spec.VGPRCount, MaxVGPRPerLane)
	}
	waves := (spec.MaxWGSize + 31) / 32
	if spec.WGPModeZero {
		// CU mode: 2 SIMDs per CU -> ceil(waves/2) waves per SIMD must fit within 1,536 VGPRs.
		vgprPerSIMD := ((waves + 1) / 2) * spec.VGPRCount
		if vgprPerSIMD > MaxVGPRPerSIMD {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): CU mode (WGPModeZero=true) requires %d VGPR/SIMD (waves=%d, vgpr=%d) > %d (deadlocks gfx1201 scheduler; use WGP mode)",
				spec.Name, vgprPerSIMD, waves, spec.VGPRCount, MaxVGPRPerSIMD)
		}
		if spec.LDSBytes > MaxLDSBytesCU {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): CU mode LDSBytes=%d exceeds limit %d", spec.Name, spec.LDSBytes, MaxLDSBytesCU)
		}
	} else {
		// WGP mode: 4 SIMDs per WGP -> ceil(waves/4) waves per SIMD must fit within 1,536 VGPRs.
		vgprPerSIMD := ((waves + 3) / 4) * spec.VGPRCount
		if vgprPerSIMD > MaxVGPRPerSIMD {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): WGP mode requires %d VGPR/SIMD (waves=%d, vgpr=%d) > %d",
				spec.Name, vgprPerSIMD, waves, spec.VGPRCount, MaxVGPRPerSIMD)
		}
		if spec.LDSBytes > MaxLDSBytesWGP {
			return fmt.Errorf("rdna4.ValidateKernelSpec(%s): WGP mode LDSBytes=%d exceeds limit %d", spec.Name, spec.LDSBytes, MaxLDSBytesWGP)
		}
	}

	// Verify kernel descriptor bitfield consistency (granVGPR fits in 6 bits [5:0], reserved bits clear).
	granVGPR := ((spec.VGPRCount + 7) / 8) - 1
	if granVGPR > 0x3F {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): granVGPR=%d overflows 6-bit RSRC1 field", spec.Name, granVGPR)
	}
	kd := buildKernelDescriptor(spec, 0)
	if binary.LittleEndian.Uint32(kd[4:8]) != 0 {
		return fmt.Errorf("rdna4.ValidateKernelSpec(%s): unexpected non-zero private_segment_fixed_size", spec.Name)
	}
	// Reserved KD bytes [12:16], [24:44], [60:64] must be zero per AMDHSA v6 ABI.
	for _, rng := range [][2]int{{12, 16}, {24, 44}, {60, 64}} {
		for idx := rng[0]; idx < rng[1]; idx++ {
			if kd[idx] != 0 {
				return fmt.Errorf("rdna4.ValidateKernelSpec(%s): non-zero reserved KD byte at offset %d", spec.Name, idx)
			}
		}
	}
	return nil
}

// ValidateMultiHSACO validates all specs in a multi-kernel .hsaco bundle (including name uniqueness).
func ValidateMultiHSACO(rawSpecs []KernelSpec) error {
	if len(rawSpecs) == 0 {
		return fmt.Errorf("rdna4.ValidateMultiHSACO: empty kernel list")
	}
	seen := make(map[string]struct{}, len(rawSpecs))
	for _, s := range rawSpecs {
		if err := ValidateKernelSpec(s); err != nil {
			return err
		}
		if _, dup := seen[s.Name]; dup {
			return fmt.Errorf("rdna4.ValidateMultiHSACO: duplicate kernel name %q", s.Name)
		}
		seen[s.Name] = struct{}{}
	}
	return nil
}

// BuildHSACOSafe validates spec and builds a standalone ELF64 AMDHSA v6 binary.
func BuildHSACOSafe(spec KernelSpec) ([]byte, error) {
	return BuildMultiHSACOSafe([]KernelSpec{spec})
}

// BuildMultiHSACOSafe validates all specs and packs them into an ELF64 AMDHSA v6 binary.
func BuildMultiHSACOSafe(rawSpecs []KernelSpec) ([]byte, error) {
	if err := ValidateMultiHSACO(rawSpecs); err != nil {
		return nil, err
	}
	return buildMultiHSACOValidated(rawSpecs), nil
}

// BuildHSACO generates a standalone ELF64 AMDHSA Code Object v6 binary for gfx1201
// containing a single compute kernel. Panics if ValidateKernelSpec fails.
func BuildHSACO(spec KernelSpec) []byte {
	return BuildMultiHSACO([]KernelSpec{spec})
}

// BuildMultiHSACO packs one or more RDNA4 (gfx1201) kernels into a single ELF64
// AMDHSA Code Object v6 binary so all kernels can be loaded with one HSA executable.
// Panics if ValidateMultiHSACO fails.
func BuildMultiHSACO(rawSpecs []KernelSpec) []byte {
	if err := ValidateMultiHSACO(rawSpecs); err != nil {
		panic(err.Error())
	}
	return buildMultiHSACOValidated(rawSpecs)
}

func buildMultiHSACOValidated(rawSpecs []KernelSpec) []byte {
	specs := make([]KernelSpec, len(rawSpecs))
	for i, s := range rawSpecs {
		specs[i] = normalizeSpec(s)
	}

	const (
		ehdrSize = 64
		phdrOff  = 64
		phdrSize = 56
		noteOff  = 0x200
	)
	alignUp := func(v, a uint64) uint64 { return (v + a - 1) &^ (a - 1) }

	note := buildAMDHSAKernelNote(specs)

	// .dynsym has 1 NULL entry + 2 entries per kernel (FUNC + .kd OBJECT)
	numSyms := 1 + 2*len(specs)
	dynsymOff := alignUp(noteOff+uint64(len(note)), 8)
	dynsymSz := uint64(numSyms * 24)

	// Minimal SysV hash table: nbucket=1, nchain=numSyms, linear chain 1->2->...->(numSyms-1)->0
	hashOff := alignUp(dynsymOff+dynsymSz, 4)
	hashSz := uint64((2 + 1 + numSyms) * 4)

	dynstrOff := hashOff + hashSz
	var dynstr []byte
	dynstr = append(dynstr, 0)
	nameOffs := make([]uint32, len(specs))
	kdNameOffs := make([]uint32, len(specs))
	for i, sp := range specs {
		nameOffs[i] = uint32(len(dynstr))
		dynstr = append(dynstr, sp.Name...)
		dynstr = append(dynstr, 0)
		kdNameOffs[i] = uint32(len(dynstr))
		dynstr = append(dynstr, sp.Name...)
		dynstr = append(dynstr, ".kd"...)
		dynstr = append(dynstr, 0)
	}

	rodataOff := alignUp(dynstrOff+uint64(len(dynstr)), 64)
	rodataSz := uint64(len(specs) * 64)
	segREnd := rodataOff + rodataSz

	textOff := alignUp(segREnd, 0x1000)
	textVAddr := textOff

	// Place each kernel's .text aligned to 256 bytes (hardware entry alignment)
	codeRelOffs := make([]uint64, len(specs))
	var curText uint64
	for i, sp := range specs {
		curText = alignUp(curText, 256)
		codeRelOffs[i] = curText
		curText += uint64(len(sp.Code) * 4)
	}
	textSz := curText

	dynOff := alignUp(textOff+textSz, 0x1000)
	dynVAddr := dynOff
	dynSz := uint64(6 * 16)

	shstrNames := []string{"", ".note", ".dynsym", ".hash", ".dynstr", ".rodata", ".text", ".dynamic", ".symtab", ".shstrtab"}
	var shstr []byte
	shstrOffsets := make([]uint32, len(shstrNames))
	for i, s := range shstrNames {
		shstrOffsets[i] = uint32(len(shstr))
		shstr = append(shstr, s...)
		shstr = append(shstr, 0)
	}

	shstrOff := alignUp(dynOff+dynSz, 8)
	shdrOff := alignUp(shstrOff+uint64(len(shstr)), 8)
	shdrNum := uint16(len(shstrNames))
	totalSize := shdrOff + uint64(shdrNum)*64

	buf := make([]byte, totalSize)

	// 1. ELF64 Header
	copy(buf[0:4], []byte{0x7f, 'E', 'L', 'F'})
	buf[4] = 2                                         // ELFCLASS64
	buf[5] = 1                                         // ELFDATA2LSB
	buf[6] = 1                                         // EV_CURRENT
	buf[7] = 64                                        // ELFOSABI_AMDGPU_HSA
	buf[8] = 4                                         // ELFABIVERSION_AMDGPU_HSA_V6
	binary.LittleEndian.PutUint16(buf[16:18], 3)       // ET_DYN
	binary.LittleEndian.PutUint16(buf[18:20], 224)     // EM_AMDGPU
	binary.LittleEndian.PutUint32(buf[20:24], 1)       // EV_CURRENT
	binary.LittleEndian.PutUint64(buf[32:40], phdrOff) // e_phoff
	binary.LittleEndian.PutUint64(buf[40:48], shdrOff) // e_shoff
	binary.LittleEndian.PutUint32(buf[48:52], 0x4e)    // EF_AMDGPU_MACH_AMDGCN_GFX1201
	binary.LittleEndian.PutUint16(buf[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(buf[54:56], phdrSize)
	binary.LittleEndian.PutUint16(buf[56:58], 6) // e_phnum
	binary.LittleEndian.PutUint16(buf[58:60], 64)
	binary.LittleEndian.PutUint16(buf[60:62], shdrNum)
	binary.LittleEndian.PutUint16(buf[62:64], shdrNum-1)

	// 2. Program Headers
	putPhdr := func(idx int, pType, pFlags uint32, off, vaddr, filesz, memsz, align uint64) {
		p := buf[phdrOff+idx*phdrSize:]
		binary.LittleEndian.PutUint32(p[0:4], pType)
		binary.LittleEndian.PutUint32(p[4:8], pFlags)
		binary.LittleEndian.PutUint64(p[8:16], off)
		binary.LittleEndian.PutUint64(p[16:24], vaddr)
		binary.LittleEndian.PutUint64(p[24:32], vaddr)
		binary.LittleEndian.PutUint64(p[32:40], filesz)
		binary.LittleEndian.PutUint64(p[40:48], memsz)
		binary.LittleEndian.PutUint64(p[48:56], align)
	}
	putPhdr(0, 6 /*PT_PHDR*/, 4 /*R*/, phdrOff, phdrOff, 6*phdrSize, 6*phdrSize, 8)
	putPhdr(1, 1 /*PT_LOAD*/, 4 /*R*/, 0, 0, segREnd, segREnd, 0x1000)
	putPhdr(2, 1 /*PT_LOAD*/, 5 /*RX*/, textOff, textVAddr, textSz, textSz, 0x1000)
	putPhdr(3, 1 /*PT_LOAD*/, 6 /*RW*/, dynOff, dynVAddr, dynSz, dynSz, 0x1000)
	putPhdr(4, 2 /*PT_DYNAMIC*/, 6 /*RW*/, dynOff, dynVAddr, dynSz, dynSz, 8)
	putPhdr(5, 4 /*PT_NOTE*/, 4 /*R*/, noteOff, noteOff, uint64(len(note)), uint64(len(note)), 4)

	// 3. .note
	copy(buf[noteOff:], note)

	// 4. .dynsym
	putSym := func(idx int, name uint32, info, other byte, shndx uint16, val, sz uint64) {
		s := buf[dynsymOff+uint64(idx*24):]
		binary.LittleEndian.PutUint32(s[0:4], name)
		s[4] = info
		s[5] = other
		binary.LittleEndian.PutUint16(s[6:8], shndx)
		binary.LittleEndian.PutUint64(s[8:16], val)
		binary.LittleEndian.PutUint64(s[16:24], sz)
	}
	for i, sp := range specs {
		funcIdx := 1 + 2*i
		kdIdx := 2 + 2*i
		codeAddr := textVAddr + codeRelOffs[i]
		kdAddr := rodataOff + uint64(i*64)
		putSym(funcIdx, nameOffs[i], (1<<4)|2 /*STB_GLOBAL|STT_FUNC*/, 3 /*STV_PROTECTED*/, 6 /*.text*/, codeAddr, uint64(len(sp.Code)*4))
		putSym(kdIdx, kdNameOffs[i], (1<<4)|1 /*STB_GLOBAL|STT_OBJECT*/, 0 /*STV_DEFAULT*/, 5 /*.rodata*/, kdAddr, 64)
	}

	// 5. .hash (1 bucket, linear chain over all symbols 1..numSyms-1)
	binary.LittleEndian.PutUint32(buf[hashOff+0:], 1)
	binary.LittleEndian.PutUint32(buf[hashOff+4:], uint32(numSyms))
	binary.LittleEndian.PutUint32(buf[hashOff+8:], 1) // bucket[0] = 1
	// chain[0] = 0
	for s := 1; s < numSyms-1; s++ {
		binary.LittleEndian.PutUint32(buf[hashOff+uint64(12+s*4):], uint32(s+1))
	}
	// chain[numSyms-1] = 0 (already zeroed)

	// 6. .dynstr
	copy(buf[dynstrOff:], dynstr)

	// 7. .rodata (64-byte Kernel Descriptors) & 8. .text
	for i, sp := range specs {
		kdAddr := rodataOff + uint64(i*64)
		codeAddr := textVAddr + codeRelOffs[i]
		kd := buildKernelDescriptor(sp, int64(codeAddr)-int64(kdAddr))
		copy(buf[kdAddr:], kd[:])
		dst := buf[textOff+codeRelOffs[i]:]
		for j, w := range sp.Code {
			binary.LittleEndian.PutUint32(dst[j*4:], w)
		}
	}

	// 9. .dynamic
	putDyn := func(idx int, tag, val uint64) {
		d := buf[dynOff+uint64(idx*16):]
		binary.LittleEndian.PutUint64(d[0:8], tag)
		binary.LittleEndian.PutUint64(d[8:16], val)
	}
	putDyn(0, 4 /*DT_HASH*/, hashOff)
	putDyn(1, 5 /*DT_STRTAB*/, dynstrOff)
	putDyn(2, 6 /*DT_SYMTAB*/, dynsymOff)
	putDyn(3, 10 /*DT_STRSZ*/, uint64(len(dynstr)))
	putDyn(4, 11 /*DT_SYMENT*/, 24)
	putDyn(5, 0 /*DT_NULL*/, 0)

	// 10. .shstrtab
	copy(buf[shstrOff:], shstr)

	// 11. Section Headers
	putShdr := func(idx int, name uint32, shType uint32, flags, addr, off, sz uint64, link, info uint32, align, entsz uint64) {
		sh := buf[shdrOff+uint64(idx*64):]
		binary.LittleEndian.PutUint32(sh[0:4], name)
		binary.LittleEndian.PutUint32(sh[4:8], shType)
		binary.LittleEndian.PutUint64(sh[8:16], flags)
		binary.LittleEndian.PutUint64(sh[16:24], addr)
		binary.LittleEndian.PutUint64(sh[24:32], off)
		binary.LittleEndian.PutUint64(sh[32:40], sz)
		binary.LittleEndian.PutUint32(sh[40:44], link)
		binary.LittleEndian.PutUint32(sh[44:48], info)
		binary.LittleEndian.PutUint64(sh[48:56], align)
		binary.LittleEndian.PutUint64(sh[56:64], entsz)
	}
	putShdr(1, shstrOffsets[1], 7 /*SHT_NOTE*/, 2 /*A*/, noteOff, noteOff, uint64(len(note)), 0, 0, 4, 0)
	putShdr(2, shstrOffsets[2], 11 /*SHT_DYNSYM*/, 2 /*A*/, dynsymOff, dynsymOff, dynsymSz, 4 /*.dynstr*/, 1, 8, 24)
	putShdr(3, shstrOffsets[3], 5 /*SHT_HASH*/, 2 /*A*/, hashOff, hashOff, hashSz, 2 /*.dynsym*/, 0, 4, 4)
	putShdr(4, shstrOffsets[4], 3 /*SHT_STRTAB*/, 2 /*A*/, dynstrOff, dynstrOff, uint64(len(dynstr)), 0, 0, 1, 0)
	putShdr(5, shstrOffsets[5], 1 /*SHT_PROGBITS*/, 2 /*A*/, rodataOff, rodataOff, rodataSz, 0, 0, 64, 0)
	putShdr(6, shstrOffsets[6], 1 /*SHT_PROGBITS*/, 6 /*AX*/, textVAddr, textOff, textSz, 0, 0, 256, 0)
	putShdr(7, shstrOffsets[7], 6 /*SHT_DYNAMIC*/, 3 /*WA*/, dynVAddr, dynOff, dynSz, 4 /*.dynstr*/, 0, 8, 16)
	putShdr(8, shstrOffsets[8], 2 /*SHT_SYMTAB*/, 0, 0, dynsymOff, dynsymSz, 4 /*.dynstr*/, 1, 8, 24)
	putShdr(9, shstrOffsets[9], 3 /*SHT_STRTAB*/, 0, 0, shstrOff, uint64(len(shstr)), 0, 0, 1, 0)

	return buf
}

// InspectKD parses the ELF64 .dynsym/.dynstr/.rodata of a BuildHSACO/BuildMultiHSACO
// binary and returns the KernelDescriptorInfo for symName (e.g. "my_kernel.kd").
func InspectKD(elf []byte, symName string) (KernelDescriptorInfo, error) {
	if len(elf) < 64 || string(elf[0:4]) != "\x7fELF" {
		return KernelDescriptorInfo{}, fmt.Errorf("rdna4.InspectKD: invalid ELF header")
	}
	shoff := binary.LittleEndian.Uint64(elf[40:48])
	shentsize := uint64(binary.LittleEndian.Uint16(elf[58:60]))
	shnum := uint64(binary.LittleEndian.Uint16(elf[60:62]))
	if shoff+shentsize*shnum > uint64(len(elf)) {
		return KernelDescriptorInfo{}, fmt.Errorf("rdna4.InspectKD: truncated section headers")
	}

	var dynsymOff, dynsymSz, dynstrOff, dynstrSz uint64
	for i := range shnum {
		sh := elf[shoff+i*shentsize:]
		shType := binary.LittleEndian.Uint32(sh[4:8])
		off := binary.LittleEndian.Uint64(sh[24:32])
		sz := binary.LittleEndian.Uint64(sh[32:40])
		if shType == 11 /*SHT_DYNSYM*/ {
			dynsymOff, dynsymSz = off, sz
			link := uint64(binary.LittleEndian.Uint32(sh[40:44]))
			if link < shnum {
				lsh := elf[shoff+link*shentsize:]
				dynstrOff = binary.LittleEndian.Uint64(lsh[24:32])
				dynstrSz = binary.LittleEndian.Uint64(lsh[32:40])
			}
			break
		}
	}
	if dynsymSz == 0 || dynstrSz == 0 {
		return KernelDescriptorInfo{}, fmt.Errorf("rdna4.InspectKD: missing .dynsym/.dynstr")
	}

	readCStr := func(off uint32) string {
		if uint64(off) >= dynstrSz {
			return ""
		}
		s := elf[dynstrOff+uint64(off) : dynstrOff+dynstrSz]
		for i, b := range s {
			if b == 0 {
				return string(s[:i])
			}
		}
		return string(s)
	}

	funcName := symName
	if len(funcName) > 3 && funcName[len(funcName)-3:] == ".kd" {
		funcName = funcName[:len(funcName)-3]
	}

	var kdOff uint64
	var codeSz uint32
	foundKD := false
	for p := dynsymOff; p+24 <= dynsymOff+dynsymSz; p += 24 {
		nameOff := binary.LittleEndian.Uint32(elf[p : p+4])
		name := readCStr(nameOff)
		val := binary.LittleEndian.Uint64(elf[p+8 : p+16])
		sz := binary.LittleEndian.Uint64(elf[p+16 : p+24])
		if name == symName {
			kdOff = val
			foundKD = true
		} else if name == funcName {
			codeSz = uint32(sz)
		}
	}
	if !foundKD || kdOff+64 > uint64(len(elf)) {
		return KernelDescriptorInfo{}, fmt.Errorf("rdna4.InspectKD: symbol %q not found", symName)
	}
	kd := elf[kdOff : kdOff+64]
	rsrc2 := binary.LittleEndian.Uint32(kd[52:56])
	props := binary.LittleEndian.Uint32(kd[56:60])
	userSGPR := (rsrc2 >> 1) & 0x1F
	var directUserSGPR uint32
	if (props&0x0008) == 0 && userSGPR > 0 {
		directUserSGPR = userSGPR
	}
	return KernelDescriptorInfo{
		LDSBytes:       binary.LittleEndian.Uint32(kd[0:4]),
		KernargSize:    binary.LittleEndian.Uint32(kd[8:12]),
		EntryOffset:    int64(binary.LittleEndian.Uint64(kd[16:24])),
		Rsrc3:          binary.LittleEndian.Uint32(kd[44:48]),
		Rsrc1:          binary.LittleEndian.Uint32(kd[48:52]),
		Rsrc2:          rsrc2,
		UserSGPRCount:  userSGPR,
		DirectUserSGPR: directUserSGPR,
		CodeSize:       codeSz,
	}, nil
}
