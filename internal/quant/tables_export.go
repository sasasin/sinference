package quant

import "math"

// Exported read-only table accessors and FP16 LUT packers for GPU upload and CPU AVX2 kernels.
// Underlying IQ2_XXS / IQ2_S / IQ4_NL tables are derived from ggml / llama.cpp
// (MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md).
func IQ2XXSGrid() *[256]uint64 { return &iq2xxsGrid }
func IQ2SGrid() *[1024]uint64  { return &iq2sGrid }
func KSignsIQ2XS() *[128]uint8 { return &ksignsIQ2XS }
func KMaskIQ2XS() *[8]uint8    { return &kmaskIQ2XS }
func KValuesIQ4NL() *[16]int8  { return &kvaluesIQ4NL }

func u8ToFP16(v uint8) uint16 {
	if v == 0 {
		return 0
	}
	bits := math.Float32bits(float32(v))
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := (bits >> 13) & 0x3FF
	return uint16((exp << 10) | int(mant))
}

func packGridEntryF16(g uint64) [4]uint32 {
	var out [4]uint32
	for w := 0; w < 4; w++ {
		lo := u8ToFP16(uint8((g >> uint(w*16)) & 0xFF))
		hi := u8ToFP16(uint8((g >> uint(w*16+8)) & 0xFF))
		out[w] = uint32(lo) | (uint32(hi) << 16)
	}
	return out
}

func packSignMaskF16(sgn uint8) [4]uint32 {
	var out [4]uint32
	for w := 0; w < 4; w++ {
		var m uint32
		if (sgn>>uint(w*2))&1 != 0 {
			m |= 0x00008000
		}
		if (sgn>>uint(w*2+1))&1 != 0 {
			m |= 0x80000000
		}
		out[w] = m
	}
	return out
}

// IQ2SGridF16 returns 1024 x uvec4 (16 KB) pre-converted FP16 magnitudes for 1-load GPU IQ2_S decoding.
func IQ2SGridF16() [1024][4]uint32 {
	var t [1024][4]uint32
	for i, g := range iq2sGrid {
		t[i] = packGridEntryF16(g)
	}
	return t
}

// IQ2XXSGridF16 returns 256 x uvec4 (4 KB) pre-converted FP16 magnitudes for 1-load GPU IQ2_XXS decoding.
func IQ2XXSGridF16() [256][4]uint32 {
	var t [256][4]uint32
	for i, g := range iq2xxsGrid {
		t[i] = packGridEntryF16(g)
	}
	return t
}

// SignMaskF16 returns 256 x uvec4 (4 KB) packed FP16 sign bitmasks for 1-load GPU IQ2_S sign flipping.
func SignMaskF16() [256][4]uint32 {
	var t [256][4]uint32
	for s := 0; s < 256; s++ {
		t[s] = packSignMaskF16(uint8(s))
	}
	return t
}

// IQ2XXSSignMaskF16 returns 128 x uvec4 (2 KB) fused ksigns_iq2xs -> FP16 sign bitmasks (eliminates ksigns indirection!).
func IQ2XXSSignMaskF16() [128][4]uint32 {
	var t [128][4]uint32
	for i, sgn := range ksignsIQ2XS {
		t[i] = packSignMaskF16(sgn)
	}
	return t
}
