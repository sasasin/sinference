// Copyright 2026 The SealKV Authors (derived from sealkv/codebook.py in
// https://github.com/Dao-AILab/sealkv-kv-quant-inference, commit b14f5c5a4f69509e5a3bbfba4e23798498c2fac1).
//
// Licensed under the Apache License, Version 2.0 (see THIRD_PARTY_NOTICES.md).
//
// Notice of modifications (Apache-2.0 Section 4(b)):
// Ported and re-implemented from Python/PyTorch (`sealkv/codebook.py`) into pure Go
// for sinference, adding bit-exact IEEE-754 float32->bfloat16 rounding and SHA-256
// verification helpers while preserving exact bit-level equivalence with
// `sealkv/data/codebook_L10_bf16.bin`.

package spirv

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"sort"
)

// SealKVCodebookL10SHA256 is the pinned SHA-256 digest of sealkv/data/codebook_L10_bf16.bin
// from Dao-AILab/sealkv-kv-quant-inference (arXiv:2612.02036).
const SealKVCodebookL10SHA256 = "508e632a14d78a9bac147662e749bd85015c93f8066dd3d825b413ba4c8c341d"

func sealStdNormalICDF(x float64) float64 {
	lo, hi := -32.0, 32.0
	invSqrt2 := math.Sqrt(0.5)
	for lo < hi {
		m := (lo + hi) * 0.5
		if m == lo || m == hi {
			break
		}
		mv := 0.5 * math.Erfc(-m*invSqrt2)
		if mv == x {
			return m
		}
		if mv < x {
			lo = m
		} else {
			hi = m
		}
	}
	return lo
}

func sealStdNormalPDF(x float64) float64 {
	return 0.39894228040143267793994605993438 * math.Exp(-0.5*x*x)
}

func sealConditionalMean(a, b float64) float64 {
	return (sealStdNormalPDF(sealStdNormalICDF(a)) - sealStdNormalPDF(sealStdNormalICDF(b))) / (b - a)
}

func sealFloat32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	// Round-to-nearest-even (matches PyTorch float32 -> bfloat16)
	lsb := (u >> 16) & 1
	u += 0x7FFF + lsb
	return uint16(u >> 16)
}

func sealBF16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// BuildSealKVCodebookL10 reproduces the exact 1,024-entry L=10 CPTC codebook from
// Dao-AILab/sealkv-kv-quant-inference (sealkv/codebook.py), returning both float32
// values (exact BF16-rounded values) and raw little-endian BF16 bytes (2,048 B).
func BuildSealKVCodebookL10() (f32 [1024]float32, bf16Bytes [2048]byte) {
	const (
		nStates   = 1024
		tableSize = 64
		size      = 2*tableSize - 1 // 127
		a0        = 0x39C0
		a1        = 0x4E00
	)
	var h [nStates]int
	var hSorted [nStates]int
	for w := 0; w < nStates; w++ {
		hv := (((w * a0) & 0xFFFF) >> 10) + (((w * a1) & 0xFFFF) >> 10)
		h[w] = hv
		hSorted[w] = hv
	}
	sort.Ints(hSorted[:])

	var cdfLo, cdfHi [size]float64
	for idx := 0; idx < size; idx++ {
		lo := sort.SearchInts(hSorted[:], idx)
		hi := sort.SearchInts(hSorted[:], idx+1)
		cdfLo[idx] = float64(lo) / float64(nStates)
		cdfHi[idx] = float64(hi) / float64(nStates)
	}
	for i := 0; i < size/2; i++ {
		j := size - 1 - i
		newLo := (cdfLo[i] + 1.0 - cdfHi[j]) * 0.5
		newHi := (cdfHi[i] + 1.0 - cdfLo[j]) * 0.5
		cdfLo[i], cdfHi[i] = newLo, newHi
		cdfLo[j], cdfHi[j] = 1.0-newHi, 1.0-newLo
	}

	// Build 256-entry signed E2M5 grid (entry 127 and 255 = NaN)
	var grid [256]float64
	const E, M = 2, 5
	for i := 1 << M; i < 127; i++ {
		e := ((i >> M) & ((1 << E) - 1)) - ((1 << (E - 1)) - 1)
		m := i & ((1 << M) - 1)
		grid[i] = math.Ldexp(float64((1<<M)+m), e-M)
	}
	for i := 0; i < (1 << M); i++ {
		grid[i] = math.Ldexp(grid[1<<M]*float64(i), -M)
	}
	grid[127] = math.NaN()
	for i := 0; i < 128; i++ {
		grid[128+i] = -grid[i]
	}

	var table [tableSize]int
	for i := 0; i < tableSize; i++ {
		v := sealConditionalMean(cdfLo[i], cdfHi[i]) * 2.0
		bestIdx := 0
		bestDist := math.Inf(1)
		for g := 0; g < 256; g++ {
			if math.IsNaN(grid[g]) {
				continue
			}
			d := math.Abs(grid[g] - v)
			if d < bestDist {
				bestDist = d
				bestIdx = g
			}
		}
		table[i] = bestIdx
	}

	for w := 0; w < nStates; w++ {
		var val float64
		if h[w] < tableSize {
			val = grid[table[h[w]]]
		} else {
			folded := 2*tableSize - 2 - h[w]
			val = -grid[table[folded]]
		}
		bf := sealFloat32ToBF16(float32(val))
		binary.LittleEndian.PutUint16(bf16Bytes[w*2:w*2+2], bf)
		f32[w] = sealBF16ToFloat32(bf)
	}
	return f32, bf16Bytes
}

// VerifySealKVCodebookL10Digest returns the hex SHA-256 of the built L=10 BF16 codebook.
func VerifySealKVCodebookL10Digest() string {
	_, raw := BuildSealKVCodebookL10()
	sum := sha256.Sum256(raw[:])
	return hex.EncodeToString(sum[:])
}
