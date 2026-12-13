package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
)

// F32ToFP16 converts a float32 to IEEE 754 binary16 with round-to-nearest-even.
// Finite values exceeding max FP16 magnitude (65504) are clamped to ±65504.
func F32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x007FFFFF

	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		// Subnormal FP16
		mant |= 0x00800000
		shift := uint(14 - exp)
		half := uint32(1) << (shift - 1)
		// Round-to-nearest-even
		lsb := (mant >> shift) & 1
		rounded := (mant + half - 1 + lsb) >> shift
		return sign | uint16(rounded)
	}
	if exp >= 31 {
		if ((bits>>23)&0xFF) == 0xFF && mant != 0 {
			return sign | 0x7E00 // quiet NaN
		}
		return sign | 0x7BFF // clamp finite/inf to max finite fp16
	}
	// Normal FP16 with round-to-nearest-even; '+' handles mantissa carry into exp cleanly.
	lsb := (mant >> 13) & 1
	rounded := (mant + 0x0FFF + lsb) >> 13
	expMant := uint16(exp<<10) + uint16(rounded)
	if (expMant & 0x7C00) >= 0x7C00 {
		return sign | 0x7BFF
	}
	return sign | expMant
}

// F32ToBF16 converts a float32 to bfloat16 with round-to-nearest-even.
func F32ToBF16(f float32) uint16 {
	bits := math.Float32bits(f)
	if (bits & 0x7FFFFFFF) > 0x7F800000 {
		return uint16(bits>>16) | 0x0040 // quiet NaN
	}
	// Round-to-nearest-even on lower 16 bits.
	roundingBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + roundingBias) >> 16)
}

// QuantizeQ2_0Block quantizes 64 float32 values into one 18-byte Type 42 (Q2_0) block:
//
//	blk[0:2]  = d (IEEE FP16 little-endian, signed)
//	blk[2:18] = 64 x 2-bit codes packed 4 per byte LSB-first, decoded as d * (q - 1)
//
// Searches both d > 0 (codebook {-d, 0, +d, +2d}) and d < 0 (codebook {-2|d|, -|d|, 0, +|d|})
// with alternating Lloyd-Max coordinate descent and selects the candidate with minimum exact MSE
// after FP16 scale quantization.
func QuantizeQ2_0Block(x []float32, dst []byte) {
	var minV, maxV float32
	var sumSq float32
	minV = x[0]
	maxV = x[0]
	for i := 0; i < 64; i++ {
		v := x[i]
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
		sumSq += v * v
	}
	if minV == 0 && maxV == 0 {
		for i := 0; i < 18; i++ {
			dst[i] = 0
		}
		return
	}

	rms := float32(math.Sqrt(float64(sumSq) / 64.0))
	dPosRange := maxV * 0.5
	if -minV > dPosRange {
		dPosRange = -minV
	}
	dNegRange := -minV * 0.5
	if maxV > dNegRange {
		dNegRange = maxV
	}

	// Evaluate 4 initializations: positive/negative range-based and RMS-based scales.
	inits := [4]float32{
		dPosRange,
		-dNegRange,
		0.85 * rms,
		-0.85 * rms,
	}

	var bestD16 uint16
	var bestQ [64]uint8
	bestErr := float32(math.MaxFloat32)

	var qCur [64]uint8
	for _, dInit := range inits {
		d := dInit
		if d == 0 {
			continue
		}
		for iter := 0; iter < 5; iter++ {
			invD := 1.0 / d
			var num, den float32
			for i := 0; i < 64; i++ {
				v := x[i] * invD
				var k float32
				if v < -0.5 {
					k = -1
				} else if v < 0.5 {
					k = 0
				} else if v < 1.5 {
					k = 1
				} else {
					k = 2
				}
				num += x[i] * k
				den += k * k
			}
			if den == 0 {
				break
			}
			dNew := num / den
			if dNew == 0 {
				break
			}
			if math.Abs(float64(dNew-d)) <= 1e-6*math.Abs(float64(d)) {
				d = dNew
				break
			}
			d = dNew
		}

		// Snap scale to FP16 and compute exact quantized MSE.
		d16 := F32ToFP16(d)
		dq := FP16ToF32(d16)
		if dq == 0 {
			continue
		}
		invDQ := 1.0 / dq
		var errSum float32
		for i := 0; i < 64; i++ {
			v := x[i] * invDQ
			var q uint8
			var k float32
			if v < -0.5 {
				q = 0
				k = -1
			} else if v < 0.5 {
				q = 1
				k = 0
			} else if v < 1.5 {
				q = 2
				k = 1
			} else {
				q = 3
				k = 2
			}
			qCur[i] = q
			diff := x[i] - dq*k
			errSum += diff * diff
		}
		if errSum < bestErr {
			bestErr = errSum
			bestD16 = d16
			bestQ = qCur
		}
	}

	binary.LittleEndian.PutUint16(dst[0:2], bestD16)
	for j := 0; j < 16; j++ {
		dst[2+j] = bestQ[4*j+0] | (bestQ[4*j+1] << 2) | (bestQ[4*j+2] << 4) | (bestQ[4*j+3] << 6)
	}
}

// QuantizeBF16ToQ2_0 quantizes a contiguous BF16 buffer (length n*2 bytes, n multiple of 64)
// into Type 42 Q2_0 blocks ((n/64)*18 bytes) in parallel across CPU workers.
func QuantizeBF16ToQ2_0(srcBF16 []byte, dst []byte, n int, workers int) error {
	if n%64 != 0 {
		return fmt.Errorf("QuantizeBF16ToQ2_0: n=%d not multiple of 64", n)
	}
	nb := n / 64
	if len(srcBF16) < n*2 {
		return fmt.Errorf("QuantizeBF16ToQ2_0: src len %d < %d", len(srcBF16), n*2)
	}
	if len(dst) < nb*18 {
		return fmt.Errorf("QuantizeBF16ToQ2_0: dst len %d < %d", len(dst), nb*18)
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if nb < 256 || workers == 1 {
		var buf [64]float32
		for b := 0; b < nb; b++ {
			off := b * 128
			for i := 0; i < 64; i++ {
				buf[i] = BF16ToF32(binary.LittleEndian.Uint16(srcBF16[off+i*2:]))
			}
			QuantizeQ2_0Block(buf[:], dst[b*18:b*18+18])
		}
		return nil
	}

	chunk := (nb + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		b0 := w * chunk
		if b0 >= nb {
			break
		}
		b1 := b0 + chunk
		if b1 > nb {
			b1 = nb
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var buf [64]float32
			for b := start; b < end; b++ {
				off := b * 128
				for i := 0; i < 64; i++ {
					buf[i] = BF16ToF32(binary.LittleEndian.Uint16(srcBF16[off+i*2:]))
				}
				QuantizeQ2_0Block(buf[:], dst[b*18:b*18+18])
			}
		}(b0, b1)
	}
	wg.Wait()
	return nil
}

// QuantizeQ8_0Block quantizes 32 float32 values into one 34-byte Q8_0 block:
//
//	blk[0:2]  = d (IEEE FP16 little-endian)
//	blk[2:34] = 32 x int8 values, decoded as d * float32(q_i)
func QuantizeQ8_0Block(x []float32, dst []byte) {
	var amax float32
	for i := 0; i < 32; i++ {
		v := x[i]
		if v < 0 {
			v = -v
		}
		if v > amax {
			amax = v
		}
	}
	if amax == 0 {
		for i := 0; i < 34; i++ {
			dst[i] = 0
		}
		return
	}
	d16 := F32ToFP16(amax / 127.0)
	dq := FP16ToF32(d16)
	if dq == 0 {
		for i := 0; i < 34; i++ {
			dst[i] = 0
		}
		return
	}
	invD := 1.0 / dq
	binary.LittleEndian.PutUint16(dst[0:2], d16)
	for i := 0; i < 32; i++ {
		q := int32(math.Round(float64(x[i] * invD)))
		if q < -127 {
			q = -127
		} else if q > 127 {
			q = 127
		}
		dst[2+i] = byte(int8(q))
	}
}

// QuantizeBF16ToQ8_0 quantizes a contiguous BF16 buffer (n*2 bytes, n multiple of 32)
// into standard GGML Q8_0 blocks ((n/32)*34 bytes).
func QuantizeBF16ToQ8_0(srcBF16 []byte, dst []byte, n int, workers int) error {
	if n%32 != 0 {
		return fmt.Errorf("QuantizeBF16ToQ8_0: n=%d not multiple of 32", n)
	}
	nb := n / 32
	if len(srcBF16) < n*2 {
		return fmt.Errorf("QuantizeBF16ToQ8_0: src len %d < %d", len(srcBF16), n*2)
	}
	if len(dst) < nb*34 {
		return fmt.Errorf("QuantizeBF16ToQ8_0: dst len %d < %d", len(dst), nb*34)
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	runRange := func(start, end int) {
		var buf [32]float32
		for b := start; b < end; b++ {
			off := b * 64
			for i := 0; i < 32; i++ {
				buf[i] = BF16ToF32(binary.LittleEndian.Uint16(srcBF16[off+i*2:]))
			}
			QuantizeQ8_0Block(buf[:], dst[b*34:b*34+34])
		}
	}
	if nb < 256 || workers == 1 {
		runRange(0, nb)
		return nil
	}
	chunk := (nb + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		b0 := w * chunk
		if b0 >= nb {
			break
		}
		b1 := b0 + chunk
		if b1 > nb {
			b1 = nb
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			runRange(s, e)
		}(b0, b1)
	}
	wg.Wait()
	return nil
}

// iq4nlMidpoints holds midpoints between consecutive entries of kvaluesIQ4NL for fast nearest lookup
// (derived from ggml / llama.cpp IQ4_NL codebook; MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md).
var iq4nlMidpoints = [15]float32{
	-115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5,
	7.0, 19.0, 31.5, 45.5, 61.0, 79.0, 101.0,
}

func nearestIQ4NL(v float32) uint8 {
	// Binary search over 15 sorted midpoints (4 comparisons).
	lo, hi := 0, 15
	for lo < hi {
		mid := (lo + hi) >> 1
		if v >= iq4nlMidpoints[mid] {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return uint8(lo)
}

// QuantizeIQ4_NLBlock quantizes 32 float32 values into one 18-byte split-half IQ4_NL block:
//
//	blk[0:2]  = d (IEEE FP16 little-endian, signed)
//	blk[2:18] = 16 bytes; low nibble j -> x[j], high nibble j -> x[j+16], decoded as d * kvaluesIQ4NL[q]
//
// Evaluates both d > 0 and d < 0 with alternating least-squares refinement and picks the minimum exact MSE.
func QuantizeIQ4_NLBlock(x []float32, dst []byte) {
	var minV, maxV float32
	minV = x[0]
	maxV = x[0]
	for i := 1; i < 32; i++ {
		if x[i] < minV {
			minV = x[i]
		}
		if x[i] > maxV {
			maxV = x[i]
		}
	}
	if minV == 0 && maxV == 0 {
		for i := 0; i < 18; i++ {
			dst[i] = 0
		}
		return
	}

	dPos := maxV / 113.0
	if -minV/127.0 > dPos {
		dPos = -minV / 127.0
	}
	dNeg := -minV / 113.0
	if maxV/127.0 > dNeg {
		dNeg = maxV / 127.0
	}
	inits := [2]float32{dPos, -dNeg}

	var bestD16 uint16
	var bestQ [32]uint8
	bestErr := float32(math.MaxFloat32)

	var qCur [32]uint8
	for _, dInit := range inits {
		d := dInit
		if d == 0 {
			continue
		}
		for iter := 0; iter < 4; iter++ {
			invD := 1.0 / d
			var num, den float32
			for i := 0; i < 32; i++ {
				q := nearestIQ4NL(x[i] * invD)
				c := float32(kvaluesIQ4NL[q])
				num += x[i] * c
				den += c * c
			}
			if den == 0 {
				break
			}
			dNew := num / den
			if dNew == 0 {
				break
			}
			if math.Abs(float64(dNew-d)) <= 1e-5*math.Abs(float64(d)) {
				d = dNew
				break
			}
			d = dNew
		}

		d16 := F32ToFP16(d)
		dq := FP16ToF32(d16)
		if dq == 0 {
			continue
		}
		invDQ := 1.0 / dq
		var errSum float32
		for i := 0; i < 32; i++ {
			q := nearestIQ4NL(x[i] * invDQ)
			qCur[i] = q
			diff := x[i] - dq*float32(kvaluesIQ4NL[q])
			errSum += diff * diff
		}
		if errSum < bestErr {
			bestErr = errSum
			bestD16 = d16
			bestQ = qCur
		}
	}

	binary.LittleEndian.PutUint16(dst[0:2], bestD16)
	for j := 0; j < 16; j++ {
		dst[2+j] = (bestQ[j] & 0x0F) | ((bestQ[j+16] & 0x0F) << 4)
	}
}

// QuantizeBF16ToIQ4_NL quantizes a contiguous BF16 buffer (n*2 bytes, n multiple of 32)
// into split-half IQ4_NL blocks ((n/32)*18 bytes).
func QuantizeBF16ToIQ4_NL(srcBF16 []byte, dst []byte, n int, workers int) error {
	if n%32 != 0 {
		return fmt.Errorf("QuantizeBF16ToIQ4_NL: n=%d not multiple of 32", n)
	}
	nb := n / 32
	if len(srcBF16) < n*2 {
		return fmt.Errorf("QuantizeBF16ToIQ4_NL: src len %d < %d", len(srcBF16), n*2)
	}
	if len(dst) < nb*18 {
		return fmt.Errorf("QuantizeBF16ToIQ4_NL: dst len %d < %d", len(dst), nb*18)
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	runRange := func(start, end int) {
		var buf [32]float32
		for b := start; b < end; b++ {
			off := b * 64
			for i := 0; i < 32; i++ {
				buf[i] = BF16ToF32(binary.LittleEndian.Uint16(srcBF16[off+i*2:]))
			}
			QuantizeIQ4_NLBlock(buf[:], dst[b*18:b*18+18])
		}
	}
	if nb < 256 || workers == 1 {
		runRange(0, nb)
		return nil
	}
	chunk := (nb + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		b0 := w * chunk
		if b0 >= nb {
			break
		}
		b1 := b0 + chunk
		if b1 > nb {
			b1 = nb
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			runRange(s, e)
		}(b0, b1)
	}
	wg.Wait()
	return nil
}
