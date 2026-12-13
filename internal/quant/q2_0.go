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
