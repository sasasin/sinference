package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/sasasin/sinference/internal/gguf"
)

// kvaluesIQ4NL is the 16-entry non-linear IQ4_NL / IQ4_XS codebook (no -8 offset),
// derived from ggml / llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md).
var kvaluesIQ4NL = [16]int8{
	-127, -104, -83, -65, -49, -35, -22, -10,
	1, 13, 25, 38, 53, 69, 89, 113,
}

// FP16ToF32 converts IEEE-754 binary16 bits to float32 (exact for all normal, subnormal, zero, Inf, NaN).
func FP16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: normalize
		exp32 := uint32(127 - 14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp32--
		}
		mant &= 0x03FF
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000) // Inf
		}
		return math.Float32frombits(sign | 0x7FC00000 | (mant << 13)) // NaN
	default:
		return math.Float32frombits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
	}
}

// BF16ToF32 converts bfloat16 bits to float32.
func BF16ToF32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// DequantizeRow decodes a single contiguous row of n elements of type typ from src into dst.
func DequantizeRow(typ gguf.TensorType, src []byte, dst []float32) error {
	n := len(dst)
	switch typ {
	case gguf.TypeF32:
		if len(src) < n*4 {
			return fmt.Errorf("F32 src too short: %d < %d", len(src), n*4)
		}
		for i := 0; i < n; i++ {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
		}
		return nil

	case gguf.TypeBF16:
		if len(src) < n*2 {
			return fmt.Errorf("BF16 src too short: %d < %d", len(src), n*2)
		}
		for i := 0; i < n; i++ {
			dst[i] = BF16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
		return nil

	case gguf.TypeF16:
		if len(src) < n*2 {
			return fmt.Errorf("F16 src too short: %d < %d", len(src), n*2)
		}
		for i := 0; i < n; i++ {
			dst[i] = FP16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
		return nil

	case gguf.TypeQ8_0:
		if n%32 != 0 {
			return fmt.Errorf("Q8_0 len %d not multiple of 32", n)
		}
		nb := n / 32
		if len(src) < nb*34 {
			return fmt.Errorf("Q8_0 src too short: %d < %d", len(src), nb*34)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*34 : b*34+34]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			out := dst[b*32 : b*32+32]
			for j := 0; j < 32; j++ {
				out[j] = d * float32(int8(blk[2+j]))
			}
		}
		return nil

	case gguf.TypeQ5_0:
		if n%32 != 0 {
			return fmt.Errorf("Q5_0 len %d not multiple of 32", n)
		}
		nb := n / 32
		if len(src) < nb*22 {
			return fmt.Errorf("Q5_0 src too short: %d < %d", len(src), nb*22)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*22 : b*22+22]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qh := binary.LittleEndian.Uint32(blk[2:6])
			qs := blk[6:22]
			out := dst[b*32 : b*32+32]
			for j := 0; j < 16; j++ {
				xh0 := ((qh >> uint(j)) & 1) << 4
				xh1 := ((qh >> uint(j+16)) & 1) << 4
				q0 := int32((uint32(qs[j]&0x0F) | xh0)) - 16
				q1 := int32((uint32(qs[j]>>4) | xh1)) - 16
				out[j] = d * float32(q0)
				out[j+16] = d * float32(q1)
			}
		}
		return nil

	case gguf.TypeQ6_K:
		if n%256 != 0 {
			return fmt.Errorf("Q6_K len %d not multiple of 256", n)
		}
		nb := n / 256
		if len(src) < nb*210 {
			return fmt.Errorf("Q6_K src too short: %d < %d", len(src), nb*210)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*210 : b*210+210]
			ql := blk[0:128]
			qh := blk[128:192]
			sc := blk[192:208]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
			y := dst[b*256 : b*256+256]
			for half := 0; half < 2; half++ {
				qlH := ql[half*64:]
				qhH := qh[half*32:]
				scH := sc[half*8:]
				yH := y[half*128:]
				for l := 0; l < 32; l++ {
					is := l / 16
					q1 := int32((qlH[l]&0xF)|(((qhH[l]>>0)&3)<<4)) - 32
					q2 := int32((qlH[l+32]&0xF)|(((qhH[l]>>2)&3)<<4)) - 32
					q3 := int32((qlH[l]>>4)|(((qhH[l]>>4)&3)<<4)) - 32
					q4 := int32((qlH[l+32]>>4)|(((qhH[l]>>6)&3)<<4)) - 32
					yH[l+0] = d * float32(int8(scH[is+0])) * float32(q1)
					yH[l+32] = d * float32(int8(scH[is+2])) * float32(q2)
					yH[l+64] = d * float32(int8(scH[is+4])) * float32(q3)
					yH[l+96] = d * float32(int8(scH[is+6])) * float32(q4)
				}
			}
		}
		return nil

	case gguf.TypeIQ4_NL:
		if n%32 != 0 {
			return fmt.Errorf("IQ4_NL len %d not multiple of 32", n)
		}
		nb := n / 32
		if len(src) < nb*18 {
			return fmt.Errorf("IQ4_NL src too short: %d < %d", len(src), nb*18)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*18 : b*18+18]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:18]
			out := dst[b*32 : b*32+32]
			// CRITICAL: split-half nibble order!
			for j := 0; j < 16; j++ {
				out[j] = d * float32(kvaluesIQ4NL[qs[j]&0x0F])
				out[j+16] = d * float32(kvaluesIQ4NL[qs[j]>>4])
			}
		}
		return nil

	case gguf.TypeIQ4_XS:
		if n%256 != 0 {
			return fmt.Errorf("IQ4_XS len %d not multiple of 256", n)
		}
		nb := n / 256
		if len(src) < nb*136 {
			return fmt.Errorf("IQ4_XS src too short: %d < %d", len(src), nb*136)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*136 : b*136+136]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			scalesH := binary.LittleEndian.Uint16(blk[2:4])
			scalesL := blk[4:8]
			qs := blk[8:136]
			y := dst[b*256 : b*256+256]
			for ib := 0; ib < 8; ib++ {
				ls := int((scalesL[ib/2]>>uint(4*(ib%2)))&0x0F) | int(((scalesH>>uint(2*ib))&3)<<4)
				dl := d * float32(ls-32)
				qSub := qs[ib*16 : ib*16+16]
				ySub := y[ib*32 : ib*32+32]
				for j := 0; j < 16; j++ {
					ySub[j] = dl * float32(kvaluesIQ4NL[qSub[j]&0x0F])
					ySub[j+16] = dl * float32(kvaluesIQ4NL[qSub[j]>>4])
				}
			}
		}
		return nil

	case gguf.TypeQ2_0:
		if n%64 != 0 {
			return fmt.Errorf("Q2_0 len %d not multiple of 64", n)
		}
		nb := n / 64
		if len(src) < nb*18 {
			return fmt.Errorf("Q2_0 src too short: %d < %d", len(src), nb*18)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*18 : b*18+18]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:18]
			out := dst[b*64 : b*64+64]
			for j := 0; j < 16; j++ {
				v := qs[j]
				out[4*j+0] = d * float32(int32((v>>0)&3)-1)
				out[4*j+1] = d * float32(int32((v>>2)&3)-1)
				out[4*j+2] = d * float32(int32((v>>4)&3)-1)
				out[4*j+3] = d * float32(int32((v>>6)&3)-1)
			}
		}
		return nil

	case gguf.TypeIQ2_XXS:
		if n%256 != 0 {
			return fmt.Errorf("IQ2_XXS len %d not multiple of 256", n)
		}
		nb := n / 256
		if len(src) < nb*66 {
			return fmt.Errorf("IQ2_XXS src too short: %d < %d", len(src), nb*66)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*66 : b*66+66]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:66]
			y := dst[b*256 : b*256+256]
			for ib32 := 0; ib32 < 8; ib32++ {
				sub := qs[ib32*8 : ib32*8+8]
				aux1 := binary.LittleEndian.Uint32(sub[4:8])
				db := d * (0.5 + float32(aux1>>28)) * 0.25
				for l := 0; l < 4; l++ {
					gridVal := iq2xxsGrid[sub[l]]
					signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
					base := ib32*32 + l*8
					for j := 0; j < 8; j++ {
						mag := float32((gridVal >> uint(8*j)) & 0xFF)
						if (signs & kmaskIQ2XS[j]) != 0 {
							y[base+j] = -db * mag
						} else {
							y[base+j] = db * mag
						}
					}
				}
			}
		}
		return nil

	case gguf.TypeIQ2_S:
		if n%256 != 0 {
			return fmt.Errorf("IQ2_S len %d not multiple of 256", n)
		}
		nb := n / 256
		if len(src) < nb*82 {
			return fmt.Errorf("IQ2_S src too short: %d < %d", len(src), nb*82)
		}
		for b := 0; b < nb; b++ {
			blk := src[b*82 : b*82+82]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:34]
			signsAll := blk[34:66]
			qh := blk[66:74]
			scales := blk[74:82]
			y := dst[b*256 : b*256+256]
			for ib32 := 0; ib32 < 8; ib32++ {
				db0 := d * (0.5 + float32(scales[ib32]&0x0F)) * 0.25
				db1 := d * (0.5 + float32(scales[ib32]>>4)) * 0.25
				qhi := uint32(qh[ib32])
				for l := 0; l < 4; l++ {
					dl := db0
					if l >= 2 {
						dl = db1
					}
					idx := uint32(qs[ib32*4+l]) | ((qhi << uint(8-2*l)) & 0x300)
					gridVal := iq2sGrid[idx]
					signByte := signsAll[ib32*4+l]
					base := ib32*32 + l*8
					for j := 0; j < 8; j++ {
						mag := float32((gridVal >> uint(8*j)) & 0xFF)
						if (signByte & kmaskIQ2XS[j]) != 0 {
							y[base+j] = -dl * mag
						} else {
							y[base+j] = dl * mag
						}
					}
				}
			}
		}
		return nil

	default:
		return fmt.Errorf("unsupported quantization type %s", typ)
	}
}

// DotF32 computes the exact dot product between a quantized row w of type typ and FP32 vector x.
func DotF32(typ gguf.TensorType, w []byte, x []float32) float32 {
	n := len(x)
	var sum float32
	switch typ {
	case gguf.TypeF32:
		for i := 0; i < n; i++ {
			sum += math.Float32frombits(binary.LittleEndian.Uint32(w[i*4:])) * x[i]
		}
		return sum

	case gguf.TypeBF16:
		for i := 0; i < n; i++ {
			sum += BF16ToF32(binary.LittleEndian.Uint16(w[i*2:])) * x[i]
		}
		return sum

	case gguf.TypeF16:
		for i := 0; i < n; i++ {
			sum += FP16ToF32(binary.LittleEndian.Uint16(w[i*2:])) * x[i]
		}
		return sum

	case gguf.TypeQ8_0:
		nb := n / 32
		for b := 0; b < nb; b++ {
			blk := w[b*34 : b*34+34]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			xb := x[b*32 : b*32+32]
			var s float32
			for j := 0; j < 32; j++ {
				s += float32(int8(blk[2+j])) * xb[j]
			}
			sum += d * s
		}
		return sum

	case gguf.TypeQ5_0:
		nb := n / 32
		for b := 0; b < nb; b++ {
			blk := w[b*22 : b*22+22]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qh := binary.LittleEndian.Uint32(blk[2:6])
			qs := blk[6:22]
			xb := x[b*32 : b*32+32]
			var s float32
			for j := 0; j < 16; j++ {
				xh0 := ((qh >> uint(j)) & 1) << 4
				xh1 := ((qh >> uint(j+16)) & 1) << 4
				q0 := int32(uint32(qs[j]&0x0F)|xh0) - 16
				q1 := int32(uint32(qs[j]>>4)|xh1) - 16
				s += float32(q0)*xb[j] + float32(q1)*xb[j+16]
			}
			sum += d * s
		}
		return sum

	case gguf.TypeQ6_K:
		nb := n / 256
		for b := 0; b < nb; b++ {
			blk := w[b*210 : b*210+210]
			ql := blk[0:128]
			qh := blk[128:192]
			sc := blk[192:208]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
			xb := x[b*256 : b*256+256]
			var bs float32
			for half := 0; half < 2; half++ {
				qlH := ql[half*64:]
				qhH := qh[half*32:]
				scH := sc[half*8:]
				xH := xb[half*128:]
				for l := 0; l < 32; l++ {
					is := l / 16
					q1 := int32((qlH[l]&0xF)|(((qhH[l]>>0)&3)<<4)) - 32
					q2 := int32((qlH[l+32]&0xF)|(((qhH[l]>>2)&3)<<4)) - 32
					q3 := int32((qlH[l]>>4)|(((qhH[l]>>4)&3)<<4)) - 32
					q4 := int32((qlH[l+32]>>4)|(((qhH[l]>>6)&3)<<4)) - 32
					bs += float32(int8(scH[is+0]))*float32(q1)*xH[l+0] +
						float32(int8(scH[is+2]))*float32(q2)*xH[l+32] +
						float32(int8(scH[is+4]))*float32(q3)*xH[l+64] +
						float32(int8(scH[is+6]))*float32(q4)*xH[l+96]
				}
			}
			sum += d * bs
		}
		return sum

	case gguf.TypeIQ4_NL:
		nb := n / 32
		for b := 0; b < nb; b++ {
			blk := w[b*18 : b*18+18]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:18]
			xb := x[b*32 : b*32+32]
			var s float32
			for j := 0; j < 16; j++ {
				s += float32(kvaluesIQ4NL[qs[j]&0x0F])*xb[j] +
					float32(kvaluesIQ4NL[qs[j]>>4])*xb[j+16]
			}
			sum += d * s
		}
		return sum

	case gguf.TypeIQ4_XS:
		nb := n / 256
		for b := 0; b < nb; b++ {
			blk := w[b*136 : b*136+136]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			scalesH := binary.LittleEndian.Uint16(blk[2:4])
			scalesL := blk[4:8]
			qs := blk[8:136]
			xb := x[b*256 : b*256+256]
			for ib := 0; ib < 8; ib++ {
				ls := int((scalesL[ib/2]>>uint(4*(ib%2)))&0x0F) | int(((scalesH>>uint(2*ib))&3)<<4)
				dl := d * float32(ls-32)
				qSub := qs[ib*16 : ib*16+16]
				xSub := xb[ib*32 : ib*32+32]
				var s float32
				for j := 0; j < 16; j++ {
					s += float32(kvaluesIQ4NL[qSub[j]&0x0F])*xSub[j] +
						float32(kvaluesIQ4NL[qSub[j]>>4])*xSub[j+16]
				}
				sum += dl * s
			}
		}
		return sum

	case gguf.TypeQ2_0:
		nb := n / 64
		for b := 0; b < nb; b++ {
			blk := w[b*18 : b*18+18]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:18]
			xb := x[b*64 : b*64+64]
			var s float32
			for j := 0; j < 16; j++ {
				v := qs[j]
				s += float32(int32((v>>0)&3)-1)*xb[4*j+0] +
					float32(int32((v>>2)&3)-1)*xb[4*j+1] +
					float32(int32((v>>4)&3)-1)*xb[4*j+2] +
					float32(int32((v>>6)&3)-1)*xb[4*j+3]
			}
			sum += d * s
		}
		return sum

	case gguf.TypeIQ2_XXS:
		nb := n / 256
		for b := 0; b < nb; b++ {
			blk := w[b*66 : b*66+66]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:66]
			xb := x[b*256 : b*256+256]
			for ib32 := 0; ib32 < 8; ib32++ {
				sub := qs[ib32*8 : ib32*8+8]
				aux1 := binary.LittleEndian.Uint32(sub[4:8])
				db := d * (0.5 + float32(aux1>>28)) * 0.25
				var s float32
				for l := 0; l < 4; l++ {
					gridVal := iq2xxsGrid[sub[l]]
					signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
					xSub := xb[ib32*32+l*8:]
					for j := 0; j < 8; j++ {
						mag := float32((gridVal >> uint(8*j)) & 0xFF)
						if (signs & kmaskIQ2XS[j]) != 0 {
							s -= mag * xSub[j]
						} else {
							s += mag * xSub[j]
						}
					}
				}
				sum += db * s
			}
		}
		return sum

	case gguf.TypeIQ2_S:
		nb := n / 256
		for b := 0; b < nb; b++ {
			blk := w[b*82 : b*82+82]
			d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:34]
			signsAll := blk[34:66]
			qh := blk[66:74]
			scales := blk[74:82]
			xb := x[b*256 : b*256+256]
			for ib32 := 0; ib32 < 8; ib32++ {
				db0 := d * (0.5 + float32(scales[ib32]&0x0F)) * 0.25
				db1 := d * (0.5 + float32(scales[ib32]>>4)) * 0.25
				qhi := uint32(qh[ib32])
				for l := 0; l < 4; l++ {
					dl := db0
					if l >= 2 {
						dl = db1
					}
					idx := uint32(qs[ib32*4+l]) | ((qhi << uint(8-2*l)) & 0x300)
					gridVal := iq2sGrid[idx]
					signByte := signsAll[ib32*4+l]
					xSub := xb[ib32*32+l*8:]
					var s float32
					for j := 0; j < 8; j++ {
						mag := float32((gridVal >> uint(8*j)) & 0xFF)
						if (signByte & kmaskIQ2XS[j]) != 0 {
							s -= mag * xSub[j]
						} else {
							s += mag * xSub[j]
						}
					}
					sum += dl * s
				}
			}
		}
		return sum
	}
	return 0
}

// MatVecF32 computes y[r] = dot(W[r, 0:cols], x) for r in [0, rows), parallelized across CPU cores.
func MatVecF32(typ gguf.TensorType, wBytes []byte, rows, cols int, x []float32, y []float32) {
	qk, bb, ok := typ.BlockSpec()
	if !ok {
		panic(fmt.Sprintf("unsupported tensor type %s", typ))
	}
	rowBytes := (cols / int(qk)) * int(bb)

	workers := runtime.NumCPU()
	if workers > 12 {
		workers = 12
	}
	if rows < 64 || workers <= 1 {
		for r := 0; r < rows; r++ {
			y[r] = DotF32(typ, wBytes[r*rowBytes:(r+1)*rowBytes], x)
		}
		return
	}

	var wg sync.WaitGroup
	chunk := (rows + workers - 1) / workers
	for w := 0; w < workers; w++ {
		r0 := w * chunk
		if r0 >= rows {
			break
		}
		r1 := r0 + chunk
		if r1 > rows {
			r1 = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for r := start; r < end; r++ {
				y[r] = DotF32(typ, wBytes[r*rowBytes:(r+1)*rowBytes], x)
			}
		}(r0, r1)
	}
	wg.Wait()
}
