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
	switch typ {
	case gguf.TypeF32, gguf.TypeBF16, gguf.TypeF16:
		return dequantizeFloatRow(typ, src, dst)
	case gguf.TypeQ8_0:
		return dequantizeQ8_0Row(src, dst)
	case gguf.TypeQ5_0:
		return dequantizeQ5_0Row(src, dst)
	case gguf.TypeQ6_K:
		return dequantizeQ6_KRow(src, dst)
	case gguf.TypeIQ4_NL:
		return dequantizeIQ4_NLRow(src, dst)
	case gguf.TypeIQ4_XS:
		return dequantizeIQ4_XSRow(src, dst)
	case gguf.TypeQ2_0:
		return dequantizeQ2_0Row(src, dst)
	case gguf.TypeIQ2_XXS:
		return dequantizeIQ2_XXSRow(src, dst)
	case gguf.TypeIQ2_S:
		return dequantizeIQ2_SRow(src, dst)
	default:
		return fmt.Errorf("unsupported quantization type %s", typ)
	}
}

func dequantizeFloatRow(typ gguf.TensorType, src []byte, dst []float32) error {
	n := len(dst)
	switch typ {
	case gguf.TypeF32:
		if len(src) < n*4 {
			return fmt.Errorf("F32 src too short: %d < %d", len(src), n*4)
		}
		for i := range n {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
		}
	case gguf.TypeBF16:
		if len(src) < n*2 {
			return fmt.Errorf("BF16 src too short: %d < %d", len(src), n*2)
		}
		for i := range n {
			dst[i] = BF16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
	case gguf.TypeF16:
		if len(src) < n*2 {
			return fmt.Errorf("F16 src too short: %d < %d", len(src), n*2)
		}
		for i := range n {
			dst[i] = FP16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
	}
	return nil
}

func dequantizeQ8_0Row(src []byte, dst []float32) error {
	n := len(dst)
	if n%32 != 0 {
		return fmt.Errorf("Q8_0 len %d not multiple of 32", n)
	}
	nb := n / 32
	if len(src) < nb*34 {
		return fmt.Errorf("Q8_0 src too short: %d < %d", len(src), nb*34)
	}
	for b := range nb {
		blk := src[b*34 : b*34+34]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		out := dst[b*32 : b*32+32]
		for j := range 32 {
			out[j] = d * float32(int8(blk[2+j]))
		}
	}
	return nil
}

func dequantizeQ5_0Row(src []byte, dst []float32) error {
	n := len(dst)
	if n%32 != 0 {
		return fmt.Errorf("Q5_0 len %d not multiple of 32", n)
	}
	nb := n / 32
	if len(src) < nb*22 {
		return fmt.Errorf("Q5_0 src too short: %d < %d", len(src), nb*22)
	}
	for b := range nb {
		blk := src[b*22 : b*22+22]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qh := binary.LittleEndian.Uint32(blk[2:6])
		qs := blk[6:22]
		out := dst[b*32 : b*32+32]
		for j := range 16 {
			xh0 := ((qh >> uint(j)) & 1) << 4
			xh1 := ((qh >> uint(j+16)) & 1) << 4
			out[j] = d * float32(int32(uint32(qs[j]&0x0F)|xh0)-16)
			out[j+16] = d * float32(int32(uint32(qs[j]>>4)|xh1)-16)
		}
	}
	return nil
}

func dequantizeQ6_KRow(src []byte, dst []float32) error {
	n := len(dst)
	if n%256 != 0 {
		return fmt.Errorf("Q6_K len %d not multiple of 256", n)
	}
	nb := n / 256
	if len(src) < nb*210 {
		return fmt.Errorf("Q6_K src too short: %d < %d", len(src), nb*210)
	}
	for b := range nb {
		blk := src[b*210 : b*210+210]
		ql, qh, sc := blk[0:128], blk[128:192], blk[192:208]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
		y := dst[b*256 : b*256+256]
		for half := range 2 {
			dequantizeQ6_KHalf(ql[half*64:], qh[half*32:], sc[half*8:], d, y[half*128:])
		}
	}
	return nil
}

func dequantizeQ6_KHalf(qlH, qhH, scH []byte, d float32, yH []float32) {
	for l := range 32 {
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

func dequantizeIQ4_NLRow(src []byte, dst []float32) error {
	n := len(dst)
	if n%32 != 0 {
		return fmt.Errorf("IQ4_NL len %d not multiple of 32", n)
	}
	nb := n / 32
	if len(src) < nb*18 {
		return fmt.Errorf("IQ4_NL src too short: %d < %d", len(src), nb*18)
	}
	for b := range nb {
		blk := src[b*18 : b*18+18]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs := blk[2:18]
		out := dst[b*32 : b*32+32]
		for j := range 16 {
			out[j] = d * float32(kvaluesIQ4NL[qs[j]&0x0F])
			out[j+16] = d * float32(kvaluesIQ4NL[qs[j]>>4])
		}
	}
	return nil
}

func dequantizeIQ4_XSRow(src []byte, dst []float32) error {
	n := len(dst)
	if n%256 != 0 {
		return fmt.Errorf("IQ4_XS len %d not multiple of 256", n)
	}
	nb := n / 256
	if len(src) < nb*136 {
		return fmt.Errorf("IQ4_XS src too short: %d < %d", len(src), nb*136)
	}
	for b := range nb {
		blk := src[b*136 : b*136+136]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		scalesH := binary.LittleEndian.Uint16(blk[2:4])
		scalesL, qs := blk[4:8], blk[8:136]
		y := dst[b*256 : b*256+256]
		for ib := range 8 {
			ls := int((scalesL[ib/2]>>uint(4*(ib%2)))&0x0F) | int(((scalesH>>uint(2*ib))&3)<<4)
			dl := d * float32(ls-32)
			qSub, ySub := qs[ib*16:ib*16+16], y[ib*32:ib*32+32]
			for j := range 16 {
				ySub[j] = dl * float32(kvaluesIQ4NL[qSub[j]&0x0F])
				ySub[j+16] = dl * float32(kvaluesIQ4NL[qSub[j]>>4])
			}
		}
	}
	return nil
}

func dequantizeQ2_0Row(src []byte, dst []float32) error {
	n := len(dst)
	if n%64 != 0 {
		return fmt.Errorf("Q2_0 len %d not multiple of 64", n)
	}
	nb := n / 64
	if len(src) < nb*18 {
		return fmt.Errorf("Q2_0 src too short: %d < %d", len(src), nb*18)
	}
	for b := range nb {
		blk := src[b*18 : b*18+18]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs, out := blk[2:18], dst[b*64:b*64+64]
		for j := range 16 {
			v := qs[j]
			out[4*j+0] = d * float32(int32((v>>0)&3)-1)
			out[4*j+1] = d * float32(int32((v>>2)&3)-1)
			out[4*j+2] = d * float32(int32((v>>4)&3)-1)
			out[4*j+3] = d * float32(int32((v>>6)&3)-1)
		}
	}
	return nil
}

func dequantizeIQ2_XXSRow(src []byte, dst []float32) error {
	n := len(dst)
	if n%256 != 0 {
		return fmt.Errorf("IQ2_XXS len %d not multiple of 256", n)
	}
	nb := n / 256
	if len(src) < nb*66 {
		return fmt.Errorf("IQ2_XXS src too short: %d < %d", len(src), nb*66)
	}
	for b := range nb {
		blk := src[b*66 : b*66+66]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs, y := blk[2:66], dst[b*256:b*256+256]
		for ib32 := range 8 {
			dequantizeIQ2_XXSSub(qs[ib32*8:ib32*8+8], d, y[ib32*32:ib32*32+32])
		}
	}
	return nil
}

func dequantizeIQ2_XXSSub(sub []byte, d float32, y []float32) {
	aux1 := binary.LittleEndian.Uint32(sub[4:8])
	db := d * (0.5 + float32(aux1>>28)) * 0.25
	for l := range 4 {
		gridVal := iq2xxsGrid[sub[l]]
		signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
		for j := range 8 {
			mag := float32((gridVal >> uint(8*j)) & 0xFF)
			if (signs & kmaskIQ2XS[j]) != 0 {
				y[l*8+j] = -db * mag
			} else {
				y[l*8+j] = db * mag
			}
		}
	}
}

func dequantizeIQ2_SRow(src []byte, dst []float32) error {
	n := len(dst)
	if n%256 != 0 {
		return fmt.Errorf("IQ2_S len %d not multiple of 256", n)
	}
	nb := n / 256
	if len(src) < nb*82 {
		return fmt.Errorf("IQ2_S src too short: %d < %d", len(src), nb*82)
	}
	for b := range nb {
		blk := src[b*82 : b*82+82]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		y := dst[b*256 : b*256+256]
		for ib32 := range 8 {
			dequantizeIQ2_SSub(blk, ib32, d, y[ib32*32:ib32*32+32])
		}
	}
	return nil
}

func dequantizeIQ2_SSub(blk []byte, ib32 int, d float32, y []float32) {
	qs, signsAll, qh, scales := blk[2:34], blk[34:66], blk[66:74], blk[74:82]
	db0 := d * (0.5 + float32(scales[ib32]&0x0F)) * 0.25
	db1 := d * (0.5 + float32(scales[ib32]>>4)) * 0.25
	qhi := uint32(qh[ib32])
	for l := range 4 {
		dl := db0
		if l >= 2 {
			dl = db1
		}
		idx := uint32(qs[ib32*4+l]) | ((qhi << uint(8-2*l)) & 0x300)
		gridVal := iq2sGrid[idx]
		signByte := signsAll[ib32*4+l]
		for j := range 8 {
			mag := float32((gridVal >> uint(8*j)) & 0xFF)
			if (signByte & kmaskIQ2XS[j]) != 0 {
				y[l*8+j] = -dl * mag
			} else {
				y[l*8+j] = dl * mag
			}
		}
	}
}

func DotF32(typ gguf.TensorType, w []byte, x []float32) float32 {
	switch typ {
	case gguf.TypeF32:
		return dotF32Raw(w, x)
	case gguf.TypeBF16:
		return dotBF16(w, x)
	case gguf.TypeF16:
		return dotF16(w, x)
	case gguf.TypeQ8_0:
		return dotQ8_0(w, x)
	case gguf.TypeQ5_0:
		return dotQ5_0(w, x)
	case gguf.TypeQ6_K:
		return dotQ6_K(w, x)
	case gguf.TypeIQ4_NL:
		return dotIQ4_NL(w, x)
	case gguf.TypeIQ4_XS:
		return dotIQ4_XS(w, x)
	case gguf.TypeQ2_0:
		return dotQ2_0(w, x)
	case gguf.TypeIQ2_XXS:
		return dotIQ2_XXS(w, x)
	case gguf.TypeIQ2_S:
		return dotIQ2_S(w, x)
	default:
		return 0
	}
}

func dotF32Raw(w []byte, x []float32) float32 {
	var sum float32
	for i := range x {
		sum += math.Float32frombits(binary.LittleEndian.Uint32(w[i*4:])) * x[i]
	}
	return sum
}

func dotBF16(w []byte, x []float32) float32 {
	var sum float32
	for i := range x {
		sum += BF16ToF32(binary.LittleEndian.Uint16(w[i*2:])) * x[i]
	}
	return sum
}

func dotF16(w []byte, x []float32) float32 {
	var sum float32
	for i := range x {
		sum += FP16ToF32(binary.LittleEndian.Uint16(w[i*2:])) * x[i]
	}
	return sum
}

func dotQ8_0(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 32 {
		blk := w[b*34 : b*34+34]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		xb := x[b*32 : b*32+32]
		var s float32
		for j := range 32 {
			s += float32(int8(blk[2+j])) * xb[j]
		}
		sum += d * s
	}
	return sum
}

func dotQ5_0(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 32 {
		blk := w[b*22 : b*22+22]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qh := binary.LittleEndian.Uint32(blk[2:6])
		qs, xb := blk[6:22], x[b*32:b*32+32]
		var s float32
		for j := range 16 {
			xh0 := ((qh >> uint(j)) & 1) << 4
			xh1 := ((qh >> uint(j+16)) & 1) << 4
			s += float32(int32(uint32(qs[j]&0x0F)|xh0)-16)*xb[j] +
				float32(int32(uint32(qs[j]>>4)|xh1)-16)*xb[j+16]
		}
		sum += d * s
	}
	return sum
}

func dotQ6_K(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 256 {
		blk := w[b*210 : b*210+210]
		ql, qh, sc := blk[0:128], blk[128:192], blk[192:208]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[208:210]))
		xb := x[b*256 : b*256+256]
		var bs float32
		for half := range 2 {
			qlH, qhH, scH, xH := ql[half*64:], qh[half*32:], sc[half*8:], xb[half*128:]
			for l := range 32 {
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
}

func dotIQ4_NL(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 32 {
		blk := w[b*18 : b*18+18]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs, xb := blk[2:18], x[b*32:b*32+32]
		var s float32
		for j := range 16 {
			s += float32(kvaluesIQ4NL[qs[j]&0x0F])*xb[j] +
				float32(kvaluesIQ4NL[qs[j]>>4])*xb[j+16]
		}
		sum += d * s
	}
	return sum
}

func dotIQ4_XS(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 256 {
		blk := w[b*136 : b*136+136]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		scalesH := binary.LittleEndian.Uint16(blk[2:4])
		scalesL, qs, xb := blk[4:8], blk[8:136], x[b*256:b*256+256]
		for ib := range 8 {
			ls := int((scalesL[ib/2]>>uint(4*(ib%2)))&0x0F) | int(((scalesH>>uint(2*ib))&3)<<4)
			dl := d * float32(ls-32)
			qSub, xSub := qs[ib*16:ib*16+16], xb[ib*32:ib*32+32]
			var s float32
			for j := range 16 {
				s += float32(kvaluesIQ4NL[qSub[j]&0x0F])*xSub[j] +
					float32(kvaluesIQ4NL[qSub[j]>>4])*xSub[j+16]
			}
			sum += dl * s
		}
	}
	return sum
}

func dotQ2_0(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 64 {
		blk := w[b*18 : b*18+18]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs, xb := blk[2:18], x[b*64:b*64+64]
		var s float32
		for j := range 16 {
			v := qs[j]
			s += float32(int32((v>>0)&3)-1)*xb[4*j+0] +
				float32(int32((v>>2)&3)-1)*xb[4*j+1] +
				float32(int32((v>>4)&3)-1)*xb[4*j+2] +
				float32(int32((v>>6)&3)-1)*xb[4*j+3]
		}
		sum += d * s
	}
	return sum
}

func dotIQ2_XXS(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 256 {
		blk := w[b*66 : b*66+66]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs, xb := blk[2:66], x[b*256:b*256+256]
		for ib32 := range 8 {
			sum += dotIQ2_XXSSub(qs[ib32*8:ib32*8+8], d, xb[ib32*32:ib32*32+32])
		}
	}
	return sum
}

func dotIQ2_XXSSub(sub []byte, d float32, x []float32) float32 {
	aux1 := binary.LittleEndian.Uint32(sub[4:8])
	db := d * (0.5 + float32(aux1>>28)) * 0.25
	var s float32
	for l := range 4 {
		gridVal := iq2xxsGrid[sub[l]]
		signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
		for j := range 8 {
			mag := float32((gridVal >> uint(8*j)) & 0xFF)
			if (signs & kmaskIQ2XS[j]) != 0 {
				s -= mag * x[l*8+j]
			} else {
				s += mag * x[l*8+j]
			}
		}
	}
	return db * s
}

func dotIQ2_S(w []byte, x []float32) float32 {
	var sum float32
	for b := range len(x) / 256 {
		blk := w[b*82 : b*82+82]
		d := FP16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		xb := x[b*256 : b*256+256]
		for ib32 := range 8 {
			sum += dotIQ2_SSub(blk, ib32, d, xb[ib32*32:ib32*32+32])
		}
	}
	return sum
}

func dotIQ2_SSub(blk []byte, ib32 int, d float32, x []float32) float32 {
	qs, signsAll, qh, scales := blk[2:34], blk[34:66], blk[66:74], blk[74:82]
	db0 := d * (0.5 + float32(scales[ib32]&0x0F)) * 0.25
	db1 := d * (0.5 + float32(scales[ib32]>>4)) * 0.25
	qhi := uint32(qh[ib32])
	var total float32
	for l := range 4 {
		dl := db0
		if l >= 2 {
			dl = db1
		}
		idx := uint32(qs[ib32*4+l]) | ((qhi << uint(8-2*l)) & 0x300)
		gridVal := iq2sGrid[idx]
		signByte := signsAll[ib32*4+l]
		var s float32
		for j := range 8 {
			mag := float32((gridVal >> uint(8*j)) & 0xFF)
			if (signByte & kmaskIQ2XS[j]) != 0 {
				s -= mag * x[l*8+j]
			} else {
				s += mag * x[l*8+j]
			}
		}
		total += dl * s
	}
	return total
}

// MatVecF32 computes y[r] = dot(W[r, 0:cols], x) for r in [0, rows), parallelized across CPU cores.
func MatVecF32(typ gguf.TensorType, wBytes []byte, rows, cols int, x []float32, y []float32) {
	qk, bb, ok := typ.BlockSpec()
	if !ok {
		panic(fmt.Sprintf("unsupported tensor type %s", typ))
	}
	rowBytes := (cols / int(qk)) * int(bb)

	workers := min(runtime.NumCPU(), 12)
	if rows < 64 || workers <= 1 {
		for r := range rows {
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
		r1 := min(r0+chunk, rows)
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
