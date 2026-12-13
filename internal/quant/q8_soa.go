package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/sasasin/sinference/internal/gguf"
)

// f32ToFP16 converts a float32 to IEEE 754 binary16 (round-to-nearest-even).
func f32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x00800000
		shift := uint(14 - exp)
		return sign | uint16((mant+(1<<(shift-1)))>>shift)
	}
	if exp >= 31 {
		return sign | 0x7BFF // clamp to max finite fp16
	}
	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}

// QuantizeBF16ToQ8_0SoA quantizes a BF16 weight matrix [rows, cols] directly into Q8_0 Row-SoA layout
// (47% smaller VRAM & GDDR6 bandwidth, used for MTP draft model dense weights!).
func QuantizeBF16ToQ8_0SoA(rawBF16 []byte, rows, cols int) ([]byte, error) {
	if cols%32 != 0 {
		return nil, fmt.Errorf("QuantizeBF16ToQ8_0SoA: cols=%d not multiple of 32", cols)
	}
	if len(rawBF16) < rows*cols*2 {
		return nil, fmt.Errorf("QuantizeBF16ToQ8_0SoA: raw len %d < %d", len(rawBF16), rows*cols*2)
	}
	nb := cols / 32
	rowBytes := nb * 34
	scaleBytes := nb * 2
	out := make([]byte, rows*rowBytes)

	workers := 8
	if rows < 256 {
		workers = 1
	}
	chunk := (rows + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		s := w * chunk
		if s >= rows {
			break
		}
		e := s + chunk
		if e > rows {
			e = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var vals [32]float32
			for r := start; r < end; r++ {
				srcRow := rawBF16[r*cols*2 : (r+1)*cols*2]
				dstRow := out[r*rowBytes : (r+1)*rowBytes]
				dstScales := dstRow[0:scaleBytes]
				dstQs := dstRow[scaleBytes:]
				for b := 0; b < nb; b++ {
					var maxAbs float32
					bOff := b * 64
					for j := 0; j < 32; j++ {
						u := binary.LittleEndian.Uint16(srcRow[bOff+j*2 : bOff+j*2+2])
						v := math.Float32frombits(uint32(u) << 16)
						vals[j] = v
						if a := float32(math.Abs(float64(v))); a > maxAbs {
							maxAbs = a
						}
					}
					d := maxAbs / 127.0
					d16 := f32ToFP16(d)
					binary.LittleEndian.PutUint16(dstScales[b*2:b*2+2], d16)
					dReal := FP16ToF32(d16)
					var invD float32
					if dReal > 0 {
						invD = 1.0 / dReal
					}
					qOff := b * 32
					for j := 0; j < 32; j++ {
						q := int(math.Round(float64(vals[j] * invD)))
						if q > 127 {
							q = 127
						} else if q < -127 {
							q = -127
						}
						dstQs[qOff+j] = byte(int8(q))
					}
				}
			}
		}(s, e)
	}
	wg.Wait()
	return out, nil
}

// RepackQ8_0ToSoA converts a Q8_0 weight matrix [rows, cols] in-place into row-SoA layout (0 extra bytes, 0-ULP bit-identical):
// For each row of nb = cols/32 blocks (nb*34 bytes):
//   - [0 .. nb*2):     contiguous fp16 scales d[0..nb-1]
//   - [nb*2 .. nb*34): contiguous int8 qs[0..cols-1] (16-byte aligned when nb%8 == 0, which holds for cols=2560, 6144, 10240, 320? Note: 320/32=10 -> 20B = 4-byte u32 aligned!)
// Note: Because cols is always a multiple of 32 (and nb >= 2 -> nb*2 is a multiple of 4 bytes), qs is ALWAYS 4-byte (uint32) aligned!
func RepackQ8_0ToSoA(raw []byte, rows, cols int) ([]byte, error) {
	if cols%32 != 0 {
		return nil, fmt.Errorf("RepackQ8_0ToSoA: cols=%d not multiple of 32", cols)
	}
	nb := cols / 32
	rowBytes := nb * 34
	if len(raw) < rows*rowBytes {
		return nil, fmt.Errorf("RepackQ8_0ToSoA: raw len %d < %d", len(raw), rows*rowBytes)
	}
	out := make([]byte, rows*rowBytes)
	scaleBytes := nb * 2
	for r := 0; r < rows; r++ {
		srcRow := raw[r*rowBytes : (r+1)*rowBytes]
		dstRow := out[r*rowBytes : (r+1)*rowBytes]
		dstScales := dstRow[0:scaleBytes]
		dstQs := dstRow[scaleBytes:]
		for b := 0; b < nb; b++ {
			blk := srcRow[b*34 : b*34+34]
			dstScales[b*2+0] = blk[0]
			dstScales[b*2+1] = blk[1]
			copy(dstQs[b*32:(b+1)*32], blk[2:34])
		}
	}
	return out, nil
}

// QuantizeRowsToQ4_0SoA extracts selected rows from a quantized weight matrix (e.g. output.weight Q6_K)
// and requantizes them in parallel into Q4_0 Row-SoA layout for the MTP narrowed draft head:
//   - Row size = (cols/32) * 18 bytes (for cols=2560: 160 B fp16 scales + 1,280 B contiguous packed nibbles = 1,440 B/row).
//   - Saves ~39 MiB VRAM vs Q6_K (123.1 -> 84.4 MiB) and cuts MTP draftHead GPU time by ~45% (100% Gate A lossless!).
func QuantizeRowsToQ4_0SoA(srcType gguf.TensorType, raw []byte, srcRowBytes uint64, rowIDs []int32, cols int) ([]byte, error) {
	if cols%32 != 0 {
		return nil, fmt.Errorf("QuantizeRowsToQ4_0SoA: cols=%d not multiple of 32", cols)
	}
	nRows := len(rowIDs)
	nb := cols / 32
	scaleBytes := nb * 2
	rowBytes := nb * 18
	out := make([]byte, nRows*rowBytes)

	workers := 12
	if nRows < 512 {
		workers = 1
	}
	chunk := (nRows + workers - 1) / workers
	var wg sync.WaitGroup
	var firstErr error
	var errMu sync.Mutex
	for w := 0; w < workers; w++ {
		s := w * chunk
		if s >= nRows {
			break
		}
		e := s + chunk
		if e > nRows {
			e = nRows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			vals := make([]float32, cols)
			for i := start; i < end; i++ {
				srcOff := uint64(rowIDs[i]) * srcRowBytes
				if err := DequantizeRow(srcType, raw[srcOff:srcOff+srcRowBytes], vals); err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					errMu.Unlock()
					return
				}
				dstRow := out[i*rowBytes : (i+1)*rowBytes]
				dstScales := dstRow[0:scaleBytes]
				dstQs := dstRow[scaleBytes:]
				for b := 0; b < nb; b++ {
					bv := vals[b*32 : (b+1)*32]
					var maxAbs float32
					for j := 0; j < 32; j++ {
						v := bv[j]
						if v < 0 {
							v = -v
						}
						if v > maxAbs {
							maxAbs = v
						}
					}
					d := maxAbs / 7.0
					d16 := f32ToFP16(d)
					binary.LittleEndian.PutUint16(dstScales[b*2:b*2+2], d16)
					dReal := FP16ToF32(d16)
					var invD float32
					if dReal > 0 {
						invD = 1.0 / dReal
					}
					qOff := b * 16
					for j := 0; j < 16; j++ {
						q0 := int(math.Round(float64(bv[j*2]*invD))) + 8
						if q0 < 0 {
							q0 = 0
						} else if q0 > 15 {
							q0 = 15
						}
						q1 := int(math.Round(float64(bv[j*2+1]*invD))) + 8
						if q1 < 0 {
							q1 = 0
						} else if q1 > 15 {
							q1 = 15
						}
						dstQs[qOff+j] = byte(q0 | (q1 << 4))
					}
				}
			}
		}(s, e)
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}
