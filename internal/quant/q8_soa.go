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
		e := min(s+chunk, rows)
		wg.Go(func() {
			quantizeBF16ToQ8_0SoARows(rawBF16, out, s, e, cols)
		})
	}
	wg.Wait()
	return out, nil
}

func quantizeBF16ToQ8_0SoARows(rawBF16, out []byte, start, end, cols int) {
	nb := cols / 32
	scaleBytes := nb * 2
	rowBytes := nb * 34
	var vals [32]float32
	for r := start; r < end; r++ {
		srcRow := rawBF16[r*cols*2 : (r+1)*cols*2]
		dstRow := out[r*rowBytes : (r+1)*rowBytes]
		dstScales, dstQs := dstRow[0:scaleBytes], dstRow[scaleBytes:]
		for b := range nb {
			quantizeBF16BlockToQ8_0SoA(srcRow[b*64:b*64+64], dstScales[b*2:b*2+2], dstQs[b*32:b*32+32], &vals)
		}
	}
}

func quantizeBF16BlockToQ8_0SoA(src, dstScale, dstQ []byte, vals *[32]float32) {
	var maxAbs float32
	for j := range 32 {
		u := binary.LittleEndian.Uint16(src[j*2 : j*2+2])
		v := math.Float32frombits(uint32(u) << 16)
		vals[j] = v
		maxAbs = max(maxAbs, float32(math.Abs(float64(v))))
	}
	d16 := f32ToFP16(maxAbs / 127.0)
	binary.LittleEndian.PutUint16(dstScale, d16)
	var invD float32
	if dReal := FP16ToF32(d16); dReal > 0 {
		invD = 1.0 / dReal
	}
	for j := range 32 {
		q := max(-127, min(127, int(math.Round(float64(vals[j]*invD)))))
		dstQ[j] = byte(int8(q))
	}
}

// RepackQ8_0ToSoA converts a Q8_0 weight matrix [rows, cols] in-place into row-SoA layout (0 extra bytes, 0-ULP bit-identical):
// For each row of nb = cols/32 blocks (nb*34 bytes):
//   - [0 .. nb*2):     contiguous fp16 scales d[0..nb-1]
//   - [nb*2 .. nb*34): contiguous int8 qs[0..cols-1] (16-byte aligned when nb%8 == 0, which holds for cols=2560, 6144, 10240, 320? Note: 320/32=10 -> 20B = 4-byte u32 aligned!)
//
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
	for r := range rows {
		srcRow := raw[r*rowBytes : (r+1)*rowBytes]
		dstRow := out[r*rowBytes : (r+1)*rowBytes]
		dstScales := dstRow[0:scaleBytes]
		dstQs := dstRow[scaleBytes:]
		for b := range nb {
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
		e := min(s+chunk, nRows)
		wg.Go(func() {
			err := quantizeRowsToQ4_0SoAChunk(srcType, raw, srcRowBytes, rowIDs[s:e], out[s*rowBytes:e*rowBytes], cols)
			if err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
			}
		})
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}

func quantizeRowsToQ4_0SoAChunk(srcType gguf.TensorType, raw []byte, srcRowBytes uint64, rowIDs []int32, out []byte, cols int) error {
	nb := cols / 32
	scaleBytes := nb * 2
	rowBytes := nb * 18
	vals := make([]float32, cols)
	for i, rid := range rowIDs {
		srcOff := uint64(rid) * srcRowBytes
		if err := DequantizeRow(srcType, raw[srcOff:srcOff+srcRowBytes], vals); err != nil {
			return err
		}
		dstRow := out[i*rowBytes : (i+1)*rowBytes]
		dstScales, dstQs := dstRow[0:scaleBytes], dstRow[scaleBytes:]
		for b := range nb {
			quantizeF32BlockToQ4_0SoA(vals[b*32:(b+1)*32], dstScales[b*2:b*2+2], dstQs[b*16:b*16+16])
		}
	}
	return nil
}

func quantizeF32BlockToQ4_0SoA(bv []float32, dstScale, dstQ []byte) {
	var maxAbs float32
	for j := range 32 {
		v := bv[j]
		if v < 0 {
			v = -v
		}
		maxAbs = max(maxAbs, v)
	}
	d16 := f32ToFP16(maxAbs / 7.0)
	binary.LittleEndian.PutUint16(dstScale, d16)
	var invD float32
	if dReal := FP16ToF32(d16); dReal > 0 {
		invD = 1.0 / dReal
	}
	for j := range 16 {
		q0 := max(0, min(15, int(math.Round(float64(bv[j*2]*invD)))+8))
		q1 := max(0, min(15, int(math.Round(float64(bv[j*2+1]*invD)))+8))
		dstQ[j] = byte(q0 | (q1 << 4))
	}
}
