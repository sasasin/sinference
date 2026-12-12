package quant

import "fmt"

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
