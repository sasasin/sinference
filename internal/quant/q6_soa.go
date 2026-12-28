package quant

import (
	"fmt"
	"sync"
)

// RepackQ6_KToSoA converts a Q6_K weight matrix [rows, cols] into a 0-extra-byte
// Block-Local 128-bit Structure-of-Arrays (SoA) layout. Every 256-col block stays
// 100% contiguous at its exact 210-byte stride (1.000x GDDR6 cache-line efficiency,
// zero cross-plane amplification, single 64-bit pointer per row):
//
// Inside each 210-byte block (out[blk*210 : blk*210+210]):
//   - [  0 .. 127] (QL, 128 B): for g4=0..7 (16 B contiguous/g4):
//                               [half=0 ql0(4B), half=0 ql32(4B), half=1 ql0(4B), half=1 ql32(4B)]
//   - [128 .. 191] (QH,  64 B): for g4=0..7 (8 B contiguous/g4):
//                               [half=0 qh(4B), half=1 qh(4B)]
//   - [192 .. 207] (Sc,  16 B): raw scales[0..15] verbatim
//   - [208 .. 209] (D,    2 B): raw fp16 d[0..1] verbatim
func RepackQ6_KToSoA(raw []byte, rows, cols int) ([]byte, error) {
	if cols%256 != 0 {
		return nil, fmt.Errorf("RepackQ6_KToSoA: cols=%d not multiple of 256", cols)
	}
	if rows < 0 {
		return nil, fmt.Errorf("RepackQ6_KToSoA: negative rows=%d", rows)
	}
	nb := cols / 256
	totalBlocks := rows * nb
	need := totalBlocks * 210
	if len(raw) < need {
		return nil, fmt.Errorf("RepackQ6_KToSoA: raw len %d < %d", len(raw), need)
	}
	out := make([]byte, need)
	if totalBlocks == 0 {
		return out, nil
	}

	workers := 12
	if totalBlocks < 1024 {
		workers = 1
	}
	chunk := (totalBlocks + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		b0 := w * chunk
		if b0 >= totalBlocks {
			break
		}
		b1 := b0 + chunk
		if b1 > totalBlocks {
			b1 = totalBlocks
		}
		wg.Add(1)
		go func(startB, endB int) {
			defer wg.Done()
			for blk := startB; blk < endB; blk++ {
				off := blk * 210
				src := raw[off : off+210]
				dst := out[off : off+210]
				for g4 := 0; g4 < 8; g4++ {
					d := dst[g4*16:]
					s00 := src[0+g4*4:]
					s01 := src[32+g4*4:]
					s10 := src[64+g4*4:]
					s11 := src[96+g4*4:]
					d[0], d[1], d[2], d[3] = s00[0], s00[1], s00[2], s00[3]
					d[4], d[5], d[6], d[7] = s01[0], s01[1], s01[2], s01[3]
					d[8], d[9], d[10], d[11] = s10[0], s10[1], s10[2], s10[3]
					d[12], d[13], d[14], d[15] = s11[0], s11[1], s11[2], s11[3]

					dh := dst[128+g4*8:]
					h0 := src[128+g4*4:]
					h1 := src[160+g4*4:]
					dh[0], dh[1], dh[2], dh[3] = h0[0], h0[1], h0[2], h0[3]
					dh[4], dh[5], dh[6], dh[7] = h1[0], h1[1], h1[2], h1[3]
				}
				copy(dst[192:208], src[192:208])
				dst[208] = src[208]
				dst[209] = src[209]
			}
		}(b0, b1)
	}
	wg.Wait()
	return out, nil
}
