package quant

import (
	"fmt"
	"sync"
)

// RepackQ6_KToSoA converts a Q6_K weight matrix [rows, cols] into a 0-extra-byte
// Row-SoA layout. Each row remains contiguous at its exact nb*210-byte stride
// (1.000x GDDR6 cache-line efficiency, zero cross-row amplification):
//
// Inside each row (rowBase = row * nb * 210, nb = cols / 256):
//   - [0        .. nb*128) (QL, 128 B/blk): for b=0..nb-1, g4=0..7 (16 B/g4):
//       [half=0 ql0(4B), half=0 ql32(4B), half=1 ql0(4B), half=1 ql32(4B)]
//   - [nb*128   .. nb*192) (QH,  64 B/blk): for b=0..nb-1, g4=0..7 (8 B/g4):
//       [half=0 qh(4B), half=1 qh(4B)]
//   - [nb*192   .. nb*208) (Sc,  16 B/blk): for b=0..nb-1, pre-swizzled by (half, is):
//       [0..3]   = [sc[0],  sc[2],  sc[4],  sc[6]]   (half=0, is=0)
//       [4..7]   = [sc[1],  sc[3],  sc[5],  sc[7]]   (half=0, is=1)
//       [8..11]  = [sc[8],  sc[10], sc[12], sc[14]]  (half=1, is=0)
//       [12..15] = [sc[9],  sc[11], sc[13], sc[15]]  (half=1, is=1)
//   - [nb*208   .. nb*210) (D,    2 B/blk): for b=0..nb-1, raw fp16 d[0..1] verbatim.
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

	rowBytes := nb * 210
	qhPlaneOff := nb * 128
	scPlaneOff := nb * 192
	dPlaneOff := nb * 208

	workers := 12
	if rows < 12 || totalBlocks < 1024 {
		workers = 1
	}
	chunk := (rows + workers - 1) / workers
	var wg sync.WaitGroup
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
		go func(startR, endR int) {
			defer wg.Done()
			for r := startR; r < endR; r++ {
				rowOff := r * rowBytes
				qlDst := out[rowOff : rowOff+qhPlaneOff]
				qhDst := out[rowOff+qhPlaneOff : rowOff+scPlaneOff]
				scDst := out[rowOff+scPlaneOff : rowOff+dPlaneOff]
				dDst := out[rowOff+dPlaneOff : rowOff+rowBytes]
				for b := 0; b < nb; b++ {
					src := raw[rowOff+b*210 : rowOff+(b+1)*210]
					dq := qlDst[b*128:]
					dhBase := qhDst[b*64:]
					for g4 := 0; g4 < 8; g4++ {
						d := dq[g4*16:]
						s00 := src[0+g4*4:]
						s01 := src[32+g4*4:]
						s10 := src[64+g4*4:]
						s11 := src[96+g4*4:]
						d[0], d[1], d[2], d[3] = s00[0], s00[1], s00[2], s00[3]
						d[4], d[5], d[6], d[7] = s01[0], s01[1], s01[2], s01[3]
						d[8], d[9], d[10], d[11] = s10[0], s10[1], s10[2], s10[3]
						d[12], d[13], d[14], d[15] = s11[0], s11[1], s11[2], s11[3]

						dh := dhBase[g4*8:]
						h0 := src[128+g4*4:]
						h1 := src[160+g4*4:]
						dh[0], dh[1], dh[2], dh[3] = h0[0], h0[1], h0[2], h0[3]
						dh[4], dh[5], dh[6], dh[7] = h1[0], h1[1], h1[2], h1[3]
					}
					ds := scDst[b*16:]
					ss := src[192:208]
					ds[0], ds[1], ds[2], ds[3] = ss[0], ss[2], ss[4], ss[6]
					ds[4], ds[5], ds[6], ds[7] = ss[1], ss[3], ss[5], ss[7]
					ds[8], ds[9], ds[10], ds[11] = ss[8], ss[10], ss[12], ss[14]
					ds[12], ds[13], ds[14], ds[15] = ss[9], ss[11], ss[13], ss[15]

					dDst[b*2] = src[208]
					dDst[b*2+1] = src[209]
				}
			}
		}(r0, r1)
	}
	wg.Wait()
	return out, nil
}
