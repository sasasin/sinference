package spirv

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"sort"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func refRMSNormAndRoPE(dst, src, normW []float32, pos int, invFreq []float32, mscale, eps float32) {
	var sumSq float64
	for _, v := range src {
		sumSq += float64(v) * float64(v)
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(src))+float64(eps)))
	for i := range src {
		dst[i] = src[i] * invRMS * normW[i]
	}
	for i := 0; i < 32; i++ {
		ang := float64(pos) * float64(invFreq[i])
		c := math.Cos(ang) * float64(mscale)
		s := math.Sin(ang) * float64(mscale)
		x0 := float64(dst[i])
		x1 := float64(dst[i+32])
		dst[i] = float32(x0*c - x1*s)
		dst[i+32] = float32(x0*s + x1*c)
	}
}

func packBlockS8Ref(dstU32 []uint32, dstF32 []float32, src []float32) {
	var maxAbs float32
	for _, v := range src {
		a := float32(math.Abs(float64(v)))
		if a > maxAbs {
			maxAbs = a
		}
	}
	sc := maxAbs / 127.0
	var invSc float32
	if maxAbs > 1e-30 {
		invSc = 127.0 / maxAbs
	}
	dstF32[32] = sc
	for q := 0; q < 32; q++ {
		var pk uint32
		for j := 0; j < 4; j++ {
			vf := src[q*4+j] * invSc
			qf := math.RoundToEven(float64(vf))
			if qf < -127 {
				qf = -127
			} else if qf > 127 {
				qf = 127
			}
			b := uint32(int32(qf)) & 0xFF
			pk |= b << (8 * j)
		}
		dstU32[q] = pk
	}
}

// TestDecodeQSAIdxKernelsR9700 validates SPIR-V, RADV occupancy/spill stats, CPU-reference accuracy,
// and 4K..960K microbenchmark timings on R9700 for QSADecodeIdxNormQ, QSADecodePoolTailS8, QSADecodeScorerS8, and QSATopKSelectV2.
func TestDecodeQSAIdxKernelsR9700(t *testing.T) {
	spvNormQ := QSADecodeIdxNormQShader()
	spvPoolTail := QSADecodePoolTailS8Shader()
	spvScorer := QSADecodeScorerS8Shader()
	spvTopK := QSATopKSelectV2Shader()
	spvTKHist := QSADecodeTopKHistShader()
	spvTKFilter := QSADecodeTopKFilterShader()
	spvTKFinish := QSADecodeTopKFinishShader()

	for name, words := range map[string][]uint32{
		"QSADecodeIdxNormQ":    spvNormQ,
		"QSADecodePoolTailS8":  spvPoolTail,
		"QSADecodeScorerS8":    spvScorer,
		"QSATopKSelectV2":      spvTopK,
		"QSADecodeTopKHist":    spvTKHist,
		"QSADecodeTopKFilter":  spvTKFilter,
		"QSADecodeTopKFinish":  spvTKFinish,
	} {
		if _, err := exec.LookPath("spirv-val"); err == nil {
			f, err := os.CreateTemp("", name+"-*.spv")
			if err != nil {
				t.Fatalf("CreateTemp: %v", err)
			}
			raw := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(raw[i*4:], w)
			}
			_, _ = f.Write(raw)
			_ = f.Close()
			out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
			_ = os.Remove(f.Name())
			if err != nil {
				t.Fatalf("spirv-val(%s) failed: %v\n%s", name, err, string(out))
			}
		}
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	mkPipe := func(name string, spv []uint32, pcSz uint32) *vk.ComputePipeline {
		p, err := ctx.CreateComputePipeline(spv, pcSz, 32)
		if err != nil {
			t.Fatalf("CreateComputePipeline(%s): %v", name, err)
		}
		stats, _, err := ctx.GetPipelineStats(p)
		if err == nil && len(stats) > 0 {
			var vgpr, sgpr, spill, codeB, wsm float64
			for _, st := range stats {
				switch st.Name {
				case "VGPRs":
					vgpr = st.ValueFloat()
				case "SGPRs":
					sgpr = st.ValueFloat()
				case "Spilled VGPRs", "Scratch size":
					if v := st.ValueFloat(); v > spill {
						spill = v
					}
				case "Code size":
					codeB = st.ValueFloat()
				case "Subgroups per SIMD", "Max Waves":
					if v := st.ValueFloat(); v > wsm {
						wsm = v
					}
				}
			}
			t.Logf("[Stats %-20s] VGPR=%2.0f SGPR=%3.0f Spill=%.0f CodeB=%5.0f W/SM=%2.0f",
				name, vgpr, sgpr, spill, codeB, wsm)
			if spill > 0 {
				t.Errorf("%s has VGPR spill=%.0f", name, spill)
			}
			if codeB > 32768 {
				t.Errorf("%s exceeds 32KB L0-I$: %.0f", name, codeB)
			}
		}
		return p
	}

	pNormQ := mkPipe("QSADecodeIdxNormQ", spvNormQ, uint32(unsafe.Sizeof(QSADecodeIdxNormQPushConst{})))
	defer ctx.DestroyComputePipeline(pNormQ)
	pPoolTail := mkPipe("QSADecodePoolTailS8", spvPoolTail, uint32(unsafe.Sizeof(QSADecodePoolTailPushConst{})))
	defer ctx.DestroyComputePipeline(pPoolTail)
	pScorer := mkPipe("QSADecodeScorerS8", spvScorer, uint32(unsafe.Sizeof(QSADecodeScorerS8PushConst{})))
	defer ctx.DestroyComputePipeline(pScorer)
	pTopK := mkPipe("QSATopKSelectV2", spvTopK, uint32(unsafe.Sizeof(QSAScorerPushConst{})))
	defer ctx.DestroyComputePipeline(pTopK)
	pTKHist := mkPipe("QSADecodeTopKHist", spvTKHist, uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKHist)
	pTKFilter := mkPipe("QSADecodeTopKFilter", spvTKFilter, uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKFilter)
	pTKFinish := mkPipe("QSADecodeTopKFinish", spvTKFinish, uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKFinish)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	// Deterministic RNG
	rngState := uint64(0x123456789abcdef1)
	nextF32 := func() float32 {
		rngState ^= rngState >> 12
		rngState ^= rngState << 25
		rngState ^= rngState >> 27
		u := (rngState * 0x2545F4914F6CDD1D) >> 40
		return float32(int32(u&0xFFFFFF)-0x800000) / float32(0x800000)
	}

	// Shared YaRN inv_freq (1M factor=4)
	const eps = float32(1e-6)
	const mscale = float32(1.1386294)
	invFreq := make([]float32, 32)
	for i := 0; i < 32; i++ {
		invFreq[i] = float32(1.0 / math.Pow(1e7, float64(2*i)/64.0))
	}

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer((sz+63)&^63, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatalf("CreateBuffer(%d): %v", sz, err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatalf("MapBuffer: %v", err)
		}
		return b, p
	}

	invFreqBuf, invFreqPtr := allocHost(32 * 4)
	defer ctx.DestroyBuffer(invFreqBuf)
	copy(unsafe.Slice((*float32)(invFreqPtr), 32), invFreq)

	normQWBuf, normQWPtr := allocHost(128 * 4)
	defer ctx.DestroyBuffer(normQWBuf)
	normQW := unsafe.Slice((*float32)(normQWPtr), 128)
	normKWBuf, normKWPtr := allocHost(128 * 4)
	defer ctx.DestroyBuffer(normKWBuf)
	normKW := unsafe.Slice((*float32)(normKWPtr), 128)
	for i := 0; i < 128; i++ {
		normQW[i] = 0.8 + 0.4*float32(i)/128.0
		normKW[i] = 0.9 + 0.2*float32(i)/128.0
	}

	liveBPBuf, liveBPPtr := allocHost(64)
	defer ctx.DestroyBuffer(liveBPBuf)
	hLiveBP := unsafe.Slice((*uint32)(liveBPPtr), 16)

	// =========================================================================
	// 1. Accuracy Verification: PoolTailS8 + NormQ + ScorerS8 + TopKV2 vs CPU ref
	//    Test basePos % 4 = 0, 1, 2, 3 and T = 1, 4, 12 at nBlocks = 4096 (16K)!
	// =========================================================================
	const testMaxBlocks = 4120
	poolS8Buf, poolS8Ptr := allocHost(uint64(testMaxBlocks) * 36 * 4)
	defer ctx.DestroyBuffer(poolS8Buf)
	hPoolU32 := unsafe.Slice((*uint32)(poolS8Ptr), testMaxBlocks*36)
	hPoolF32 := unsafe.Slice((*float32)(poolS8Ptr), testMaxBlocks*36)

	// Populate initial 4096 blocks with realistic diverse vectors
	refK := make([][]float32, testMaxBlocks)
	for b := 0; b < 4096; b++ {
		v := make([]float32, 128)
		for d := 0; d < 128; d++ {
			v[d] = nextF32()
		}
		// Give 20 blocks slightly stronger norms so Top-512 has clear winners + realistic tail
		if b%197 == 0 {
			for d := 0; d < 128; d++ {
				v[d] *= 1.8
			}
		}
		refK[b] = v
		packBlockS8Ref(hPoolU32[b*36:(b+1)*36], hPoolF32[b*36:(b+1)*36], v)
	}

	tailKBuf, tailKPtr := allocHost(3 * 128 * 4)
	defer ctx.DestroyBuffer(tailKBuf)
	hTailK := unsafe.Slice((*float32)(tailKPtr), 3*128)

	curKBuf, curKPtr := allocHost(16 * 128 * 4)
	defer ctx.DestroyBuffer(curKBuf)
	hCurK := unsafe.Slice((*float32)(curKPtr), 16*128)

	qBuf, qPtr := allocHost(16 * 4 * 128 * 4)
	defer ctx.DestroyBuffer(qBuf)
	hQ := unsafe.Slice((*float32)(qPtr), 16*4*128)

	maxGroups := (testMaxBlocks + 7) / 8
	scoresBuf, _ := allocHost(uint64(16*maxGroups) * 16)
	defer ctx.DestroyBuffer(scoresBuf)
	gmBuf, _ := allocHost(uint64(16*maxGroups) * 4)
	defer ctx.DestroyBuffer(gmBuf)
	const selStride = 2052
	selBuf, selPtr := allocHost(uint64(16*selStride) * 4)
	defer ctx.DestroyBuffer(selBuf)
	hSel := unsafe.Slice((*uint32)(selPtr), 16*selStride)
	widthsBuf, widthsPtr := allocHost(16 * 4)
	defer ctx.DestroyBuffer(widthsBuf)
	hWidths := unsafe.Slice((*uint32)(widthsPtr), 16)
	chosenBuf, chosenPtr := allocHost(16 * 512 * 4)
	defer ctx.DestroyBuffer(chosenBuf)
	hChosen := unsafe.Slice((*uint32)(chosenPtr), 16*512)

	for _, tc := range []struct {
		basePos int
		T       int
	}{
		{16384, 1}, // rem=0, completes 0 blocks
		{16387, 1}, // rem=3, completes 1 block (using 3 tail + 1 cur!)
		{16385, 4}, // rem=1, completes 1 block
		{16386, 12}, // rem=2, completes 3 blocks, T>8 (2-tile scorer!)
	} {
		rem := tc.basePos & 3
		oldBlocks := tc.basePos / 4
		newBlocks := (tc.basePos + tc.T) / 4

		// Fill tail rows [0..rem-1] and curK [0..T-1]
		for r := 0; r < rem; r++ {
			for d := 0; d < 128; d++ {
				hTailK[r*128+d] = nextF32()
			}
		}
		for tIdx := 0; tIdx < tc.T; tIdx++ {
			for d := 0; d < 128; d++ {
				hCurK[tIdx*128+d] = nextF32()
			}
		}
		rawQ := make([]float32, tc.T*4*128)
		for i := range rawQ {
			rawQ[i] = nextF32()
		}
		copy(hQ[:len(rawQ)], rawQ)
		hLiveBP[0] = uint32(tc.basePos)

		// Compute CPU reference for newly pooled blocks
		for b := oldBlocks; b < newBlocks; b++ {
			var meanK [128]float32
			for j := 0; j < 4; j++ {
				p := b*4 + j
				var row []float32
				if p < tc.basePos {
					row = hTailK[(p&3)*128 : (p&3+1)*128]
				} else {
					row = hCurK[(p-tc.basePos)*128 : (p-tc.basePos+1)*128]
				}
				for d := 0; d < 128; d++ {
					meanK[d] += row[d] * 0.25
				}
			}
			pooled := make([]float32, 128)
			refRMSNormAndRoPE(pooled, meanK[:], normKW, b*4, invFreq, mscale, eps)
			refK[b] = pooled
		}

		// Run all 4 GPU kernels in ONE CB using LiveBasePosAddr!
		qs8Buf, _ := allocHost(uint64(tc.T*4*36) * 4)
		defer ctx.DestroyBuffer(qs8Buf)
		histBuf, _ := allocHost(uint64(tc.T*2052) * 4)
		defer ctx.DestroyBuffer(histBuf)
		const candCap = 16384
		candBuf, _ := allocHost(uint64(tc.T*candCap*2) * 4)
		defer ctx.DestroyBuffer(candBuf)

		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatalf("BeginCmd: %v", err)
		}
		pcTail := QSADecodePoolTailPushConst{
			TailKAddr: tailKBuf.BDA, CurKAddr: curKBuf.BDA, NormWAddr: normKWBuf.BDA,
			DstS8Addr: poolS8Buf.BDA, RoPEInvFreqAddr: invFreqBuf.BDA, LiveBasePosAddr: liveBPBuf.BDA,
			T: uint32(tc.T), Eps: eps, RoPEMScale: mscale,
		}
		ctx.CmdBindDispatch(cb, pPoolTail, unsafe.Pointer(&pcTail), uint32(unsafe.Sizeof(pcTail)), uint32((tc.T+3)/4+1), 1, 1)
		pcNQ := QSADecodeIdxNormQPushConst{
			QAddr: qBuf.BDA, NormWAddr: normQWBuf.BDA, RoPEInvFreqAddr: invFreqBuf.BDA,
			LiveBasePosAddr: liveBPBuf.BDA, T: uint32(tc.T), Eps: eps, RoPEMScale: mscale,
			HistZeroAddr: histBuf.BDA,
		}
		ctx.CmdBindDispatch(cb, pNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, uint32(tc.T), 1)
		ctx.CmdBarrierCompute(cb)

		pcSc := QSADecodeScorerS8PushConst{
			IdxQAddr: qBuf.BDA, PoolS8Addr: poolS8Buf.BDA,
			ScoresAddr: scoresBuf.BDA, GroupMaxAddr: gmBuf.BDA,
			LiveBasePosAddr: liveBPBuf.BDA, T: uint32(tc.T), GridStride: 512,
		}
		ctx.CmdBindDispatch(cb, pScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
		ctx.CmdBarrierCompute(cb)

		pcMTK := QSADecodeTopKPushConst{
			ScoresAddr: scoresBuf.BDA, GroupMaxAddr: gmBuf.BDA,
			HistBufAddr: histBuf.BDA, CandBufAddr: candBuf.BDA,
			SelAddr: selBuf.BDA, WidthsAddr: widthsBuf.BDA,
			ChosenBlocksAddr: chosenBuf.BDA, LiveBasePosAddr: liveBPBuf.BDA,
			T: uint32(tc.T), ResidentCells: 0, SelStride: selStride, TopKBlocks: 512,
			NumPartWGs: 64, CandCap: candCap,
		}
		ctx.CmdBindDispatch(cb, pTKHist, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(tc.T), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pTKFilter, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(tc.T), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pTKFinish, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), uint32(tc.T), 1, 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatalf("EndCmd: %v", err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("SubmitAndWait: %v", err)
		}

		// Verify PoolTailS8 exact S8/scale match
		for b := oldBlocks; b < newBlocks; b++ {
			var refU [36]uint32
			var refF [36]float32
			packBlockS8Ref(refU[:], refF[:], refK[b])
			gotSc := hPoolF32[b*36+32]
			if math.Abs(float64(gotSc-refF[32])) > 1e-5 {
				t.Fatalf("PoolTailS8 block %d scale mismatch: got=%g want=%g", b, gotSc, refF[32])
			}
			for q := 0; q < 32; q++ {
				gW := hPoolU32[b*36+q]
				rW := refU[q]
				for j := 0; j < 4; j++ {
					gb := int8((gW >> (8 * j)) & 0xFF)
					rb := int8((rW >> (8 * j)) & 0xFF)
					diff := int(gb) - int(rb)
					if diff < -1 || diff > 1 {
						t.Fatalf("PoolTailS8 block %d dim %d mismatch: got=%d want=%d", b, q*4+j, gb, rb)
					}
				}
			}
		}

		// Verify NormQ vs CPU ref
		refNormQ := make([]float32, tc.T*4*128)
		var maxQDiff float64
		for tIdx := 0; tIdx < tc.T; tIdx++ {
			for h := 0; h < 4; h++ {
				off := (tIdx*4 + h) * 128
				refRMSNormAndRoPE(refNormQ[off:off+128], rawQ[off:off+128], normQW, tc.basePos+tIdx, invFreq, mscale, eps)
				for d := 0; d < 128; d++ {
					if df := math.Abs(float64(hQ[off+d] - refNormQ[off+d])); df > maxQDiff {
						maxQDiff = df
					}
				}
			}
		}
		if maxQDiff > 2e-3 {
			t.Fatalf("basePos=%d T=%d NormQ maxDiff=%.3e > 2e-3", tc.basePos, tc.T, maxQDiff)
		}

		// Verify Top-512 recall vs CPU S8 reference!
		minOverlap := 512
		for tIdx := 0; tIdx < tc.T; tIdx++ {
			nKV := tc.basePos + tIdx + 1
			nValid := nKV / 4
			wantW := uint32(2048 + (nKV - nValid*4))
			if hWidths[tIdx] != wantW {
				t.Fatalf("basePos=%d T=%d t=%d width=%d want=%d", tc.basePos, tc.T, tIdx, hWidths[tIdx], wantW)
			}
			// Compute CPU reference scores from the exact same quantized S8 pool
			type item struct {
				b int
				s float32
			}
			items := make([]item, nValid)
			for b := 0; b < nValid; b++ {
				sc := hPoolF32[b*36+32]
				var acc float32
				for h := 0; h < 4; h++ {
					qOff := (tIdx*4 + h) * 128
					var dot float32
					for q := 0; q < 32; q++ {
						w := hPoolU32[b*36+q]
						dot += refNormQ[qOff+q*4+0] * float32(int8(w&0xFF))
						dot += refNormQ[qOff+q*4+1] * float32(int8((w>>8)&0xFF))
						dot += refNormQ[qOff+q*4+2] * float32(int8((w>>16)&0xFF))
						dot += refNormQ[qOff+q*4+3] * float32(int8((w>>24)&0xFF))
					}
					if dot > 0 {
						acc += dot
					}
				}
				items[b] = item{b: b, s: acc * sc}
			}
			sort.Slice(items, func(i, j int) bool {
				if items[i].s != items[j].s {
					return items[i].s > items[j].s
				}
				return items[i].b < items[j].b
			})
			refSet := make(map[int]bool, 512)
			for i := 0; i < 512; i++ {
				refSet[items[i].b] = true
			}
			overlap := 0
			for i := 0; i < 512; i++ {
				cbVal := int(hChosen[tIdx*512+i])
				if i > 0 && cbVal <= int(hChosen[tIdx*512+i-1]) {
					t.Fatalf("hChosen not strictly ascending at t=%d i=%d: prev=%d cur=%d", tIdx, i, hChosen[tIdx*512+i-1], cbVal)
				}
				if refSet[cbVal] {
					overlap++
				}
				// Verify hSel expansion matches hChosen
				for j := 0; j < 4; j++ {
					gotCell := hSel[tIdx*selStride+i*4+j]
					wantCell := uint32(cbVal*4 + j)
					if gotCell != wantCell {
						t.Fatalf("hSel mismatch t=%d i=%d j=%d: got=%d want=%d", tIdx, i, j, gotCell, wantCell)
					}
				}
			}
			if overlap < minOverlap {
				minOverlap = overlap
			}
		}
		t.Logf("[Accuracy basePos=%d T=%2d] NormQ maxDiff=%.2e | Top-512 overlap vs CPU S8 ref: %d/512 (%.2f%%)",
			tc.basePos, tc.T, maxQDiff, minOverlap, float64(minOverlap)/512.0*100.0)
		if minOverlap < 504 {
			t.Fatalf("Top-512 overlap too low: %d/512 (want >= 504)", minOverlap)
		}
	}

	// =========================================================================
	// 2. Microbenchmark on R9700: 4K .. 960K with realistic non-zero scores (T=1, T=4, T=16!)
	// =========================================================================
	const maxBenchBlocks = 245760 // 960K tokens
	benchPoolVRAM, err := ctx.CreateBuffer(uint64(maxBenchBlocks)*36*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer ReBAR VRAM pool: %v", err)
	}
	defer ctx.DestroyBuffer(benchPoolVRAM)
	bpPtr, err := ctx.MapBuffer(benchPoolVRAM)
	if err != nil {
		t.Fatalf("MapBuffer benchPoolVRAM: %v", err)
	}
	bpU32 := unsafe.Slice((*uint32)(bpPtr), maxBenchBlocks*36)
	bpF32 := unsafe.Slice((*float32)(bpPtr), maxBenchBlocks*36)
	// Fill with varied non-zero S8 patterns & scales so scores have a realistic non-degenerate distribution!
	for b := 0; b < maxBenchBlocks; b++ {
		seed := uint32(b*2654435761 + 17)
		for q := 0; q < 32; q++ {
			seed = seed*1664525 + 1013904223
			bpU32[b*36+q] = seed & 0x7F7F7F7F // varied S8 bytes
		}
		bpF32[b*36+32] = 0.005 + float32(b&255)*0.0001
	}

	maxBenchGroups := (maxBenchBlocks + 7) / 8
	bScores, err := ctx.CreateBuffer(uint64(16*maxBenchGroups)*16, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer scores: %v", err)
	}
	defer ctx.DestroyBuffer(bScores)
	bGM, err := ctx.CreateBuffer(uint64(16*maxBenchGroups)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer gm: %v", err)
	}
	defer ctx.DestroyBuffer(bGM)
	bQS8, err := ctx.CreateBuffer(uint64(16*4*36)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer qs8: %v", err)
	}
	defer ctx.DestroyBuffer(bQS8)
	bHist, err := ctx.CreateBuffer(uint64(16*2052)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer hist: %v", err)
	}
	defer ctx.DestroyBuffer(bHist)
	const benchCandCap = 16384
	bCand, err := ctx.CreateBuffer(uint64(16*benchCandCap*2)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer cand: %v", err)
	}
	defer ctx.DestroyBuffer(bCand)
	bSel, _ := allocHost(uint64(16*selStride) * 4)
	defer ctx.DestroyBuffer(bSel)
	bWidths, _ := allocHost(16 * 4)
	defer ctx.DestroyBuffer(bWidths)
	bChosen, _ := allocHost(uint64(16*512) * 4)
	defer ctx.DestroyBuffer(bChosen)
	bQ16, bQ16Ptr := allocHost(uint64(16*4*128) * 4)
	defer ctx.DestroyBuffer(bQ16)
	bQ16F := unsafe.Slice((*float32)(bQ16Ptr), 16*4*128)
	for i := range bQ16F {
		bQ16F[i] = nextF32()
	}

	for _, tier := range []struct {
		name string
		bda  uint64
	}{
		{"VRAM-GDDR6", benchPoolVRAM.BDA},
	} {
		for _, nBlocks := range []int{1024, 32768, 65536, 131072, 245760} {
			for _, T := range []int{1, 4, 16} {
				hLiveBP[0] = uint32(nBlocks*4 - T)
				const iters = 24
				// Measure Scorer alone
				if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					t.Fatalf("BeginCmd scorer: %v", err)
				}
				for it := 0; it < iters; it++ {
					pcSc := QSADecodeScorerS8PushConst{
						IdxQAddr: bQ16.BDA, PoolS8Addr: tier.bda,
						ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
						LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), GridStride: 512,
					}
					ctx.CmdBindDispatch(cb, pScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
					ctx.CmdBarrierCompute(cb)
				}
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
				tS := time.Now()
				_ = ctx.SubmitAndWait(0, cb)
				usScorer := float64(time.Since(tS).Microseconds()) / float64(iters)

				// Measure full chain (NormQ + Scorer + 3-stage Multi-WG TopK)
				if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					t.Fatalf("BeginCmd bench: %v", err)
				}
				for it := 0; it < iters; it++ {
					pcNQ := QSADecodeIdxNormQPushConst{
						QAddr: bQ16.BDA, NormWAddr: normQWBuf.BDA, RoPEInvFreqAddr: invFreqBuf.BDA,
						LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), Eps: eps, RoPEMScale: mscale,
						HistZeroAddr: bHist.BDA,
					}
					ctx.CmdBindDispatch(cb, pNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, uint32(T), 1)
					ctx.CmdBarrierCompute(cb)
					pcSc := QSADecodeScorerS8PushConst{
						IdxQAddr: bQ16.BDA, PoolS8Addr: tier.bda,
						ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
						LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), GridStride: 512,
					}
					ctx.CmdBindDispatch(cb, pScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
					ctx.CmdBarrierCompute(cb)
					pcMTK := QSADecodeTopKPushConst{
						ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
						HistBufAddr: bHist.BDA, CandBufAddr: bCand.BDA,
						SelAddr: bSel.BDA, WidthsAddr: bWidths.BDA,
						ChosenBlocksAddr: bChosen.BDA, LiveBasePosAddr: liveBPBuf.BDA,
						T: uint32(T), ResidentCells: 0, SelStride: selStride, TopKBlocks: 512,
						NumPartWGs: 64, CandCap: benchCandCap,
					}
					ctx.CmdBindDispatch(cb, pTKHist, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
					ctx.CmdBarrierCompute(cb)
					ctx.CmdBindDispatch(cb, pTKFilter, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
					ctx.CmdBarrierCompute(cb)
					ctx.CmdBindDispatch(cb, pTKFinish, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), uint32(T), 1, 1)
					ctx.CmdBarrierCompute(cb)
				}
				if err := ctx.EndCmd(cb); err != nil {
					t.Fatalf("EndCmd bench: %v", err)
				}
				// Warmup + measure
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					t.Fatalf("bench warmup: %v", err)
				}
				t0 := time.Now()
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					t.Fatalf("bench run: %v", err)
				}
				usPerLayer := float64(time.Since(t0).Microseconds()) / float64(iters)
				t.Logf("[Bench %-10s ctx=%4dK T=%2d] total=%6.1f us/layer (scorer=%5.1f topk+norm=%5.1f) -> 12-layer = %5.2f ms",
					tier.name, nBlocks*4/1024, T, usPerLayer, usScorer, usPerLayer-usScorer, usPerLayer*12.0/1000.0)
			}
		}
	}
	_ = pTopK
	_ = fmt.Sprintf("")
}

func TestDecodeQSAIdxScorerSDotR9700(t *testing.T) {
	spvSDot := QSADecodeScorerSDotShader()
	if _, err := exec.LookPath("spirv-val"); err == nil {
		f, err := os.CreateTemp("", "QSADecodeScorerSDot-*.spv")
		if err != nil {
			t.Fatalf("CreateTemp: %v", err)
		}
		raw := make([]byte, len(spvSDot)*4)
		for i, w := range spvSDot {
			binary.LittleEndian.PutUint32(raw[i*4:], w)
		}
		_, _ = f.Write(raw)
		_ = f.Close()
		out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
		_ = os.Remove(f.Name())
		if err != nil {
			t.Fatalf("spirv-val(QSADecodeScorerSDot) failed: %v\n%s", err, string(out))
		}
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	mkPipe := func(name string, spv []uint32, pcSz uint32) *vk.ComputePipeline {
		p, err := ctx.CreateComputePipeline(spv, pcSz, 32)
		if err != nil {
			t.Fatalf("CreateComputePipeline(%s): %v", name, err)
		}
		stats, _, err := ctx.GetPipelineStats(p)
		if err == nil && len(stats) > 0 {
			var vgpr, sgpr, spill, codeB, wsm float64
			for _, st := range stats {
				switch st.Name {
				case "VGPRs":
					vgpr = st.ValueFloat()
				case "SGPRs":
					sgpr = st.ValueFloat()
				case "Spilled VGPRs", "Scratch size":
					if v := st.ValueFloat(); v > spill {
						spill = v
					}
				case "Code size":
					codeB = st.ValueFloat()
				case "Subgroups per SIMD", "Max Waves":
					if v := st.ValueFloat(); v > wsm {
						wsm = v
					}
				}
			}
			t.Logf("[Stats %-20s] VGPR=%2.0f SGPR=%3.0f Spill=%.0f CodeB=%5.0f W/SM=%2.0f",
				name, vgpr, sgpr, spill, codeB, wsm)
			if spill > 0 {
				t.Errorf("%s has VGPR spill=%.0f", name, spill)
			}
			if codeB > 32768 {
				t.Errorf("%s exceeds 32KB L0-I$: %.0f", name, codeB)
			}
		}
		return p
	}

	pNormQ := mkPipe("QSADecodeIdxNormQ", QSADecodeIdxNormQShader(), uint32(unsafe.Sizeof(QSADecodeIdxNormQPushConst{})))
	defer ctx.DestroyComputePipeline(pNormQ)
	pScorerF32 := mkPipe("QSADecodeScorerS8", QSADecodeScorerS8Shader(), uint32(unsafe.Sizeof(QSADecodeScorerS8PushConst{})))
	defer ctx.DestroyComputePipeline(pScorerF32)
	pScorerSDot := mkPipe("QSADecodeScorerSDot", spvSDot, uint32(unsafe.Sizeof(QSADecodeScorerS8PushConst{})))
	defer ctx.DestroyComputePipeline(pScorerSDot)
	pTKHist := mkPipe("QSADecodeTopKHist", QSADecodeTopKHistShader(), uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKHist)
	pTKFilter := mkPipe("QSADecodeTopKFilter", QSADecodeTopKFilterShader(), uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKFilter)
	pTKFinish := mkPipe("QSADecodeTopKFinish", QSADecodeTopKFinishShader(), uint32(unsafe.Sizeof(QSADecodeTopKPushConst{})))
	defer ctx.DestroyComputePipeline(pTKFinish)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	rngState := uint64(0x987654321fedcba1)
	nextF32 := func() float32 {
		rngState ^= rngState >> 12
		rngState ^= rngState << 25
		rngState ^= rngState >> 27
		u := (rngState * 0x2545F4914F6CDD1D) >> 40
		return float32(int32(u&0xFFFFFF)-0x800000) / float32(0x800000)
	}

	allocHost := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer((sz+63)&^63, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatalf("CreateBuffer(%d): %v", sz, err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatalf("MapBuffer: %v", err)
		}
		return b, p
	}

	const eps = float32(1e-6)
	const mscale = float32(1.1386294)
	invFreqBuf, invFreqPtr := allocHost(32 * 4)
	defer ctx.DestroyBuffer(invFreqBuf)
	invFreq := unsafe.Slice((*float32)(invFreqPtr), 32)
	for i := 0; i < 32; i++ {
		invFreq[i] = float32(1.0 / math.Pow(1e7, float64(2*i)/64.0))
	}
	normQWBuf, normQWPtr := allocHost(128 * 4)
	defer ctx.DestroyBuffer(normQWBuf)
	normQW := unsafe.Slice((*float32)(normQWPtr), 128)
	for i := 0; i < 128; i++ {
		normQW[i] = 0.8 + 0.4*float32(i)/128.0
	}
	liveBPBuf, liveBPPtr := allocHost(64)
	defer ctx.DestroyBuffer(liveBPBuf)
	hLiveBP := unsafe.Slice((*uint32)(liveBPPtr), 16)

	// 1. Accuracy: compare Top-512 between QSADecodeScorerS8 (FP32 Q) and QSADecodeScorerSDot (per-32 S8 Q)
	const accBlocks = 8192
	accPoolBuf, accPoolPtr := allocHost(uint64(accBlocks) * 36 * 4)
	defer ctx.DestroyBuffer(accPoolBuf)
	hPoolU32 := unsafe.Slice((*uint32)(accPoolPtr), accBlocks*36)
	hPoolF32 := unsafe.Slice((*float32)(accPoolPtr), accBlocks*36)
	for b := 0; b < accBlocks; b++ {
		v := make([]float32, 128)
		for d := 0; d < 128; d++ {
			v[d] = nextF32()
		}
		if b%197 == 0 {
			for d := 0; d < 128; d++ {
				v[d] *= 1.8
			}
		}
		packBlockS8Ref(hPoolU32[b*36:(b+1)*36], hPoolF32[b*36:(b+1)*36], v)
	}

	const maxB = 245760
	maxGroups := (maxB + 7) / 8
	bScores, _ := ctx.CreateBuffer(uint64(16*maxGroups)*16, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bScores)
	bGM, _ := ctx.CreateBuffer(uint64(16*maxGroups)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bGM)
	bHist, _ := ctx.CreateBuffer(uint64(16*2052)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bHist)
	const candCap = 16384
	bCand, _ := ctx.CreateBuffer(uint64(16*candCap*2)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bCand)
	const selStride = 2052
	bSel, _ := allocHost(uint64(16*selStride) * 4)
	defer ctx.DestroyBuffer(bSel)
	bWidths, _ := allocHost(16 * 4)
	defer ctx.DestroyBuffer(bWidths)
	bChosenA, pChosenA := allocHost(uint64(16*512) * 4)
	defer ctx.DestroyBuffer(bChosenA)
	bChosenB, pChosenB := allocHost(uint64(16*512) * 4)
	defer ctx.DestroyBuffer(bChosenB)
	hChosenA := unsafe.Slice((*uint32)(pChosenA), 16*512)
	hChosenB := unsafe.Slice((*uint32)(pChosenB), 16*512)

	bQF32, pQF32 := allocHost(uint64(16*4*128) * 4)
	defer ctx.DestroyBuffer(bQF32)
	hQF32 := unsafe.Slice((*float32)(pQF32), 16*4*128)
	bQS8, _ := ctx.CreateBuffer(uint64(16*4*36)*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bQS8)

	origQ := make([]float32, 16*4*128)
	for i := range origQ {
		origQ[i] = nextF32()
	}

	for _, T := range []int{1, 4, 12} {
		hLiveBP[0] = uint32(accBlocks*4 - T)
		runChain := func(scorer *vk.ComputePipeline, qAddr uint64, chosen *vk.Buffer) {
			copy(hQF32, origQ)
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			pcNQ := QSADecodeIdxNormQPushConst{
				QAddr: bQF32.BDA, NormWAddr: normQWBuf.BDA, RoPEInvFreqAddr: invFreqBuf.BDA,
				LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), Eps: eps, RoPEMScale: mscale,
				QS8Addr: bQS8.BDA, HistZeroAddr: bHist.BDA,
			}
			ctx.CmdBindDispatch(cb, pNormQ, unsafe.Pointer(&pcNQ), uint32(unsafe.Sizeof(pcNQ)), 1, uint32(T), 1)
			ctx.CmdBarrierCompute(cb)
			pcSc := QSADecodeScorerS8PushConst{
				IdxQAddr: qAddr, PoolS8Addr: accPoolBuf.BDA,
				ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
				LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), GridStride: 512,
			}
			ctx.CmdBindDispatch(cb, scorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
			ctx.CmdBarrierCompute(cb)
			pcMTK := QSADecodeTopKPushConst{
				ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
				HistBufAddr: bHist.BDA, CandBufAddr: bCand.BDA,
				SelAddr: bSel.BDA, WidthsAddr: bWidths.BDA,
				ChosenBlocksAddr: chosen.BDA, LiveBasePosAddr: liveBPBuf.BDA,
				T: uint32(T), ResidentCells: 0, SelStride: selStride, TopKBlocks: 512,
				NumPartWGs: 64, CandCap: candCap,
			}
			ctx.CmdBindDispatch(cb, pTKHist, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pTKFilter, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), 64, uint32(T), 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pTKFinish, unsafe.Pointer(&pcMTK), uint32(unsafe.Sizeof(pcMTK)), uint32(T), 1, 1)
			ctx.CmdBarrierCompute(cb)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("SubmitAndWait: %v", err)
			}
		}
		runChain(pScorerF32, bQF32.BDA, bChosenA)
		runChain(pScorerSDot, bQS8.BDA, bChosenB)

		minOv := 512
		for ti := 0; ti < T; ti++ {
			setA := make(map[uint32]struct{}, 512)
			for i := 0; i < 512; i++ {
				setA[hChosenA[ti*512+i]] = struct{}{}
			}
			ov := 0
			for i := 0; i < 512; i++ {
				if _, ok := setA[hChosenB[ti*512+i]]; ok {
					ov++
				}
			}
			if ov < minOv {
				minOv = ov
			}
		}
		t.Logf("[Accuracy SDot vs F32Q ctx=32K T=%2d] min Top-512 overlap = %d/512 (%.2f%%)", T, minOv, 100.0*float64(minOv)/512.0)
		if minOv < 504 {
			t.Fatalf("Top-512 overlap too low: %d/512", minOv)
		}
	}

	// 2. Microbenchmark on 960K VRAM-GDDR6: ScorerS8 (F32 Q) vs ScorerSDot (OpSDot)
	benchPoolVRAM, err := ctx.CreateBuffer(uint64(maxB)*36*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatalf("CreateBuffer benchPoolVRAM: %v", err)
	}
	defer ctx.DestroyBuffer(benchPoolVRAM)

	for _, nBlocks := range []int{65536, 131072, 245760} {
		for _, T := range []int{1, 4, 16} {
			hLiveBP[0] = uint32(nBlocks*4 - T)
			const iters = 32
			benchScorer := func(pipe *vk.ComputePipeline, qAddr uint64) float64 {
				_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
				for it := 0; it < iters; it++ {
					pcSc := QSADecodeScorerS8PushConst{
						IdxQAddr: qAddr, PoolS8Addr: benchPoolVRAM.BDA,
						ScoresAddr: bScores.BDA, GroupMaxAddr: bGM.BDA,
						LiveBasePosAddr: liveBPBuf.BDA, T: uint32(T), GridStride: 512,
					}
					ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), 512, 1, 1)
					ctx.CmdBarrierCompute(cb)
				}
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
				t0 := time.Now()
				_ = ctx.SubmitAndWait(0, cb)
				return float64(time.Since(t0).Microseconds()) / float64(iters)
			}
			usF32 := benchScorer(pScorerF32, bQF32.BDA)
			usSDot := benchScorer(pScorerSDot, bQS8.BDA)
			t.Logf("[Bench VRAM ctx=%4dK T=%2d] F32Q=%6.1f us -> SDot=%6.1f us (%.2fx, 12-layer: %.2f -> %.2f ms)",
				nBlocks*4/1024, T, usF32, usSDot, usF32/usSDot, usF32*12/1000.0, usSDot*12/1000.0)
		}
	}
}
