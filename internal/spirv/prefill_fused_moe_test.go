package spirv

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func validateSPIRVIfToolAvailable(t *testing.T, name string, words []uint32) {
	t.Helper()
	valPath, err := exec.LookPath("spirv-val")
	if err != nil {
		return
	}
	dir := t.TempDir()
	p := filepath.Join(dir, name+".spv")
	buf := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[i*4:], w)
	}
	if err := os.WriteFile(p, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(valPath, "--target-env", "vulkan1.4", p).CombinedOutput()
	if err != nil {
		t.Fatalf("spirv-val failed for %s: %v\n%s", name, err, string(out))
	}
}

func rowBytesFor(typ gguf.TensorType, cols int) int {
	switch typ {
	case gguf.TypeIQ2_S:
		return (cols / 256) * 82
	case gguf.TypeIQ2_XXS:
		return (cols / 256) * 66
	case gguf.TypeQ2_0:
		return (cols / 64) * 18
	case gguf.TypeIQ4_NL:
		return (cols / 32) * 18
	case gguf.TypeQ5_0:
		return (cols / 32) * 22
	default:
		panic(typ)
	}
}

func makeRandomQuantMatrix(rng *rand.Rand, typ gguf.TensorType, rows, cols int) (raw []byte, f32 []float32) {
	rowBytes := rowBytesFor(typ, cols)
	raw = make([]byte, rows*rowBytes)
	f32 = make([]float32, rows*cols)
	// Generate realistic small FP16 scales (~0.01..0.05) so dequantized weights lie in [-1.5, +1.5]
	// matching real Qwen3.8-Flash-Next UD-IQ2_XS expert weight distributions!
	for r := 0; r < rows; r++ {
		rb := raw[r*rowBytes : (r+1)*rowBytes]
		for i := range rb {
			rb[i] = byte(rng.Intn(256))
		}
		var blkBytes, blkElems int
		switch typ {
		case gguf.TypeIQ2_S:
			blkBytes, blkElems = 82, 256
		case gguf.TypeIQ2_XXS:
			blkBytes, blkElems = 66, 256
		case gguf.TypeQ2_0:
			blkBytes, blkElems = 18, 64
		case gguf.TypeIQ4_NL:
			blkBytes, blkElems = 18, 32
		case gguf.TypeQ5_0:
			blkBytes, blkElems = 22, 32
		}
		nb := cols / blkElems
		for b := 0; b < nb; b++ {
			// FP16 ~ 0.008 (0x2000) to 0.031 (0x2800) for IQ2/IQ4/Q5, or ~0.125 (0x3000) for Q2_0
			var h uint16
			if typ == gguf.TypeIQ2_S || typ == gguf.TypeIQ2_XXS {
				h = uint16(0x1E00 + rng.Intn(0x0600)) // ~0.005..0.015
			} else if typ == gguf.TypeIQ4_NL || typ == gguf.TypeQ5_0 {
				h = uint16(0x2000 + rng.Intn(0x0600)) // ~0.008..0.025
			} else {
				h = uint16(0x2800 + rng.Intn(0x0800)) // ~0.03..0.12
			}
			binary.LittleEndian.PutUint16(rb[b*blkBytes:], h)
		}
		if err := quant.DequantizeRow(typ, rb, f32[r*cols:(r+1)*cols]); err != nil {
			panic(err)
		}
	}
	return raw, f32
}

func TestGroupedFusedMoEFP8R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Validate SPIR-V & compile all 7 shaders + print RADV compiler stats!
	qSPV := QuantizePerTokenFP8FastShader()
	validateSPIRVIfToolAvailable(t, "QuantizePerTokenFP8Fast", qSPV)
	pQuant, err := ctx.CreateComputePipeline(qSPV, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QuantizePerTokenFP8Fast: %v", err)
	}
	defer ctx.DestroyComputePipeline(pQuant)

	guPipes := make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, gt := range []gguf.TensorType{gguf.TypeIQ2_S, gguf.TypeIQ2_XXS, gguf.TypeQ2_0} {
		spv := GroupedFusedMoEGateUpFP8Shader(gt)
		validateSPIRVIfToolAvailable(t, "GroupedFusedMoEGateUp_"+gt.String(), spv)
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(GroupedFusedMoEPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile GateUp %s: %v", gt, err)
		}
		defer ctx.DestroyComputePipeline(p)
		guPipes[gt] = p
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds, waves int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "Spilled VGPRs":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats GateUp_%-7s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", gt, vgpr, spill, code, lds, waves)
		}
	}

	dnPipes := make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
		spv := GroupedFusedMoEDownFP8Shader(dt)
		validateSPIRVIfToolAvailable(t, "GroupedFusedMoEDown_"+dt.String(), spv)
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(GroupedFusedMoEPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile Down %s: %v", dt, err)
		}
		defer ctx.DestroyComputePipeline(p)
		dnPipes[dt] = p
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds, waves int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "Spilled VGPRs":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats Down_%-7s  : VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", dt, vgpr, spill, code, lds, waves)
		}
	}

	// Upload LUTs
	mkHostBuf := func(data []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		return b
	}
	u64Bytes := func(s []uint64) []byte {
		return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*8)
	}
	i8Bytes := func(s []int8) []byte {
		return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s))
	}
	lutXXS := mkHostBuf(u64Bytes(quant.IQ2XXSGrid()[:]))
	lutS := mkHostBuf(u64Bytes(quant.IQ2SGrid()[:]))
	lutSigns := mkHostBuf(quant.KSignsIQ2XS()[:])
	lutIQ4 := mkHostBuf(i8Bytes(quant.KValuesIQ4NL()[:]))
	defer func() {
		ctx.DestroyBuffer(lutXXS); ctx.DestroyBuffer(lutS); ctx.DestroyBuffer(lutSigns); ctx.DestroyBuffer(lutIQ4)
	}()

	// 2. Numerical accuracy test across ALL (GateUpType, DownType) pairs with 3 experts & non-multiple-of-64 token counts!
	const D = 2560
	const FFN = 640
	const numTok = 192
	rng := rand.New(rand.NewSource(42))
	xHost := make([]float32, numTok*D)
	for i := range xHost {
		xHost[i] = float32(rng.NormFloat64() * 0.5)
	}
	xBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&xHost[0])), len(xHost)*4))
	xFP8Buf := mkHostBuf(make([]byte, numTok*D))
	xScBuf := mkHostBuf(make([]byte, numTok*4))
	defer func() { ctx.DestroyBuffer(xBuf); ctx.DestroyBuffer(xFP8Buf); ctx.DestroyBuffer(xScBuf) }()

	// Quantize X -> XFP8 once
	pcQX := QuantPushConst{SrcAddr: xBuf.BDA, DstAddr: xFP8Buf.BDA, ScaleAddr: xScBuf.BDA, Rows: numTok, Cols: D}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), numTok, 1, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	pairs := []struct {
		gt gguf.TensorType
		dt gguf.TensorType
	}{
		{gguf.TypeIQ2_S, gguf.TypeIQ4_NL},
		{gguf.TypeIQ2_XXS, gguf.TypeQ2_0},
		{gguf.TypeQ2_0, gguf.TypeQ5_0},
	}

	for _, pr := range pairs {
		cnts := []int{70, 17, 130} // deliberately non-multiple of 64!
		totTok := 70 + 17 + 130
		bucketIdx := make([]uint32, totTok)
		for i := range bucketIdx {
			bucketIdx[i] = uint32((i*37 + 13) % numTok)
		}
		var jobs []MoEGroupJob
		var tiles []MoETileMapEntry
		var wBufs []*vk.Buffer
		var refGate, refUp, refDown [][]float32
		off := 0
		for eIdx, c := range cnts {
			gRaw, gF := makeRandomQuantMatrix(rng, pr.gt, FFN, D)
			uRaw, uF := makeRandomQuantMatrix(rng, pr.gt, FFN, D)
			dRaw, dF := makeRandomQuantMatrix(rng, pr.dt, D, FFN)
			bg, bu, bd := mkHostBuf(gRaw), mkHostBuf(uRaw), mkHostBuf(dRaw)
			wBufs = append(wBufs, bg, bu, bd)
			refGate = append(refGate, gF)
			refUp = append(refUp, uF)
			refDown = append(refDown, dF)
			jobs = append(jobs, MoEGroupJob{
				BDAGate: bg.BDA, BDAUp: bu.BDA, BDADown: bd.BDA,
				TokOff: uint32(off), TokCnt: uint32(c), OutOff: uint32(off),
			})
			for m := 0; m < c; m += 64 {
				tiles = append(tiles, MoETileMapEntry{JobIdx: uint32(eIdx), MLocalBase: uint32(m)})
			}
			off += c
		}

		jobsBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&jobs[0])), len(jobs)*int(unsafe.Sizeof(MoEGroupJob{}))))
		tilesBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&tiles[0])), len(tiles)*8))
		bktBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bucketIdx[0])), len(bucketIdx)*4))
		hidF32Buf := mkHostBuf(make([]byte, totTok*FFN*4))
		hidFP8Buf := mkHostBuf(make([]byte, totTok*FFN))
		hidScBuf := mkHostBuf(make([]byte, totTok*4))
		outF32Buf := mkHostBuf(make([]byte, totTok*D*4))

		var gL1, gL2, dL1 uint64
		switch pr.gt {
		case gguf.TypeIQ2_S:
			gL1 = lutS.BDA
		case gguf.TypeIQ2_XXS:
			gL1, gL2 = lutXXS.BDA, lutSigns.BDA
		}
		if pr.dt == gguf.TypeIQ4_NL {
			dL1 = lutIQ4.BDA
		}

		pcGU := GroupedFusedMoEPushConst{
			JobsAddr: jobsBuf.BDA, TileMapAddr: tilesBuf.BDA,
			XFP8Addr: xFP8Buf.BDA, XScaleAddr: xScBuf.BDA,
			BucketIdxAddr: bktBuf.BDA, OutAddr: hidF32Buf.BDA,
			LutAddr: gL1, Lut2Addr: gL2,
			N: FFN, K: D, WScale: 128.0, TotalMTiles: uint32(len(tiles)),
		}
		pcQH := QuantPushConst{SrcAddr: hidF32Buf.BDA, DstAddr: hidFP8Buf.BDA, ScaleAddr: hidScBuf.BDA, Rows: uint32(totTok), Cols: FFN}
		pcDn := GroupedFusedMoEPushConst{
			JobsAddr: jobsBuf.BDA, TileMapAddr: tilesBuf.BDA,
			XFP8Addr: hidFP8Buf.BDA, XScaleAddr: hidScBuf.BDA,
			OutAddr: outF32Buf.BDA, LutAddr: dL1,
			N: D, K: FFN, WScale: 128.0, TotalMTiles: uint32(len(tiles)),
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, guPipes[pr.gt], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), FFN/32, uint32(len(tiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQH), uint32(unsafe.Sizeof(pcQH)), uint32(totTok), 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, dnPipes[pr.dt], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), D/64, uint32(len(tiles)), 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		gotHid := unsafe.Slice((*float32)(hidF32Buf.Mapped), totTok*FFN)
		gotOut := unsafe.Slice((*float32)(outF32Buf.Mapped), totTok*D)

		// Compare sample rows from every expert against exact FP32 CPU oracle!
		var dotH, nGH, nRH, dotO, nGO, nRO float64
		for eIdx, j := range jobs {
			checkRows := []int{0, int(j.TokCnt) / 2, int(j.TokCnt) - 1}
			for _, m := range checkRows {
				srcT := int(bucketIdx[int(j.TokOff)+m])
				xRow := xHost[srcT*D : (srcT+1)*D]
				hRef := make([]float32, FFN)
				for n := 0; n < FFN; n++ {
					var sg, su float32
					gRow := refGate[eIdx][n*D : (n+1)*D]
					uRow := refUp[eIdx][n*D : (n+1)*D]
					for k := 0; k < D; k++ {
						sg += xRow[k] * gRow[k]
						su += xRow[k] * uRow[k]
					}
					sw := (sg / (1.0 + float32(math.Exp(float64(-sg))))) * su
					hRef[n] = sw
					gh := gotHid[(int(j.OutOff)+m)*FFN+n]
					dotH += float64(gh) * float64(sw)
					nGH += float64(gh) * float64(gh)
					nRH += float64(sw) * float64(sw)
				}
				for n := 0; n < D; n++ {
					var sd float32
					dRow := refDown[eIdx][n*FFN : (n+1)*FFN]
					for k := 0; k < FFN; k++ {
						sd += hRef[k] * dRow[k]
					}
					goV := gotOut[(int(j.OutOff)+m)*D+n]
					dotO += float64(goV) * float64(sd)
					nGO += float64(goV) * float64(goV)
					nRO += float64(sd) * float64(sd)
				}
			}
		}
		cosH := dotH / (math.Sqrt(nGH) * math.Sqrt(nRH))
		cosO := dotO / (math.Sqrt(nGO) * math.Sqrt(nRO))
		t.Logf("Accuracy (%s + %s): GateUpSwiGLU cos=%.6f | FullMoEOut cos=%.6f", pr.gt, pr.dt, cosH, cosO)
		if cosH < 0.995 || cosO < 0.990 {
			t.Errorf("accuracy too low for (%s, %s): cosH=%.6f cosO=%.6f", pr.gt, pr.dt, cosH, cosO)
		}

		for _, b := range wBufs {
			ctx.DestroyBuffer(b)
		}
		for _, b := range []*vk.Buffer{jobsBuf, tilesBuf, bktBuf, hidF32Buf, hidFP8Buf, hidScBuf, outF32Buf} {
			ctx.DestroyBuffer(b)
		}
	}

	// 3. Speed microbenchmark: 18K 1-layer MoE equivalent (256 experts x 360 tokens = 92,160 token-expert pairs -> 2x for 512 experts!)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	const bExps = 256
	const bTokPerExp = 360
	const bTotTok = bExps * bTokPerExp // 92,160 (half of 18K*10 = 184,320 -> 1 full VRAM batch!)
	const bT = 18432
	gOneBytes := uint64(FFN * rowBytesFor(gguf.TypeIQ2_S, D))
	dOneBytes := uint64(D * rowBytesFor(gguf.TypeIQ4_NL, FFN))
	// Allocate 32 distinct experts in DEVICE_LOCAL VRAM and cycle across 256 jobs to exercise realistic cache footprint
	devWG := allocDev(32 * gOneBytes)
	devWU := allocDev(32 * gOneBytes)
	devWD := allocDev(32 * dOneBytes)
	devXFP8 := allocDev(bT * D)
	devXSc := allocDev(bT * 4)
	devHidF32 := allocDev(bTotTok * FFN * 4)
	devHidFP8 := allocDev(bTotTok * FFN)
	devHidSc := allocDev(bTotTok * 4)
	devOutF32 := allocDev(bTotTok * D * 4)
	bJobs := make([]MoEGroupJob, bExps)
	var bTiles []MoETileMapEntry
	bBkt := make([]uint32, bTotTok)
	for i := range bBkt {
		bBkt[i] = uint32(i % bT)
	}
	for e := 0; e < bExps; e++ {
		off := uint32(e * bTokPerExp)
		slot := uint64(e % 32)
		bJobs[e] = MoEGroupJob{
			BDAGate: devWG.BDA + slot*gOneBytes,
			BDAUp:   devWU.BDA + slot*gOneBytes,
			BDADown: devWD.BDA + slot*dOneBytes,
			TokOff:  off, TokCnt: bTokPerExp, OutOff: off,
		}
		for m := 0; m < bTokPerExp; m += 64 {
			bTiles = append(bTiles, MoETileMapEntry{JobIdx: uint32(e), MLocalBase: uint32(m)})
		}
	}
	bJobsBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bJobs[0])), len(bJobs)*int(unsafe.Sizeof(MoEGroupJob{}))))
	bTilesBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bTiles[0])), len(bTiles)*8))
	bBktBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bBkt[0])), len(bBkt)*4))
	defer func() {
		for _, b := range []*vk.Buffer{devWG, devWU, devWD, devXFP8, devXSc, devHidF32, devHidFP8, devHidSc, devOutF32, bJobsBuf, bTilesBuf, bBktBuf} {
			ctx.DestroyBuffer(b)
		}
	}()

	pcGU := GroupedFusedMoEPushConst{
		JobsAddr: bJobsBuf.BDA, TileMapAddr: bTilesBuf.BDA,
		XFP8Addr: devXFP8.BDA, XScaleAddr: devXSc.BDA,
		BucketIdxAddr: bBktBuf.BDA, OutAddr: devHidF32.BDA,
		LutAddr: lutS.BDA, N: FFN, K: D, WScale: 128.0, TotalMTiles: uint32(len(bTiles)),
	}
	pcQH := QuantPushConst{SrcAddr: devHidF32.BDA, DstAddr: devHidFP8.BDA, ScaleAddr: devHidSc.BDA, Rows: bTotTok, Cols: FFN}
	pcDn := GroupedFusedMoEPushConst{
		JobsAddr: bJobsBuf.BDA, TileMapAddr: bTilesBuf.BDA,
		XFP8Addr: devHidFP8.BDA, XScaleAddr: devHidSc.BDA,
		OutAddr: devOutF32.BDA, LutAddr: lutIQ4.BDA,
		N: D, K: FFN, WScale: 128.0, TotalMTiles: uint32(len(bTiles)),
	}
	qp, _ := ctx.CreateTimestampPool(8)
	defer ctx.DestroyQueryPool(qp)

	runOnce := func() (guMS, qhMS, dnMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 8)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, guPipes[gguf.TypeIQ2_S], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), FFN/32, uint32(len(bTiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pQuant, unsafe.Pointer(&pcQH), uint32(unsafe.Sizeof(pcQH)), 32768, uint32((bTotTok+32767)/32768), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, dnPipes[gguf.TypeIQ4_NL], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), D/64, uint32(len(bTiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		pNS := float64(ctx.Info.TimestampPeriodNS)
		return float64(ts[1]-ts[0]) * pNS / 1e6, float64(ts[2]-ts[1]) * pNS / 1e6, float64(ts[3]-ts[2]) * pNS / 1e6
	}
	runOnce() // warmup
	t0 := time.Now()
	guMS, qhMS, dnMS := runOnce()
	_ = t0
	totHalf := guMS + qhMS + dnMS
	flops := float64(bTotTok) * 3.0 * 2.0 * float64(D) * float64(FFN) // Gate + Up + Down
	tflops := flops / (totHalf * 1e9)
	t.Logf("18K Half-Layer (256 exps, 92K pairs): GateUp=%.2f ms, QuantH=%.2f ms, Down=%.2f ms -> Total=%.2f ms (%.1f TFLOPS) | Est 18K 48-layer GPU MoE = %.0f ms!",
		guMS, qhMS, dnMS, totHalf, tflops, totHalf*2.0*48.0)
}

func TestGroupedFusedMoES8R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	ctx.SetCapturePipelineStats(true)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	logStats := func(name string, p *vk.ComputePipeline) {
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds, waves int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "Spilled VGPRs":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats %-22s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
		}
	}

	// 1. Validate SPIR-V & compile all 9 S8 shaders + print RADV compiler stats!
	q256SPV := QuantizePerBlock256S8Shader()
	validateSPIRVIfToolAvailable(t, "QuantizePerBlock256S8", q256SPV)
	pQ256, err := ctx.CreateComputePipeline(q256SPV, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QuantizePerBlock256S8: %v", err)
	}
	defer ctx.DestroyComputePipeline(pQ256)
	logStats("QuantPerBlock256S8", pQ256)

	q32SPV := QuantizePerBlock32S8Shader()
	validateSPIRVIfToolAvailable(t, "QuantizePerBlock32S8", q32SPV)
	pQ32, err := ctx.CreateComputePipeline(q32SPV, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QuantizePerBlock32S8: %v", err)
	}
	defer ctx.DestroyComputePipeline(pQ32)
	logStats("QuantPerBlock32S8", pQ32)

	q64SPV := QuantizePerBlock64S8Shader()
	validateSPIRVIfToolAvailable(t, "QuantizePerBlock64S8", q64SPV)
	pQ64, err := ctx.CreateComputePipeline(q64SPV, uint32(unsafe.Sizeof(QuantPushConst{})), 32)
	if err != nil {
		t.Fatalf("compile QuantizePerBlock64S8: %v", err)
	}
	defer ctx.DestroyComputePipeline(pQ64)
	logStats("QuantPerBlock64S8", pQ64)

	guPipes := make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, gt := range []gguf.TensorType{gguf.TypeIQ2_S, gguf.TypeIQ2_XXS, gguf.TypeQ2_0} {
		spv := GroupedFusedMoEGateUpS8Shader(gt)
		validateSPIRVIfToolAvailable(t, "GroupedFusedMoEGateUpS8_"+gt.String(), spv)
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(GroupedFusedMoEPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile GateUpS8 %s: %v", gt, err)
		}
		defer ctx.DestroyComputePipeline(p)
		guPipes[gt] = p
		logStats("GateUpS8_"+gt.String(), p)
	}

	dnPipes := make(map[gguf.TensorType]*vk.ComputePipeline)
	for _, dt := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
		spv := GroupedFusedMoEDownS8Shader(dt)
		validateSPIRVIfToolAvailable(t, "GroupedFusedMoEDownS8_"+dt.String(), spv)
		p, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(GroupedFusedMoEPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile DownS8 %s: %v", dt, err)
		}
		defer ctx.DestroyComputePipeline(p)
		dnPipes[dt] = p
		logStats("DownS8_"+dt.String(), p)
	}

	mkHostBuf := func(data []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		return b
	}
	u64Bytes := func(s []uint64) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*8) }
	i8Bytes := func(s []int8) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)) }
	lutXXS := mkHostBuf(u64Bytes(quant.IQ2XXSGrid()[:]))
	lutS := mkHostBuf(u64Bytes(quant.IQ2SGrid()[:]))
	lutSigns := mkHostBuf(quant.KSignsIQ2XS()[:])
	lutIQ4 := mkHostBuf(i8Bytes(quant.KValuesIQ4NL()[:]))
	defer func() {
		ctx.DestroyBuffer(lutXXS); ctx.DestroyBuffer(lutS); ctx.DestroyBuffer(lutSigns); ctx.DestroyBuffer(lutIQ4)
	}()

	// 2. Accuracy test across ALL 3 (GateUpType, DownType) pairs!
	const D = 2560
	const FFN = 640
	const numTok = 192
	rng := rand.New(rand.NewSource(42))
	xHost := make([]float32, numTok*D)
	for i := range xHost {
		xHost[i] = float32(rng.NormFloat64() * 0.5)
	}
	xBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&xHost[0])), len(xHost)*4))
	xS8Buf := mkHostBuf(make([]byte, numTok*D))
	xScBuf := mkHostBuf(make([]byte, numTok*(D/256)*4))
	defer func() { ctx.DestroyBuffer(xBuf); ctx.DestroyBuffer(xS8Buf); ctx.DestroyBuffer(xScBuf) }()

	pcQX := QuantPushConst{SrcAddr: xBuf.BDA, DstAddr: xS8Buf.BDA, ScaleAddr: xScBuf.BDA, Rows: numTok, Cols: D}
	_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
	ctx.CmdBindDispatch(cb, pQ256, unsafe.Pointer(&pcQX), uint32(unsafe.Sizeof(pcQX)), D/256, numTok, 1)
	_ = ctx.EndCmd(cb)
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatal(err)
	}

	pairs := []struct {
		gt gguf.TensorType
		dt gguf.TensorType
	}{
		{gguf.TypeIQ2_S, gguf.TypeIQ4_NL},
		{gguf.TypeIQ2_XXS, gguf.TypeQ2_0},
		{gguf.TypeQ2_0, gguf.TypeQ5_0},
	}

	for _, pr := range pairs {
		cnts := []int{140, 17, 270}
		totTok := 140 + 17 + 270
		bucketIdx := make([]uint32, totTok)
		for i := range bucketIdx {
			bucketIdx[i] = uint32((i*37 + 13) % numTok)
		}
		var jobs []MoEGroupJob
		var tiles []MoETileMapEntry
		var wBufs []*vk.Buffer
		var refGate, refUp, refDown [][]float32
		off := 0
		for eIdx, c := range cnts {
			gRaw, gF := makeRandomQuantMatrix(rng, pr.gt, FFN, D)
			uRaw, uF := makeRandomQuantMatrix(rng, pr.gt, FFN, D)
			dRaw, dF := makeRandomQuantMatrix(rng, pr.dt, D, FFN)
			bg, bu, bd := mkHostBuf(gRaw), mkHostBuf(uRaw), mkHostBuf(dRaw)
			wBufs = append(wBufs, bg, bu, bd)
			refGate = append(refGate, gF)
			refUp = append(refUp, uF)
			refDown = append(refDown, dF)
			jobs = append(jobs, MoEGroupJob{
				BDAGate: bg.BDA, BDAUp: bu.BDA, BDADown: bd.BDA,
				TokOff: uint32(off), TokCnt: uint32(c), OutOff: uint32(off),
			})
			for m := 0; m < c; m += 128 {
				tiles = append(tiles, MoETileMapEntry{JobIdx: uint32(eIdx), MLocalBase: uint32(m)})
			}
			off += c
		}

		jobsBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&jobs[0])), len(jobs)*int(unsafe.Sizeof(MoEGroupJob{}))))
		tilesBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&tiles[0])), len(tiles)*8))
		bktBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bucketIdx[0])), len(bucketIdx)*4))
		hidF32Buf := mkHostBuf(make([]byte, totTok*FFN*4))
		hidS8Buf := mkHostBuf(make([]byte, totTok*FFN))
		hidScBuf := mkHostBuf(make([]byte, totTok*(FFN/32)*4))
		outF32Buf := mkHostBuf(make([]byte, totTok*D*4))

		var gL1, gL2, dL1 uint64
		switch pr.gt {
		case gguf.TypeIQ2_S:
			gL1 = lutS.BDA
		case gguf.TypeIQ2_XXS:
			gL1, gL2 = lutXXS.BDA, lutSigns.BDA
		}
		if pr.dt == gguf.TypeIQ4_NL {
			dL1 = lutIQ4.BDA
		}

		pcGU := GroupedFusedMoEPushConst{
			JobsAddr: jobsBuf.BDA, TileMapAddr: tilesBuf.BDA,
			XFP8Addr: xS8Buf.BDA, XScaleAddr: xScBuf.BDA,
			BucketIdxAddr: bktBuf.BDA, OutAddr: hidF32Buf.BDA,
			LutAddr: gL1, Lut2Addr: gL2,
			N: FFN, K: D, TotalMTiles: uint32(len(tiles)),
		}
		pcQH := QuantPushConst{SrcAddr: hidF32Buf.BDA, DstAddr: hidS8Buf.BDA, ScaleAddr: hidScBuf.BDA, Rows: uint32(totTok), Cols: FFN}
		pcDn := GroupedFusedMoEPushConst{
			JobsAddr: jobsBuf.BDA, TileMapAddr: tilesBuf.BDA,
			XFP8Addr: hidS8Buf.BDA, XScaleAddr: hidScBuf.BDA,
			OutAddr: outF32Buf.BDA, LutAddr: dL1,
			N: D, K: FFN, TotalMTiles: uint32(len(tiles)),
		}

		pQH := pQ32
		qBlks := uint32(FFN / 32)
		if pr.dt == gguf.TypeQ2_0 {
			pQH = pQ64
			qBlks = uint32(FFN / 64)
		}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, guPipes[pr.gt], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), FFN/32, uint32(len(tiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pQH, unsafe.Pointer(&pcQH), uint32(unsafe.Sizeof(pcQH)), qBlks, uint32(totTok), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, dnPipes[pr.dt], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), D/64, uint32(len(tiles)), 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		gotHid := unsafe.Slice((*float32)(hidF32Buf.Mapped), totTok*FFN)
		gotOut := unsafe.Slice((*float32)(outF32Buf.Mapped), totTok*D)

		var dotH, nGH, nRH, dotO, nGO, nRO float64
		for eIdx, j := range jobs {
			checkRows := []int{0, int(j.TokCnt) / 2, int(j.TokCnt) - 1}
			for _, m := range checkRows {
				srcT := int(bucketIdx[int(j.TokOff)+m])
				xRow := xHost[srcT*D : (srcT+1)*D]
				hRef := make([]float32, FFN)
				for n := 0; n < FFN; n++ {
					var sg, su float32
					gRow := refGate[eIdx][n*D : (n+1)*D]
					uRow := refUp[eIdx][n*D : (n+1)*D]
					for k := 0; k < D; k++ {
						sg += xRow[k] * gRow[k]
						su += xRow[k] * uRow[k]
					}
					sw := (sg / (1.0 + float32(math.Exp(float64(-sg))))) * su
					hRef[n] = sw
					gh := gotHid[(int(j.OutOff)+m)*FFN+n]
					dotH += float64(gh) * float64(sw)
					nGH += float64(gh) * float64(gh)
					nRH += float64(sw) * float64(sw)
				}
				for n := 0; n < D; n++ {
					var sd float32
					dRow := refDown[eIdx][n*FFN : (n+1)*FFN]
					for k := 0; k < FFN; k++ {
						sd += hRef[k] * dRow[k]
					}
					goV := gotOut[(int(j.OutOff)+m)*D+n]
					dotO += float64(goV) * float64(sd)
					nGO += float64(goV) * float64(goV)
					nRO += float64(sd) * float64(sd)
				}
			}
		}
		cosH := dotH / (math.Sqrt(nGH) * math.Sqrt(nRH))
		cosO := dotO / (math.Sqrt(nGO) * math.Sqrt(nRO))
		t.Logf("S8 Accuracy (%s + %s): GateUpSwiGLU cos=%.7f | FullMoEOut cos=%.7f", pr.gt, pr.dt, cosH, cosO)
		if cosH < 0.9995 || cosO < 0.9990 {
			t.Errorf("S8 accuracy below target for (%s, %s): cosH=%.7f cosO=%.7f", pr.gt, pr.dt, cosH, cosO)
		}

		for _, b := range wBufs {
			ctx.DestroyBuffer(b)
		}
		for _, b := range []*vk.Buffer{jobsBuf, tilesBuf, bktBuf, hidF32Buf, hidS8Buf, hidScBuf, outF32Buf} {
			ctx.DestroyBuffer(b)
		}
	}

	// 3. Speed microbenchmark: 18K Half-Layer (256 experts x 360 tokens = 92,160 pairs)
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	const bExps = 256
	const bTokPerExp = 360
	const bTotTok = bExps * bTokPerExp
	const bT = 18432
	gOneBytes := uint64(FFN * rowBytesFor(gguf.TypeIQ2_S, D))
	dOneBytes := uint64(D * rowBytesFor(gguf.TypeIQ4_NL, FFN))
	devWG := allocDev(32 * gOneBytes)
	devWU := allocDev(32 * gOneBytes)
	devWD := allocDev(32 * dOneBytes)
	devXS8 := allocDev(bT * D)
	devXSc := allocDev(bT * (D / 256) * 4)
	devHidF32 := allocDev(bTotTok * FFN * 4)
	devHidS8 := allocDev(bTotTok * FFN)
	devHidSc := allocDev(bTotTok * (FFN / 32) * 4)
	devOutF32 := allocDev(bTotTok * D * 4)
	bJobs := make([]MoEGroupJob, bExps)
	var bTiles []MoETileMapEntry
	bBkt := make([]uint32, bTotTok)
	for i := range bBkt {
		bBkt[i] = uint32(i % bT)
	}
	for e := 0; e < bExps; e++ {
		off := uint32(e * bTokPerExp)
		slot := uint64(e % 32)
		bJobs[e] = MoEGroupJob{
			BDAGate: devWG.BDA + slot*gOneBytes,
			BDAUp:   devWU.BDA + slot*gOneBytes,
			BDADown: devWD.BDA + slot*dOneBytes,
			TokOff:  off, TokCnt: bTokPerExp, OutOff: off,
		}
		for m := 0; m < bTokPerExp; m += 128 {
			bTiles = append(bTiles, MoETileMapEntry{JobIdx: uint32(e), MLocalBase: uint32(m)})
		}
	}
	bJobsBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bJobs[0])), len(bJobs)*int(unsafe.Sizeof(MoEGroupJob{}))))
	bTilesBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bTiles[0])), len(bTiles)*8))
	bBktBuf := mkHostBuf(unsafe.Slice((*byte)(unsafe.Pointer(&bBkt[0])), len(bBkt)*4))
	defer func() {
		for _, b := range []*vk.Buffer{devWG, devWU, devWD, devXS8, devXSc, devHidF32, devHidS8, devHidSc, devOutF32, bJobsBuf, bTilesBuf, bBktBuf} {
			ctx.DestroyBuffer(b)
		}
	}()

	pcGU := GroupedFusedMoEPushConst{
		JobsAddr: bJobsBuf.BDA, TileMapAddr: bTilesBuf.BDA,
		XFP8Addr: devXS8.BDA, XScaleAddr: devXSc.BDA,
		BucketIdxAddr: bBktBuf.BDA, OutAddr: devHidF32.BDA,
		LutAddr: lutS.BDA, N: FFN, K: D, TotalMTiles: uint32(len(bTiles)),
	}
	pcQH := QuantPushConst{SrcAddr: devHidF32.BDA, DstAddr: devHidS8.BDA, ScaleAddr: devHidSc.BDA, Rows: bTotTok, Cols: FFN}
	pcDn := GroupedFusedMoEPushConst{
		JobsAddr: bJobsBuf.BDA, TileMapAddr: bTilesBuf.BDA,
		XFP8Addr: devHidS8.BDA, XScaleAddr: devHidSc.BDA,
		OutAddr: devOutF32.BDA, LutAddr: lutIQ4.BDA,
		N: D, K: FFN, TotalMTiles: uint32(len(bTiles)),
	}
	qp, _ := ctx.CreateTimestampPool(8)
	defer ctx.DestroyQueryPool(qp)

	runOnce := func() (guMS, qhMS, dnMS float64) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 8)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, guPipes[gguf.TypeIQ2_S], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), FFN/32, uint32(len(bTiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pQ32, unsafe.Pointer(&pcQH), uint32(unsafe.Sizeof(pcQH)), FFN/32, 32768, uint32((bTotTok+32767)/32768))
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, dnPipes[gguf.TypeIQ4_NL], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), D/64, uint32(len(bTiles)), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		pNS := float64(ctx.Info.TimestampPeriodNS)
		return float64(ts[1]-ts[0]) * pNS / 1e6, float64(ts[2]-ts[1]) * pNS / 1e6, float64(ts[3]-ts[2]) * pNS / 1e6
	}
	runOnce() // warmup
	guMS, qhMS, dnMS := runOnce()
	totHalf := guMS + qhMS + dnMS
	flops := float64(bTotTok) * 3.0 * 2.0 * float64(D) * float64(FFN)
	tflops := flops / (totHalf * 1e9)
	t.Logf("S8 18K Half-Layer (256 exps, 92K pairs): GateUp=%.2f ms, QuantH=%.2f ms, Down=%.2f ms -> Total=%.2f ms (%.1f TOPS) | Est 18K 48-layer GPU MoE = %.0f ms!",
		guMS, qhMS, dnMS, totHalf, tflops, totHalf*2.0*48.0)
}
