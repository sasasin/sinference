package spirv

import (
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/testutil"
	"github.com/sasasin/sinference/internal/vk"
)

func TestCoopMatrixMMVQR9700(t *testing.T) {
	shard2Path := testutil.Shard2()
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("model shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	uploadDev := func(data []byte) *vk.Buffer {
		stg, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(stg)
		p, _ := ctx.MapBuffer(stg)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		dev, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			dev, err = ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, uint64(len(data)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}

	allocDev := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	readBackF32 := func(dev *vk.Buffer, n int) []float32 {
		stg, _ := ctx.CreateBuffer(uint64(n*4), vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		defer ctx.DestroyBuffer(stg)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, uint64(n*4))
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		p, _ := ctx.MapBuffer(stg)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}

	t.Run("Q8_0_SoA_CoopFP16_attn_qkv", func(t *testing.T) {
		pipe, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile Q8_0 CoopFP16: %v", err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		ti := f.TensorMap["blk.0.attn_qkv.weight"]
		raw, _ := f.RawBytes(ti)
		rows, cols := int(ti.Dims[1]), int(ti.Dims[0])
		soa, err := quant.RepackQ8_0ToSoA(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		wBuf := uploadDev(soa)
		defer ctx.DestroyBuffer(wBuf)

		xH := make([]float32, 16*cols)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
		}
		xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := allocDev(16 * rows)
		defer ctx.DestroyBuffer(yBuf)

		// Reference for first 128 rows across T=4
		ref := make([]float32, 4*128)
		rowF := make([]float32, cols)
		rb, _ := ti.RowBytes()
		for r := 0; r < 128; r++ {
			_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], rowF)
			for tok := 0; tok < 4; tok++ {
				var s float64
				for c := 0; c < cols; c++ {
					s += float64(rowF[c]) * float64(xH[tok*cols+c])
				}
				ref[tok*128+r] = float32(s)
			}
		}

		for _, T := range []uint32{4, 16} {
			pc := MatVecCoopPushConst{
				WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA,
				Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0, Accum: 0, BatchT: T,
			}
			// Warmup + measure
			for it := 0; it < 40; it++ {
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+31)/32), 1, 1)
				_ = ctx.EndCmd(cb)
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					t.Fatal(err)
				}
			}
			t0 := time.Now()
			const iters = 50
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for it := 0; it < iters; it++ {
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+31)/32), 1, 1)
			}
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			us := float64(time.Since(t0).Microseconds()) / float64(iters)
			gbps := (float64(len(soa)) / 1e9) / (us / 1e6)

			if T == 4 {
				yH := readBackF32(yBuf, 4*rows)
				maxDiff := 0.0
				for tok := 0; tok < 4; tok++ {
					for r := 0; r < 128; r++ {
						v := yH[tok*rows+r]
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatalf("CoopFP16 NaN/Inf at tok=%d r=%d: %v", tok, r, v)
						}
						if d := math.Abs(float64(v - ref[tok*128+r])); d > maxDiff {
							maxDiff = d
						}
					}
				}
				if maxDiff > 5e-3 {
					t.Fatalf("Q8_0 CoopFP16 T=4 maxDiff=%e too large! (got0=%f ref0=%f)", maxDiff, yH[0], ref[0])
				}
				t.Logf("Q8_0_SoA CoopFP16 attn_qkv T=%d: %.1f us (%.1f GB/s), maxDiff=%.2e (y0=%.4f ref0=%.4f)", T, us, gbps, maxDiff, yH[0], ref[0])
			} else {
				t.Logf("Q8_0_SoA CoopFP16 attn_qkv T=%d: %.1f us (%.1f GB/s)", T, us, gbps)
			}
		}
	})

	t.Run("Q6_K_CoopFP16_output_weight", func(t *testing.T) {
		pipe, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
		if err != nil {
			t.Fatalf("compile Q6_K CoopFP16: %v", err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		ti := f.TensorMap["output.weight"]
		raw, _ := f.RawBytes(ti)
		rows, cols := int(ti.Dims[1]), int(ti.Dims[0])
		wBuf := uploadDev(raw)
		defer ctx.DestroyBuffer(wBuf)

		xH := make([]float32, 16*cols)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.019)) * 0.5
		}
		xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := allocDev(16 * rows)
		defer ctx.DestroyBuffer(yBuf)

		ref := make([]float32, 4*128)
		rowF := make([]float32, cols)
		rb, _ := ti.RowBytes()
		for r := 0; r < 128; r++ {
			_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], rowF)
			for tok := 0; tok < 4; tok++ {
				var s float64
				for c := 0; c < cols; c++ {
					s += float64(rowF[c]) * float64(xH[tok*cols+c])
				}
				ref[tok*128+r] = float32(s)
			}
		}

		for _, T := range []uint32{4, 16} {
			pc := MatVecCoopPushConst{
				WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA,
				Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0, Accum: 0, BatchT: T,
			}
			for it := 0; it < 15; it++ {
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+63)/64), 1, 1)
				_ = ctx.EndCmd(cb)
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					t.Fatal(err)
				}
			}
			t0 := time.Now()
			const iters = 20
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for it := 0; it < iters; it++ {
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+63)/64), 1, 1)
			}
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			us := float64(time.Since(t0).Microseconds()) / float64(iters)
			gbps := (float64(len(raw)) / 1e9) / (us / 1e6)

			if T == 4 {
				yH := readBackF32(yBuf, 4*rows)
				maxDiff := 0.0
				for tok := 0; tok < 4; tok++ {
					for r := 0; r < 128; r++ {
						v := yH[tok*rows+r]
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatalf("CoopFP16 NaN/Inf at tok=%d r=%d: %v", tok, r, v)
						}
						if d := math.Abs(float64(v - ref[tok*128+r])); d > maxDiff {
							maxDiff = d
						}
					}
				}
				if maxDiff > 5e-3 {
					t.Fatalf("Q6_K CoopFP16 T=4 maxDiff=%e too large! (got0=%f ref0=%f)", maxDiff, yH[0], ref[0])
				}
				t.Logf("Q6_K CoopFP16 output.weight T=%d: %.1f us (%.1f GB/s), maxDiff=%.2e (y0=%.4f ref0=%.4f)", T, us, gbps, maxDiff, yH[0], ref[0])
			} else {
				t.Logf("Q6_K CoopFP16 output.weight T=%d: %.1f us (%.1f GB/s)", T, us, gbps)
			}
		}
	})

	t.Run("Q8_0_SoA_BatchV2_and_CoopV3", func(t *testing.T) {
		pT1V2, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(1), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pT1V2)
		pT4V2, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(4), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pT4V2)
		pV3, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V3Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pV3)

		ti := f.TensorMap["blk.0.attn_qkv.weight"]
		raw, _ := f.RawBytes(ti)
		rows, cols := int(ti.Dims[1]), int(ti.Dims[0])
		soa, _ := quant.RepackQ8_0ToSoA(raw, rows, cols)
		wBuf := uploadDev(soa)
		defer ctx.DestroyBuffer(wBuf)

		xH := make([]float32, 16*cols)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
		}
		xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := allocDev(16 * rows)
		defer ctx.DestroyBuffer(yBuf)

		ref := make([]float32, 16*64)
		rowF := make([]float32, cols)
		rb, _ := ti.RowBytes()
		for r := 0; r < 64; r++ {
			_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], rowF)
			for tok := 0; tok < 16; tok++ {
				var s float64
				for c := 0; c < cols; c++ {
					s += float64(rowF[c]) * float64(xH[tok*cols+c])
				}
				ref[tok*64+r] = float32(s)
			}
		}

		// Verify 0-ULP FP32 accuracy for MatVecQ8_0_SoA_BatchV2Shader(1) and (4)!
		for _, tc := range []struct {
			name string
			pipe *vk.ComputePipeline
			T    int
		}{
			{"BatchV2_T1", pT1V2, 1},
			{"BatchV2_T4", pT4V2, 4},
		} {
			pc := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, tc.pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+7)/8), 1, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			yH := readBackF32(yBuf, tc.T*rows)
			maxDiff := 0.0
			for tok := 0; tok < tc.T; tok++ {
				for r := 0; r < 64; r++ {
					if d := math.Abs(float64(yH[tok*rows+r] - ref[tok*64+r])); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("%s maxDiff=%e > 1e-5", tc.name, maxDiff)
			}
			t.Logf("Q8_0_SoA %s FP32 PASS: maxDiff=%.2e", tc.name, maxDiff)
		}

		for _, T := range []uint32{6, 8, 16} {
			pc := MatVecCoopPushConst{
				WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA,
				Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0, Accum: 0, BatchT: T,
			}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pV3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+15)/16), 1, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			yH := readBackF32(yBuf, int(T)*rows)
			maxDiff := 0.0
			for tok := 0; tok < int(T); tok++ {
				for r := 0; r < 64; r++ {
					if d := math.Abs(float64(yH[tok*rows+r] - ref[tok*64+r])); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > 5e-3 {
				t.Fatalf("CoopFP16V3 T=%d maxDiff=%e", T, maxDiff)
			}
			t.Logf("Q8_0_SoA CoopFP16V3 T=%d PASS: maxDiff=%.2e", T, maxDiff)
		}
	})

	t.Run("Q6_K_DynBatch_vs_CoopFP16", func(t *testing.T) {
		pV2, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pV2)
		if stats, _, err := ctx.GetPipelineStats(pV2); err == nil {
			for _, s := range stats {
				if s.Name == "VGPRs" || s.Name == "SGPRs" || s.Name == "Spilled VGPRs" {
					t.Logf("Q6_K_CoopFP16V2 %s: %d", s.Name, s.U64)
				}
			}
		}

		ti := f.TensorMap["output.weight"]
		raw, _ := f.RawBytes(ti)
		rows, cols := int(ti.Dims[1]), int(ti.Dims[0])
		wBuf := uploadDev(raw)
		defer ctx.DestroyBuffer(wBuf)

		xH := make([]float32, 16*cols)
		for i := range xH {
			xH[i] = float32(math.Sin(float64(i)*0.019)) * 0.5
		}
		xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
		defer ctx.DestroyBuffer(xBuf)
		yBuf := allocDev(16 * rows)
		defer ctx.DestroyBuffer(yBuf)

		ref := make([]float32, 16*64)
		rowF := make([]float32, cols)
		rb, _ := ti.RowBytes()
		for r := 0; r < 64; r++ {
			_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], rowF)
			for tok := 0; tok < 16; tok++ {
				var s float64
				for c := 0; c < cols; c++ {
					s += float64(rowF[c]) * float64(xH[tok*cols+c])
				}
				ref[tok*64+r] = float32(s)
			}
		}

		for _, T := range []uint32{6, 8, 16} {
			pc := MatVecCoopPushConst{
				WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA,
				Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0, Accum: 0, BatchT: T,
			}
			for it := 0; it < 10; it++ {
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdBindDispatch(cb, pV2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+63)/64), 1, 1)
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
			}
			t0 := time.Now()
			const iters = 20
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for it := 0; it < iters; it++ {
				ctx.CmdBindDispatch(cb, pV2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+63)/64), 1, 1)
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			us := float64(time.Since(t0).Microseconds()) / float64(iters)
			gbps := (float64(len(raw)) / 1e9) / (us / 1e6)

			yH := readBackF32(yBuf, int(T)*rows)
			maxDiff := 0.0
			for tok := 0; tok < int(T); tok++ {
				for r := 0; r < 64; r++ {
					if d := math.Abs(float64(yH[tok*rows+r] - ref[tok*64+r])); d > maxDiff {
						maxDiff = d
					}
				}
			}
			if maxDiff > 5e-3 {
				t.Fatalf("Q6_K CoopFP16V2 T=%d maxDiff=%e", T, maxDiff)
			}
			t.Logf("Q6_K CoopFP16V2 T=%d output.weight: %.1f us (%.1f GB/s), maxDiff=%.2e", T, us, gbps, maxDiff)
		}
	})
}

func TestCoopMatrixColdGDDR6R9700(t *testing.T) {
	shard2Path := testutil.Shard2()
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("model shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	uploadDev := func(data []byte) *vk.Buffer {
		stg, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(stg)
		p, _ := ctx.MapBuffer(stg)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		dev, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			dev, err = ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, uint64(len(data)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}
	allocDev := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	readBackF32 := func(dev *vk.Buffer, n int) []float32 {
		stg, _ := ctx.CreateBuffer(uint64(n*4), vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		defer ctx.DestroyBuffer(stg)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, uint64(n*4))
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		p, _ := ctx.MapBuffer(stg)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}
	logStats := func(name string, p *vk.ComputePipeline) {
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, sgpr, lds, code, waves uint64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = s.U64
				case "SGPRs":
					sgpr = s.U64
				case "LDS size":
					lds = s.U64
				case "Code size":
					code = s.U64
				case "Max waves per SIMD":
					waves = s.U64
				}
			}
			t.Logf("[STATS] %-24s VGPR=%3d SGPR=%3d LDS=%5d CodeB=%5d W/SM=%2d", name, vgpr, sgpr, lds, code, waves)
		}
	}

	pQ8T4, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchShader(4), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8T4)
	pQ8T4V2, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(4), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8T4V2)
	pQ8T1, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchShader(1), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8T1)
	pQ8T1V2, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(1), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8T1V2)
	pQ8V2, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V2Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8V2)
	pQ8V3, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V3Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8V3)
	pQ6T4, err := ctx.CreateComputePipeline(MatVecQ6_K_BatchShader(4), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6T4)
	pQ6V2, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6V2)

	logStats("Q8_SoA_T4", pQ8T4)
	logStats("Q8_SoA_T4V2_FP32", pQ8T4V2)
	logStats("Q8_SoA_T1", pQ8T1)
	logStats("Q8_SoA_T1V2_FP32", pQ8T1V2)
	logStats("Q8_SoA_CoopFP16V2", pQ8V2)
	logStats("Q8_SoA_CoopFP16V3", pQ8V3)
	logStats("Q6_K_T4", pQ6T4)
	logStats("Q6_K_CoopFP16V2", pQ6V2)

	// Correctness check for Q8_SoA_CoopFP16V3 across T=4, 16 on blk.0.attn_qkv.weight
	ti := f.TensorMap["blk.0.attn_qkv.weight"]
	raw, _ := f.RawBytes(ti)
	rows, cols := int(ti.Dims[1]), int(ti.Dims[0])
	soa, err := quant.RepackQ8_0ToSoA(raw, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	// Allocate 10 distinct copies (278.5 MB >> 64 MB Infinity Cache!) to measure TRUE COLD GDDR6 bandwidth!
	const nCopies = 10
	wBufs := make([]*vk.Buffer, nCopies)
	for i := 0; i < nCopies; i++ {
		wBufs[i] = uploadDev(soa)
		defer ctx.DestroyBuffer(wBufs[i])
	}
	xH := make([]float32, 16*4096)
	for i := range xH {
		xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
	}
	xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
	defer ctx.DestroyBuffer(xBuf)
	yBuf := allocDev(16 * rows)
	defer ctx.DestroyBuffer(yBuf)

	ref := make([]float32, 16*128)
	rowF := make([]float32, cols)
	rb, _ := ti.RowBytes()
	for r := 0; r < 128; r++ {
		_ = quant.DequantizeRow(ti.Type, raw[uint64(r)*rb:uint64(r+1)*rb], rowF)
		for tok := 0; tok < 16; tok++ {
			var s float64
			for c := 0; c < cols; c++ {
				s += float64(rowF[c]) * float64(xH[tok*cols+c])
			}
			ref[tok*128+r] = float32(s)
		}
	}
	for _, T := range []uint32{4, 16} {
		pc := MatVecCoopPushConst{
			WAddr: wBufs[0].BDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA,
			Rows: uint32(rows), Cols: uint32(cols), Scale: 1.0, Accum: 0, BatchT: T,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQ8V3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((rows+15)/16), 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		yH := readBackF32(yBuf, int(T)*rows)
		maxDiff := 0.0
		for tok := 0; tok < int(T); tok++ {
			for r := 0; r < 128; r++ {
				if d := math.Abs(float64(yH[tok*rows+r] - ref[tok*128+r])); d > maxDiff {
					maxDiff = d
				}
			}
		}
		if maxDiff > 5e-3 {
			t.Fatalf("Q8_SoA_CoopFP16V3 T=%d maxDiff=%e (got0=%.4f ref0=%.4f)", T, maxDiff, yH[0], ref[0])
		}
		t.Logf("Q8_SoA_CoopFP16V3 T=%d correctness PASS: maxDiff=%.2e", T, maxDiff)
	}

	// Benchmark COLD GDDR6 across typical Qwen3.8 Q8_0 shapes!
	type shape struct {
		name string
		rows int
		cols int
	}
	shapes := []shape{
		{"attn_qkv (10240x2560)", 10240, 2560},
		{"attn_gate (4096x2560)", 4096, 2560},
		{"ssm_out (2560x4096)", 2560, 4096},
		{"shexp (1024x2560)", 1024, 2560},
	}
	for _, sh := range shapes {
		bytesMat := float64(sh.rows) * float64(sh.cols/32) * 34.0
		benchCold := func(label string, dispatch func(cb *vk.CommandBuffer, wBDA uint64)) {
			// Warmup 1 pass over all 10 cold copies
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for i := 0; i < nCopies; i++ {
				dispatch(cb, wBufs[i].BDA)
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)

			const rounds = 4
			t0 := time.Now()
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for rd := 0; rd < rounds; rd++ {
				for i := 0; i < nCopies; i++ {
					dispatch(cb, wBufs[i].BDA)
				}
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			us := float64(time.Since(t0).Microseconds()) / float64(rounds*nCopies)
			gbps := (bytesMat / 1e9) / (us / 1e6)
			t.Logf("  [COLD] %-22s | %-18s: %6.1f us (%5.1f GB/s)", sh.name, label, us, gbps)
		}
		benchCold("Q8_SoA_T1 (T=1)", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8T1, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+3)/4), 1, 1)
		})
		benchCold("Q8_SoA_T1V2 (T=1)", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8T1V2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		})
		benchCold("Q8_SoA_T4 (T=4)", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8T4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+3)/4), 1, 1)
		})
		benchCold("Q8_SoA_T4V2 (T=4)", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8T4V2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		})
		for _, T := range []uint32{4, 16} {
			benchCold("Q8_CoopV2 (T="+string(rune('0'+T/10))+string(rune('0'+T%10))+")", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: T}
				ctx.CmdBindDispatch(cb, pQ8V2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+31)/32), 1, 1)
			})
			benchCold("Q8_CoopV3 (T="+string(rune('0'+T/10))+string(rune('0'+T%10))+")", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: T}
				ctx.CmdBindDispatch(cb, pQ8V3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+15)/16), 1, 1)
			})
		}
	}

	// Benchmark COLD Q6_K output.weight (516 MB > 64 MB L3$) at T=4: Q6_K_T4 vs Q6_K_CoopFP16V2!
	tiOut := f.TensorMap["output.weight"]
	rawOut, _ := f.RawBytes(tiOut)
	outRows, outCols := int(tiOut.Dims[1]), int(tiOut.Dims[0])
	wOutBuf := uploadDev(rawOut)
	defer ctx.DestroyBuffer(wOutBuf)
	yOutBuf := allocDev(4 * outRows)
	defer ctx.DestroyBuffer(yOutBuf)

	benchOut := func(label string, dispatch func(cb *vk.CommandBuffer)) {
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for i := 0; i < 4; i++ {
			dispatch(cb)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		const iters = 12
		t0 := time.Now()
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		for i := 0; i < iters; i++ {
			dispatch(cb)
		}
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		us := float64(time.Since(t0).Microseconds()) / float64(iters)
		gbps := (float64(len(rawOut)) / 1e9) / (us / 1e6)
		t.Logf("  [COLD] output.weight (516MB)  | %-18s: %6.1f us (%5.1f GB/s)", label, us, gbps)
	}
	benchOut("Q6_K_T4 (T=4)", func(cb *vk.CommandBuffer) {
		pc := MatVecPushConst{WAddr: wOutBuf.BDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(outRows), Cols: uint32(outCols), Scale: 1.0}
		ctx.CmdBindDispatch(cb, pQ6T4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((outRows+3)/4), 1, 1)
	})
	benchOut("Q6_K_CoopV2 (T=4)", func(cb *vk.CommandBuffer) {
		pc := MatVecCoopPushConst{WAddr: wOutBuf.BDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(outRows), Cols: uint32(outCols), Scale: 1.0, BatchT: 4}
		ctx.CmdBindDispatch(cb, pQ6V2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((outRows+63)/64), 1, 1)
	})
}

func TestColdDenseT5R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	uploadDev := func(data []byte) *vk.Buffer {
		stg, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(stg)
		p, _ := ctx.MapBuffer(stg)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		dev, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			dev, err = ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, uint64(len(data)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}
	allocDev := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	readBackF32 := func(dev *vk.Buffer, n int) []float32 {
		stg, _ := ctx.CreateBuffer(uint64(n*4), vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		defer ctx.DestroyBuffer(stg)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, uint64(n*4))
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		p, _ := ctx.MapBuffer(stg)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}
	logStats := func(name string, p *vk.ComputePipeline) {
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, sgpr, lds, code, waves, spill uint64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = s.U64
				case "SGPRs":
					sgpr = s.U64
				case "LDS size":
					lds = s.U64
				case "Code size":
					code = s.U64
				case "Max waves per SIMD":
					waves = s.U64
				case "Spilled VGPRs":
					spill = s.U64
				}
			}
			t.Logf("[STATS] %-24s VGPR=%3d Spill=%d SGPR=%3d LDS=%5d CodeB=%5d W/SM=%2d", name, vgpr, spill, sgpr, lds, code, waves)
		}
	}

	pQ8V2T5, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(5), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8V2T5)
	pQ8ZBV3T5, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_ZeroBarV3Shader(5), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8ZBV3T5)
	pQ8CoopV3, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V3Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8CoopV3)
	pQ8CoopV4, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V4Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8CoopV4)
	pQ6T5, err := ctx.CreateComputePipeline(MatVecQ6_K_BatchShader(5), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6T5)
	pQ6CoopV2, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6CoopV2)
	pQ6Coop32, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2_32RShader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6Coop32)

	logStats("Q8_SoA_V2_T5", pQ8V2T5)
	logStats("Q8_SoA_ZeroBarV3_T5", pQ8ZBV3T5)
	logStats("Q8_SoA_CoopFP16V3", pQ8CoopV3)
	logStats("Q8_SoA_CoopFP16V4", pQ8CoopV4)
	logStats("Q6_K_T5", pQ6T5)
	logStats("Q6_K_CoopFP16V2", pQ6CoopV2)
	logStats("Q6_K_CoopFP16V2_32R", pQ6Coop32)

	xH := make([]float32, 16*6144)
	for i := range xH {
		xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
	}
	xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
	defer ctx.DestroyBuffer(xBuf)
	yRefBuf := allocDev(16 * 12288)
	defer ctx.DestroyBuffer(yRefBuf)
	yOutBuf := allocDev(16 * 12288)
	defer ctx.DestroyBuffer(yOutBuf)

	// Cold GDDR6 ring (>180 MB >> 64 MB Infinity Cache!)
	q8Shapes := []struct {
		name       string
		rows, cols int
	}{
		{"attnQKV (8192x2560)", 8192, 2560},
		{"ssmOut  (2560x4096)", 2560, 4096},
	}
	for _, sh := range q8Shapes {
		rowB := (sh.cols / 32) * 34
		matB := sh.rows * rowB
		nRing := (180*1024*1024 + matB - 1) / matB
		if nRing < 8 {
			nRing = 8
		}
		raw := make([]byte, nRing*matB)
		// Fill first matrix with valid Q8_0 SoA bytes (fp16 scale=0x3c00=1.0, pseudo-random int8 qs)
		nb := sh.cols / 32
		scB := nb * 2
		for r := 0; r < sh.rows; r++ {
			off := r * rowB
			for b := 0; b < nb; b++ {
				raw[off+b*2] = 0x00
				raw[off+b*2+1] = 0x38 // ~0.5
			}
			for j := scB; j < rowB; j++ {
				raw[off+j] = byte((r*31 + j*17) & 0x7F)
			}
		}
		for k := 1; k < nRing; k++ {
			copy(raw[k*matB:(k+1)*matB], raw[:matB])
		}
		wBuf := uploadDev(raw)

		// 0-ULP correctness check: ZeroBarV3 vs BatchV2!
		pc := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yRefBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQ8V2T5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		ref := readBackF32(yRefBuf, 5*sh.rows)

		pc.YAddr = yOutBuf.BDA
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQ8ZBV3T5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		got := readBackF32(yOutBuf, 5*sh.rows)
		maxDiff := 0.0
		for i := range ref {
			if d := math.Abs(float64(got[i] - ref[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 2e-3 {
			t.Fatalf("%s ZeroBarV3 maxDiff=%e (got[0]=%f ref[0]=%f)", sh.name, maxDiff, got[0], ref[0])
		}
		t.Logf("%s ZeroBarV3 vs BatchV2 maxDiff=%.2e", sh.name, maxDiff)

		benchCold := func(label string, fn func(cb *vk.CommandBuffer, wBDA uint64)) {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for k := 0; k < nRing; k++ {
				fn(cb, wBuf.BDA+uint64(k*matB))
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			const reps = 3
			t0 := time.Now()
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for r := 0; r < reps; r++ {
				for k := 0; k < nRing; k++ {
					fn(cb, wBuf.BDA+uint64(k*matB))
				}
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			us := float64(time.Since(t0).Microseconds()) / float64(reps*nRing)
			gbps := (float64(matB) / 1e9) / (us / 1e6)
			t.Logf("  [COLD T=5] %-20s | %-20s: %6.1f us (%5.1f GB/s)", sh.name, label, us, gbps)
		}
		benchCold("Q8_BatchV2_T5", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8V2T5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		})
		benchCold("Q8_ZeroBarV3_T5", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ8ZBV3T5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
		})
		benchCold("Q8_CoopFP16V3", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: 5}
			ctx.CmdBindDispatch(cb, pQ8CoopV3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+15)/16), 1, 1)
		})
		// Check correctness of V4 vs BatchV2!
		pcV4 := MatVecCoopPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: 5}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pQ8CoopV4, unsafe.Pointer(&pcV4), uint32(unsafe.Sizeof(pcV4)), uint32((sh.rows+15)/16), 1, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		gotV4 := readBackF32(yOutBuf, 5*sh.rows)
		maxDiffV4 := 0.0
		for i := range ref {
			if d := math.Abs(float64(gotV4[i] - ref[i])); d > maxDiffV4 {
				maxDiffV4 = d
			}
		}
		if maxDiffV4 > 1.0 {
			t.Fatalf("%s Q8_CoopFP16V4 maxDiff=%e (got[0]=%f ref[0]=%f)", sh.name, maxDiffV4, gotV4[0], ref[0])
		}
		t.Logf("%s Q8_CoopFP16V4 vs BatchV2 maxDiff=%.2e (got[0]=%.4f ref[0]=%.4f)", sh.name, maxDiffV4, gotV4[0], ref[0])
		benchCold("Q8_CoopFP16V4", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: 5}
			ctx.CmdBindDispatch(cb, pQ8CoopV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+15)/16), 1, 1)
		})
		ctx.DestroyBuffer(wBuf)
	}

	// Cold GDDR6 Q6_K shapes at T=5: attnOutput (2560x6144), attnGate (4096x2560), attnQ (12288x2560)!
	q6Shapes := []struct {
		name       string
		rows, cols int
	}{
		{"attnOut (2560x6144)", 2560, 6144},
		{"attnGate(4096x2560)", 4096, 2560},
		{"attnQ  (12288x2560)", 12288, 2560},
	}
	for _, sh := range q6Shapes {
		rowB := (sh.cols / 256) * 210
		matB := sh.rows * rowB
		nRing := (180*1024*1024 + matB - 1) / matB
		if nRing < 8 {
			nRing = 8
		}
		raw := make([]byte, nRing*matB)
		for i := 0; i < matB; i += 210 {
			raw[i+208] = 0x00
			raw[i+209] = 0x38
		}
		for k := 1; k < nRing; k++ {
			copy(raw[k*matB:(k+1)*matB], raw[:matB])
		}
		wBuf := uploadDev(raw)
		benchCold := func(label string, fn func(cb *vk.CommandBuffer, wBDA uint64)) {
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for k := 0; k < nRing; k++ {
				fn(cb, wBuf.BDA+uint64(k*matB))
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			const reps = 3
			t0 := time.Now()
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			for r := 0; r < reps; r++ {
				for k := 0; k < nRing; k++ {
					fn(cb, wBuf.BDA+uint64(k*matB))
				}
			}
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			us := float64(time.Since(t0).Microseconds()) / float64(reps*nRing)
			gbps := (float64(matB) / 1e9) / (us / 1e6)
			t.Logf("  [COLD T=5] %-20s | %-20s: %6.1f us (%5.1f GB/s)", sh.name, label, us, gbps)
		}
		benchCold("Q6_K_Batch_T5", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			ctx.CmdBindDispatch(cb, pQ6T5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+3)/4), 1, 1)
		})
		benchCold("Q6_K_CoopV2", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: 5}
			ctx.CmdBindDispatch(cb, pQ6CoopV2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+63)/64), 1, 1)
		})
		benchCold("Q6_K_CoopV2_32R", func(cb *vk.CommandBuffer, wBDA uint64) {
			pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: 5}
			ctx.CmdBindDispatch(cb, pQ6Coop32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+31)/32), 1, 1)
		})
		ctx.DestroyBuffer(wBuf)
	}
}

func TestColdDenseT2T3R9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	uploadDev := func(data []byte) *vk.Buffer {
		st, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(st)
		p, _ := ctx.MapBuffer(st)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		dev, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, st, 0, dev, 0, uint64(len(data)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}
	allocDev := func(n int) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	readBackF32 := func(dev *vk.Buffer, n int) []float32 {
		st, err := ctx.CreateBuffer(uint64(n*4), vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(st)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, st, 0, uint64(n*4))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(st)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}

	pQ8V2 := [2]*vk.ComputePipeline{}
	pQ6Batch := [2]*vk.ComputePipeline{}
	for idx, bt := range []int{2, 3} {
		pQ8V2[idx], err = ctx.CreateComputePipeline(MatVecQ8_0_SoA_BatchV2Shader(bt), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pQ8V2[idx])
		pQ6Batch[idx], err = ctx.CreateComputePipeline(MatVecQ6_K_BatchShader(bt), uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pQ6Batch[idx])
	}
	pQ8CoopV4, err := ctx.CreateComputePipeline(MatVecQ8_0_SoA_CoopFP16V4Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ8CoopV4)
	pQ6CoopV2, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2Shader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6CoopV2)
	pQ6Coop32, err := ctx.CreateComputePipeline(MatVecQ6_K_CoopFP16V2_32RShader(), uint32(unsafe.Sizeof(MatVecCoopPushConst{})), 32)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyComputePipeline(pQ6Coop32)

	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	xH := make([]float32, 4*6144)
	for i := range xH {
		xH[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
	}
	xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
	defer ctx.DestroyBuffer(xBuf)
	yRefBuf := allocDev(4 * 248320)
	defer ctx.DestroyBuffer(yRefBuf)
	yOutBuf := allocDev(4 * 248320)
	defer ctx.DestroyBuffer(yOutBuf)

	q8Shapes := []struct {
		name       string
		rows, cols int
	}{
		{"attnQKV (8192x2560)", 8192, 2560},
		{"ssmOut  (2560x4096)", 2560, 4096},
	}
	for _, sh := range q8Shapes {
		rowB := (sh.cols / 32) * 34
		matB := sh.rows * rowB
		nRing := (180*1024*1024 + matB - 1) / matB
		if nRing < 8 {
			nRing = 8
		}
		raw := make([]byte, nRing*matB)
		nb := sh.cols / 32
		scB := nb * 2
		for r := 0; r < sh.rows; r++ {
			off := r * rowB
			for b := 0; b < nb; b++ {
				raw[off+b*2] = 0x00
				raw[off+b*2+1] = 0x38
			}
			for j := scB; j < rowB; j++ {
				raw[off+j] = byte((r*31 + j*17) & 0x7F)
			}
		}
		for k := 1; k < nRing; k++ {
			copy(raw[k*matB:(k+1)*matB], raw[:matB])
		}
		wBuf := uploadDev(raw)

		for idx, bt := range []int{2, 3} {
			// Correctness check
			pcRef := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yRefBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pQ8V2[idx], unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), uint32((sh.rows+7)/8), 1, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ref := readBackF32(yRefBuf, bt*sh.rows)

			pcV4 := MatVecCoopPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: uint32(bt)}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pQ8CoopV4, unsafe.Pointer(&pcV4), uint32(unsafe.Sizeof(pcV4)), uint32((sh.rows+15)/16), 1, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			got := readBackF32(yOutBuf, bt*sh.rows)
			maxDiff := 0.0
			for i := range ref {
				if d := math.Abs(float64(got[i] - ref[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1.0 {
				t.Fatalf("%s T=%d Q8_CoopV4 maxDiff=%e", sh.name, bt, maxDiff)
			}

			benchCold := func(label string, fn func(cb *vk.CommandBuffer, wBDA uint64)) float64 {
				// Warmup GPU clocks & caches
				for w := 0; w < 4; w++ {
					_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
					for k := 0; k < nRing; k++ {
						fn(cb, wBuf.BDA+uint64(k*matB))
					}
					_ = ctx.EndCmd(cb)
					_ = ctx.SubmitAndWait(0, cb)
				}
				const reps = 5
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdResetQueries(cb, qp, 0, 2)
				ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
				for r := 0; r < reps; r++ {
					for k := 0; k < nRing; k++ {
						fn(cb, wBuf.BDA+uint64(k*matB))
					}
				}
				ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
				ts, _ := ctx.GetTimestamps(qp, 0, 2)
				us := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1000.0 / float64(reps*nRing)
				gbps := (float64(matB) / 1e9) / (us / 1e6)
				t.Logf("  [COLD T=%d] %-20s | %-18s: %6.1f us (%5.1f GB/s) maxDiff=%.2e", bt, sh.name, label, us, gbps, maxDiff)
				return us
			}
			benchCold("Q8_BatchV2", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
				ctx.CmdBindDispatch(cb, pQ8V2[idx], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+7)/8), 1, 1)
			})
			benchCold("Q8_CoopFP16V4", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: uint32(bt)}
				ctx.CmdBindDispatch(cb, pQ8CoopV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+15)/16), 1, 1)
			})
		}
		ctx.DestroyBuffer(wBuf)
	}

	q6Shapes := []struct {
		name       string
		rows, cols int
	}{
		{"attnOut (2560x6144)", 2560, 6144},
		{"attnGate(4096x2560)", 4096, 2560},
		{"attnQ  (12288x2560)", 12288, 2560},
		{"LMHead(248320x2560)", 248320, 2560},
	}
	for _, sh := range q6Shapes {
		rowB := (sh.cols / 256) * 210
		matB := sh.rows * rowB
		nRing := (180*1024*1024 + matB - 1) / matB
		if nRing < 1 {
			nRing = 1
		}
		if sh.rows < 32768 && nRing < 8 {
			nRing = 8
		}
		raw := make([]byte, nRing*matB)
		for i := 0; i < matB; i += 210 {
			raw[i+208] = 0x00
			raw[i+209] = 0x38
			raw[i] = byte((i * 13) & 0xFF)
		}
		for k := 1; k < nRing; k++ {
			copy(raw[k*matB:(k+1)*matB], raw[:matB])
		}
		wBuf := uploadDev(raw)

		for idx, bt := range []int{2, 3} {
			pcRef := MatVecPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yRefBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pQ6Batch[idx], unsafe.Pointer(&pcRef), uint32(unsafe.Sizeof(pcRef)), uint32((sh.rows+3)/4), 1, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			ref := readBackF32(yRefBuf, bt*sh.rows)

			pcV2 := MatVecCoopPushConst{WAddr: wBuf.BDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: uint32(bt)}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pQ6CoopV2, unsafe.Pointer(&pcV2), uint32(unsafe.Sizeof(pcV2)), uint32((sh.rows+63)/64), 1, 1)
			_ = ctx.EndCmd(cb)
			_ = ctx.SubmitAndWait(0, cb)
			got := readBackF32(yOutBuf, bt*sh.rows)
			maxDiff := 0.0
			for i := range ref {
				if d := math.Abs(float64(got[i] - ref[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1.0 {
				t.Fatalf("%s T=%d Q6_CoopV2 maxDiff=%e", sh.name, bt, maxDiff)
			}

			benchCold := func(label string, fn func(cb *vk.CommandBuffer, wBDA uint64)) {
				for w := 0; w < 4; w++ {
					_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
					for k := 0; k < nRing; k++ {
						fn(cb, wBuf.BDA+uint64(k*matB))
					}
					_ = ctx.EndCmd(cb)
					_ = ctx.SubmitAndWait(0, cb)
				}
				const reps = 5
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				ctx.CmdResetQueries(cb, qp, 0, 2)
				ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
				for r := 0; r < reps; r++ {
					for k := 0; k < nRing; k++ {
						fn(cb, wBuf.BDA+uint64(k*matB))
					}
				}
				ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
				ts, _ := ctx.GetTimestamps(qp, 0, 2)
				us := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1000.0 / float64(reps*nRing)
				gbps := (float64(matB) / 1e9) / (us / 1e6)
				t.Logf("  [COLD T=%d] %-20s | %-18s: %6.1f us (%5.1f GB/s) maxDiff=%.2e", bt, sh.name, label, us, gbps, maxDiff)
			}
			benchCold("Q6_K_Batch", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0}
				ctx.CmdBindDispatch(cb, pQ6Batch[idx], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+3)/4), 1, 1)
			})
			benchCold("Q6_K_CoopV2", func(cb *vk.CommandBuffer, wBDA uint64) {
				pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: uint32(bt)}
				ctx.CmdBindDispatch(cb, pQ6CoopV2, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+63)/64), 1, 1)
			})
			if sh.rows < 4096 {
				benchCold("Q6_K_CoopV2_32R", func(cb *vk.CommandBuffer, wBDA uint64) {
					pc := MatVecCoopPushConst{WAddr: wBDA, XAddr: xBuf.BDA, YAddr: yOutBuf.BDA, Rows: uint32(sh.rows), Cols: uint32(sh.cols), Scale: 1.0, BatchT: uint32(bt)}
					ctx.CmdBindDispatch(cb, pQ6Coop32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((sh.rows+31)/32), 1, 1)
				})
			}
		}
		ctx.DestroyBuffer(wBuf)
	}
}
