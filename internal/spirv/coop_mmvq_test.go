package spirv

import (
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestCoopMatrixMMVQR9700(t *testing.T) {
	const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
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
}
