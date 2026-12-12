package spirv

import (
	"math"
	"os"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestAll9MatVecGPUShaders(t *testing.T) {
	const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("shard2 not present: %v", err)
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

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	// Upload LUTs to ReBAR VRAM
	uploadBytes := func(src []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(src)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatalf("upload buffer(%d): %v", len(src), err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatalf("map: %v", err)
		}
		copy(unsafe.Slice((*byte)(p), len(src)), src)
		return b
	}

	lutXXS := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8))
	defer ctx.DestroyBuffer(lutXXS)
	lutS := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8))
	defer ctx.DestroyBuffer(lutS)
	lutSigns := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128))
	defer ctx.DestroyBuffer(lutSigns)
	lutIQ4 := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16))
	defer ctx.DestroyBuffer(lutIQ4)

	cases := []struct {
		typ    gguf.TensorType
		tensor string
		rows   int
		lut1   uint64
		lut2   uint64
	}{
		{gguf.TypeF32, "blk.0.ffn_gate_inp.weight", 512, 0, 0},
		{gguf.TypeBF16, "blk.0.ssm_alpha.weight", 48, 0, 0},
		{gguf.TypeQ8_0, "blk.0.attn_qkv.weight", 10240, 0, 0},
		{gguf.TypeQ6_K, "blk.0.attn_gate.weight", 6144, 0, 0},
		{gguf.TypeQ5_0, "blk.4.ffn_down_exps.weight", 2560, 0, 0},
		{gguf.TypeIQ4_NL, "blk.0.ffn_down_exps.weight", 2560, lutIQ4.BDA, 0},
		{gguf.TypeQ2_0, "blk.1.ffn_down_exps.weight", 2560, 0, 0},
		{gguf.TypeIQ2_XXS, "blk.0.ffn_gate_exps.weight", 640, lutXXS.BDA, lutSigns.BDA},
		{gguf.TypeIQ2_S, "blk.3.ffn_gate_exps.weight", 640, lutS.BDA, 0},
	}

	for _, tc := range cases {
		t.Run(tc.typ.String(), func(t *testing.T) {
			ti := f.TensorMap[tc.tensor]
			if ti == nil {
				t.Fatalf("missing %s", tc.tensor)
			}
			cols := int(ti.Dims[0])
			rb, _ := ti.RowBytes()
			rawAll, _ := f.RawBytes(ti)
			wBytes := rawAll[:uint64(tc.rows)*rb]

			code := MatVecShader(tc.typ)
			pipe, err := ctx.CreateComputePipeline(code, uint32(unsafe.Sizeof(MatVecPushConst{})), 32)
			if err != nil {
				t.Fatalf("CreateComputePipeline(%s): %v", tc.typ, err)
			}
			defer ctx.DestroyComputePipeline(pipe)

			wBuf := uploadBytes(wBytes)
			defer ctx.DestroyBuffer(wBuf)

			x := make([]float32, cols)
			for i := range x {
				x[i] = float32(((i*31)%19)-9) * 0.05
			}
			xBuf := uploadBytes(unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), cols*4))
			defer ctx.DestroyBuffer(xBuf)

			yBuf, err := ctx.CreateBuffer(uint64(tc.rows*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyBuffer(yBuf)
			yPtr, _ := ctx.MapBuffer(yBuf)
			yGot := unsafe.Slice((*float32)(yPtr), tc.rows)

			pc := MatVecPushConst{
				WAddr:    wBuf.BDA,
				XAddr:    xBuf.BDA,
				YAddr:    yBuf.BDA,
				LutAddr:  tc.lut1,
				Lut2Addr: tc.lut2,
				Rows:     uint32(tc.rows),
				Cols:     uint32(cols),
				Scale:    1.0,
				Accum:    0,
			}
			gridX := uint32((tc.rows + 3) / 4)

			_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), gridX, 1, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			_ = ctx.EndCmd(cb)

			// Warmup + timed run
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("SubmitAndWait: %v", err)
			}
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("SubmitAndWait 2: %v", err)
			}
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			us := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
			gbps := (float64(len(wBytes)) / 1e9) / (us / 1e6)

			yRef := make([]float32, tc.rows)
			quant.MatVecF32(tc.typ, wBytes, tc.rows, cols, x, yRef)

			maxDiff := 0.0
			for i := 0; i < tc.rows; i++ {
				d := math.Abs(float64(yGot[i] - yRef[i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-4 {
				t.Fatalf("%s mismatch: maxDiff=%v (got[0]=%v ref[0]=%v)", tc.typ, maxDiff, yGot[0], yRef[0])
			}
			t.Logf("%-7s [%5d x %4d] (%6.2f MB): maxDiff=%.2e, GPU=%6.1f us (%5.1f GB/s)",
				tc.typ, tc.rows, cols, float64(len(wBytes))/(1<<20), maxDiff, us, gbps)
		})
	}
}
