package spirv

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestNoopAndFillShaders(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	noopCode := NoopComputeShader(32)
	pipeNoop, err := ctx.CreateComputePipeline(noopCode, 0, 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(noop): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeNoop)

	fillCode := FillU32Shader(64)
	pipeFill, err := ctx.CreateComputePipeline(fillCode, uint32(unsafe.Sizeof(FillU32PushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(fill): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeFill)

	const count = 1024
	buf, err := ctx.CreateBuffer(count*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	defer ctx.DestroyBuffer(buf)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)

	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	pc := FillU32PushConst{DstAddr: buf.BDA, Seed: 0x12345678, Count: count}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		t.Fatalf("BeginCmd: %v", err)
	}
	ctx.CmdBindDispatch(cb, pipeFill, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), count/64, 1, 1)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatalf("EndCmd: %v", err)
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("SubmitAndWait: %v", err)
	}

	ptr, err := ctx.MapBuffer(buf)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	data := unsafe.Slice((*uint32)(ptr), count)
	for i := uint32(0); i < count; i++ {
		want := i ^ pc.Seed
		if data[i] != want {
			t.Fatalf("mismatch at %d: got 0x%x want 0x%x", i, data[i], want)
		}
	}
}

func TestCoopMatShadersCompileAndVerify(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)

	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	modes := []CoopMatMode{
		CoopFP16toFP32,
		CoopFP16toFP16,
		CoopBF16toFP32,
		CoopS8toS32,
		CoopU8xS8toS32,
		CoopFP8E4M3toFP32,
		CoopFP8E5M2toFP32,
	}

	for _, mode := range modes {
		t.Run(mode.String(), func(t *testing.T) {
			code, err := CoopMatBenchShader(mode, 128)
			if err != nil {
				t.Fatalf("CoopMatBenchShader: %v", err)
			}
			pipe, err := ctx.CreateComputePipeline(code, uint32(unsafe.Sizeof(CoopMatBenchPushConst{})), 32)
			if err != nil {
				t.Fatalf("CreateComputePipeline(%s): %v", mode, err)
			}
			defer ctx.DestroyComputePipeline(pipe)

			bufA, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			if err != nil {
				t.Fatalf("bufA: %v", err)
			}
			defer ctx.DestroyBuffer(bufA)
			bufB, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			if err != nil {
				t.Fatalf("bufB: %v", err)
			}
			defer ctx.DestroyBuffer(bufB)
			bufC, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
			if err != nil {
				t.Fatalf("bufC: %v", err)
			}
			defer ctx.DestroyBuffer(bufC)

			pA, _ := ctx.MapBuffer(bufA)
			pB, _ := ctx.MapBuffer(bufB)
			pC, _ := ctx.MapBuffer(bufC)
			sA := unsafe.Slice((*byte)(pA), 4096)
			sB := unsafe.Slice((*byte)(pB), 4096)
			sC := unsafe.Slice((*byte)(pC), 4096)
			for i := range sC {
				sC[i] = 0
			}

			// Fill A and B tiles (512 elements each = 2 tiles of 16x16) with 1.0 (or 1 for int)
			switch mode {
			case CoopFP16toFP32, CoopFP16toFP16:
				for i := 0; i < 512; i++ {
					binary.LittleEndian.PutUint16(sA[i*2:], 0x3C00) // 1.0 fp16
					binary.LittleEndian.PutUint16(sB[i*2:], 0x3C00)
				}
			case CoopBF16toFP32:
				for i := 0; i < 512; i++ {
					binary.LittleEndian.PutUint16(sA[i*2:], 0x3F80) // 1.0 bf16
					binary.LittleEndian.PutUint16(sB[i*2:], 0x3F80)
				}
			case CoopS8toS32, CoopU8xS8toS32:
				for i := 0; i < 512; i++ {
					sA[i] = 1
					sB[i] = 1
				}
			case CoopFP8E4M3toFP32:
				// E4M3 1.0: sign=0, exp=7 (0111), mant=000 -> 0x38
				for i := 0; i < 512; i++ {
					sA[i] = 0x38
					sB[i] = 0x38
				}
			case CoopFP8E5M2toFP32:
				// E5M2 1.0: sign=0, exp=15 (01111), mant=00 -> 0x3C
				for i := 0; i < 512; i++ {
					sA[i] = 0x3C
					sB[i] = 0x3C
				}
			}

			const iters = 10
			pc := CoopMatBenchPushConst{AddrA: bufA.BDA, AddrB: bufB.BDA, AddrC: bufC.BDA, Iters: iters}
			if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
				t.Fatalf("BeginCmd: %v", err)
			}
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			if err := ctx.EndCmd(cb); err != nil {
				t.Fatalf("EndCmd: %v", err)
			}
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("SubmitAndWait: %v", err)
			}

			// Each tile computes 16 (dot product of 16 ones) * iters = 160; sum of 4 tiles = 640!
			const want = 4 * 16 * iters
			switch mode {
			case CoopS8toS32, CoopU8xS8toS32:
				got := int32(binary.LittleEndian.Uint32(sC[0:4]))
				if got != want {
					t.Fatalf("got %d want %d", got, want)
				}
			case CoopFP16toFP16:
				// 640.0 in FP16 = 0x6100 (exp=15+9=24=0b11000, mant=640/512-1=0.25 -> 0b0100000000 -> 0x6100)
				gotBits := binary.LittleEndian.Uint16(sC[0:2])
				if gotBits != 0x6100 {
					t.Fatalf("got fp16 0x%04x want 0x6100 (640.0)", gotBits)
				}
			default:
				got := math.Float32frombits(binary.LittleEndian.Uint32(sC[0:4]))
				if math.Abs(float64(got-want)) > 1e-3 {
					t.Fatalf("got %v want %v", got, want)
				}
			}
		})
	}
}
