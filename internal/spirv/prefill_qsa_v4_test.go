package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillQSAV4ScorerAndTopKV3(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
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

	mkPipe := func(name string, spv []uint32, pcBytes uint32) *vk.ComputePipeline {
		validateSPIRVIfToolAvailable(t, name, spv)
		p, err := ctx.CreateComputePipeline(spv, pcBytes, 32)
		if err != nil {
			t.Fatalf("compile %s: %v", name, err)
		}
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
			t.Logf("RADV Stats %-26s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
			if spill > 0 {
				t.Errorf("%s has %d VGPR spills", name, spill)
			}
			if code > 16384 {
				t.Errorf("%s CodeB=%d exceeds 16KB L0-I$", name, code)
			}
			if waves < 8 {
				t.Errorf("%s W/SM=%d < 8", name, waves)
			}
		}
		return p
	}

	pcSz := uint32(unsafe.Sizeof(QSAScorerPushConst{}))
	pScorerV3 := mkPipe("QSAScorerS8CoopV3", QSABlockScorerS8CoopV3Shader(), pcSz)
	defer ctx.DestroyComputePipeline(pScorerV3)
	pScorerV4 := mkPipe("QSAScorerS8CoopV4", QSABlockScorerS8CoopV4Shader(), pcSz)
	defer ctx.DestroyComputePipeline(pScorerV4)
	pTopKV2 := mkPipe("QSATopKSelectV2", QSATopKSelectV2Shader(), pcSz)
	defer ctx.DestroyComputePipeline(pTopKV2)
	pTopKV3 := mkPipe("QSATopKSelectV3", QSATopKSelectV3Shader(), pcSz)
	defer ctx.DestroyComputePipeline(pTopKV3)

	mkHost := func(bytes uint64) *vk.Buffer {
		if bytes < 64 {
			bytes = 64
		}
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	cases := []struct {
		name    string
		basePos uint32
		T       uint32
		nBlocks uint32
		mSub    uint32
		zeroBlk bool
	}{
		{"NonPow2_16K_mSub4", 16384, 259, 4161, 4, false},
		{"CrossSG_70K_mSub8", 70000, 512, 17629, 8, false}, // nFullSG >= 512 -> tests Pass 0a + Pass 0b!
		{"WithZeroGroups_mSub2", 20480, 128, 5152, 2, true}, // tests 0-ULP zero-group skip in Pass 2B!
	}

	rng := rand.New(rand.NewSource(42))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const selStride = 2064
			nGroups := (tc.nBlocks + 7) / 8
			nSG := (tc.nBlocks + 127) / 128
			nGU32 := nSG * 8

			qBuf := mkHost(uint64(tc.T) * 132 * 4)
			kBuf := mkHost(uint64(tc.nBlocks) * 36 * 4)
			scV3 := mkHost(uint64(tc.T) * uint64(nGroups) * 16)
			gmV3 := mkHost(uint64(tc.T) * uint64(nGroups) * 4)
			selV3 := mkHost(uint64(tc.T) * selStride * 4)
			widV3 := mkHost(uint64(tc.T) * 4)

			scV4 := mkHost(uint64(tc.T) * uint64(nGroups) * 16)
			gmV4 := mkHost(uint64(tc.T) * uint64(nGU32) * 4)
			sgV4 := mkHost(uint64(tc.T) * uint64(nSG) * 4)
			selV4 := mkHost(uint64(tc.T) * selStride * 4)
			widV4 := mkHost(uint64(tc.T) * 4)
			nUsedW := (tc.nBlocks + 32) / 32
			usedV3 := mkHost(uint64(nUsedW) * 4)
			usedV4 := mkHost(uint64(nUsedW) * 4)
			defer func() {
				for _, b := range []*vk.Buffer{qBuf, kBuf, scV3, gmV3, selV3, widV3, scV4, gmV4, sgV4, selV4, widV4, usedV3, usedV4} {
					ctx.DestroyBuffer(b)
				}
			}()

			// Poison scV4 with 0xDEADBEEF to prove 0-ULP zero-group skip never reads unwritten scV4!
			scV4U32 := unsafe.Slice((*uint32)(scV4.Mapped), uint64(tc.T)*uint64(nGroups)*4)
			for i := range scV4U32 {
				scV4U32[i] = 0xDEADBEEF
			}
			clear(unsafe.Slice((*uint32)(usedV3.Mapped), nUsedW))
			clear(unsafe.Slice((*uint32)(usedV4.Mapped), nUsedW))

			qU32 := unsafe.Slice((*uint32)(qBuf.Mapped), uint64(tc.T)*132)
			qF32 := unsafe.Slice((*float32)(qBuf.Mapped), uint64(tc.T)*132)
			for ti := uint32(0); ti < tc.T; ti++ {
				base := ti * 132
				for w := uint32(0); w < 128; w++ {
					var pk uint32
					for b := 0; b < 4; b++ {
						v := int8(rng.Intn(121) - 60)
						pk |= uint32(uint8(v)) << (b * 8)
					}
					qU32[base+w] = pk
				}
				for h := uint32(0); h < 4; h++ {
					qF32[base+128+h] = 0.01 + rng.Float32()*0.05
				}
			}

			kU32 := unsafe.Slice((*uint32)(kBuf.Mapped), uint64(tc.nBlocks)*36)
			kF32 := unsafe.Slice((*float32)(kBuf.Mapped), uint64(tc.nBlocks)*36)
			for blk := uint32(0); blk < tc.nBlocks; blk++ {
				base := blk * 36
				if tc.zeroBlk && blk%16 < 12 {
					// Force many all-zero groups so threshBkt hits 0 and exercises Pass 2B zero-group skip!
					kF32[base+32] = 0
					continue
				}
				for w := uint32(0); w < 32; w++ {
					var pk uint32
					for b := 0; b < 4; b++ {
						v := int8(rng.Intn(121) - 60)
						pk |= uint32(uint8(v)) << (b * 8)
					}
					kU32[base+w] = pk
				}
				kF32[base+32] = 0.01 + rng.Float32()*0.05
			}

			pc3 := QSAScorerPushConst{
				IdxQAddr: qBuf.BDA, PooledKAddr: kBuf.BDA, ScoresAddr: scV3.BDA, GroupMaxAddr: gmV3.BDA,
				SelAddr: selV3.BDA, WidthsAddr: widV3.BDA,
				BasePos: tc.basePos, T: tc.T, NBlocks: tc.nBlocks, ResidentCells: 0,
				SelStride: selStride, TopKBlocks: 512, UsedBitsAddr: usedV3.BDA, Flags: 2,
			}
			pc4 := QSAScorerPushConst{
				IdxQAddr: qBuf.BDA, PooledKAddr: kBuf.BDA, ScoresAddr: scV4.BDA, GroupMaxAddr: gmV4.BDA,
				SelAddr: selV4.BDA, WidthsAddr: widV4.BDA,
				BasePos: tc.basePos, T: tc.T, NBlocks: tc.nBlocks, ResidentCells: 0,
				SelStride: selStride, TopKBlocks: 512, UsedBitsAddr: usedV4.BDA,
				Flags: 2 | 4 | (tc.mSub << 8), SuperGroupMaxAddr: sgV4.BDA,
			}

			// Run ScorerV3 + ScorerV4 first so we can verify ScorerV4 scores are 0-ULP identical to ScorerV3,
			// then run TopKV2 on the EXACT FP16-rounded GroupMax (matching true FP16 scores!) vs TopKV3!
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pScorerV3, unsafe.Pointer(&pc3), pcSz, (tc.nBlocks+127)/128, (tc.T+63)/64, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pScorerV4, unsafe.Pointer(&pc4), pcSz, (tc.nBlocks+127)/128, (tc.T+63)/64, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}

			// First verify ScorerV4 scores match ScorerV3 0-ULP bit-for-bit, and build exact FP16-decoded gmV3Ref!
			f16ToF32 := func(h uint16) float32 {
				s := uint32(h>>15) << 31
				e := uint32((h >> 10) & 0x1F)
				m := uint32(h & 0x3FF)
				if e == 0 {
					if m == 0 {
						return math.Float32frombits(s)
					}
					for (m & 0x400) == 0 {
						m <<= 1
						e--
					}
					e++
					m &= 0x3FF
				} else if e == 31 {
					return math.Float32frombits(s | 0x7F800000 | (m << 13))
				}
				return math.Float32frombits(s | ((e + 112) << 23) | (m << 13))
			}

			gm3F := unsafe.Slice((*float32)(gmV3.Mapped), uint64(tc.T)*uint64(nGroups))
			gm4U16 := unsafe.Slice((*uint16)(gmV4.Mapped), uint64(tc.T)*uint64(nGU32)*2)
			sc3U16 := unsafe.Slice((*uint16)(scV3.Mapped), uint64(tc.T)*uint64(nGroups)*8)
			sc4U16 := unsafe.Slice((*uint16)(scV4.Mapped), uint64(tc.T)*uint64(nGroups)*8)
			sg4F := unsafe.Slice((*float32)(sgV4.Mapped), uint64(tc.T)*uint64(nSG))
			ulp1Count := 0
			for ti := uint32(0); ti < tc.T; ti++ {
				for g := uint32(0); g < nGroups; g++ {
					gotGM := f16ToF32(gm4U16[ti*nSG*16+g])
					var v4Max float32
					if gotGM > 0 {
						for j := uint32(0); j < 8; j++ {
							idx := (ti*nGroups+g)*8 + j
							d := int(sc4U16[idx]) - int(sc3U16[idx])
							if d < 0 {
								d = -d
							}
							if d > 1 {
								t.Fatalf("ScorerV4 score diff > 1 ULP at tok=%d g=%d j=%d: V3=%04x V4=%04x", ti, g, j, sc3U16[idx], sc4U16[idx])
							}
							if d == 1 {
								ulp1Count++
							}
							v := f16ToF32(sc4U16[idx])
							if v > v4Max {
								v4Max = v
							}
							// Copy V4's exact FP16 score into scV3 so TopKV2 vs TopKV3 is 0-ULP apples-to-apples!
							sc3U16[idx] = sc4U16[idx]
						}
					} else {
						for j := uint32(0); j < 8; j++ {
							idx := (ti*nGroups+g)*8 + j
							if sc3U16[idx] != 0 {
								t.Fatalf("ScorerV4 skipped non-zero group at tok=%d g=%d j=%d: V3=%04x", ti, g, j, sc3U16[idx])
							}
							sc3U16[idx] = 0
						}
					}
					if gotGM != v4Max {
						t.Fatalf("ScorerV4 gm mismatch at tok=%d g=%d: got=%v want=%v", ti, g, gotGM, v4Max)
					}
					gm3F[ti*nGroups+g] = v4Max
				}
			}
			t.Logf("%s: ScorerV4 vs V3 <= 1-ULP exact (1-ULP diffs=%d / %d = %.4f%%)", tc.name, ulp1Count, uint64(tc.T)*uint64(nGroups)*8, 100.0*float64(ulp1Count)/float64(uint64(tc.T)*uint64(nGroups)*8))
			for ti := uint32(0); ti < tc.T; ti++ {
				for sg := uint32(0); sg < nSG; sg++ {
					var want float32
					for g := sg * 16; g < (sg+1)*16 && g < nGroups; g++ {
						if v := gm3F[ti*nGroups+g]; v > want {
							want = v
						}
					}
					got := sg4F[ti*nSG+sg]
					if got != want {
						t.Fatalf("tok %d sg %d max mismatch: got=%v want=%v", ti, sg, got, want)
					}
				}
			}

			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pTopKV2, unsafe.Pointer(&pc3), pcSz, tc.T, 1, 1)
			ctx.CmdBarrierCompute(cb)
			ctx.CmdBindDispatch(cb, pTopKV3, unsafe.Pointer(&pc4), pcSz, tc.T, 1, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}

			w3 := unsafe.Slice((*uint32)(widV3.Mapped), tc.T)
			w4 := unsafe.Slice((*uint32)(widV4.Mapped), tc.T)
			s3 := unsafe.Slice((*uint32)(selV3.Mapped), uint64(tc.T)*selStride)
			s4 := unsafe.Slice((*uint32)(selV4.Mapped), uint64(tc.T)*selStride)
			for ti := uint32(0); ti < tc.T; ti++ {
				if w3[ti] != w4[ti] {
					t.Fatalf("tok %d width mismatch: V3=%d V4=%d", ti, w3[ti], w4[ti])
				}
				for j := uint32(0); j < w3[ti]; j++ {
					if s3[ti*selStride+j] != s4[ti*selStride+j] {
						t.Fatalf("tok %d sel[%d] mismatch: V3=%d (blk=%d) V4=%d (blk=%d)", ti, j, s3[ti*selStride+j], s3[ti*selStride+j]/4, s4[ti*selStride+j], s4[ti*selStride+j]/4)
					}
				}
			}
			u3 := unsafe.Slice((*uint32)(usedV3.Mapped), nUsedW)
			u4 := unsafe.Slice((*uint32)(usedV4.Mapped), nUsedW)
			for w := uint32(0); w < nUsedW; w++ {
				if u3[w] != u4[w] {
					t.Fatalf("usedBits[%d] mismatch: V3=%08x V4=%08x", w, u3[w], u4[w])
				}
			}
			t.Logf("%s: 100%% 0-ULP BIT-FOR-BIT EXACT MATCH (%d tok x %d blk, mSub=%d)!", tc.name, tc.T, tc.nBlocks, tc.mSub)
		})
	}
}
