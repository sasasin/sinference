package spirv

import (
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"sort"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func validateSPIRV(t *testing.T, name string, words []uint32) {
	t.Helper()
	if _, err := exec.LookPath("spirv-val"); err != nil {
		t.Logf("spirv-val not found, skipping validation for %s", name)
		return
	}
	f, err := os.CreateTemp("", "sinf-*.spv")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	defer os.Remove(f.Name())
	buf := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[i*4:], w)
	}
	if _, err := f.Write(buf); err != nil {
		f.Close()
		t.Fatalf("Write spv: %v", err)
	}
	f.Close()
	out, err := exec.Command("spirv-val", "--target-env", "vulkan1.4", f.Name()).CombinedOutput()
	if err != nil {
		t.Fatalf("spirv-val failed for %s: %v\n%s", name, err, string(out))
	}
}

// Reference CPU helpers mirroring internal/engine/sampler.go & internal/speculative/verifier.go
func refDeterministicRand(seed, pos uint64) float64 {
	z := seed + (pos+1)*0x9E3779B97F4A7C15
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	z = z ^ (z >> 31)
	return float64(z>>11) * (1.0 / float64(uint64(1)<<53))
}

func refApplyPenalties(logits []float32, counts map[int32]int, pres, freq, rep float64) []float32 {
	out := append([]float32(nil), logits...)
	hasRep := rep > 0 && rep != 1.0
	for id, cnt := range counts {
		if cnt <= 0 || id < 0 || int(id) >= len(out) {
			continue
		}
		v := float64(out[id])
		if hasRep {
			if v > 0 {
				v /= rep
			} else {
				v *= rep
			}
		}
		if freq != 0 {
			v -= freq * float64(cnt)
		}
		if pres != 0 {
			v -= pres
		}
		out[id] = float32(v)
	}
	return out
}

type refCand struct {
	id int32
	v  float32
}

func refFilteredDist(logits []float32, temp float64, topK int, topP float64) ([]refCand, []float64) {
	cands := make([]refCand, len(logits))
	for i, v := range logits {
		cands[i] = refCand{id: int32(i), v: v}
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].v != cands[j].v {
			return cands[i].v > cands[j].v
		}
		return cands[i].id < cands[j].id
	})
	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}
	maxV := float64(cands[0].v)
	invT := 1.0 / temp
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		p := math.Exp((float64(c.v) - maxV) * invT)
		probs[i] = p
		sum += p
	}
	for i := range probs {
		probs[i] /= sum
	}
	if topP > 0 && topP < 1.0 {
		var cum float64
		cut := len(probs)
		for i, p := range probs {
			cum += p
			if cum >= topP {
				cut = i + 1
				break
			}
		}
		cands = cands[:cut]
		probs = probs[:cut]
		var s2 float64
		for _, p := range probs {
			s2 += p
		}
		if s2 > 0 {
			for i := range probs {
				probs[i] /= s2
			}
		}
	}
	return cands, probs
}

func refSample(logits []float32, temp float64, topK int, topP float64, seed, pos uint64) int32 {
	if temp <= 0 {
		bestID := int32(0)
		bestV := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestV {
				bestV = logits[i]
				bestID = int32(i)
			}
		}
		return bestID
	}
	cands, probs := refFilteredDist(logits, temp, topK, topP)
	u := refDeterministicRand(seed, pos)
	var acc float64
	for i, p := range probs {
		acc += p
		if u < acc {
			return cands[i].id
		}
	}
	return cands[len(cands)-1].id
}

func refVerifyDraft(logits []float32, draftTok int32, temp float64, topK int, topP float64, seed, pos uint64) (bool, int32) {
	if temp <= 0 {
		tok := refSample(logits, temp, topK, topP, seed, pos)
		return tok == draftTok, tok
	}
	cands, probs := refFilteredDist(logits, temp, topK, topP)
	pDraft := 0.0
	draftIdx := -1
	for i, c := range cands {
		if c.id == draftTok {
			pDraft = probs[i]
			draftIdx = i
			break
		}
	}
	uAcc := refDeterministicRand(seed, pos)
	if pDraft >= 1.0 || uAcc < pDraft {
		return true, draftTok
	}
	remSum := 1.0 - pDraft
	if remSum <= 0 {
		return true, draftTok
	}
	uRes := refDeterministicRand(seed^0x517CC1B727220A95, pos)
	target := uRes * remSum
	var acc float64
	lastOther := cands[0].id
	for i, p := range probs {
		if i == draftIdx {
			continue
		}
		lastOther = cands[i].id
		acc += p
		if target < acc {
			return false, cands[i].id
		}
	}
	return false, lastOther
}

func TestGPUSamplingShadersR9700(t *testing.T) {
	// 1. Validate all 4 SPIR-V binaries strictly against Vulkan 1.4
	spvPen := SamplePenaltyShader()
	spvS1 := SampleTopKStage1Shader()
	spvS2F64 := SampleVerifyStage2Shader(true)
	spvS2F32 := SampleVerifyStage2Shader(false)
	validateSPIRV(t, "SamplePenalty", spvPen)
	validateSPIRV(t, "SampleTopKStage1", spvS1)
	validateSPIRV(t, "SampleVerifyStage2_F64", spvS2F64)
	validateSPIRV(t, "SampleVerifyStage2_F32", spvS2F32)

	// Verify ABI struct sizes match shader offsets
	if unsafe.Sizeof(GPUSampleParam{}) != 160 {
		t.Fatalf("sizeof(GPUSampleParam) = %d, want 160", unsafe.Sizeof(GPUSampleParam{}))
	}
	if unsafe.Sizeof(GPUSampleOut{}) != 96 {
		t.Fatalf("sizeof(GPUSampleOut) = %d, want 96", unsafe.Sizeof(GPUSampleOut{}))
	}
	if unsafe.Sizeof(GPUSamplePushConst{}) != 40 {
		t.Fatalf("sizeof(GPUSamplePushConst) = %d, want 40", unsafe.Sizeof(GPUSamplePushConst{}))
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	pcSz := uint32(unsafe.Sizeof(GPUSamplePushConst{}))
	pipePen, err := ctx.CreateComputePipeline(spvPen, pcSz, 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(Penalty): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipePen)
	pipeS1, err := ctx.CreateComputePipeline(spvS1, pcSz, 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(TopKS1): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeS1)
	pipeS2F64, err := ctx.CreateComputePipeline(spvS2F64, pcSz, 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(VerifyS2_F64): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeS2F64)
	pipeS2F32, err := ctx.CreateComputePipeline(spvS2F32, pcSz, 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(VerifyS2_F32): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeS2F32)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}
	qp, err := ctx.CreateTimestampPool(6)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyQueryPool(qp)

	const vocab = 248320
	const maxT = 8
	logitsBuf, err := ctx.CreateBuffer(uint64(maxT*vocab*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(logitsBuf)
	pLogits, _ := ctx.MapBuffer(logitsBuf)
	hLogits := unsafe.Slice((*float32)(pLogits), maxT*vocab)

	partBuf, err := ctx.CreateBuffer(uint64(maxT*GPUSamplePartStride*8), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(partBuf)

	paramBuf, err := ctx.CreateBuffer(256, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(paramBuf)
	pParam, _ := ctx.MapBuffer(paramBuf)
	hParam := (*GPUSampleParam)(pParam)

	penBuf, err := ctx.CreateBuffer(uint64(GPUSampleMaxPenalties*8), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(penBuf)
	pPen, _ := ctx.MapBuffer(penBuf)
	hPen := unsafe.Slice((*uint32)(pPen), GPUSampleMaxPenalties*2)

	outBuf, err := ctx.CreateBuffer(128, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(outBuf)
	pOut, _ := ctx.MapBuffer(outBuf)
	hOut := (*GPUSampleOut)(pOut)

	runGPU := func(pipeS2 *vk.ComputePipeline, T int, logits []float32, param GPUSampleParam, penPairs []uint32) (GPUSampleOut, [3]float64) {
		copy(hLogits[:len(logits)], logits)
		*hParam = param
		copy(hPen[:len(penPairs)], penPairs)
		*hOut = GPUSampleOut{}

		pc := GPUSamplePushConst{
			LogitsAddr:  logitsBuf.BDA,
			PartAddr:    partBuf.BDA,
			ParamAddr:   paramBuf.BDA,
			PenaltyAddr: penBuf.BDA,
			OutAddr:     outBuf.BDA,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdResetQueries(cb, qp, 0, 6)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, pipePen, unsafe.Pointer(&pc), pcSz, 64, uint32(T), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		ctx.CmdBindDispatch(cb, pipeS1, unsafe.Pointer(&pc), pcSz, 64, uint32(T), 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 2)
		ctx.CmdBindDispatch(cb, pipeS2, unsafe.Pointer(&pc), pcSz, 1, 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 3)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("SubmitAndWait: %v", err)
		}
		ts, _ := ctx.GetTimestamps(qp, 0, 4)
		ns := float64(ctx.Info.TimestampPeriodNS)
		us := [3]float64{
			float64(ts[1]-ts[0]) * ns / 1e3,
			float64(ts[2]-ts[1]) * ns / 1e3,
			float64(ts[3]-ts[2]) * ns / 1e3,
		}
		return *hOut, us
	}

	// Deterministic realistic logit generator over V=248,320
	makeLogits := func(T int, seed uint64) []float32 {
		out := make([]float32, T*vocab)
		z := seed + 12345
		for i := range out {
			z = z*6364136223846793005 + 1442695040888963407
			out[i] = float32(int32(z>>33)%2000-1000) * 0.01
		}
		// Inject realistic peaked distribution around top ~30 tokens per row
		for r := 0; r < T; r++ {
			base := r * vocab
			for k := 0; k < 32; k++ {
				z = z*6364136223846793005 + 1
				id := int((z >> 32) % vocab)
				out[base+id] = 12.0 - float32(k)*0.22
			}
		}
		return out
	}

	// 2. Tie-break test (equal logits -> lowest token ID must win!)
	t.Run("TieBreakLowID", func(t *testing.T) {
		lg := make([]float32, vocab)
		for i := range lg {
			lg[i] = -5.0
		}
		// Plant exact ties at scattered IDs
		tieIDs := []int{200001, 123456, 7777, 42, 99999}
		for _, id := range tieIDs {
			lg[id] = 10.0
		}
		param := GPUSampleParam{
			Temperature: 0.0, ThinkingTemperature: -1.0, TopP: 1.0,
			RepetitionPenalty: 1.0, Seed: 7, StartPos: 10,
			VocabSize: vocab, BatchT: 1, TopK: 1,
			TokenThinkStart: 248068, TokenThinkEnd: 248069,
		}
		got, _ := runGPU(pipeS2F64, 1, lg, param, nil)
		if got.NextBaseTok != 42 || got.CommitCount != 1 {
			t.Fatalf("tie-break greedy got tok=%d commit=%d, want tok=42 commit=1", got.NextBaseTok, got.CommitCount)
		}
		// Also test TopK=20 stochastic tie-breaking matches CPU bit-for-bit across 20 seeds
		for s := uint64(0); s < 20; s++ {
			param.Temperature = 1.0
			param.TopK = 20
			param.TopP = 0.95
			param.Seed = s
			gotS, _ := runGPU(pipeS2F64, 1, lg, param, nil)
			want := refSample(lg, 1.0, 20, 0.95, s, 10)
			if int32(gotS.NextBaseTok) != want {
				t.Fatalf("tie-break stochastic seed=%d got=%d want=%d", s, gotS.NextBaseTok, want)
			}
		}
	})

	// 3. Compare F64-Exp vs F32-Exp accuracy & latency across 50 seeds x multiple configs (T=1 and T=4)
	t.Run("AccuracyAndSpeed_F64_vs_F32", func(t *testing.T) {
		lg4 := makeLogits(4, 999)
		// Pick plausible drafts near top tokens
		drafts := [3]int32{
			refSample(lg4[0:vocab], 0, 1, 1, 0, 0),
			refSample(lg4[vocab:2*vocab], 0, 1, 1, 0, 0),
			refSample(lg4[2*vocab:3*vocab], 0, 1, 1, 0, 0),
		}

		for _, tc := range []struct {
			name string
			temp float64
			topK int
			topP float64
		}{
			{"T1.0_K20_P0.95", 1.0, 20, 0.95},
			{"T0.7_K20_P0.80", 0.7, 20, 0.80},
			{"T1.0_K1_P1.0", 1.0, 1, 1.0},
			{"T1.0_K64_P0.95", 1.0, 64, 0.95},
		} {
			f64Match, f32Match := 0, 0
			const trials = 40
			var sumUsF64, sumUsF32 [3]float64
			for tr := 0; tr < trials; tr++ {
				seed := uint64(1000 + tr)
				startPos := uint64(50 + tr*3)
				// Reference CPU VerifyWindowStochastic
				wantEmit := make([]int32, 0, 4)
				wantCommit := 4
				wantLastR := 3
				for i := 0; i < 3; i++ {
					ok, tok := refVerifyDraft(lg4[i*vocab:(i+1)*vocab], drafts[i], tc.temp, tc.topK, tc.topP, seed, startPos+uint64(i))
					wantEmit = append(wantEmit, tok)
					if !ok {
						wantCommit = i + 1
						wantLastR = i
						break
					}
				}
				if len(wantEmit) == 3 && wantCommit == 4 {
					bonus := refSample(lg4[3*vocab:4*vocab], tc.temp, tc.topK, tc.topP, seed, startPos+3)
					wantEmit = append(wantEmit, bonus)
				}

				param := GPUSampleParam{
					Temperature: tc.temp, ThinkingTemperature: -1.0, TopP: tc.topP,
					RepetitionPenalty: 1.0, Seed: seed, StartPos: startPos,
					VocabSize: vocab, BatchT: 4, TopK: uint32(tc.topK),
					Flags:           GPUSampleFlagIsSpeculative,
					TokenThinkStart: 248068, TokenThinkEnd: 248069,
				}
				for i := 0; i < 3; i++ {
					param.Drafts[i] = uint32(drafts[i])
				}

				got64, us64 := runGPU(pipeS2F64, 4, lg4, param, nil)
				got32, us32 := runGPU(pipeS2F32, 4, lg4, param, nil)
				for k := 0; k < 3; k++ {
					sumUsF64[k] += us64[k]
					sumUsF32[k] += us32[k]
				}
				match := func(g GPUSampleOut) bool {
					if int(g.CommitCount) != wantCommit || int(g.LastRIndex) != wantLastR || int(g.EmittedCount) != len(wantEmit) {
						return false
					}
					for i, w := range wantEmit {
						if int32(g.EmittedTokens[i]) != w {
							return false
						}
					}
					return true
				}
				if match(got64) {
					f64Match++
				}
				if match(got32) {
					f32Match++
				}
			}
			t.Logf("%-15s | F64Exp: %2d/%d match (Pen=%.1fus S1=%.1fus S2=%.1fus) | F32Exp: %2d/%d match (S2=%.1fus)",
				tc.name, f64Match, trials, sumUsF64[0]/trials, sumUsF64[1]/trials, sumUsF64[2]/trials,
				f32Match, trials, sumUsF32[2]/trials)
			if f64Match != trials {
				t.Fatalf("%s: F64Exp expected %d/%d exact match, got %d", tc.name, trials, trials, f64Match)
			}
		}
	})

	// 4. Penalties (presence / frequency / repetition alone and combined) + in-window draft increment!
	t.Run("PenaltiesAndInWindowIncrements", func(t *testing.T) {
		lg4 := makeLogits(4, 2026)
		// Force row 0 top-1 = token 100, row 1 top-1 = token 100, row 2 top-1 = token 200
		for r := 0; r < 4; r++ {
			lg4[r*vocab+100] = 15.0
			lg4[r*vocab+101] = 14.2
			lg4[r*vocab+200] = 13.8
		}
		// Drafts: [100, 100, 200]. Token 100 is NOT in baseCounts initially -> tests zero-base draft increment!
		// Token 200 IS in baseCounts with count=2 -> tests existing-base draft increment!
		baseCounts := map[int32]int{200: 2, 101: 1, 500: 5}
		penPairs := []uint32{
			200, 2,
			101, 1,
			500, 5,
			100, 0, // zero-base draft appended uniquely
		}
		drafts := []int32{100, 100, 200}

		for _, pc := range []struct {
			name            string
			pres, freq, rep float64
		}{
			{"PresenceOnly", 1.5, 0.0, 1.0},
			{"FrequencyOnly", 0.0, 0.6, 1.0},
			{"RepetitionOnly", 0.0, 0.0, 1.25},
			{"AllCombined", 1.2, 0.4, 1.15},
		} {
			// CPU reference with winCounts mutated per accepted token
			winCounts := map[int32]int{}
			for k, v := range baseCounts {
				winCounts[k] = v
			}
			wantEmit := make([]int32, 0, 4)
			wantCommit := 4
			wantLastR := 3
			for i := 0; i < 3; i++ {
				row := refApplyPenalties(lg4[i*vocab:(i+1)*vocab], winCounts, pc.pres, pc.freq, pc.rep)
				ok, tok := refVerifyDraft(row, drafts[i], 1.0, 20, 0.95, 777, uint64(100+i))
				winCounts[tok]++
				wantEmit = append(wantEmit, tok)
				if !ok {
					wantCommit = i + 1
					wantLastR = i
					break
				}
			}
			if len(wantEmit) == 3 && wantCommit == 4 {
				row := refApplyPenalties(lg4[3*vocab:4*vocab], winCounts, pc.pres, pc.freq, pc.rep)
				wantEmit = append(wantEmit, refSample(row, 1.0, 20, 0.95, 777, 103))
			}

			param := GPUSampleParam{
				Temperature: 1.0, ThinkingTemperature: -1.0, TopP: 0.95,
				PresencePenalty: pc.pres, FrequencyPenalty: pc.freq, RepetitionPenalty: pc.rep,
				Seed: 777, StartPos: 100,
				VocabSize: vocab, BatchT: 4, TopK: 20,
				Flags:           GPUSampleFlagHasPenalties | GPUSampleFlagIsSpeculative,
				PenaltyCount:    uint32(len(penPairs) / 2),
				TokenThinkStart: 248068, TokenThinkEnd: 248069,
			}
			for i, d := range drafts {
				param.Drafts[i] = uint32(d)
			}
			got, _ := runGPU(pipeS2F64, 4, lg4, param, penPairs)
			if int(got.CommitCount) != wantCommit || int(got.LastRIndex) != wantLastR || int(got.EmittedCount) != len(wantEmit) {
				t.Fatalf("%s: got commit=%d lastR=%d emitCnt=%d, want commit=%d lastR=%d emitCnt=%d",
					pc.name, got.CommitCount, got.LastRIndex, got.EmittedCount, wantCommit, wantLastR, len(wantEmit))
			}
			for i, w := range wantEmit {
				if int32(got.EmittedTokens[i]) != w {
					t.Fatalf("%s: emit[%d] got=%d want=%d", pc.name, i, got.EmittedTokens[i], w)
				}
			}
		}
	})

	// 5. </think> temperature-split boundary truncation!
	t.Run("ThinkEndBoundaryTruncation", func(t *testing.T) {
		const tokThinkEnd = 248069
		lg4 := makeLogits(4, 31415)
		// Row 0 strongly favors token 55, Row 1 strongly favors </think>, Row 2 has two close tokens (500, 501)
		// so temp=0.0 (thinking) vs temp=1.0 (answer) can be verified cleanly!
		lg4[0*vocab+55] = 25.0
		lg4[1*vocab+tokThinkEnd] = 25.0
		lg4[2*vocab+500] = 20.0
		lg4[2*vocab+501] = 19.9
		lg4[3*vocab+777] = 25.0

		drafts := []int32{55, tokThinkEnd, 500}
		// InThinking=true, ThinkingTemp=0.0 (greedy inside think), Answer Temp=1.0
		param := GPUSampleParam{
			Temperature: 1.0, ThinkingTemperature: 0.0, TopP: 0.95,
			RepetitionPenalty: 1.0, Seed: 42, StartPos: 20,
			VocabSize: vocab, BatchT: 4, TopK: 20,
			Flags:           GPUSampleFlagInThinking | GPUSampleFlagHasThinkTempSplit | GPUSampleFlagIsSpeculative,
			TokenThinkStart: 248068, TokenThinkEnd: tokThinkEnd,
		}
		for i, d := range drafts {
			param.Drafts[i] = uint32(d)
		}
		got, _ := runGPU(pipeS2F64, 4, lg4, param, nil)
		// Row 0 accepts 55 (thinking temp=0), Row 1 accepts </think> (thinking temp=0) -> triggers truncation!
		// Row 2 samples with answer temp=1.0 and stops at CommitCount=3, LastRIndex=2, TruncatedAtThinkEnd=true!
		wantNext := refSample(lg4[2*vocab:3*vocab], 1.0, 20, 0.95, 42, 22)
		if got.CommitCount != 3 || got.LastRIndex != 2 || got.EmittedCount != 3 {
			t.Fatalf("ThinkEnd: got commit=%d lastR=%d emitCnt=%d, want 3/2/3", got.CommitCount, got.LastRIndex, got.EmittedCount)
		}
		if (got.Flags & GPUSampleOutFlagTruncatedAtThinkEnd) == 0 {
			t.Fatalf("ThinkEnd: expected TruncatedAtThinkEnd flag set, got flags=%x", got.Flags)
		}
		if (got.Flags & GPUSampleOutFlagEndThinking) != 0 {
			t.Fatalf("ThinkEnd: expected EndThinking=false, got flags=%x", got.Flags)
		}
		if got.EmittedTokens[0] != 55 || got.EmittedTokens[1] != tokThinkEnd || int32(got.EmittedTokens[2]) != wantNext || int32(got.NextBaseTok) != wantNext {
			t.Fatalf("ThinkEnd: emitted=%v want [55 %d %d]", got.EmittedTokens[:3], tokThinkEnd, wantNext)
		}
	})
}
