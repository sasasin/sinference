package engine

import (
	"math"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type routerTopItem struct {
	id int
	v  float32
}

type moeLayerPlan struct {
	layerGateType gguf.TensorType
	layerDownType gguf.TensorType
	misses        []cpuexec.MissExpert
	totalHits     int
	numUnique     int
	useUniq       bool
}

func selectRouterTop10(rRow []float32, expertCount int) [10]routerTopItem {
	var top10 [10]routerTopItem
	for k := range 10 {
		top10[k] = routerTopItem{id: k, v: rRow[k]}
	}
	minIdx := findTop10Min(&top10)
	for i := 10; i < expertCount; i++ {
		if rRow[i] > top10[minIdx].v {
			top10[minIdx] = routerTopItem{id: i, v: rRow[i]}
			minIdx = findTop10Min(&top10)
		}
	}
	for k := range 9 {
		best := k
		for j := k + 1; j < 10; j++ {
			if top10[j].v > top10[best].v || (top10[j].v == top10[best].v && top10[j].id < top10[best].id) {
				best = j
			}
		}
		top10[k], top10[best] = top10[best], top10[k]
	}
	return top10
}

func findTop10Min(top10 *[10]routerTopItem) int {
	minIdx := 0
	for k := 1; k < 10; k++ {
		if top10[k].v < top10[minIdx].v || (top10[k].v == top10[minIdx].v && top10[k].id > top10[minIdx].id) {
			minIdx = k
		}
	}
	return minIdx
}

type moePlanBuilder struct {
	e         *Engine
	p         moeLayerPlan
	eidSlot   [512]int16
	localUniq [MaxBatchT * 10]isa.UniqueExpertPlanEntry
	localRed  [MaxBatchT * 10]isa.HitReduceEntry
}

func (b *moePlanBuilder) appendVRAMHit(loc *ExpertLoc, t, eid int, w float32) {
	p := &b.p
	if p.useUniq {
		u := int(b.eidSlot[eid])
		if u < 0 || b.localUniq[u].Count >= 4 {
			u = p.numUnique
			p.numUnique++
			b.eidSlot[eid] = int16(u)
			b.localUniq[u] = isa.UniqueExpertPlanEntry{
				BDAGate: loc.BDAGate, BDAUp: loc.BDAUp, BDADown: loc.BDADown,
				Count:   1,
				TokIdx:  [4]uint32{uint32(t), uint32(t), uint32(t), uint32(t)},
				HidSlot: [4]uint32{uint32(p.totalHits), uint32(p.totalHits), uint32(p.totalHits), uint32(p.totalHits)},
			}
		} else {
			c := b.localUniq[u].Count
			b.localUniq[u].TokIdx[c] = uint32(t)
			b.localUniq[u].HidSlot[c] = uint32(p.totalHits)
			b.localUniq[u].Count = c + 1
		}
		b.localRed[p.totalHits] = isa.HitReduceEntry{HidSlot: uint32(p.totalHits), Weight: w}
	} else {
		b.e.hHitPlan[p.totalHits] = isa.BatchHitPlanEntry{
			BDAGate: loc.BDAGate, BDAUp: loc.BDAUp, BDADown: loc.BDADown,
			Weight: w, TokenIdx: uint32(t),
		}
	}
	p.totalHits++
}

func (e *Engine) buildLayerMoEPlan(l, T int) moeLayerPlan {
	cfg := &e.Cfg
	b := moePlanBuilder{e: e, p: moeLayerPlan{useUniq: T >= 2}}
	var localRange [MaxBatchT]isa.BatchTokenRange
	if b.p.useUniq {
		for i := range b.eidSlot {
			b.eidSlot[i] = -1
		}
	}

	e.locMu.RLock()
	b.p.layerGateType = e.expertLocs[l*cfg.ExpertCount].GateType
	b.p.layerDownType = e.expertLocs[l*cfg.ExpertCount].DownType
	for t := range T {
		rRow := e.hRouter[t*cfg.ExpertCount : (t+1)*cfg.ExpertCount]
		top10 := selectRouterTop10(rRow, cfg.ExpertCount)
		maxR := top10[0].v
		var topP [10]float64
		var sumTop float64
		for k := range 10 {
			ev := math.Exp(float64(top10[k].v - maxR))
			topP[k] = ev
			sumTop += ev
		}
		sg := float32(1.0 / (1.0 + math.Exp(-float64(e.hShGateDot[t]))))
		startHit := b.p.totalHits
		for k := range 10 {
			w := float32(topP[k] / sumTop)
			eid := top10[k].id
			flat := l*cfg.ExpertCount + eid
			if e.adapt != nil {
				e.adapt.RecordAccess(flat)
			}
			loc := &e.expertLocs[flat]
			if loc.Tier != TierVRAM {
				b.p.misses = append(b.p.misses, cpuexec.MissExpert{
					GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
					GateType: loc.GateType, DownType: loc.DownType,
					Weight: w, TokenIdx: uint32(t),
				})
				continue
			}
			b.appendVRAMHit(loc, t, eid, w)
		}
		localRange[t] = isa.BatchTokenRange{StartHit: uint32(startHit), EndHit: uint32(b.p.totalHits), SharedScale: sg}
	}
	e.locMu.RUnlock()

	if b.p.useUniq {
		if b.p.numUnique > 0 {
			copy(e.hUniqPlan[:b.p.numUnique], b.localUniq[:b.p.numUnique])
		}
		if b.p.totalHits > 0 {
			copy(e.hHitReduce[:b.p.totalHits], b.localRed[:b.p.totalHits])
		}
	}
	copy(e.hHitRange[:T], localRange[:T])
	e.Metrics.ExpertVRAMHits.Add(int64(b.p.totalHits))
	e.Metrics.ExpertRAMMisses.Add(int64(len(b.p.misses)))
	return b.p
}

func (e *Engine) recordMoEVRAMDispatches(cb *hsa.PM4Recorder, gl *gpuLayer, p *moeLayerPlan, T int) {
	cfg := &e.Cfg
	e.cmdMatVecBatch(cb, gl.ffnDownShexp, e.scShHid.Addr, e.scPrevOut.Addr, T)
	if !p.useUniq {
		if p.totalHits > 0 {
			gL1, gL2 := e.lutForUniqGateUp(p.layerGateType)
			pcGU := isa.BatchMultiExpertPushConst{
				PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
				XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
				LutAddr: gL1, Lut2Addr: gL2,
				TotalHits: uint32(p.totalHits), Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.batchGateUpPipes[p.layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/4), uint32(p.totalHits), 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		dL1, dL2 := e.lutFor(p.layerDownType)
		pcDn := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
			XAddr: e.scExpHid.Addr, OutAddr: e.scPrevOut.Addr,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: uint32(T), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.batchDownPipes[p.layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(T), 1))
		return
	}
	if p.numUnique > 0 {
		gL1, gL2 := e.lutForUniqGateUp(p.layerGateType)
		pcGU := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.Addr, RangesAddr: e.scHitRange.Addr,
			XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
			LutAddr: gL1, Lut2Addr: gL2,
			TotalHits: uint32(p.numUnique), Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
		}
		if p.layerGateType == gguf.TypeIQ2_S && cfg.ExpertFFNDim%16 == 0 && e.pipeUniqGateUpIQ2S16R != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/16), uint32(p.numUnique), 1))
		} else {
			_ = e.hsaCtx.RecordDispatch(cb, e.uniqGateUpPipes[p.layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/4), uint32(p.numUnique), 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		dL1, dL2 := e.lutFor(p.layerDownType)
		pcDn := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.Addr, RangesAddr: e.scHitRange.Addr,
			XAddr: e.scExpHid.Addr, OutAddr: e.scExpDownTmp.Addr,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: uint32(p.numUnique), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		switch {
		case p.layerDownType == gguf.TypeIQ4_NL && cfg.D%64 == 0 && e.pipeUniqDownIQ4NL64R != nil:
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/64), uint32(p.numUnique), 1))
		case p.layerDownType == gguf.TypeQ2_0 && cfg.D%64 == 0 && e.pipeUniqDownQ20_64R != nil:
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/64), uint32(p.numUnique), 1))
		default:
			_ = e.hsaCtx.RecordDispatch(cb, e.uniqDownPipes[p.layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(p.numUnique), 1))
		}
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcRed := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitReduce.Addr, RangesAddr: e.scHitRange.Addr,
		XAddr: e.scExpDownTmp.Addr, OutAddr: e.scPrevOut.Addr,
		TotalHits: uint32(T), Rows: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), hsa.D3(uint32(cfg.D/128), uint32(T), 1))
}

func (s *forwardBatchState) submitNonMegaMoEWithMiss(l int, misses []cpuexec.MissExpert) error {
	e := s.e
	cfg := &e.Cfg
	e.semSeq++
	sigVal := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, e.cbB, nil, 0, e.semGPU, sigVal); err != nil {
		return err
	}
	var tCPU time.Time
	if s.prof != nil || e.GPUProf != nil {
		tCPU = time.Now()
	}
	e.cpuPool.RunExpertsBatch(misses, e.hX[:s.T*cfg.D], e.cpuMissLayerSlice(l, s.T), s.T, cfg.D, cfg.ExpertFFNDim)
	if s.prof != nil {
		s.prof.CPUMissMS += float64(time.Since(tCPU).Microseconds()) / 1000.0
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/MoE", "CPUMiss_AVX2", float64(time.Since(tCPU).Microseconds()))
		tCPU = time.Now()
	}
	s.pendingCPUMiss = true
	if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
		return err
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/MoE", "WaitGPU_AfterCPUMiss", float64(time.Since(tCPU).Microseconds()))
		_ = e.GPUProf.Flush()
	}
	return nil
}

func (s *forwardBatchState) runNonMegaMoELayer(gl *gpuLayer, l int) (bool, error) {
	e := s.e
	cfg := &e.Cfg
	if s.prof != nil {
		s.t0 = time.Now()
	}
	p := e.buildLayerMoEPlan(l, s.T)
	if s.prof != nil {
		s.prof.RouterMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
		s.t0 = time.Now()
	}
	e.hsaCtx.BeginCmd(e.cbB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbB, "Decode/MoE_NonMega", l)
	}
	e.recordMoEVRAMDispatches(e.cbB, gl, &p, s.T)
	chainNext := len(p.misses) == 0 && l+1 < cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != cfg.PLELayer && s.usePreRec
	if chainNext {
		e.hsaCtx.RecordBarrierCompute(e.cbB)
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbB)
	}
	if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
		return false, err
	}
	skipNextPartA := false
	switch {
	case chainNext:
		if err := e.hsaCtx.SubmitPairAndWait(0, e.cbB, e.preRecGDN[s.T-1][0][e.gdnLayerIdx[l+1]]); err != nil {
			return false, err
		}
		skipNextPartA = true
	case len(p.misses) == 0:
		if err := e.hsaCtx.SubmitAndWait(0, e.cbB); err != nil {
			return false, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
	default:
		if err := s.submitNonMegaMoEWithMiss(l, p.misses); err != nil {
			return false, err
		}
	}
	if s.prof != nil {
		s.prof.MoEWallMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	s.hasPrev = 1
	return skipNextPartA, nil
}

func (s *forwardBatchState) flushLastRWithoutLogits() error {
	e := s.e
	if e.mtp == nil {
		return nil
	}
	cfg := &e.Cfg
	e.hsaCtx.BeginCmd(e.cbA)
	if s.pendingCPUMiss {
		pcAdd := isa.ElemPushConst{AAddr: e.cpuMissLayerBDA(cfg.BlockCount - 1), BAddr: e.scPrevOut.Addr, Count: uint32(s.T * cfg.D), Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((s.T*cfg.D+127)/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	pcFlush := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: e.outputHCNorm,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: s.hasPrev, DoNorm: 0,
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(s.T), 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, s.T*cfg.HCD)
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}
	copy(s.st.LastR[:s.T*cfg.HCD], e.hR[:s.T*cfg.HCD])
	return nil
}

func (e *Engine) recordGreedyArgmax2Stage(cb *hsa.PM4Recorder, logitsBDA uint64, T int) {
	e.hsaCtx.RecordBarrierCompute(cb)
	vBytes := uint64(e.Cfg.VocabSize) * 4
	for t := range T {
		pcArg1 := isa.ArgmaxTop1ProbPushConst{
			LogitsAddr: logitsBDA + uint64(t)*vBytes,
			OutAddr:    e.scArgmaxPart.Addr + uint64(t)*64*16,
			Count:      uint32(e.Cfg.VocabSize),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint64(uint32(unsafe.Sizeof(pcArg1))), hsa.D3(64, 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	for t := range T {
		pcArg2 := isa.ArgmaxTop1ProbPushConst{
			LogitsAddr: e.scArgmaxPart.Addr + uint64(t)*64*16,
			OutAddr:    e.scTop1Out.Addr + uint64(t)*16,
			Count:      64,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint64(uint32(unsafe.Sizeof(pcArg2))), hsa.D3(1, 1, 1))
	}
}

func (s *forwardBatchState) readForwardBatchOutput(logitsBDA uint64, useGPUSample bool) []float32 {
	e := s.e
	cfg := &e.Cfg
	tCopy := time.Now()
	if e.mtp != nil {
		copy(s.st.LastR[:s.T*cfg.HCD], e.hR[:s.T*cfg.HCD])
	}
	if s.args.greedyArgmax && logitsBDA == e.scLogitsDev.Addr {
		for t := range s.T {
			s.args.outTopIDs[t] = int32(e.hTop1Out[t*4])
		}
		if s.prof != nil {
			s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil
	}
	if useGPUSample {
		if s.prof != nil {
			s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil
	}
	if s.args.borrowLogits {
		if s.prof != nil {
			s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return e.hLogits[:s.T*cfg.VocabSize]
	}
	out := make([]float32, s.T*cfg.VocabSize)
	copy(out, e.hLogits[:s.T*cfg.VocabSize])
	if s.prof != nil {
		s.prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
	}
	return out
}

func (s *forwardBatchState) finalizeForwardBatchOutput() ([]float32, error) {
	e := s.e
	cfg := &e.Cfg
	if !s.args.computeLogits {
		return nil, s.flushLastRWithoutLogits()
	}
	if s.prof != nil {
		s.t0 = time.Now()
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Decode/LMHead", -1)
	}
	if s.useMega {
		e.cmdMegaQSAHC(e.cbA, 12, s.T, s.pendingCPUMiss)
	} else {
		e.recordHCReadBatch(e.cbA, hcReadBatchArgs{T: s.T, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, hasPrev: s.hasPrev, addCPUMiss: s.pendingCPUMiss, espLayer: cfg.BlockCount - 1})
	}
	if e.mtp != nil {
		e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, s.T*cfg.HCD)
	}
	useGPUSample := s.args.gpuSample && !s.args.greedyArgmax && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil
	logitsBDA := e.scLogits.Addr
	if (s.args.greedyArgmax && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil) || useGPUSample {
		logitsBDA = e.scLogitsDev.Addr
	}
	if useGPUSample {
		e.cmdGPUSampleVerify(e.cbA, s.T)
	} else {
		e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, logitsBDA, s.T)
	}
	if s.args.greedyArgmax && logitsBDA == e.scLogitsDev.Addr {
		e.recordGreedyArgmax2Stage(e.cbA, logitsBDA, s.T)
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return nil, err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return nil, err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	if s.prof != nil {
		s.prof.LMHeadMS += float64(time.Since(s.t0).Microseconds()) / 1000.0
	}
	return s.readForwardBatchOutput(logitsBDA, useGPUSample), nil
}
