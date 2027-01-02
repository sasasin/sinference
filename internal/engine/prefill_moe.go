package engine

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type prefillMoEArgs struct {
	l             int
	T             int
	compressDmQ16 bool
	shExpIsF16    bool
	fusedHC       *moeFusedHCParams
	shExpWaitSem  uint64
	preHalf       int
	preSlots      []prefill.RingSlotInfo
	preSlotByID   *[512]int
}

type moeVRAMJob struct {
	eid              int
	bdaG, bdaU, bdaD uint64
	gType, dType     gguf.TensorType
	off, cnt         int
}

type moeOffEntry struct {
	src          prefill.ExpertSource
	gType, dType gguf.TensorType
	off, cnt     int
}

type moeExecItem struct {
	bdaG, bdaU, bdaD uint64
	gType, dType     gguf.TensorType
	off, cnt         int
}

type moeSubJob struct {
	item   moeExecItem
	subOff int
	sc     int
	outOff int
}

type moePreparedCompute struct {
	gType, dType gguf.TensorType
	jobs         []isa.MoEGroupJob
	guM256Tiles  []uint32
	nGuM256Tiles int
	guM128Tiles  []uint32
	nGuM128Tiles int
	guTailTiles  []uint32
	nGuTailTiles int
	tiles        []uint32
	nTiles       int
	tailTiles    []uint32
	nTailTiles   int
}

type moePreparedReduce struct {
	totTok   int
	uCount   int
	tokOff   []uint32
	row      []uint32
	wt       []float32
	writeQ16 bool
}

type moePreparedOp struct {
	isReduce bool
	comp     moePreparedCompute
	red      moePreparedReduce
}

type prefillMoERun struct {
	e                *Engine
	ps               *prefillState
	a                prefillMoEArgs
	prof             *PrefillProfile
	t0               time.Time
	flatIdx          []uint32
	flatWt           []float32
	bCnt             [512]int
	bOff             [512]int
	vramJobs         []moeVRAMJob
	offEntries       []moeOffEntry
	offSrcs          []prefill.ExpertSource
	xS8BDA           uint64
	xS8ScBDA         uint64
	subBatchMaxTok   int
	hidS8BDA         uint64
	hidScBDA         uint64
	moeOutF16BDA     uint64
	jobsReBAR        []isa.MoEGroupJob
	layerOutBase     int
	layerAccSJs      []moeSubJob
	hcFusedDone      bool
	firstRingSlots   []prefill.RingSlotInfo
	firstOffOps      []moePreparedOp
	firstStreamDone  chan struct{}
	firstStreamUS    float64
	firstStreamLabel string
	cb1Sig           uint64
	halfRing         int
	remStartHalf     int
	lastRingHalf     int
}

func (m *prefillMoERun) histogramAndScatter() {
	ps := m.ps
	ws := ps.ws
	T := m.a.T
	need10 := T * 10
	if cap(ps.flatIdx) < need10 {
		ps.flatIdx = make([]uint32, need10)
		ps.flatWt = make([]float32, need10)
	}
	topEID32 := unsafe.Slice((*uint32)(ws.Router.Ptr), need10)
	topWt := unsafe.Slice((*float32)(unsafe.Add(ws.Router.Ptr, align64(uint64(need10)*4))), need10)
	m.flatIdx, m.flatWt = ps.flatIdx[:need10], ps.flatWt[:need10]

	if T >= 2048 {
		m.histogramParallel(topEID32, topWt)
	} else {
		m.histogramSerial(topEID32, topWt)
	}
	if need10 >= 32768 {
		const cW = 4
		cChunk := (need10 + cW - 1) / cW
		var cwg sync.WaitGroup
		for w := range cW {
			s, en := w*cChunk, min((w+1)*cChunk, need10)
			cwg.Add(1)
			go func(start, end int) {
				defer cwg.Done()
				copy(ws.HMoEBucketI[start:end], m.flatIdx[start:end])
			}(s, en)
		}
		cwg.Wait()
	} else {
		copy(ws.HMoEBucketI[:need10], m.flatIdx)
	}
}

func (m *prefillMoERun) histogramParallel(topEID32 []uint32, topWt []float32) {
	ps := m.ps
	T := m.a.T
	const nW = 12
	ps.rtrLocCnt = [nW][512]int{}
	chunk := (T + nW - 1) / nW
	var bwg sync.WaitGroup
	for w := range nW {
		s := w * chunk
		if s >= T {
			break
		}
		en := min(s+chunk, T)
		bwg.Add(1)
		go func(wid, start, end int) {
			defer bwg.Done()
			cnt := &ps.rtrLocCnt[wid]
			for _, eid := range topEID32[start*10 : end*10] {
				cnt[eid]++
			}
		}(w, s, en)
	}
	bwg.Wait()
	acc := 0
	for eid := range 512 {
		m.bOff[eid] = acc
		cSum := 0
		for w := range nW {
			ps.rtrLocCur[w][eid] = acc + cSum
			cSum += ps.rtrLocCnt[w][eid]
		}
		m.bCnt[eid] = cSum
		acc += cSum
	}
	for w := range nW {
		s := w * chunk
		if s >= T {
			break
		}
		en := min(s+chunk, T)
		bwg.Add(1)
		go func(wid, start, end int) {
			defer bwg.Done()
			cur := &ps.rtrLocCur[wid]
			for t := start; t < end; t++ {
				base := t * 10
				for k := range 10 {
					eid := topEID32[base+k]
					pos := cur[eid]
					cur[eid] = pos + 1
					m.flatIdx[pos] = uint32(t)
					m.flatWt[pos] = topWt[base+k]
				}
			}
		}(w, s, en)
	}
	bwg.Wait()
}

func (m *prefillMoERun) histogramSerial(topEID32 []uint32, topWt []float32) {
	for _, eid := range topEID32 {
		m.bCnt[eid]++
	}
	var bCur [512]int
	acc := 0
	for eid := range 512 {
		m.bOff[eid], bCur[eid] = acc, acc
		acc += m.bCnt[eid]
	}
	for t := range m.a.T {
		base := t * 10
		for k := range 10 {
			eid := topEID32[base+k]
			pos := bCur[eid]
			bCur[eid] = pos + 1
			m.flatIdx[pos] = uint32(t)
			m.flatWt[pos] = topWt[base+k]
		}
	}
}

func (m *prefillMoERun) classifyExperts(vramBuf *[512]moeVRAMJob, offBuf *[512]moeOffEntry) {
	e := m.e
	cfg := &e.Cfg
	m.vramJobs = vramBuf[:0]
	m.offEntries = offBuf[:0]
	var vramHits, offHits int64
	e.locMu.RLock()
	for eid := 0; eid < cfg.ExpertCount; eid++ {
		cnt := m.bCnt[eid]
		if cnt == 0 {
			continue
		}
		flat := m.a.l*cfg.ExpertCount + eid
		if e.adapt != nil {
			e.adapt.RecordAccessWeight(flat, min(float32(cnt), 8.0))
		}
		loc := &e.expertLocs[flat]
		switch {
		case loc.Tier == TierVRAM:
			m.vramJobs = append(m.vramJobs, moeVRAMJob{eid: eid, bdaG: loc.BDAGate, bdaU: loc.BDAUp, bdaD: loc.BDADown, gType: loc.GateType, dType: loc.DownType, off: m.bOff[eid], cnt: cnt})
			vramHits += int64(cnt)
		case m.a.preSlotByID != nil && m.a.preSlotByID[eid] >= 0:
			sl := m.a.preSlots[m.a.preSlotByID[eid]]
			m.vramJobs = append(m.vramJobs, moeVRAMJob{eid: eid, bdaG: sl.BDAGate, bdaU: sl.BDAUp, bdaD: sl.BDADown, gType: loc.GateType, dType: loc.DownType, off: m.bOff[eid], cnt: cnt})
			offHits += int64(cnt)
		default:
			m.offEntries = append(m.offEntries, moeOffEntry{src: e.makePrefillExpertSource(eid, loc), gType: loc.GateType, dType: loc.DownType, off: m.bOff[eid], cnt: cnt})
			offHits += int64(cnt)
		}
	}
	e.locMu.RUnlock()
	slices.SortFunc(m.vramJobs, func(a, b moeVRAMJob) int {
		if c := cmp.Compare(a.gType, b.gType); c != 0 {
			return c
		}
		if c := cmp.Compare(a.dType, b.dType); c != 0 {
			return c
		}
		return cmp.Compare(a.eid, b.eid)
	})
	slices.SortFunc(m.offEntries, func(a, b moeOffEntry) int {
		if c := cmp.Compare(b.gType, a.gType); c != 0 {
			return c
		}
		if c := cmp.Compare(b.dType, a.dType); c != 0 {
			return c
		}
		return cmp.Compare(a.src.ExpertID, b.src.ExpertID)
	})
	m.offSrcs = m.ps.rtrOffSrc[:len(m.offEntries)]
	for i := range m.offEntries {
		m.offSrcs[i] = m.offEntries[i].src
	}
	e.Metrics.ExpertVRAMHits.Add(vramHits)
	e.Metrics.ExpertRAMMisses.Add(offHits)
}

func (m *prefillMoERun) initMoEScratch() {
	ps := m.ps
	ws := ps.ws
	cfg := &m.e.Cfg
	T := m.a.T
	m.xS8BDA = ws.XFP16.Addr
	m.xS8ScBDA = m.xS8BDA + align64(uint64(T)*uint64(cfg.D))
	m.subBatchMaxTok = int(ws.Buf12K.Size / uint64(cfg.D*2))
	row10K := uint64(cfg.ExpertFFNDim) + uint64(cfg.ExpertFFNDim/32)*4
	if buf10Cap := int((ws.Buf10K.Size - 256) / row10K); m.subBatchMaxTok > buf10Cap {
		m.subBatchMaxTok = buf10Cap
	}
	if redCap := len(ws.HMoERedRow); m.subBatchMaxTok > redCap {
		m.subBatchMaxTok = redCap
	}
	if m.subBatchMaxTok < 4096 {
		m.subBatchMaxTok = 4096
	}
	m.hidS8BDA = ws.Buf10K.Addr
	m.hidScBDA = m.hidS8BDA + align64(uint64(m.subBatchMaxTok)*uint64(cfg.ExpertFFNDim))
	m.moeOutF16BDA = ws.Buf12K.Addr
	if len(ps.redMark) < T {
		ps.redMark, ps.redSlot = make([]int32, T), make([]int32, T)
	}
	if len(ps.redTokOff) < T*2 {
		ps.redTokOff = make([]uint32, T*2)
		ps.redUStart, ps.redUCnt, ps.redUCur = make([]int32, T), make([]int32, T), make([]int32, T)
	}
	if cap(ps.redRow) < T*10 {
		ps.redRow, ps.redWt = make([]uint32, T*10), make([]float32, T*10)
	}
	m.jobsReBAR = unsafe.Slice((*isa.MoEGroupJob)(unsafe.Pointer(&ws.HMoEJobsBytes[0])), prefill.MoEGroupMaxJobs)
	m.cb1Sig = m.a.shExpWaitSem
	if ps.ring != nil {
		m.halfRing = max(ps.ring.NumSlots()/2, 1)
	}
	if m.a.preHalf >= 0 {
		m.remStartHalf = 1 - m.a.preHalf
	}
	m.lastRingHalf = m.a.preHalf
	if m.lastRingHalf < 0 {
		m.lastRingHalf = 1
	}
}

func (m *prefillMoERun) scatterReduceWorker(cur []int32, sjs []moeSubJob, row []uint32, wt []float32) {
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		outOff := uint32(sj.outOff)
		fi, fw := m.flatIdx[bStart:bStart+sj.sc], m.flatWt[bStart:bStart+sj.sc]
		for i, tok := range fi {
			pos := cur[tok]
			cur[tok] = pos + 1
			row[pos], wt[pos] = outOff+uint32(i), fw[i]
		}
	}
}

func (m *prefillMoERun) countReduceWorker(cnt []uint8, sjs []moeSubJob) {
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		for _, tok := range m.flatIdx[bStart : bStart+sj.sc] {
			cnt[tok]++
		}
	}
}

func (m *prefillMoERun) buildReduceParallel(sjs []moeSubJob, row []uint32, wt []float32, writeQ16, useScratch bool) (int, []uint32) {
	ps, T := m.ps, m.a.T
	const nW = 6
	var wg sync.WaitGroup
	sjChunk := (len(sjs) + nW - 1) / nW
	if cap(ps.redLCnt) < nW*T {
		ps.redLCnt, ps.redLCur = make([]uint8, nW*T), make([]int32, nW*T)
	}
	lCnt, lCur := ps.redLCnt[:nW*T], ps.redLCur[:nW*T]
	clear(lCnt)
	for w := range nW {
		s := w * sjChunk
		if s >= len(sjs) {
			break
		}
		wg.Add(1)
		go func(wid, st, en int) {
			defer wg.Done()
			m.countReduceWorker(lCnt[wid*T:(wid+1)*T], sjs[st:en])
		}(w, s, min(s+sjChunk, len(sjs)))
	}
	wg.Wait()
	tokOff := make([]uint32, T*2)
	if useScratch {
		tokOff = ps.redTokOff[:T*2]
	}
	uCount, acc := 0, int32(0)
	for t := range T {
		cSum := int32(0)
		for w := range nW {
			lCur[w*T+t] = acc + cSum
			cSum += int32(lCnt[w*T+t])
		}
		if writeQ16 || cSum > 0 {
			tokOff[uCount*2], tokOff[uCount*2+1] = uint32(t), (uint32(acc)<<5)|uint32(cSum)
			uCount++
			acc += cSum
		}
	}
	if !writeQ16 {
		tokOff = tokOff[:uCount*2]
	}
	for w := range nW {
		s := w * sjChunk
		if s >= len(sjs) {
			break
		}
		wg.Add(1)
		go func(wid, st, en int) {
			defer wg.Done()
			m.scatterReduceWorker(lCur[wid*T:(wid+1)*T], sjs[st:en], row, wt)
		}(w, s, min(s+sjChunk, len(sjs)))
	}
	wg.Wait()
	return uCount, tokOff
}

func (m *prefillMoERun) buildReduceQ16(sjs []moeSubJob, row []uint32, wt []float32, useScratch bool) (int, []uint32) {
	ps := m.ps
	T := m.a.T
	clear(ps.redUCnt[:T])
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		for i := 0; i < sj.sc; i++ {
			ps.redUCnt[m.flatIdx[bStart+i]]++
		}
	}
	tokOff := make([]uint32, T*2)
	if useScratch {
		tokOff = ps.redTokOff[:T*2]
	}
	acc := int32(0)
	for t := range T {
		cnt := ps.redUCnt[t]
		ps.redUCur[t] = acc
		tokOff[t*2] = uint32(t)
		tokOff[t*2+1] = (uint32(acc) << 5) | uint32(cnt)
		acc += cnt
	}
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		for i := 0; i < sj.sc; i++ {
			tok := m.flatIdx[bStart+i]
			pos := ps.redUCur[tok]
			ps.redUCur[tok] = pos + 1
			row[pos], wt[pos] = uint32(sj.outOff+i), m.flatWt[bStart+i]
		}
	}
	return T, tokOff
}

func (m *prefillMoERun) buildReduceSparse(sjs []moeSubJob, row []uint32, wt []float32, useScratch bool) (int, []uint32) {
	ps := m.ps
	ps.redGen++
	gen := ps.redGen
	if gen == 0 {
		clear(ps.redMark)
		ps.redGen, gen = 1, 1
	}
	uCount := 0
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		for i := 0; i < sj.sc; i++ {
			tok := m.flatIdx[bStart+i]
			if ps.redMark[tok] != gen {
				ps.redMark[tok], ps.redSlot[tok] = gen, int32(uCount)
				ps.redTokOff[uCount*2], ps.redUCnt[uCount] = tok, 1
				uCount++
			} else {
				ps.redUCnt[ps.redSlot[tok]]++
			}
		}
	}
	acc := int32(0)
	for u := 0; u < uCount; u++ {
		cnt := ps.redUCnt[u]
		ps.redUCur[u] = acc
		ps.redTokOff[u*2+1] = (uint32(acc) << 5) | uint32(cnt)
		acc += cnt
	}
	tokOff := ps.redTokOff[:uCount*2]
	if !useScratch {
		tokOff = make([]uint32, uCount*2)
		copy(tokOff, ps.redTokOff[:uCount*2])
	}
	for _, sj := range sjs {
		bStart := sj.item.off + sj.subOff
		for i := 0; i < sj.sc; i++ {
			tok := m.flatIdx[bStart+i]
			u := ps.redSlot[tok]
			pos := ps.redUCur[u]
			ps.redUCur[u] = pos + 1
			row[pos], wt[pos] = uint32(sj.outOff+i), m.flatWt[bStart+i]
		}
	}
	return uCount, tokOff
}

func (m *prefillMoERun) buildReduceTable(sjs []moeSubJob, totTok int, writeQ16, useScratch bool) moePreparedReduce {
	var tRedCPU time.Time
	if m.e.GPUProf != nil {
		tRedCPU = time.Now()
	}
	var row []uint32
	var wt []float32
	if useScratch && totTok <= cap(m.ps.redRow) {
		row, wt = m.ps.redRow[:totTok], m.ps.redWt[:totTok]
	} else {
		row, wt = make([]uint32, totTok), make([]float32, totTok)
	}
	var uCount int
	var tokOff []uint32
	switch {
	case m.a.T >= 2048 && len(sjs) >= 12:
		uCount, tokOff = m.buildReduceParallel(sjs, row, wt, writeQ16, useScratch)
	case writeQ16:
		uCount, tokOff = m.buildReduceQ16(sjs, row, wt, useScratch)
	default:
		uCount, tokOff = m.buildReduceSparse(sjs, row, wt, useScratch)
	}
	if m.e.GPUProf != nil {
		m.e.GPUProf.RecordCPU("Prefill/MoE", "WaveRedTableCPU", float64(time.Since(tRedCPU).Microseconds()))
	}
	return moePreparedReduce{totTok: totTok, uCount: uCount, tokOff: tokOff, row: row, wt: wt, writeQ16: writeQ16}
}

func makeMoEComputeOp(gType, dType gguf.TensorType, sjs []moeSubJob) moePreparedOp {
	c := moePreparedCompute{
		gType: gType, dType: dType, jobs: make([]isa.MoEGroupJob, len(sjs)),
		guM256Tiles: make([]uint32, 0, len(sjs)*4), guM128Tiles: make([]uint32, 0, len(sjs)*4),
		guTailTiles: make([]uint32, 0, len(sjs)*2), tiles: make([]uint32, 0, len(sjs)*8), tailTiles: make([]uint32, 0, len(sjs)*2),
	}
	for i, sj := range sjs {
		c.jobs[i] = isa.MoEGroupJob{
			BDAGate: sj.item.bdaG, BDAUp: sj.item.bdaU, BDADown: sj.item.bdaD,
			TokOff: uint32(sj.item.off + sj.subOff), TokCnt: uint32(sj.sc), OutOff: uint32(sj.outOff),
		}
		gm := 0
		for sj.sc-gm > 192 {
			c.guM256Tiles = append(c.guM256Tiles, uint32(i), uint32(gm))
			c.nGuM256Tiles++
			gm += 256
		}
		for ; gm < sj.sc; gm += 128 {
			if sj.sc-gm <= 64 {
				c.guTailTiles = append(c.guTailTiles, uint32(i), uint32(gm))
				c.nGuTailTiles++
			} else {
				c.guM128Tiles = append(c.guM128Tiles, uint32(i), uint32(gm))
				c.nGuM128Tiles++
			}
		}
		for mm := 0; mm < sj.sc; mm += 128 {
			if sj.sc-mm <= 64 {
				c.tailTiles = append(c.tailTiles, uint32(i), uint32(mm))
				c.nTailTiles++
			} else {
				c.tiles = append(c.tiles, uint32(i), uint32(mm))
				c.nTiles++
			}
		}
	}
	return moePreparedOp{comp: c}
}

func (m *prefillMoERun) appendAccumItem(ops *[]moePreparedOp, grpSJs *[]moeSubJob, curG, curD *gguf.TensorType, it moeExecItem) {
	for sub := 0; sub < it.cnt; sub += m.subBatchMaxTok {
		sc := min(it.cnt-sub, m.subBatchMaxTok)
		if m.layerOutBase+sc > m.subBatchMaxTok {
			if len(*grpSJs) > 0 {
				*ops = append(*ops, makeMoEComputeOp(*curG, *curD, *grpSJs))
				*grpSJs = (*grpSJs)[:0]
			}
			if len(m.layerAccSJs) > 0 {
				*ops = append(*ops, moePreparedOp{isReduce: true, red: m.buildReduceTable(m.layerAccSJs, m.layerOutBase, false, false)})
				m.layerAccSJs, m.layerOutBase = m.layerAccSJs[:0], 0
			}
		}
		if len(*grpSJs) > 0 && (it.gType != *curG || it.dType != *curD) {
			*ops = append(*ops, makeMoEComputeOp(*curG, *curD, *grpSJs))
			*grpSJs = (*grpSJs)[:0]
			*curG, *curD = it.gType, it.dType
		}
		sj := moeSubJob{item: it, subOff: sub, sc: sc, outOff: m.layerOutBase}
		*grpSJs = append(*grpSJs, sj)
		m.layerAccSJs = append(m.layerAccSJs, sj)
		m.layerOutBase += sc
	}
}

func (m *prefillMoERun) buildAccumBatch(items []moeExecItem, flushAtEnd, writeQ16AtEnd bool) []moePreparedOp {
	var ops []moePreparedOp
	if len(items) > 0 {
		var grpSJs []moeSubJob
		curG, curD := items[0].gType, items[0].dType
		for _, it := range items {
			m.appendAccumItem(&ops, &grpSJs, &curG, &curD, it)
		}
		if len(grpSJs) > 0 {
			ops = append(ops, makeMoEComputeOp(curG, curD, grpSJs))
		}
	}
	if flushAtEnd && (len(m.layerAccSJs) > 0 || writeQ16AtEnd) {
		ops = append(ops, moePreparedOp{isReduce: true, red: m.buildReduceTable(m.layerAccSJs, m.layerOutBase, writeQ16AtEnd, true)})
		m.layerAccSJs, m.layerOutBase = m.layerAccSJs[:0], 0
	}
	return ops
}

func (m *prefillMoERun) recordComputeOp(cb *hsa.PM4Recorder, g moePreparedCompute, jobBase, tileBase *int) {
	e := m.e
	ps := m.ps
	ws := ps.ws
	cfg := &e.Cfg
	jStart := *jobBase
	copy(m.jobsReBAR[jStart:jStart+len(g.jobs)], g.jobs)
	*jobBase += len(g.jobs)
	pushTiles := func(src []uint32, n int) uint64 {
		start := *tileBase
		if n > 0 {
			copy(ws.HMoETilesU32[start*2:(start+n)*2], src)
			*tileBase += n
		}
		return ws.MoETilesBuf.Addr + uint64(start)*8
	}
	gu256BDA := pushTiles(g.guM256Tiles, g.nGuM256Tiles)
	gu128BDA := pushTiles(g.guM128Tiles, g.nGuM128Tiles)
	guTailBDA := pushTiles(g.guTailTiles, g.nGuTailTiles)
	tilesBDA, tailTilesBDA := gu128BDA, guTailBDA
	if g.nGuM256Tiles > 0 {
		tilesBDA = pushTiles(g.tiles, g.nTiles)
		tailTilesBDA = pushTiles(g.tailTiles, g.nTailTiles)
	}
	jobsBDA := ws.MoEJobsBuf.Addr + uint64(jStart)*48
	gL1, gL2 := e.lutFor(g.gType)
	dL1, _ := e.lutFor(g.dType)
	dispatchGU := func(p *hsa.Kernel, tileBDA uint64, nTiles int, nDiv uint32) {
		if nTiles == 0 {
			return
		}
		pc := isa.GroupedFusedMoEV2PushConst{
			JobsAddr: jobsBDA, TileMapAddr: tileBDA, XS8Addr: m.xS8BDA, XScAddr: m.xS8ScBDA,
			BucketIdx: ws.MoEBucketIdx.Addr, OutAddr: m.hidS8BDA, OutScAddr: m.hidScBDA,
			LUTAddr: gL1, LUT2Addr: gL2, N: uint32(cfg.ExpertFFNDim), K: uint32(cfg.D), TotalMTiles: uint32(nTiles),
		}
		_ = e.hsaCtx.RecordDispatch(cb, p, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(cfg.ExpertFFNDim)/nDiv, uint32(nTiles), 1))
	}
	p256, p128, pT := ps.pFusedMoEGu32M256[g.gType], ps.pFusedMoEGu32[g.gType], ps.pFusedMoEGu32Tail[g.gType]
	if g.dType == gguf.TypeQ2_0 {
		p256, p128, pT = ps.pFusedMoEGu64M256[g.gType], ps.pFusedMoEGu64[g.gType], ps.pFusedMoEGu64Tail[g.gType]
	}
	dispatchGU(p256, gu256BDA, g.nGuM256Tiles, 64)
	dispatchGU(p128, gu128BDA, g.nGuM128Tiles, 64)
	dispatchGU(pT, guTailBDA, g.nGuTailTiles, 128)
	e.hsaCtx.RecordBarrierCompute(cb)
	if g.nTiles > 0 {
		pcDn := isa.GroupedFusedMoEV2PushConst{JobsAddr: jobsBDA, TileMapAddr: tilesBDA, XS8Addr: m.hidS8BDA, XScAddr: m.hidScBDA, OutAddr: m.moeOutF16BDA, LUTAddr: dL1, N: uint32(cfg.D), K: uint32(cfg.ExpertFFNDim), TotalMTiles: uint32(g.nTiles)}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pFusedMoEDn[g.dType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/128), uint32(g.nTiles), 1))
	}
	if g.nTailTiles > 0 {
		pcDnT := isa.GroupedFusedMoEV2PushConst{JobsAddr: jobsBDA, TileMapAddr: tailTilesBDA, XS8Addr: m.hidS8BDA, XScAddr: m.hidScBDA, OutAddr: m.moeOutF16BDA, LUTAddr: dL1, N: uint32(cfg.D), K: uint32(cfg.ExpertFFNDim), TotalMTiles: uint32(g.nTailTiles)}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pFusedMoEDnTail[g.dType], unsafe.Pointer(&pcDnT), uint64(uint32(unsafe.Sizeof(pcDnT))), hsa.D3(uint32(cfg.D)/isa.MoEDownTailNTile(g.dType), uint32(g.nTailTiles), 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (m *prefillMoERun) recordReduceOp(cb *hsa.PM4Recorder, r moePreparedReduce, redTokBase, redEntBase *int) {
	if r.uCount == 0 {
		return
	}
	ps := m.ps
	ws := ps.ws
	copy(ws.HMoERedTokOff[*redTokBase*2:(*redTokBase+r.uCount)*2], r.tokOff)
	if r.totTok > 0 {
		copy(ws.HMoERedRow[*redEntBase:*redEntBase+r.totTok], r.row)
		copy(ws.HMoERedWt[*redEntBase:*redEntBase+r.totTok], r.wt)
	}
	if r.writeQ16 && m.a.fusedHC != nil && r.uCount == m.a.T && ps.pWaveReduceHC != nil {
		m.recordWaveReduceHC(cb, r, *redTokBase, *redEntBase)
	} else {
		m.recordWaveReduceQ16(cb, r, *redTokBase, *redEntBase)
	}
	*redTokBase += r.uCount
	*redEntBase += r.totTok
}

func (m *prefillMoERun) recordWaveReduceHC(cb *hsa.PM4Recorder, r moePreparedReduce, redTokBase, redEntBase int) {
	e := m.e
	ps := m.ps
	ws := ps.ws
	fhc := m.a.fusedHC
	flHC := uint32(2 | 64)
	if fhc.useQ16In {
		flHC |= 4
	}
	if fhc.useQ16Out {
		flHC |= 8
	}
	if fhc.espAddr != 0 {
		flHC |= 32
		if fhc.espAdd {
			flHC |= 128
		}
	}
	if m.a.shExpIsF16 {
		flHC |= 512
	}
	pcHC := isa.MoEWaveReduceHCWriteNormPushConst{
		SrcAddr: m.moeOutF16BDA, DstAddr: ws.PrevOut.Addr,
		TokOffAddr: ws.MoERedTokOff.Addr + uint64(redTokBase)*8, RowAddr: ws.MoERedRow.Addr + uint64(redEntBase)*4, WtAddr: ws.MoERedWt.Addr + uint64(redEntBase)*4,
		RFullAddr: ws.RFull.Addr, RQ16Addr: ws.RQ16BDA, RQ16ScaleAddr: ws.RQ16ScaleBDA, PrevInjAddr: ws.PrevInj.Addr,
		NormWAddr: fhc.normBDA, XNOutAddr: ws.Buf10K.Addr, ESPDirAddr: fhc.espAddr, ESPScale: fhc.espSc,
		UCount: uint32(r.uCount), Flags: flHC,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pWaveReduceHC, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(uint32(r.uCount), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	m.hcFusedDone = true
}

func (m *prefillMoERun) recordWaveReduceQ16(cb *hsa.PM4Recorder, r moePreparedReduce, redTokBase, redEntBase int) {
	e := m.e
	ps := m.ps
	ws := ps.ws
	cfg := &e.Cfg
	var fl uint32
	if r.writeQ16 {
		fl = 1
	}
	if m.a.shExpIsF16 {
		fl |= 2
	}
	pcRed := isa.MoEWaveReduceQ16PushConst{
		SrcAddr: m.moeOutF16BDA, DstAddr: ws.PrevOut.Addr,
		TokOffAddr: ws.MoERedTokOff.Addr + uint64(redTokBase)*8, RowAddr: ws.MoERedRow.Addr + uint64(redEntBase)*4, WtAddr: ws.MoERedWt.Addr + uint64(redEntBase)*4,
		DmQ16Addr: ws.DmQ16.Addr, DmQ16ScAddr: ws.DmQ16Scale.Addr, UCount: uint32(r.uCount), Cols: uint32(cfg.D), Flags: fl,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pWaveReduce, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), hsa.D3(uint32((cfg.D+1279)/1280), uint32(r.uCount), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (m *prefillMoERun) recordPreparedOps(cb *hsa.PM4Recorder, ops []moePreparedOp, halfBuf int) {
	redTokBase, redEntBase, jobBase, tileBase := 0, 0, 0, 0
	if halfBuf == 1 {
		jobBase, tileBase = prefill.MoEGroupMaxJobs/2, prefill.MoEGroupMaxTiles/2
	}
	for _, op := range ops {
		if !op.isReduce {
			m.recordComputeOp(cb, op.comp, &jobBase, &tileBase)
		} else {
			m.recordReduceOp(cb, op.red, &redTokBase, &redEntBase)
		}
	}
}

func (m *prefillMoERun) buildOffOps(start int, slots []prefill.RingSlotInfo, isLastBatch bool) []moePreparedOp {
	items := make([]moeExecItem, len(slots))
	for i, sl := range slots {
		oe := m.offEntries[start+i]
		items[i] = moeExecItem{bdaG: sl.BDAGate, bdaU: sl.BDAUp, bdaD: sl.BDADown, gType: oe.gType, dType: oe.dType, off: oe.off, cnt: oe.cnt}
	}
	return m.buildAccumBatch(items, isLastBatch, isLastBatch && m.a.compressDmQ16)
}

func (m *prefillMoERun) waitFirstStream() {
	if m.firstStreamDone == nil {
		return
	}
	<-m.firstStreamDone
	m.firstStreamDone = nil
	if m.e.GPUProf != nil && m.firstStreamUS > 0 {
		lbl := m.firstStreamLabel
		if lbl == "" {
			lbl = "ReBAR_Stream16t"
		}
		m.e.GPUProf.RecordCPU("Prefill/MoE", lbl, m.firstStreamUS)
	}
	m.firstStreamUS, m.firstStreamLabel = 0, ""
}

func (m *prefillMoERun) streamOffBatch(srcs []prefill.ExpertSource, slotStart, threads int) ([]prefill.RingSlotInfo, string, float64) {
	var tStr time.Time
	if m.e.GPUProf != nil {
		tStr = time.Now()
	}
	var slots []prefill.RingSlotInfo
	var usedSDMA bool
	if usePrefillSDMA(m.a.T) {
		slots, usedSDMA = m.ps.ring.StreamBatchSDMA(srcs, slotStart, threads)
	} else {
		slots = m.ps.ring.StreamBatchParallel(srcs, slotStart, threads)
	}
	lbl := "ReBAR_Stream16t"
	if usedSDMA {
		lbl = "ReBAR_StreamSDMA2"
	}
	var dtUS float64
	if m.e.GPUProf != nil {
		dtUS = float64(time.Since(tStr).Microseconds())
	}
	return slots, lbl, dtUS
}

func (m *prefillMoERun) launchFirstOffStream(firstCnt int) {
	m.firstRingSlots = m.ps.ring.PredictBatchSlots(m.offSrcs[:firstCnt], m.remStartHalf*m.halfRing)
	m.firstStreamDone = make(chan struct{})
	go func(srcs []prefill.ExpertSource, slotStart int) {
		_, lbl, dtUS := m.streamOffBatch(srcs, slotStart, 12)
		m.firstStreamLabel, m.firstStreamUS = lbl, dtUS
		close(m.firstStreamDone)
	}(m.offSrcs[:firstCnt], m.remStartHalf*m.halfRing)
	m.firstOffOps = m.buildOffOps(0, m.firstRingSlots, firstCnt >= len(m.offSrcs))
}

func (m *prefillMoERun) runVRAMCB(hasOff bool) (uint64, bool, error) {
	e := m.e
	vItems := make([]moeExecItem, len(m.vramJobs))
	for i, j := range m.vramJobs {
		vItems[i] = moeExecItem{bdaG: j.bdaG, bdaU: j.bdaU, bdaD: j.bdaD, gType: j.gType, dType: j.dType, off: j.off, cnt: j.cnt}
	}
	deferRed := hasOff && m.ps.ring != nil
	vOps := m.buildAccumBatch(vItems, !deferRed, !hasOff && m.a.compressDmQ16)
	hasInternalVRed := slices.ContainsFunc(vOps, func(op moePreparedOp) bool { return op.isReduce })
	e.hsaCtx.BeginCmd(e.cbB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbB, "Prefill/MoE_VRAM", m.a.l)
	}
	m.recordPreparedOps(e.cbB, vOps, 0)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbB)
	}
	if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
		return 0, false, err
	}
	e.semSeq++
	sigVal := e.semSeq
	var waitS *hsa.Timeline
	if m.a.shExpWaitSem != 0 {
		waitS = e.semGPU
	}
	if err := e.hsaCtx.SubmitTimeline(0, e.cbB, waitS, m.a.shExpWaitSem, e.semGPU, sigVal); err != nil {
		return 0, false, err
	}
	if deferRed {
		m.launchFirstOffStream(min(len(m.offSrcs), m.halfRing))
	}
	if !deferRed && !hasOff {
		return sigVal, true, nil
	}
	if !deferRed || hasInternalVRed {
		if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
			return 0, false, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
		m.cb1Sig = 0
		return 0, false, nil
	}
	m.cb1Sig = sigVal
	return 0, false, nil
}

func (m *prefillMoERun) recordAndSubmitOffCB(curOps []moePreparedOp, curHalf int, cb1BusySig uint64) (uint64, error) {
	e := m.e
	cb, halfBuf := e.cbB, 0
	if curHalf == 1 || cb1BusySig > 0 {
		cb, halfBuf = m.ps.cbMoE, 1
	}
	e.hsaCtx.BeginCmd(cb)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(cb, "Prefill/MoE_OffVRAM", m.a.l)
	}
	m.recordPreparedOps(cb, curOps, halfBuf)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(cb)
	}
	if err := e.hsaCtx.EndCmd(cb); err != nil {
		return 0, err
	}
	m.waitFirstStream()
	var waitS *hsa.Timeline
	if cb1BusySig != 0 {
		waitS = e.semGPU
	}
	e.semSeq++
	sigVal := e.semSeq
	return sigVal, e.hsaCtx.SubmitTimeline(0, cb, waitS, cb1BusySig, e.semGPU, sigVal)
}

func (m *prefillMoERun) runOffVRAMLoop() (uint64, uint64, error) {
	e := m.e
	if m.ps.ring == nil {
		return 0, 0, fmt.Errorf("off-VRAM experts present (%d) but ReBARExpertRing is nil", len(m.offSrcs))
	}
	curStart, curSlots, curOps, curHalf := 0, m.firstRingSlots, m.firstOffOps, m.remStartHalf
	if len(curSlots) == 0 {
		firstCnt := min(len(m.offSrcs), m.halfRing)
		curSlots, _, _ = m.streamOffBatch(m.offSrcs[:firstCnt], curHalf*m.halfRing, 16)
		curOps = m.buildOffOps(0, curSlots, firstCnt >= len(m.offSrcs))
	}
	cb1BusySig := m.cb1Sig
	for curStart < len(m.offSrcs) {
		nextStart := curStart + len(curSlots)
		isLastBatch := nextStart >= len(m.offSrcs)
		waitV := cb1BusySig
		cb1BusySig = 0
		sigVal, err := m.recordAndSubmitOffCB(curOps, curHalf, waitV)
		if err != nil {
			return 0, 0, err
		}
		if isLastBatch {
			m.lastRingHalf = curHalf
			return sigVal, waitV, nil
		}
		if waitV > 0 {
			if err := e.hsaCtx.WaitTimeline(e.semGPU, waitV, math.MaxUint64); err != nil {
				return 0, 0, err
			}
		}
		nextHalf := 1 - curHalf
		nextCnt := min(len(m.offSrcs)-nextStart, m.halfRing)
		nextSlots, lbl, dtUS := m.streamOffBatch(m.offSrcs[nextStart:nextStart+nextCnt], nextHalf*m.halfRing, 16)
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Prefill/MoE", lbl, dtUS)
		}
		nextOps := m.buildOffOps(nextStart, nextSlots, nextStart+nextCnt >= len(m.offSrcs))
		if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
			return 0, 0, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
		curStart, curSlots, curOps, curHalf = nextStart, nextSlots, nextOps, nextHalf
	}
	return 0, 0, nil
}

func (e *Engine) runPrefillMoELayer(ps *prefillState, a prefillMoEArgs) (uint64, uint64, int, bool, error) {
	m := &prefillMoERun{e: e, ps: ps, a: a, prof: e.ProfilePrefill}
	if m.prof != nil || e.GPUProf != nil {
		m.t0 = time.Now()
	}
	m.histogramAndScatter()
	var vramBuf [512]moeVRAMJob
	var offBuf [512]moeOffEntry
	m.classifyExperts(&vramBuf, &offBuf)
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Prefill/MoE", "Router+BucketCPU", float64(time.Since(m.t0).Microseconds()))
	}
	if m.prof != nil {
		m.prof.RouterMS += float64(time.Since(m.t0).Microseconds()) / 1000.0
		m.t0 = time.Now()
	}
	m.initMoEScratch()
	defer m.waitFirstStream()

	hasOff := len(m.offSrcs) > 0
	if len(m.vramJobs) > 0 {
		sig, done, err := m.runVRAMCB(hasOff)
		if err != nil {
			return 0, 0, m.lastRingHalf, false, err
		}
		if done {
			if m.prof != nil {
				m.prof.MoEMS += float64(time.Since(m.t0).Microseconds()) / 1000.0
			}
			return sig, sig, m.lastRingHalf, m.hcFusedDone, nil
		}
	}
	var finalSig, preHalfFreeSig uint64
	if hasOff {
		var err error
		if finalSig, preHalfFreeSig, err = m.runOffVRAMLoop(); err != nil {
			return 0, 0, m.lastRingHalf, false, err
		}
	} else if len(m.vramJobs) == 0 && a.compressDmQ16 {
		e.hsaCtx.BeginCmd(e.cbB)
		pcQ16 := isa.Q16PushConst{F32Addr: ps.ws.PrevOut.Addr, Q16Addr: ps.ws.DmQ16.Addr, ScaleAddr: ps.ws.DmQ16Scale.Addr, Rows: uint32(a.T), Cols: uint32(e.Cfg.D)}
		_ = e.hsaCtx.RecordDispatch(e.cbB, ps.pCompressQ16, unsafe.Pointer(&pcQ16), uint64(uint32(unsafe.Sizeof(pcQ16))), hsa.D3(uint32(e.Cfg.D/32), uint32(a.T), 1))
		if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
			return 0, 0, m.lastRingHalf, false, err
		}
		e.semSeq++
		finalSig = e.semSeq
		if err := e.hsaCtx.SubmitTimeline(0, e.cbB, nil, 0, e.semGPU, finalSig); err != nil {
			return 0, 0, m.lastRingHalf, false, err
		}
	}
	if m.prof != nil {
		m.prof.MoEMS += float64(time.Since(m.t0).Microseconds()) / 1000.0
	}
	return finalSig, preHalfFreeSig, m.lastRingHalf, m.hcFusedDone, nil
}
