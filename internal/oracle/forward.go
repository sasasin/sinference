package oracle

import (
	"fmt"
	"math"
	"sort"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

// State holds all recurrent / KV / Conv / PLE / Indexer state for a sequence on the CPU Oracle.
type State struct {
	Pos    int
	Tokens []int32

	// PLE Layer 1 dilated conv history: last 9 normalized vectors [9][10240]
	pleConvHist [9][]float32

	// GDN per-layer state (indexed by layer 0..47, nil for QSA layers)
	gdnConvHist [][3][]float32 // [3][10240]
	gdnS        [][]float32    // [48 * 128 * 128] per GDN layer

	// QSA per-layer state (indexed by layer 0..47, nil for GDN layers)
	qsaK      [][][]float32 // [layer][pos][2 * 256]
	qsaV      [][][]float32 // [layer][pos][2 * 256]
	idxKRaw   [][][]float32 // [layer][pos][128]
	idxPooled [][][]float32 // [layer][block][128]
	idxDead   [][]float32   // [layer][128]
}

func NewState(cfg Config) *State {
	st := &State{
		gdnConvHist: make([][3][]float32, cfg.BlockCount),
		gdnS:        make([][]float32, cfg.BlockCount),
		qsaK:        make([][][]float32, cfg.BlockCount),
		qsaV:        make([][][]float32, cfg.BlockCount),
		idxKRaw:     make([][][]float32, cfg.BlockCount),
		idxPooled:   make([][][]float32, cfg.BlockCount),
		idxDead:     make([][]float32, cfg.BlockCount),
	}
	for i := range 9 {
		st.pleConvHist[i] = make([]float32, cfg.HCD)
	}
	for l := 0; l < cfg.BlockCount; l++ {
		if l%cfg.FullAttnIntv == cfg.FullAttnIntv-1 {
			st.idxDead[l] = make([]float32, cfg.IdxKeyDim)
		} else {
			for k := range 3 {
				st.gdnConvHist[l][k] = make([]float32, cfg.HCD)
			}
			st.gdnS[l] = make([]float32, cfg.SSMTimeRank*cfg.SSMStateSize*cfg.SSMStateSize)
		}
	}
	return st
}

func sigmoidF32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func siluF32(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

func softplusF32(x float32) float32 {
	if x > 20.0 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func rmsNorm(dst, src, weight []float32, eps float64) {
	var sumSq float64
	for _, v := range src {
		fv := float64(v)
		sumSq += fv * fv
	}
	rs := float32(1.0 / math.Sqrt(sumSq/float64(len(src))+eps))
	for i, v := range src {
		dst[i] = v * weight[i] * rs
	}
}

func groupedRMSNorm(dst, src, weight []float32, groups, groupDim int, eps float64) {
	for g := range groups {
		off := g * groupDim
		rmsNorm(dst[off:off+groupDim], src[off:off+groupDim], weight[off:off+groupDim], eps)
	}
}

// applyPartialNEOXRoPE applies partial RoPE (first ropeDim dims, split pairs i and i+ropeDim/2) in-place.
func applyPartialNEOXRoPE(vec []float32, pos int, ropeDim int, freqBase float64) {
	half := ropeDim / 2
	p := float64(pos)
	for i := range half {
		freq := math.Pow(freqBase, -2.0*float64(i)/float64(ropeDim))
		theta := p * freq
		c := float32(math.Cos(theta))
		s := float32(math.Sin(theta))
		x0 := vec[i]
		x1 := vec[i+half]
		vec[i] = x0*c - x1*s
		vec[i+half] = x0*s + x1*c
	}
}

// PLEHashRows computes the 16 Shard-3 row indices for token at index pos in tokens.
func (m *Model) PLEHashRows(tokens []int32, pos int) [16]uint64 {
	eos := m.Cfg.PLEEOSTokenID
	t0 := tokens[pos]
	prev1 := int32(-1)
	prev2 := int32(-1)
	if pos >= 1 {
		prev1 = tokens[pos-1]
	}
	if pos >= 2 {
		prev2 = tokens[pos-2]
	}

	// Trap 1: EOS forward-propagation on preceding positions only (not on t0 itself)
	var ctx0, ctx1, ctx2 uint64
	ctx0 = uint64(int64(t0))
	if prev1 < 0 || prev1 == eos {
		ctx1 = uint64(int64(eos))
		ctx2 = uint64(int64(eos))
	} else {
		ctx1 = uint64(int64(prev1))
		if prev2 < 0 || prev2 == eos {
			ctx2 = uint64(int64(eos))
		} else {
			ctx2 = uint64(int64(prev2))
		}
	}

	// Trap 2: uint64 XOR with layer_multipliers and non-uniform prime moduli
	m0, m1, m2 := m.Cfg.PLEMultipliers[0], m.Cfg.PLEMultipliers[1], m.Cfg.PLEMultipliers[2]
	mixed2 := (ctx0 * m0) ^ (ctx1 * m1)
	mixed3 := mixed2 ^ (ctx2 * m2)

	var rows [16]uint64
	for h := range 8 {
		rows[h] = m.Cfg.PLEHeadOffsets[h] + (mixed2 % m.Cfg.PLEHeadSizes[h])
	}
	for h := 8; h < 16; h++ {
		rows[h] = m.Cfg.PLEHeadOffsets[h] + (mixed3 % m.Cfg.PLEHeadSizes[h])
	}
	return rows
}

func (m *Model) loadPLEEmbedding(tokens []int32, pos int, out []float32) error {
	rows := m.PLEHashRows(tokens, pos)
	rowBytes := m.pleRowBytes
	var rawBuf [320]byte
	raw := rawBuf[:rowBytes]
	baseOff := m.pleTableInfo.FileOffset
	for h := range 16 {
		off := int64(baseOff + rows[h]*rowBytes)
		if _, err := m.pleFile.ReadAt(raw, off); err != nil {
			return fmt.Errorf("read PLE head %d row %d: %w", h, rows[h], err)
		}
		if err := quant.DequantizeRow(m.pleTableInfo.Type, raw, out[h*160:(h+1)*160]); err != nil {
			return err
		}
	}
	return nil
}

type forwardCtx struct {
	m       *Model
	st      *State
	pos     int
	espOn   bool
	R       []float32
	xn      []float32
	lo      []float32
	up      []float32
	x       []float32
	prevOut []float32
	prevInj [4]float32
	hasPrev bool

	qkv      []float32
	qkvConv  []float32
	zBuf     []float32
	alphaBuf []float32
	betaBuf  []float32
	gdnOut   []float32

	qFull   []float32
	kCur    []float32
	vCur    []float32
	qsaOut  []float32
	idxQ    []float32
	idxKRaw []float32

	routerLogits []float32
	expGate      []float32
	expUp        []float32
	expDown      []float32
	shGate       []float32
	shUp         []float32
	shDown       []float32
}

func newForwardCtx(m *Model, st *State, pos int, espOn bool, emb []float32) *forwardCtx {
	cfg := &m.Cfg
	R := make([]float32, cfg.HCD)
	for c := 0; c < cfg.HC; c++ {
		copy(R[c*cfg.D:(c+1)*cfg.D], emb)
	}
	return &forwardCtx{
		m:            m,
		st:           st,
		pos:          pos,
		espOn:        espOn,
		R:            R,
		xn:           make([]float32, cfg.HCD),
		lo:           make([]float32, cfg.HCLR),
		up:           make([]float32, cfg.HCD),
		x:            make([]float32, cfg.D),
		prevOut:      make([]float32, cfg.D),
		qkv:          make([]float32, cfg.HCD),
		qkvConv:      make([]float32, cfg.HCD),
		zBuf:         make([]float32, cfg.SSMInnerSize),
		alphaBuf:     make([]float32, cfg.SSMTimeRank),
		betaBuf:      make([]float32, cfg.SSMTimeRank),
		gdnOut:       make([]float32, cfg.SSMInnerSize),
		qFull:        make([]float32, cfg.NHead*cfg.HeadDim*2),
		kCur:         make([]float32, cfg.NHeadKV*cfg.HeadDim),
		vCur:         make([]float32, cfg.NHeadKV*cfg.HeadDim),
		qsaOut:       make([]float32, cfg.NHead*cfg.HeadDim),
		idxQ:         make([]float32, cfg.IdxHeads*cfg.IdxKeyDim),
		idxKRaw:      make([]float32, cfg.IdxKeyDim),
		routerLogits: make([]float32, cfg.ExpertCount),
		expGate:      make([]float32, cfg.ExpertFFNDim),
		expUp:        make([]float32, cfg.ExpertFFNDim),
		expDown:      make([]float32, cfg.D),
		shGate:       make([]float32, cfg.SharedFFNDim),
		shUp:         make([]float32, cfg.SharedFFNDim),
		shDown:       make([]float32, cfg.D),
	}
}

func (fc *forwardCtx) flushResidual(espLayer int) {
	if !fc.hasPrev {
		return
	}
	cfg := &fc.m.Cfg
	for c := 0; c < cfg.HC; c++ {
		sc := 2.0 * sigmoidF32(fc.prevInj[c]/4.0)
		off := c * cfg.D
		for d := 0; d < cfg.D; d++ {
			fc.R[off+d] += fc.prevOut[d] * sc
		}
	}
	fc.hasPrev = false
	if !fc.espOn || !fc.m.ESP.Enabled || espLayer < 0 || espLayer >= cfg.BlockCount || !fc.m.ESP.Steered[espLayer] {
		return
	}
	v := fc.m.ESP.UnitDirs[espLayer]
	s := fc.m.ESP.Scales[espLayer]
	for c := 0; c < cfg.HC; c++ {
		off := c * cfg.D
		var dot float64
		for d := 0; d < cfg.D; d++ {
			dot += float64(fc.R[off+d]) * float64(v[d])
		}
		coeff := s * float32(dot)
		for d := 0; d < cfg.D; d++ {
			fc.R[off+d] -= coeff * v[d]
		}
	}
}

func (fc *forwardCtx) hcRead(normW []float32, downTV, upTV, injTV tensorView, withInj bool, espLayer int) {
	cfg := &fc.m.Cfg
	fc.flushResidual(espLayer)
	groupedRMSNorm(fc.xn, fc.R, normW, cfg.HC, cfg.D, cfg.RMSNormEps)
	quant.MatVecF32(downTV.info.Type, downTV.data, cfg.HCLR, cfg.HCD, fc.xn, fc.lo)
	for k := 0; k < cfg.HCLR; k++ {
		fc.lo[k] = siluF32(fc.lo[k] / 4.0)
	}
	if withInj {
		quant.MatVecF32(injTV.info.Type, injTV.data, cfg.HC, cfg.HCD, fc.xn, fc.prevInj[:])
	}
	quant.MatVecF32(upTV.info.Type, upTV.data, cfg.HCD, cfg.HCLR, fc.lo, fc.up)
	for d := 0; d < cfg.D; d++ {
		var acc float32
		for c := 0; c < cfg.HC; c++ {
			idx := c*cfg.D + d
			acc += fc.xn[idx] * sigmoidF32(fc.up[idx])
		}
		fc.x[d] = acc * 0.25
	}
}

func (fc *forwardCtx) runPLE(l int, lw *layerWeights) error {
	cfg := &fc.m.Cfg
	fc.flushResidual(l - 1)
	pleEmb := make([]float32, cfg.D)
	if err := fc.m.loadPLEEmbedding(fc.st.Tokens, fc.pos, pleEmb); err != nil {
		return err
	}
	pleKeyRaw := make([]float32, cfg.HCD)
	pleKey := make([]float32, cfg.HCD)
	pleQuery := make([]float32, cfg.HCD)
	pleVal := make([]float32, cfg.D)
	quant.MatVecF32(lw.pleKey.info.Type, lw.pleKey.data, cfg.HCD, cfg.D, pleEmb, pleKeyRaw)
	quant.MatVecF32(lw.pleValue.info.Type, lw.pleValue.data, cfg.D, cfg.D, pleEmb, pleVal)
	groupedRMSNorm(pleKey, pleKeyRaw, lw.pleNormKey, cfg.HC, cfg.D, cfg.RMSNormEps)
	groupedRMSNorm(pleQuery, fc.R, lw.pleNormQuery, cfg.HC, cfg.D, cfg.RMSNormEps)

	gated := make([]float32, cfg.HCD)
	invSqrtD := 1.0 / math.Sqrt(float64(cfg.D))
	for c := 0; c < cfg.HC; c++ {
		off := c * cfg.D
		var dot float64
		for d := 0; d < cfg.D; d++ {
			dot += float64(pleKey[off+d]) * float64(pleQuery[off+d])
		}
		sc := dot * invSqrtD
		absSc := max(math.Abs(sc), 1e-6)
		signedSqrt := math.Sqrt(absSc)
		if sc < 0 {
			signedSqrt = -signedSqrt
		}
		g := float32(1.0 / (1.0 + math.Exp(-signedSqrt)))
		for d := 0; d < cfg.D; d++ {
			gated[off+d] = pleVal[d] * g
		}
	}

	// Trap 3: normalize gated BEFORE conv1d and history; dilation = 3 (9 rows)
	normed := make([]float32, cfg.HCD)
	groupedRMSNorm(normed, gated, lw.pleNormConv, cfg.HC, cfg.D, cfg.RMSNormEps)
	for ch := 0; ch < cfg.HCD; ch++ {
		wBase := ch * 4
		conv := lw.pleConv1D[wBase+0]*fc.st.pleConvHist[0][ch] +
			lw.pleConv1D[wBase+1]*fc.st.pleConvHist[3][ch] +
			lw.pleConv1D[wBase+2]*fc.st.pleConvHist[6][ch] +
			lw.pleConv1D[wBase+3]*normed[ch]
		fc.R[ch] += gated[ch] + siluF32(conv)
	}
	old0 := fc.st.pleConvHist[0]
	for i := range 8 {
		fc.st.pleConvHist[i] = fc.st.pleConvHist[i+1]
	}
	copy(old0, normed)
	fc.st.pleConvHist[8] = old0
	return nil
}

func (fc *forwardCtx) runGDN(l int, lw *layerWeights) {
	cfg := &fc.m.Cfg
	quant.MatVecF32(lw.attnQKV.info.Type, lw.attnQKV.data, cfg.HCD, cfg.D, fc.x, fc.qkv)
	quant.MatVecF32(lw.attnGate.info.Type, lw.attnGate.data, cfg.SSMInnerSize, cfg.D, fc.x, fc.zBuf)
	quant.MatVecF32(lw.ssmAlpha.info.Type, lw.ssmAlpha.data, cfg.SSMTimeRank, cfg.D, fc.x, fc.alphaBuf)
	quant.MatVecF32(lw.ssmBeta.info.Type, lw.ssmBeta.data, cfg.SSMTimeRank, cfg.D, fc.x, fc.betaBuf)

	hist := &fc.st.gdnConvHist[l]
	for ch := 0; ch < cfg.HCD; ch++ {
		wBase := ch * 4
		v := lw.ssmConv1D[wBase+0]*hist[0][ch] +
			lw.ssmConv1D[wBase+1]*hist[1][ch] +
			lw.ssmConv1D[wBase+2]*hist[2][ch] +
			lw.ssmConv1D[wBase+3]*fc.qkv[ch]
		fc.qkvConv[ch] = siluF32(v)
	}
	old0 := hist[0]
	hist[0], hist[1] = hist[1], hist[2]
	copy(old0, fc.qkv)
	hist[2] = old0

	qPart := fc.qkvConv[0 : cfg.SSMGroupCount*cfg.SSMStateSize]
	kPart := fc.qkvConv[cfg.SSMGroupCount*cfg.SSMStateSize : 2*cfg.SSMGroupCount*cfg.SSMStateSize]
	vPart := fc.qkvConv[2*cfg.SSMGroupCount*cfg.SSMStateSize : cfg.HCD]
	l2NormHeads(qPart, kPart, cfg.SSMGroupCount, cfg.SSMStateSize)
	fc.runGDNRecurrence(l, lw, qPart, kPart, vPart)
	quant.MatVecF32(lw.ssmOut.info.Type, lw.ssmOut.data, cfg.D, cfg.SSMInnerSize, fc.gdnOut, fc.prevOut)
	fc.hasPrev = true
}

func l2NormHeads(qPart, kPart []float32, groups, headDim int) {
	for h := range groups {
		qh := qPart[h*headDim : (h+1)*headDim]
		kh := kPart[h*headDim : (h+1)*headDim]
		var qSq, kSq float64
		for i := range headDim {
			qSq += float64(qh[i]) * float64(qh[i])
			kSq += float64(kh[i]) * float64(kh[i])
		}
		iq := float32(1.0 / math.Sqrt(qSq+1e-6))
		ik := float32(1.0 / math.Sqrt(kSq+1e-6))
		for i := range headDim {
			qh[i] *= iq
			kh[i] *= ik
		}
	}
}

func (fc *forwardCtx) runGDNRecurrence(l int, lw *layerWeights, qPart, kPart, vPart []float32) {
	cfg := &fc.m.Cfg
	S := cfg.SSMStateSize
	invSqrtS := float32(1.0 / math.Sqrt(float64(S)))
	stateAll := fc.st.gdnS[l]
	var kvTmp, deltaTmp, oTmp, oNorm [128]float32
	for vh := 0; vh < cfg.SSMTimeRank; vh++ {
		qhIdx := vh % cfg.SSMGroupCount
		qVec := qPart[qhIdx*S : (qhIdx+1)*S]
		kVec := kPart[qhIdx*S : (qhIdx+1)*S]
		vVec := vPart[vh*S : (vh+1)*S]
		gt := float32(math.Exp(float64(softplusF32(fc.alphaBuf[vh]+lw.ssmDtBias[vh]) * lw.ssmA[vh])))
		bt := sigmoidF32(fc.betaBuf[vh])
		Sh := stateAll[vh*S*S : (vh+1)*S*S]
		clear(kvTmp[:S])
		for ki := range S {
			kv := kVec[ki]
			row := Sh[ki*S : (ki+1)*S]
			for vi := range S {
				kvTmp[vi] += row[vi] * kv
			}
		}
		for vi := range S {
			deltaTmp[vi] = (vVec[vi] - gt*kvTmp[vi]) * bt
			oTmp[vi] = 0
		}
		for ki := range S {
			kv, qv := kVec[ki], qVec[ki]
			row := Sh[ki*S : (ki+1)*S]
			for vi := range S {
				nv := gt*row[vi] + kv*deltaTmp[vi]
				row[vi] = nv
				oTmp[vi] += nv * qv
			}
		}
		for vi := range S {
			oTmp[vi] *= invSqrtS
		}
		rmsNorm(oNorm[:], oTmp[:], lw.ssmNorm, cfg.RMSNormEps)
		zOff := vh * S
		for vi := range S {
			fc.gdnOut[zOff+vi] = oNorm[vi] * sigmoidF32(fc.zBuf[zOff+vi])
		}
	}
}

func (fc *forwardCtx) selectQSATokens(l int, nKV int) []int {
	cfg := &fc.m.Cfg
	if nKV <= cfg.IdxTopK+cfg.CompressRatio-1 {
		selected := make([]int, nKV)
		for t := range nKV {
			selected[t] = t
		}
		return selected
	}
	nBlocks := len(fc.st.idxPooled[l])
	type blkScore struct {
		b int
		s float32
	}
	scores := make([]blkScore, nBlocks)
	for b := range nBlocks {
		scores[b] = blkScore{b: b, s: fc.scoreQSABlock(fc.st.idxPooled[l][b])}
	}
	sort.Slice(scores, func(i, j int) bool {
		if scores[i].s != scores[j].s {
			return scores[i].s > scores[j].s
		}
		return scores[i].b < scores[j].b
	})
	topBlocks := min(cfg.IdxTopK/cfg.CompressRatio, nBlocks)
	chosenBlocks := make([]int, topBlocks)
	for i := range topBlocks {
		chosenBlocks[i] = scores[i].b
	}
	sort.Ints(chosenBlocks)
	var selected []int
	for _, b := range chosenBlocks {
		for j := 0; j < cfg.CompressRatio; j++ {
			selected = append(selected, b*cfg.CompressRatio+j)
		}
	}
	for t := nBlocks * cfg.CompressRatio; t < nKV; t++ {
		selected = append(selected, t)
	}
	return selected
}

func (fc *forwardCtx) scoreQSABlock(pb []float32) float32 {
	cfg := &fc.m.Cfg
	var sc float32
	for ih := 0; ih < cfg.IdxHeads; ih++ {
		iq := fc.idxQ[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
		var dot float32
		for d := 0; d < cfg.IdxKeyDim; d++ {
			dot += iq[d] * pb[d]
		}
		if dot > 0 {
			sc += dot
		}
	}
	return sc
}

func (fc *forwardCtx) poolIndexerKey(l int, lw *layerWeights, nKV int) {
	cfg := &fc.m.Cfg
	if nKV%cfg.CompressRatio != 0 {
		return
	}
	b := nKV/cfg.CompressRatio - 1
	meanK := make([]float32, cfg.IdxKeyDim)
	for j := 0; j < cfg.CompressRatio; j++ {
		src := fc.st.idxKRaw[l][b*cfg.CompressRatio+j]
		for d := 0; d < cfg.IdxKeyDim; d++ {
			meanK[d] += src[d]
		}
	}
	invR := float32(1.0 / float64(cfg.CompressRatio))
	for d := 0; d < cfg.IdxKeyDim; d++ {
		meanK[d] *= invR
	}
	pooled := make([]float32, cfg.IdxKeyDim)
	rmsNorm(pooled, meanK, lw.idxKNorm, cfg.RMSNormEps)
	applyPartialNEOXRoPE(pooled, b*cfg.CompressRatio, cfg.RoPEDim, cfg.RoPEFreqBase)
	fc.st.idxPooled[l] = append(fc.st.idxPooled[l], pooled)
}

func (fc *forwardCtx) runQSA(l int, lw *layerWeights) {
	cfg := &fc.m.Cfg
	quant.MatVecF32(lw.attnQ.info.Type, lw.attnQ.data, cfg.NHead*cfg.HeadDim*2, cfg.D, fc.x, fc.qFull)
	quant.MatVecF32(lw.attnK.info.Type, lw.attnK.data, cfg.NHeadKV*cfg.HeadDim, cfg.D, fc.x, fc.kCur)
	quant.MatVecF32(lw.attnV.info.Type, lw.attnV.data, cfg.NHeadKV*cfg.HeadDim, cfg.D, fc.x, fc.vCur)
	for h := 0; h < cfg.NHead; h++ {
		qh := fc.qFull[h*512 : h*512+cfg.HeadDim]
		rmsNorm(qh, qh, lw.attnQNorm, cfg.RMSNormEps)
		applyPartialNEOXRoPE(qh, fc.pos, cfg.RoPEDim, cfg.RoPEFreqBase)
	}
	kCopy := make([]float32, cfg.NHeadKV*cfg.HeadDim)
	vCopy := make([]float32, cfg.NHeadKV*cfg.HeadDim)
	copy(vCopy, fc.vCur)
	for kh := 0; kh < cfg.NHeadKV; kh++ {
		ks := kCopy[kh*cfg.HeadDim : (kh+1)*cfg.HeadDim]
		rmsNorm(ks, fc.kCur[kh*cfg.HeadDim:(kh+1)*cfg.HeadDim], lw.attnKNorm, cfg.RMSNormEps)
		applyPartialNEOXRoPE(ks, fc.pos, cfg.RoPEDim, cfg.RoPEFreqBase)
	}
	fc.st.qsaK[l] = append(fc.st.qsaK[l], kCopy)
	fc.st.qsaV[l] = append(fc.st.qsaV[l], vCopy)

	quant.MatVecF32(lw.idxQProj.info.Type, lw.idxQProj.data, cfg.IdxHeads*cfg.IdxKeyDim, cfg.D, fc.x, fc.idxQ)
	quant.MatVecF32(lw.idxKProj.info.Type, lw.idxKProj.data, cfg.IdxKeyDim, cfg.D, fc.x, fc.idxKRaw)
	for ih := 0; ih < cfg.IdxHeads; ih++ {
		iq := fc.idxQ[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
		rmsNorm(iq, iq, lw.idxQNorm, cfg.RMSNormEps)
		applyPartialNEOXRoPE(iq, fc.pos, cfg.RoPEDim, cfg.RoPEFreqBase)
	}
	rawCopy := make([]float32, cfg.IdxKeyDim)
	copy(rawCopy, fc.idxKRaw)
	fc.st.idxKRaw[l] = append(fc.st.idxKRaw[l], rawCopy)
	if fc.pos == 0 {
		rmsNorm(fc.st.idxDead[l], rawCopy, lw.idxKNorm, cfg.RMSNormEps)
	}
	fc.poolIndexerKey(l, lw, fc.pos+1)
	selected := fc.selectQSATokens(l, fc.pos+1)
	fc.runGQAAttention(l, selected)
	quant.MatVecF32(lw.attnOutput.info.Type, lw.attnOutput.data, cfg.D, cfg.NHead*cfg.HeadDim, fc.qsaOut, fc.prevOut)
	fc.hasPrev = true
}

func (fc *forwardCtx) runGQAAttention(l int, selected []int) {
	cfg := &fc.m.Cfg
	attnScale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
	probs := make([]float64, len(selected))
	gqaGroup := cfg.NHead / cfg.NHeadKV
	for qh := 0; qh < cfg.NHead; qh++ {
		kvh := qh / gqaGroup
		qVec := fc.qFull[qh*512 : qh*512+cfg.HeadDim]
		gateVec := fc.qFull[qh*512+cfg.HeadDim : qh*512+2*cfg.HeadDim]
		maxLogit := math.Inf(-1)
		for si, t := range selected {
			kVec := fc.st.qsaK[l][t][kvh*cfg.HeadDim : (kvh+1)*cfg.HeadDim]
			var dot float64
			for d := 0; d < cfg.HeadDim; d++ {
				dot += float64(qVec[d]) * float64(kVec[d])
			}
			logit := dot * attnScale
			probs[si] = logit
			maxLogit = max(maxLogit, logit)
		}
		var sumExp float64
		for si := range probs {
			p := math.Exp(probs[si] - maxLogit)
			probs[si] = p
			sumExp += p
		}
		invSum := 1.0 / sumExp
		outSlice := fc.qsaOut[qh*cfg.HeadDim : (qh+1)*cfg.HeadDim]
		for d := 0; d < cfg.HeadDim; d++ {
			var acc float64
			for si, t := range selected {
				acc += (probs[si] * invSum) * float64(fc.st.qsaV[l][t][kvh*cfg.HeadDim+d])
			}
			g := 1.0 / (1.0 + math.Exp(-float64(gateVec[d])))
			outSlice[d] = float32(acc * g)
		}
	}
}

func (fc *forwardCtx) runMoE(lw *layerWeights) {
	cfg := &fc.m.Cfg
	fc.hcRead(lw.hcFFNNorm, lw.hcFFNDown, lw.hcFFNUp, lw.hcFFNInject, true, -1)
	quant.MatVecF32(lw.ffnGateInp.info.Type, lw.ffnGateInp.data, cfg.ExpertCount, cfg.D, fc.x, fc.routerLogits)
	maxR := fc.routerLogits[0]
	for i := 1; i < cfg.ExpertCount; i++ {
		maxR = max(maxR, fc.routerLogits[i])
	}
	type expCand struct {
		id int
		p  float64
	}
	cands := make([]expCand, cfg.ExpertCount)
	var sumExpR float64
	for i := 0; i < cfg.ExpertCount; i++ {
		e := math.Exp(float64(fc.routerLogits[i] - maxR))
		cands[i] = expCand{id: i, p: e}
		sumExpR += e
	}
	for i := range cands {
		cands[i].p /= sumExpR
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].p != cands[j].p {
			return cands[i].p > cands[j].p
		}
		return cands[i].id < cands[j].id
	})
	var sumTop float64
	for k := 0; k < cfg.ExpertUsedCount; k++ {
		sumTop += cands[k].p
	}
	denom := max(sumTop, math.Ldexp(1.0, -14))
	clear(fc.prevOut[:cfg.D])
	for k := 0; k < cfg.ExpertUsedCount; k++ {
		eid := cands[k].id
		w := float32(cands[k].p / denom)
		gOff, uOff, dOff := uint64(eid)*lw.gateExpSz, uint64(eid)*lw.upExpSz, uint64(eid)*lw.downExpSz
		quant.MatVecF32(lw.ffnGateExps.info.Type, lw.ffnGateExps.data[gOff:gOff+lw.gateExpSz], cfg.ExpertFFNDim, cfg.D, fc.x, fc.expGate)
		quant.MatVecF32(lw.ffnUpExps.info.Type, lw.ffnUpExps.data[uOff:uOff+lw.upExpSz], cfg.ExpertFFNDim, cfg.D, fc.x, fc.expUp)
		for i := 0; i < cfg.ExpertFFNDim; i++ {
			fc.expGate[i] = siluF32(fc.expGate[i]) * fc.expUp[i]
		}
		quant.MatVecF32(lw.ffnDownExps.info.Type, lw.ffnDownExps.data[dOff:dOff+lw.downExpSz], cfg.D, cfg.ExpertFFNDim, fc.expGate, fc.expDown)
		for d := 0; d < cfg.D; d++ {
			fc.prevOut[d] += w * fc.expDown[d]
		}
	}
	var sgDot float64
	for d := 0; d < cfg.D; d++ {
		sgDot += float64(lw.ffnGateInpShexp[d]) * float64(fc.x[d])
	}
	sg := float32(1.0 / (1.0 + math.Exp(-sgDot)))
	quant.MatVecF32(lw.ffnGateShexp.info.Type, lw.ffnGateShexp.data, cfg.SharedFFNDim, cfg.D, fc.x, fc.shGate)
	quant.MatVecF32(lw.ffnUpShexp.info.Type, lw.ffnUpShexp.data, cfg.SharedFFNDim, cfg.D, fc.x, fc.shUp)
	for i := 0; i < cfg.SharedFFNDim; i++ {
		fc.shGate[i] = siluF32(fc.shGate[i]) * fc.shUp[i]
	}
	quant.MatVecF32(lw.ffnDownShexp.info.Type, lw.ffnDownShexp.data, cfg.D, cfg.SharedFFNDim, fc.shGate, fc.shDown)
	for d := 0; d < cfg.D; d++ {
		fc.prevOut[d] += sg * fc.shDown[d]
	}
	fc.hasPrev = true
}

// ForwardToken executes one full 48-layer qwen4exp step for tokenID and returns 248,320 FP32 logits (or nil if !computeLogits).
func (m *Model) ForwardToken(st *State, tokenID int32, computeLogits bool, espOn bool) ([]float32, error) {
	cfg := &m.Cfg
	pos := st.Pos
	st.Tokens = append(st.Tokens, tokenID)

	embRowBytes, err := m.tokenEmbd.info.RowBytes()
	if err != nil {
		return nil, err
	}
	embStart := uint64(tokenID) * embRowBytes
	emb := make([]float32, cfg.D)
	if err := quant.DequantizeRow(m.tokenEmbd.info.Type, m.tokenEmbd.data[embStart:embStart+embRowBytes], emb); err != nil {
		return nil, err
	}

	fc := newForwardCtx(m, st, pos, espOn, emb)
	for l := 0; l < cfg.BlockCount; l++ {
		lw := &m.layers[l]
		if lw.hasPLE {
			if err := fc.runPLE(l, lw); err != nil {
				return nil, err
			}
		}
		fc.hcRead(lw.hcAttnNorm, lw.hcAttnDown, lw.hcAttnUp, lw.hcAttnInject, true, l-1)
		if !lw.isQSA {
			fc.runGDN(l, lw)
		} else {
			fc.runQSA(l, lw)
		}
		fc.runMoE(lw)
	}

	st.Pos++
	if !computeLogits {
		return nil, nil
	}
	fc.hcRead(m.outputHCNorm, m.outputHCDown, m.outputHCUp, tensorView{}, false, cfg.BlockCount-1)
	logits := make([]float32, cfg.VocabSize)
	quant.MatVecF32(m.outputWeight.info.Type, m.outputWeight.data, cfg.VocabSize, cfg.D, fc.x, logits)
	return logits, nil
}

// Argmax returns the token ID with highest logit (tie-break lower ID).
func Argmax(logits []float32) (int32, float32) {
	bestID := int32(0)
	bestVal := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestVal {
			bestVal = logits[i]
			bestID = int32(i)
		}
	}
	return bestID, bestVal
}
