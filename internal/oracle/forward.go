package oracle

import (
	"fmt"
	"math"
	"sort"

	"github.com/sasasin/sinference/internal/quant"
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
	for i := 0; i < 9; i++ {
		st.pleConvHist[i] = make([]float32, cfg.HCD)
	}
	for l := 0; l < cfg.BlockCount; l++ {
		if l%cfg.FullAttnIntv == cfg.FullAttnIntv-1 {
			st.idxDead[l] = make([]float32, cfg.IdxKeyDim)
		} else {
			for k := 0; k < 3; k++ {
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
	for g := 0; g < groups; g++ {
		off := g * groupDim
		rmsNorm(dst[off:off+groupDim], src[off:off+groupDim], weight[off:off+groupDim], eps)
	}
}

// applyPartialNEOXRoPE applies partial RoPE (first ropeDim dims, split pairs i and i+ropeDim/2) in-place.
func applyPartialNEOXRoPE(vec []float32, pos int, ropeDim int, freqBase float64) {
	half := ropeDim / 2
	p := float64(pos)
	for i := 0; i < half; i++ {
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
	for h := 0; h < 8; h++ {
		rows[h] = m.Cfg.PLEHeadOffsets[h] + (mixed2 % m.Cfg.PLEHeadSizes[h])
	}
	for h := 8; h < 16; h++ {
		rows[h] = m.Cfg.PLEHeadOffsets[h] + (mixed3 % m.Cfg.PLEHeadSizes[h])
	}
	return rows
}

func (m *Model) loadPLEEmbedding(tokens []int32, pos int, out []float32) error {
	rows := m.PLEHashRows(tokens, pos)
	const rowBytes = 90 // 160 elems IQ4_NL = 5 blocks * 18 B
	var raw [rowBytes]byte
	baseOff := m.pleTableInfo.FileOffset
	for h := 0; h < 16; h++ {
		off := int64(baseOff + rows[h]*rowBytes)
		if _, err := m.shard3.ReadAt(raw[:], off); err != nil {
			return fmt.Errorf("read PLE head %d row %d: %w", h, rows[h], err)
		}
		if err := quant.DequantizeRow(m.pleTableInfo.Type, raw[:], out[h*160:(h+1)*160]); err != nil {
			return err
		}
	}
	return nil
}

// ForwardToken executes one full 48-layer qwen4exp step for tokenID and returns 248,320 FP32 logits (or nil if !computeLogits).
func (m *Model) ForwardToken(st *State, tokenID int32, computeLogits bool, espOn bool) ([]float32, error) {
	cfg := &m.Cfg
	pos := st.Pos
	st.Tokens = append(st.Tokens, tokenID)

	// 1. Token embedding -> replicate across 4 HC streams R [4, 2560]
	embRowBytes, err := m.tokenEmbd.info.RowBytes()
	if err != nil {
		return nil, err
	}
	embStart := uint64(tokenID) * embRowBytes
	emb := make([]float32, cfg.D)
	if err := quant.DequantizeRow(m.tokenEmbd.info.Type, m.tokenEmbd.data[embStart:embStart+embRowBytes], emb); err != nil {
		return nil, err
	}

	R := make([]float32, cfg.HCD)
	for c := 0; c < cfg.HC; c++ {
		copy(R[c*cfg.D:(c+1)*cfg.D], emb)
	}

	// Reusable scratch buffers
	xn := make([]float32, cfg.HCD)
	lo := make([]float32, cfg.HCLR)
	up := make([]float32, cfg.HCD)
	x := make([]float32, cfg.D)
	prevOut := make([]float32, cfg.D)
	var prevInj [4]float32
	hasPrev := false

	// Helper: flush prevOut into R, optionally apply ESP orthogonal projection
	flushResidual := func(espLayer int) {
		if !hasPrev {
			return
		}
		for c := 0; c < cfg.HC; c++ {
			sc := 2.0 * sigmoidF32(prevInj[c]/4.0)
			off := c * cfg.D
			for d := 0; d < cfg.D; d++ {
				R[off+d] += prevOut[d] * sc
			}
		}
		hasPrev = false
		if espOn && m.ESP.Enabled && espLayer >= 0 && espLayer < cfg.BlockCount && m.ESP.Steered[espLayer] {
			v := m.ESP.UnitDirs[espLayer]
			s := m.ESP.Scales[espLayer]
			for c := 0; c < cfg.HC; c++ {
				off := c * cfg.D
				var dot float64
				for d := 0; d < cfg.D; d++ {
					dot += float64(R[off+d]) * float64(v[d])
				}
				coeff := s * float32(dot)
				for d := 0; d < cfg.D; d++ {
					R[off+d] -= coeff * v[d]
				}
			}
		}
	}

	hcRead := func(normW []float32, downTV, upTV, injTV tensorView, withInj bool, espLayer int) {
		flushResidual(espLayer)
		groupedRMSNorm(xn, R, normW, cfg.HC, cfg.D, cfg.RMSNormEps)
		quant.MatVecF32(downTV.info.Type, downTV.data, cfg.HCLR, cfg.HCD, xn, lo)
		for k := 0; k < cfg.HCLR; k++ {
			lo[k] = siluF32(lo[k] / 4.0)
		}
		if withInj {
			quant.MatVecF32(injTV.info.Type, injTV.data, cfg.HC, cfg.HCD, xn, prevInj[:])
		}
		quant.MatVecF32(upTV.info.Type, upTV.data, cfg.HCD, cfg.HCLR, lo, up)
		for d := 0; d < cfg.D; d++ {
			var acc float32
			for c := 0; c < cfg.HC; c++ {
				idx := c*cfg.D + d
				acc += xn[idx] * sigmoidF32(up[idx])
			}
			x[d] = acc * 0.25
		}
	}

	// Scratch for GDN / QSA / MoE
	qkv := make([]float32, cfg.HCD)
	qkvConv := make([]float32, cfg.HCD)
	zBuf := make([]float32, cfg.SSMInnerSize)
	alphaBuf := make([]float32, cfg.SSMTimeRank)
	betaBuf := make([]float32, cfg.SSMTimeRank)
	gdnOut := make([]float32, cfg.SSMInnerSize)

	qFull := make([]float32, cfg.NHead*cfg.HeadDim*2)
	kCur := make([]float32, cfg.NHeadKV*cfg.HeadDim)
	vCur := make([]float32, cfg.NHeadKV*cfg.HeadDim)
	qsaOut := make([]float32, cfg.NHead*cfg.HeadDim)
	idxQ := make([]float32, cfg.IdxHeads*cfg.IdxKeyDim)
	idxKRaw := make([]float32, cfg.IdxKeyDim)

	routerLogits := make([]float32, cfg.ExpertCount)
	expGate := make([]float32, cfg.ExpertFFNDim)
	expUp := make([]float32, cfg.ExpertFFNDim)
	expDown := make([]float32, cfg.D)
	shGate := make([]float32, cfg.SharedFFNDim)
	shUp := make([]float32, cfg.SharedFFNDim)
	shDown := make([]float32, cfg.D)

	// 2. Run all 48 layers
	for l := 0; l < cfg.BlockCount; l++ {
		lw := &m.layers[l]

		// PLE (Layer 1 start, AFTER Layer 0 MoE writeback into R!)
		if lw.hasPLE {
			flushResidual(l - 1)
			pleEmb := make([]float32, cfg.D)
			if err := m.loadPLEEmbedding(st.Tokens, pos, pleEmb); err != nil {
				return nil, err
			}
			pleKeyRaw := make([]float32, cfg.HCD)
			pleKey := make([]float32, cfg.HCD)
			pleQuery := make([]float32, cfg.HCD)
			pleVal := make([]float32, cfg.D)
			quant.MatVecF32(lw.pleKey.info.Type, lw.pleKey.data, cfg.HCD, cfg.D, pleEmb, pleKeyRaw)
			quant.MatVecF32(lw.pleValue.info.Type, lw.pleValue.data, cfg.D, cfg.D, pleEmb, pleVal)
			groupedRMSNorm(pleKey, pleKeyRaw, lw.pleNormKey, cfg.HC, cfg.D, cfg.RMSNormEps)
			groupedRMSNorm(pleQuery, R, lw.pleNormQuery, cfg.HC, cfg.D, cfg.RMSNormEps)

			gated := make([]float32, cfg.HCD)
			invSqrtD := 1.0 / math.Sqrt(float64(cfg.D))
			for c := 0; c < cfg.HC; c++ {
				off := c * cfg.D
				var dot float64
				for d := 0; d < cfg.D; d++ {
					dot += float64(pleKey[off+d]) * float64(pleQuery[off+d])
				}
				sc := dot * invSqrtD
				absSc := math.Abs(sc)
				if absSc < 1e-6 {
					absSc = 1e-6
				}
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

			// Dilation=3, kernel=4: k=0 -> hist[0] (t-9), k=1 -> hist[3] (t-6), k=2 -> hist[6] (t-3), k=3 -> normed (t)
			for ch := 0; ch < cfg.HCD; ch++ {
				wBase := ch * 4
				conv := lw.pleConv1D[wBase+0]*st.pleConvHist[0][ch] +
					lw.pleConv1D[wBase+1]*st.pleConvHist[3][ch] +
					lw.pleConv1D[wBase+2]*st.pleConvHist[6][ch] +
					lw.pleConv1D[wBase+3]*normed[ch]
				R[ch] += gated[ch] + siluF32(conv)
			}
			// Shift PLE conv history left by 1 and push normed at [8] (t-1 for next step)
			old0 := st.pleConvHist[0]
			for i := 0; i < 8; i++ {
				st.pleConvHist[i] = st.pleConvHist[i+1]
			}
			copy(old0, normed)
			st.pleConvHist[8] = old0
		}

		// --- First half: Mixer (GDN or QSA) ---
		hcRead(lw.hcAttnNorm, lw.hcAttnDown, lw.hcAttnUp, lw.hcAttnInject, true, l-1)

		if !lw.isQSA {
			// GDN
			quant.MatVecF32(lw.attnQKV.info.Type, lw.attnQKV.data, cfg.HCD, cfg.D, x, qkv)
			quant.MatVecF32(lw.attnGate.info.Type, lw.attnGate.data, cfg.SSMInnerSize, cfg.D, x, zBuf)
			quant.MatVecF32(lw.ssmAlpha.info.Type, lw.ssmAlpha.data, cfg.SSMTimeRank, cfg.D, x, alphaBuf)
			quant.MatVecF32(lw.ssmBeta.info.Type, lw.ssmBeta.data, cfg.SSMTimeRank, cfg.D, x, betaBuf)

			// Causal 4-tap Conv1D + SiLU on raw qkv
			hist := &st.gdnConvHist[l]
			for ch := 0; ch < cfg.HCD; ch++ {
				wBase := ch * 4
				v := lw.ssmConv1D[wBase+0]*hist[0][ch] +
					lw.ssmConv1D[wBase+1]*hist[1][ch] +
					lw.ssmConv1D[wBase+2]*hist[2][ch] +
					lw.ssmConv1D[wBase+3]*qkv[ch]
				qkvConv[ch] = siluF32(v)
			}
			old0 := hist[0]
			hist[0], hist[1] = hist[1], hist[2]
			copy(old0, qkv)
			hist[2] = old0

			// Split Q (16*128), K (16*128), V (48*128) and L2-normalize Q & K
			qPart := qkvConv[0 : cfg.SSMGroupCount*cfg.SSMStateSize]
			kPart := qkvConv[cfg.SSMGroupCount*cfg.SSMStateSize : 2*cfg.SSMGroupCount*cfg.SSMStateSize]
			vPart := qkvConv[2*cfg.SSMGroupCount*cfg.SSMStateSize : cfg.HCD]

			for h := 0; h < cfg.SSMGroupCount; h++ {
				qh := qPart[h*cfg.SSMStateSize : (h+1)*cfg.SSMStateSize]
				kh := kPart[h*cfg.SSMStateSize : (h+1)*cfg.SSMStateSize]
				var qSq, kSq float64
				for i := 0; i < cfg.SSMStateSize; i++ {
					qSq += float64(qh[i]) * float64(qh[i])
					kSq += float64(kh[i]) * float64(kh[i])
				}
				iq := float32(1.0 / math.Sqrt(qSq+1e-6))
				ik := float32(1.0 / math.Sqrt(kSq+1e-6))
				for i := 0; i < cfg.SSMStateSize; i++ {
					qh[i] *= iq
					kh[i] *= ik
				}
			}

			// DeltaNet state recurrence: Trap 4 qh = vh % 16, Trap 5 output gate = sigmoid(z)
			S := cfg.SSMStateSize
			invSqrtS := float32(1.0 / math.Sqrt(float64(S)))
			stateAll := st.gdnS[l]
			var kvTmp, deltaTmp, oTmp, oNorm [128]float32
			for vh := 0; vh < cfg.SSMTimeRank; vh++ {
				qhIdx := vh % cfg.SSMGroupCount
				qVec := qPart[qhIdx*S : (qhIdx+1)*S]
				kVec := kPart[qhIdx*S : (qhIdx+1)*S]
				vVec := vPart[vh*S : (vh+1)*S]

				gt := float32(math.Exp(float64(softplusF32(alphaBuf[vh]+lw.ssmDtBias[vh]) * lw.ssmA[vh])))
				bt := sigmoidF32(betaBuf[vh])
				Sh := stateAll[vh*S*S : (vh+1)*S*S]

				for vi := 0; vi < S; vi++ {
					kvTmp[vi] = 0
				}
				for ki := 0; ki < S; ki++ {
					kv := kVec[ki]
					row := Sh[ki*S : (ki+1)*S]
					for vi := 0; vi < S; vi++ {
						kvTmp[vi] += row[vi] * kv
					}
				}
				for vi := 0; vi < S; vi++ {
					deltaTmp[vi] = (vVec[vi] - gt*kvTmp[vi]) * bt
					oTmp[vi] = 0
				}
				for ki := 0; ki < S; ki++ {
					kv := kVec[ki]
					qv := qVec[ki]
					row := Sh[ki*S : (ki+1)*S]
					for vi := 0; vi < S; vi++ {
						nv := gt*row[vi] + kv*deltaTmp[vi]
						row[vi] = nv
						oTmp[vi] += nv * qv
					}
				}
				for vi := 0; vi < S; vi++ {
					oTmp[vi] *= invSqrtS
				}
				rmsNorm(oNorm[:], oTmp[:], lw.ssmNorm, cfg.RMSNormEps)
				zOff := vh * S
				for vi := 0; vi < S; vi++ {
					gdnOut[zOff+vi] = oNorm[vi] * sigmoidF32(zBuf[zOff+vi])
				}
			}

			quant.MatVecF32(lw.ssmOut.info.Type, lw.ssmOut.data, cfg.D, cfg.SSMInnerSize, gdnOut, prevOut)
			hasPrev = true
		} else {
			// QSA
			quant.MatVecF32(lw.attnQ.info.Type, lw.attnQ.data, cfg.NHead*cfg.HeadDim*2, cfg.D, x, qFull)
			quant.MatVecF32(lw.attnK.info.Type, lw.attnK.data, cfg.NHeadKV*cfg.HeadDim, cfg.D, x, kCur)
			quant.MatVecF32(lw.attnV.info.Type, lw.attnV.data, cfg.NHeadKV*cfg.HeadDim, cfg.D, x, vCur)

			// Q & K RMSNorm + partial NEOX RoPE
			for h := 0; h < cfg.NHead; h++ {
				qh := qFull[h*512 : h*512+cfg.HeadDim]
				rmsNorm(qh, qh, lw.attnQNorm, cfg.RMSNormEps)
				applyPartialNEOXRoPE(qh, pos, cfg.RoPEDim, cfg.RoPEFreqBase)
			}
			kCopy := make([]float32, cfg.NHeadKV*cfg.HeadDim)
			vCopy := make([]float32, cfg.NHeadKV*cfg.HeadDim)
			copy(vCopy, vCur)
			for kh := 0; kh < cfg.NHeadKV; kh++ {
				ks := kCopy[kh*cfg.HeadDim : (kh+1)*cfg.HeadDim]
				rmsNorm(ks, kCur[kh*cfg.HeadDim:(kh+1)*cfg.HeadDim], lw.attnKNorm, cfg.RMSNormEps)
				applyPartialNEOXRoPE(ks, pos, cfg.RoPEDim, cfg.RoPEFreqBase)
			}
			st.qsaK[l] = append(st.qsaK[l], kCopy)
			st.qsaV[l] = append(st.qsaV[l], vCopy)

			// Indexer K pooling (Trap 7: mean 4 raw K -> RMSNorm -> RoPE at b*4)
			quant.MatVecF32(lw.idxQProj.info.Type, lw.idxQProj.data, cfg.IdxHeads*cfg.IdxKeyDim, cfg.D, x, idxQ)
			quant.MatVecF32(lw.idxKProj.info.Type, lw.idxKProj.data, cfg.IdxKeyDim, cfg.D, x, idxKRaw)
			for ih := 0; ih < cfg.IdxHeads; ih++ {
				iq := idxQ[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
				rmsNorm(iq, iq, lw.idxQNorm, cfg.RMSNormEps)
				applyPartialNEOXRoPE(iq, pos, cfg.RoPEDim, cfg.RoPEFreqBase)
			}
			rawCopy := make([]float32, cfg.IdxKeyDim)
			copy(rawCopy, idxKRaw)
			st.idxKRaw[l] = append(st.idxKRaw[l], rawCopy)
			if pos == 0 {
				rmsNorm(st.idxDead[l], rawCopy, lw.idxKNorm, cfg.RMSNormEps)
			}
			nKV := pos + 1
			if nKV%cfg.CompressRatio == 0 {
				b := nKV/cfg.CompressRatio - 1
				meanK := make([]float32, cfg.IdxKeyDim)
				for j := 0; j < cfg.CompressRatio; j++ {
					src := st.idxKRaw[l][b*cfg.CompressRatio+j]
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
				st.idxPooled[l] = append(st.idxPooled[l], pooled)
			}

			// Sparse block selection (Trap 8: width = min(nKV, 2051); skip if <= 2051)
			var selected []int
			if nKV <= cfg.IdxTopK+cfg.CompressRatio-1 {
				selected = make([]int, nKV)
				for t := 0; t < nKV; t++ {
					selected[t] = t
				}
			} else {
				nBlocks := len(st.idxPooled[l])
				type blkScore struct {
					b int
					s float32
				}
				scores := make([]blkScore, nBlocks)
				for b := 0; b < nBlocks; b++ {
					pb := st.idxPooled[l][b]
					var sc float32
					for ih := 0; ih < cfg.IdxHeads; ih++ {
						iq := idxQ[ih*cfg.IdxKeyDim : (ih+1)*cfg.IdxKeyDim]
						var dot float32
						for d := 0; d < cfg.IdxKeyDim; d++ {
							dot += iq[d] * pb[d]
						}
						if dot > 0 {
							sc += dot
						}
					}
					scores[b] = blkScore{b: b, s: sc}
				}
				sort.Slice(scores, func(i, j int) bool {
					if scores[i].s != scores[j].s {
						return scores[i].s > scores[j].s
					}
					return scores[i].b < scores[j].b
				})
				topBlocks := cfg.IdxTopK / cfg.CompressRatio
				if topBlocks > nBlocks {
					topBlocks = nBlocks
				}
				chosenBlocks := make([]int, topBlocks)
				for i := 0; i < topBlocks; i++ {
					chosenBlocks[i] = scores[i].b
				}
				sort.Ints(chosenBlocks)
				for _, b := range chosenBlocks {
					for j := 0; j < cfg.CompressRatio; j++ {
						selected = append(selected, b*cfg.CompressRatio+j)
					}
				}
				for t := nBlocks * cfg.CompressRatio; t < nKV; t++ {
					selected = append(selected, t)
				}
			}

			// GQA attention (Trap 6: kv_h = q_h / 12) + output gate (sigmoid in FP64)
			attnScale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
			probs := make([]float64, len(selected))
			gqaGroup := cfg.NHead / cfg.NHeadKV // 12
			for qh := 0; qh < cfg.NHead; qh++ {
				kvh := qh / gqaGroup
				qVec := qFull[qh*512 : qh*512+cfg.HeadDim]
				gateVec := qFull[qh*512+cfg.HeadDim : qh*512+2*cfg.HeadDim]

				maxLogit := math.Inf(-1)
				for si, t := range selected {
					kVec := st.qsaK[l][t][kvh*cfg.HeadDim : (kvh+1)*cfg.HeadDim]
					var dot float64
					for d := 0; d < cfg.HeadDim; d++ {
						dot += float64(qVec[d]) * float64(kVec[d])
					}
					logit := dot * attnScale
					probs[si] = logit
					if logit > maxLogit {
						maxLogit = logit
					}
				}
				var sumExp float64
				for si := range probs {
					p := math.Exp(probs[si] - maxLogit)
					probs[si] = p
					sumExp += p
				}
				invSum := 1.0 / sumExp
				outSlice := qsaOut[qh*cfg.HeadDim : (qh+1)*cfg.HeadDim]
				for d := 0; d < cfg.HeadDim; d++ {
					var acc float64
					for si, t := range selected {
						acc += (probs[si] * invSum) * float64(st.qsaV[l][t][kvh*cfg.HeadDim+d])
					}
					g := 1.0 / (1.0 + math.Exp(-float64(gateVec[d])))
					outSlice[d] = float32(acc * g)
				}
			}

			quant.MatVecF32(lw.attnOutput.info.Type, lw.attnOutput.data, cfg.D, cfg.NHead*cfg.HeadDim, qsaOut, prevOut)
			hasPrev = true
		}

		// --- Second half: Sparse MoE + Shared Expert ---
		hcRead(lw.hcFFNNorm, lw.hcFFNDown, lw.hcFFNUp, lw.hcFFNInject, true, -1)

		// Router: FP32 matvec -> Softmax over all 512 -> top-10 (tie-break low idx) -> normalize by max(S10, 2^-14)
		quant.MatVecF32(lw.ffnGateInp.info.Type, lw.ffnGateInp.data, cfg.ExpertCount, cfg.D, x, routerLogits)
		maxR := routerLogits[0]
		for i := 1; i < cfg.ExpertCount; i++ {
			if routerLogits[i] > maxR {
				maxR = routerLogits[i]
			}
		}
		type expCand struct {
			id int
			p  float64
		}
		cands := make([]expCand, cfg.ExpertCount)
		var sumExpR float64
		for i := 0; i < cfg.ExpertCount; i++ {
			e := math.Exp(float64(routerLogits[i] - maxR))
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
		denom := sumTop
		if minDenom := math.Ldexp(1.0, -14); denom < minDenom {
			denom = minDenom
		}

		for d := 0; d < cfg.D; d++ {
			prevOut[d] = 0
		}

		// Routed top-10 experts
		for k := 0; k < cfg.ExpertUsedCount; k++ {
			eid := cands[k].id
			w := float32(cands[k].p / denom)
			gOff := uint64(eid) * lw.gateExpSz
			uOff := uint64(eid) * lw.upExpSz
			dOff := uint64(eid) * lw.downExpSz
			quant.MatVecF32(lw.ffnGateExps.info.Type, lw.ffnGateExps.data[gOff:gOff+lw.gateExpSz], cfg.ExpertFFNDim, cfg.D, x, expGate)
			quant.MatVecF32(lw.ffnUpExps.info.Type, lw.ffnUpExps.data[uOff:uOff+lw.upExpSz], cfg.ExpertFFNDim, cfg.D, x, expUp)
			for i := 0; i < cfg.ExpertFFNDim; i++ {
				expGate[i] = siluF32(expGate[i]) * expUp[i]
			}
			quant.MatVecF32(lw.ffnDownExps.info.Type, lw.ffnDownExps.data[dOff:dOff+lw.downExpSz], cfg.D, cfg.ExpertFFNDim, expGate, expDown)
			for d := 0; d < cfg.D; d++ {
				prevOut[d] += w * expDown[d]
			}
		}

		// Shared expert
		var sgDot float64
		for d := 0; d < cfg.D; d++ {
			sgDot += float64(lw.ffnGateInpShexp[d]) * float64(x[d])
		}
		sg := float32(1.0 / (1.0 + math.Exp(-sgDot)))
		quant.MatVecF32(lw.ffnGateShexp.info.Type, lw.ffnGateShexp.data, cfg.SharedFFNDim, cfg.D, x, shGate)
		quant.MatVecF32(lw.ffnUpShexp.info.Type, lw.ffnUpShexp.data, cfg.SharedFFNDim, cfg.D, x, shUp)
		for i := 0; i < cfg.SharedFFNDim; i++ {
			shGate[i] = siluF32(shGate[i]) * shUp[i]
		}
		quant.MatVecF32(lw.ffnDownShexp.info.Type, lw.ffnDownShexp.data, cfg.D, cfg.SharedFFNDim, shGate, shDown)
		for d := 0; d < cfg.D; d++ {
			prevOut[d] += sg * shDown[d]
		}
		hasPrev = true
	}

	st.Pos++
	if !computeLogits {
		return nil, nil
	}

	// 3. Final output_hc collapse + lm_head (Q6_K)
	hcRead(m.outputHCNorm, m.outputHCDown, m.outputHCUp, tensorView{}, false, cfg.BlockCount-1)
	logits := make([]float32, cfg.VocabSize)
	quant.MatVecF32(m.outputWeight.info.Type, m.outputWeight.data, cfg.VocabSize, cfg.D, x, logits)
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
