package engine

import (
	"time"

	"github.com/sasasin/sinference-core/chat"
	"github.com/sasasin/sinference-core/elastic"
	corelc "github.com/sasasin/sinference-core/lifecycle"
	coresrv "github.com/sasasin/sinference-core/server"
)

// CoreEngine adapts *Engine to sinference-core/lifecycle and sinference-core/server interfaces
// without altering Engine's native signatures.
type CoreEngine struct {
	Eng            *Engine
	lastPLEPersist time.Time
}

// WrapCore returns a CoreEngine adapter around e.
func (e *Engine) WrapCore() *CoreEngine {
	if e == nil {
		return nil
	}
	return &CoreEngine{Eng: e, lastPLEPersist: time.Now()}
}

func (c *CoreEngine) Close() {
	if c != nil && c.Eng != nil {
		c.Eng.Close()
	}
}

func (c *CoreEngine) TierStatus() corelc.TierStatus {
	if c == nil || c.Eng == nil {
		return corelc.TierStatus{}
	}
	vExp, rExp, vSegs, rSegs := c.Eng.Metrics.GetTierCounts()
	return corelc.TierStatus{
		Phase2RAMReady:    c.Eng.Metrics.Phase2RAMReady.Load(),
		VisionGateWaitSec: c.Eng.Metrics.VisionGateWaitSec,
		VRAMExperts:       vExp,
		RAMExperts:        rExp,
		VRAMExpertSegs:    vSegs,
		RAMExpertSegs:     rSegs,
	}
}

func (c *CoreEngine) ElasticSnapshot() elastic.Snapshot {
	if c == nil || c.Eng == nil {
		return elastic.Snapshot{Loaded: false, RAMAvailBytes: ReadMemAvailableBytes()}
	}
	es := c.Eng.ElasticSnapshot()
	return elastic.Snapshot{
		Loaded:              true,
		VRAMTotalBytes:      es.VRAMTotalBytes,
		VRAMFreeBytes:       es.VRAMFreeBytes,
		VRAMMappedBytes:     es.VRAMMappedBytes,
		VRAMFloorSegBytes:   es.VRAMFloorSegBytes,
		VRAMMaxSegBytes:     es.VRAMMaxSegBytes,
		VRAMSegs:            es.VRAMSegs,
		VRAMMaxSegs:         es.VRAMMaxSegs,
		OwnRegionBytes:      es.OwnRegionBytes,
		OwnRegionShed:       es.OwnRegionShed,
		AtVRAMFloor:         es.AtVRAMFloor,
		RAMAvailBytes:       es.RAMAvailBytes,
		RAMMappedBytes:      es.RAMMappedBytes,
		RAMMaxSegBytes:      es.RAMMaxSegBytes,
		RAMLoadedSegs:       es.RAMLoadedSegs,
		RAMTotalSegs:        es.RAMTotalSegs,
		SpillBytes:          es.SpillBytes,
		SpillSegs:           es.SpillSegs,
		SpillExperts:        es.SpillExperts,
		AtRAMFloor:          es.AtRAMFloor,
		VRAMExperts:         es.VRAMExperts,
		RAMExperts:          es.RAMExperts,
		SSDExperts:          es.SSDExperts,
		CanGrowVRAM:         es.CanGrowVRAM,
		CanGrowRAM:          es.CanGrowRAM,
		Phase2RAMReady:      es.Phase2RAMReady,
		SpillCompactions:    es.SpillCompactions,
		SpillReclaimedBytes: es.SpillReclaimedBytes,
		PLECacheEnabled:     es.PLECacheEnabled,
		PLEMappedBytes:      es.PLEMappedBytes,
		PLESlabs:            es.PLESlabs,
		PLEMaxSlabs:         es.PLEMaxSlabs,
		PLE2gSlabs:          es.PLE2gSlabs,
		PLE3gSlabs:          es.PLE3gSlabs,
		CanGrowPLE:          es.CanGrowPLE,
		PLESaturated:        es.PLESaturated,
		PLEHitRate:          es.PLEHitRate,
		PLELookups:          es.PLELookups,
		PLEHits:             es.PLEHits,
		PLEEvictions:        es.PLEEvictions,
	}
}

func (c *CoreEngine) ShrinkVRAMSegments(segs int, sysRAMKeepMiB uint64) (int, error) {
	shrunk, _, _, err := c.Eng.ShrinkVRAMSegments(segs, sysRAMKeepMiB)
	return shrunk, err
}

func (c *CoreEngine) ShedPrefillWorkspace() uint64 {
	return c.Eng.ShedPrefillWorkspace()
}

func (c *CoreEngine) GrowVRAMOneSegment() (int, error) {
	restored, _, _, err := c.Eng.GrowVRAMOneSegment()
	return restored, err
}

func (c *CoreEngine) ShrinkRAMSegments(segs int) int {
	shrunk, _ := c.Eng.ShrinkRAMSegments(segs)
	return shrunk
}

func (c *CoreEngine) GrowRAMOneSegment() (int, error) {
	return c.Eng.GrowRAMOneSegment()
}

func (c *CoreEngine) ShrinkPLESlabs(deficitMiB uint64) (int, uint64) {
	return c.Eng.ShrinkPLESlabs(deficitMiB)
}

func (c *CoreEngine) GrowPLEOneSlab() (int, string) {
	return c.Eng.GrowPLEOneSlab()
}

func (c *CoreEngine) OnIdleTick(now time.Time) {
	if c == nil || c.Eng == nil || c.Eng.pleCacheFile == "" {
		return
	}
	if !c.lastPLEPersist.IsZero() && now.Sub(c.lastPLEPersist) < 30*time.Minute {
		return
	}
	if saved, err := c.Eng.SavePLECacheIfDirty(true); err == nil && saved > 0 {
		c.lastPLEPersist = now
	}
}

func (c *CoreEngine) Tokenizer() chat.Tokenizer {
	if c == nil || c.Eng == nil || c.Eng.Tokenizer == nil {
		return nil
	}
	return c.Eng.Tokenizer
}

func (c *CoreEngine) MaxContextLength() int {
	if c == nil || c.Eng == nil {
		return 0
	}
	return c.Eng.MaxContextLength()
}

func (c *CoreEngine) Generate(req coresrv.GenerateRequest) (*coresrv.GenerateResult, error) {
	imgSpans := make([]ImageSpan, len(req.ImageSpans))
	for i, sp := range req.ImageSpans {
		imgSpans[i] = ImageSpan{
			TokenOffset: sp.TokenOffset,
			GridW:       sp.GridW,
			GridH:       sp.GridH,
			Embeds:      sp.Embeds,
		}
	}
	res, err := c.Eng.Generate(GenerateRequest{
		Ctx:          req.Ctx,
		PromptTokens: req.PromptTokens,
		ImageSpans:   imgSpans,
		MaxTokens:    req.MaxTokens,
		Sampling: SamplingParams{
			Temperature:         req.Sampling.Temperature,
			ThinkingTemperature: req.Sampling.ThinkingTemperature,
			TopP:                req.Sampling.TopP,
			TopK:                req.Sampling.TopK,
			Seed:                req.Sampling.Seed,
			PresencePenalty:     req.Sampling.PresencePenalty,
			FrequencyPenalty:    req.Sampling.FrequencyPenalty,
			RepetitionPenalty:   req.Sampling.RepetitionPenalty,
		},
		ESPOn:       req.ESPOn,
		StopTokens:  req.StopTokens,
		StopStrings: req.StopStrings,
		OnToken:     req.OnToken,
	})
	if err != nil {
		return nil, err
	}
	return &coresrv.GenerateResult{
		Tokens:         res.Tokens,
		Text:           res.Text,
		StoppedString:  res.StoppedString,
		StopToken:      res.StopToken,
		StopSource:     res.StopSource,
		PromptTokens:   res.PromptTokens,
		CachedPrefix:   res.CachedPrefix,
		PrefillMS:      res.PrefillMS,
		PrefillTokPerS: res.PrefillTokPerS,
		DecodeMS:       res.DecodeMS,
		DecodeTokPerS:  res.DecodeTokPerS,
		FinishReason:   res.FinishReason,
	}, nil
}

func (c *CoreEngine) MetricsSnapshot() coresrv.MetricsSnapshot {
	m := &c.Eng.Metrics
	return coresrv.MetricsSnapshot{
		Phase2RAMReady:     m.Phase2RAMReady.Load(),
		ActiveRequests:     m.ActiveRequests.Load(),
		TotalRequests:      m.TotalRequests.Load(),
		TotalPromptTokens:  m.TotalPromptTokens.Load(),
		TotalGenTokens:     m.TotalGenTokens.Load(),
		ExpertVRAMHits:     m.ExpertVRAMHits.Load(),
		ExpertRAMMisses:    m.ExpertRAMMisses.Load(),
		LoadDurationSec:    m.LoadDurationSec,
		LastPrefillMS:      m.LastPrefillMS(),
		LastDecodeMS:       m.LastDecodeMS(),
		LastPrefillTokPerS: m.LastPrefillTokPerS(),
		LastDecodeTokPerS:  m.LastDecodeTokPerS(),
		SpecWindows:        m.SpecWindows.Load(),
		SpecDraftTokens:    m.SpecDraftTokens.Load(),
		SpecAcceptedTokens: m.SpecAcceptedTokens.Load(),
		SuffixHits:         m.SuffixHits.Load(),
		AdaptSwaps:         m.AdaptSwaps.Load(),
		Elastic:            c.ElasticSnapshot(),
	}
}
