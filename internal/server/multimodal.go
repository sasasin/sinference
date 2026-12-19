package server

import (
	"encoding/base64"
	"fmt"
	"strings"

	"github.com/sasasin/sinference/internal/engine"
	"github.com/sasasin/sinference/internal/vision"
)

type encodedImage struct {
	GridW  int
	GridH  int
	Embeds [][]float32
}

func decodeBase64Image(raw string) ([]byte, error) {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "data:") {
		idx := strings.Index(s, ",")
		if idx < 0 {
			return nil, fmt.Errorf("malformed data URL (missing comma)")
		}
		s = s[idx+1:]
	}
	// Try standard base64 first, fall back to RawStdEncoding / URLEncoding
	if b, err := base64.StdEncoding.DecodeString(s); err == nil {
		return b, nil
	}
	if b, err := base64.RawStdEncoding.DecodeString(s); err == nil {
		return b, nil
	}
	return base64.URLEncoding.DecodeString(s)
}

// extractMultimodalContent parses OpenAI (chat/completions, responses) and Anthropic (messages) content blocks,
// encoding any embedded base64 images via vis into <|vision_start|><|image_pad|>...<|vision_end|> spans.
func extractMultimodalContent(raw any, vis *vision.Encoder) (string, []encodedImage, error) {
	parts, imgs, err := extractMultimodalParts(raw, vis)
	if err != nil {
		return "", nil, err
	}
	return joinPromptSegments(parts), imgs, nil
}

// extractMultimodalParts returns structured PromptSegments where only encoded image spans
// have ParseSpecial=true, keeping user text segments at ParseSpecial=false.
func extractMultimodalParts(raw any, vis *vision.Encoder) ([]PromptSegment, []encodedImage, error) {
	switch v := raw.(type) {
	case string:
		if v == "" {
			return nil, nil, nil
		}
		return []PromptSegment{{Text: v, ParseSpecial: false}}, nil, nil
	case []any:
		var pb promptSegmentBuilder
		var imgs []encodedImage
		for _, item := range v {
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			typ, _ := m["type"].(string)
			switch typ {
			case "image_url", "input_image":
				var urlStr string
				if iu, ok := m["image_url"].(map[string]any); ok {
					urlStr, _ = iu["url"].(string)
				} else if s, ok := m["image_url"].(string); ok {
					urlStr = s
				}
				if urlStr == "" {
					return nil, nil, fmt.Errorf("image_url block missing url")
				}
				if !strings.HasPrefix(urlStr, "data:") {
					return nil, nil, fmt.Errorf("only data: base64 image URLs are supported (got %q)", urlStr[:min(len(urlStr), 32)])
				}
				if vis == nil {
					return nil, nil, fmt.Errorf("vision encoder is not loaded (start with --mmproj or POST /v1/vision/load)")
				}
				imgBytes, err := decodeBase64Image(urlStr)
				if err != nil {
					return nil, nil, fmt.Errorf("decode image_url base64: %w", err)
				}
				embeds, mw, mh, err := vis.EncodeImageBytes(imgBytes)
				if err != nil {
					return nil, nil, fmt.Errorf("encode image: %w", err)
				}
				imgs = append(imgs, encodedImage{GridW: mw, GridH: mh, Embeds: embeds})
				pb.addSpecial("<|vision_start|>")
				pb.addSpecial(strings.Repeat("<|image_pad|>", len(embeds)))
				pb.addSpecial("<|vision_end|>")
			case "image":
				src, _ := m["source"].(map[string]any)
				if src == nil {
					return nil, nil, fmt.Errorf("anthropic image block missing source")
				}
				srcType, _ := src["type"].(string)
				if srcType != "base64" {
					return nil, nil, fmt.Errorf("only base64 anthropic image source is supported (got %q)", srcType)
				}
				dataStr, _ := src["data"].(string)
				if vis == nil {
					return nil, nil, fmt.Errorf("vision encoder is not loaded (start with --mmproj or POST /v1/vision/load)")
				}
				imgBytes, err := decodeBase64Image(dataStr)
				if err != nil {
					return nil, nil, fmt.Errorf("decode anthropic image base64: %w", err)
				}
				embeds, mw, mh, err := vis.EncodeImageBytes(imgBytes)
				if err != nil {
					return nil, nil, fmt.Errorf("encode image: %w", err)
				}
				imgs = append(imgs, encodedImage{GridW: mw, GridH: mh, Embeds: embeds})
				pb.addSpecial("<|vision_start|>")
				pb.addSpecial(strings.Repeat("<|image_pad|>", len(embeds)))
				pb.addSpecial("<|vision_end|>")
			default:
				if t, ok := m["text"].(string); ok {
					pb.addText(t)
				}
			}
		}
		return pb.segs, imgs, nil
	default:
		return nil, nil, nil
	}
}

// attachImageSpans scans tokenized promptIDs for contiguous <|image_pad|> runs and pairs them 1:1 with encodedImages.
func attachImageSpans(promptIDs []int32, imgs []encodedImage) ([]engine.ImageSpan, error) {
	if len(imgs) == 0 {
		return nil, nil
	}
	spans := make([]engine.ImageSpan, 0, len(imgs))
	imgIdx := 0
	for i := 0; i < len(promptIDs); {
		if promptIDs[i] != engine.TokenImagePad {
			i++
			continue
		}
		start := i
		for i < len(promptIDs) && promptIDs[i] == engine.TokenImagePad {
			i++
		}
		runLen := i - start
		if imgIdx >= len(imgs) {
			return nil, fmt.Errorf("prompt contains more <|image_pad|> spans than encoded images (%d)", len(imgs))
		}
		im := imgs[imgIdx]
		if runLen != len(im.Embeds) {
			return nil, fmt.Errorf("image span %d token count %d != encoded embeddings %d", imgIdx, runLen, len(im.Embeds))
		}
		spans = append(spans, engine.ImageSpan{
			TokenOffset: start,
			GridW:       im.GridW,
			GridH:       im.GridH,
			Embeds:      im.Embeds,
		})
		imgIdx++
	}
	if imgIdx != len(imgs) {
		return nil, fmt.Errorf("attached %d of %d encoded images", imgIdx, len(imgs))
	}
	return spans, nil
}
