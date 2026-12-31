package vision

import (
	"bytes"
	"fmt"
	"image"

	// Register JPEG and PNG decoders for image.Decode.
	_ "image/jpeg"
	_ "image/png"
	"math"
)

// DecodeImageBytes decodes a PNG or JPEG byte slice, resizes it with bilinear filtering to multiples of
// align (PatchSize * SpatialMergeSize = 32) clamped to [minPixels, maxPixels], and normalizes to RGB CHW float32.
func DecodeImageBytes(data []byte, align, minPixels, maxPixels int, mean, std [3]float32) ([]float32, int, int, int, int, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, 0, 0, 0, 0, fmt.Errorf("decode image: %w", err)
	}
	b := img.Bounds()
	srcW, srcH := b.Dx(), b.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("empty image bounds %dx%d", srcW, srcH)
	}
	if align <= 0 {
		align = 32
	}
	if minPixels <= 0 {
		minPixels = align * align
	}
	if maxPixels <= 0 {
		maxPixels = 768 * 768
	}

	// Smart aspect-preserving resize to multiples of align within [minPixels, maxPixels]
	w, h := smartResizeDims(srcW, srcH, align, minPixels, maxPixels)
	rgb := make([]float32, 3*w*h)

	invStd0 := float32(1.0 / float64(std[0]))
	invStd1 := float32(1.0 / float64(std[1]))
	invStd2 := float32(1.0 / float64(std[2]))
	plane := w * h

	// Fast RGBA/NRGBA extraction via bilinear sampling
	for y := range h {
		sy := (float64(y)+0.5)*float64(srcH)/float64(h) - 0.5
		if sy < 0 {
			sy = 0
		}
		if sy > float64(srcH-1) {
			sy = float64(srcH - 1)
		}
		y0 := int(math.Floor(sy))
		y1 := y0 + 1
		if y1 >= srcH {
			y1 = srcH - 1
		}
		fy := float32(sy - float64(y0))
		rowOff := y * w

		for x := range w {
			sx := (float64(x)+0.5)*float64(srcW)/float64(w) - 0.5
			if sx < 0 {
				sx = 0
			}
			if sx > float64(srcW-1) {
				sx = float64(srcW - 1)
			}
			x0 := int(math.Floor(sx))
			x1 := x0 + 1
			if x1 >= srcW {
				x1 = srcW - 1
			}
			fx := float32(sx - float64(x0))

			r00, g00, b00, _ := img.At(b.Min.X+x0, b.Min.Y+y0).RGBA()
			r01, g01, b01, _ := img.At(b.Min.X+x1, b.Min.Y+y0).RGBA()
			r10, g10, b10, _ := img.At(b.Min.X+x0, b.Min.Y+y1).RGBA()
			r11, g11, b11, _ := img.At(b.Min.X+x1, b.Min.Y+y1).RGBA()

			w00 := (1 - fy) * (1 - fx)
			w01 := (1 - fy) * fx
			w10 := fy * (1 - fx)
			w11 := fy * fx

			const inv65535 = float32(1.0 / 65535.0)
			rf := (w00*float32(r00) + w01*float32(r01) + w10*float32(r10) + w11*float32(r11)) * inv65535
			gf := (w00*float32(g00) + w01*float32(g01) + w10*float32(g10) + w11*float32(g11)) * inv65535
			bf := (w00*float32(b00) + w01*float32(b01) + w10*float32(b10) + w11*float32(b11)) * inv65535

			idx := rowOff + x
			rgb[idx] = (rf - mean[0]) * invStd0
			rgb[plane+idx] = (gf - mean[1]) * invStd1
			rgb[2*plane+idx] = (bf - mean[2]) * invStd2
		}
	}
	return rgb, w, h, w / align, h / align, nil
}

func smartResizeDims(srcW, srcH, align, minPixels, maxPixels int) (int, int) {
	hBar := int(math.Round(float64(srcH)/float64(align))) * align
	wBar := int(math.Round(float64(srcW)/float64(align))) * align
	if hBar < align {
		hBar = align
	}
	if wBar < align {
		wBar = align
	}
	if hBar*wBar > maxPixels {
		beta := math.Sqrt(float64(srcH*srcW) / float64(maxPixels))
		hBar = int(math.Floor(float64(srcH)/beta/float64(align))) * align
		wBar = int(math.Floor(float64(srcW)/beta/float64(align))) * align
	} else if hBar*wBar < minPixels {
		beta := math.Sqrt(float64(minPixels) / float64(srcH*srcW))
		hBar = int(math.Ceil(float64(srcH)*beta/float64(align))) * align
		wBar = int(math.Ceil(float64(srcW)*beta/float64(align))) * align
	}
	if hBar < align {
		hBar = align
	}
	if wBar < align {
		wBar = align
	}
	return wBar, hBar
}
