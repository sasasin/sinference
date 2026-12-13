package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// KVEntry is a single GGUF v3 metadata key-value entry to write.
type KVEntry struct {
	Key   string
	Type  ValueType
	Value any
}

// WriteTensorSpec describes a tensor entry to be written into a GGUF v3 file.
type WriteTensorSpec struct {
	Name      string
	Dims      []uint64
	Type      TensorType
	SizeBytes uint64 // computed automatically if 0
}

// ComputeTensorSizeBytes returns the exact byte size for a tensor of the given dims and type.
func ComputeTensorSizeBytes(typ TensorType, dims []uint64) (uint64, error) {
	if len(dims) == 0 {
		return 0, fmt.Errorf("tensor has no dimensions")
	}
	qk, bb, ok := typ.BlockSpec()
	if !ok {
		return 0, fmt.Errorf("unsupported tensor type %s", typ)
	}
	if dims[0]%qk != 0 {
		return 0, fmt.Errorf("dims[0]=%d not multiple of qk=%d for type %s", dims[0], qk, typ)
	}
	rows := uint64(1)
	for _, d := range dims[1:] {
		rows *= d
	}
	return (dims[0] / qk) * bb * rows, nil
}

// Writer streams a GGUF v3 file to an io.Writer with 32-byte (or custom) alignment
// without buffering the full tensor payload in memory.
type Writer struct {
	bw        *bufio.Writer
	alignment uint64
	specs     []WriteTensorSpec
	offsets   []uint64
	written   uint64 // bytes written relative to data section start
	nextIdx   int
}

// NewWriter writes the GGUF v3 header, metadata KVs, tensor info table, and alignment padding,
// returning a Writer ready to receive tensor payloads in the exact order of specs.
func NewWriter(w io.Writer, alignment uint64, kvs []KVEntry, specs []WriteTensorSpec) (*Writer, error) {
	if alignment == 0 {
		alignment = DefaultAlignment
	}
	resolved := make([]WriteTensorSpec, len(specs))
	offsets := make([]uint64, len(specs))
	var curOff uint64
	for i, s := range specs {
		sz, err := ComputeTensorSizeBytes(s.Type, s.Dims)
		if err != nil {
			return nil, fmt.Errorf("tensor %q: %w", s.Name, err)
		}
		if s.SizeBytes != 0 && s.SizeBytes != sz {
			return nil, fmt.Errorf("tensor %q: SizeBytes=%d != computed %d", s.Name, s.SizeBytes, sz)
		}
		s.SizeBytes = sz
		resolved[i] = s
		offsets[i] = curOff
		curOff += sz
		if rem := curOff % alignment; rem != 0 {
			curOff += alignment - rem
		}
	}

	bw := bufio.NewWriterSize(w, 4*1024*1024)
	cw := &countingWriter{w: bw}

	if err := writeU32(cw, MagicGGUF); err != nil {
		return nil, err
	}
	if err := writeU32(cw, 3); err != nil {
		return nil, err
	}
	if err := writeU64(cw, uint64(len(resolved))); err != nil {
		return nil, err
	}
	if err := writeU64(cw, uint64(len(kvs))); err != nil {
		return nil, err
	}

	for _, kv := range kvs {
		if err := writeString(cw, kv.Key); err != nil {
			return nil, err
		}
		if err := writeU32(cw, uint32(kv.Type)); err != nil {
			return nil, err
		}
		if err := writeValue(cw, kv.Type, kv.Value); err != nil {
			return nil, fmt.Errorf("kv %q: %w", kv.Key, err)
		}
	}

	for i, s := range resolved {
		if err := writeString(cw, s.Name); err != nil {
			return nil, err
		}
		if err := writeU32(cw, uint32(len(s.Dims))); err != nil {
			return nil, err
		}
		for _, d := range s.Dims {
			if err := writeU64(cw, d); err != nil {
				return nil, err
			}
		}
		if err := writeU32(cw, uint32(s.Type)); err != nil {
			return nil, err
		}
		if err := writeU64(cw, offsets[i]); err != nil {
			return nil, err
		}
	}

	// Pad header to alignment boundary (DataOffset).
	if rem := cw.n % alignment; rem != 0 {
		if err := writeZeros(cw, alignment-rem); err != nil {
			return nil, err
		}
	}

	return &Writer{
		bw:        bw,
		alignment: alignment,
		specs:     resolved,
		offsets:   offsets,
	}, nil
}

// WriteTensor writes the raw bytes for the next tensor in declaration order.
func (gw *Writer) WriteTensor(name string, data []byte) error {
	if gw.nextIdx >= len(gw.specs) {
		return fmt.Errorf("unexpected extra tensor %q (all %d tensors written)", name, len(gw.specs))
	}
	spec := gw.specs[gw.nextIdx]
	if spec.Name != name {
		return fmt.Errorf("tensor order mismatch at index %d: got %q, want %q", gw.nextIdx, name, spec.Name)
	}
	if uint64(len(data)) != spec.SizeBytes {
		return fmt.Errorf("tensor %q: payload len %d != expected %d", name, len(data), spec.SizeBytes)
	}
	targetOff := gw.offsets[gw.nextIdx]
	if gw.written < targetOff {
		if err := writeZeros(gw.bw, targetOff-gw.written); err != nil {
			return err
		}
		gw.written = targetOff
	}
	if _, err := gw.bw.Write(data); err != nil {
		return err
	}
	gw.written += spec.SizeBytes
	gw.nextIdx++
	return nil
}

// BeginTensor pads to the next tensor's alignment offset and returns a writer
// that accepts streaming chunks totaling exactly spec.SizeBytes.
// Call EndTensor after writing all chunks.
func (gw *Writer) BeginTensor(name string) (io.Writer, uint64, error) {
	if gw.nextIdx >= len(gw.specs) {
		return nil, 0, fmt.Errorf("unexpected extra tensor %q (all %d tensors written)", name, len(gw.specs))
	}
	spec := gw.specs[gw.nextIdx]
	if spec.Name != name {
		return nil, 0, fmt.Errorf("tensor order mismatch at index %d: got %q, want %q", gw.nextIdx, name, spec.Name)
	}
	targetOff := gw.offsets[gw.nextIdx]
	if gw.written < targetOff {
		if err := writeZeros(gw.bw, targetOff-gw.written); err != nil {
			return nil, 0, err
		}
		gw.written = targetOff
	}
	return gw.bw, spec.SizeBytes, nil
}

// EndTensor records completion of a streamed tensor started with BeginTensor.
func (gw *Writer) EndTensor(writtenBytes uint64) error {
	spec := gw.specs[gw.nextIdx]
	if writtenBytes != spec.SizeBytes {
		return fmt.Errorf("tensor %q: streamed %d bytes != expected %d", spec.Name, writtenBytes, spec.SizeBytes)
	}
	gw.written += writtenBytes
	gw.nextIdx++
	return nil
}

// Finish validates that all declared tensors were written and flushes buffered output.
func (gw *Writer) Finish() error {
	if gw.nextIdx != len(gw.specs) {
		return fmt.Errorf("incomplete GGUF: wrote %d/%d tensors", gw.nextIdx, len(gw.specs))
	}
	return gw.bw.Flush()
}

type countingWriter struct {
	w io.Writer
	n uint64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += uint64(n)
	return n, err
}

func writeU32(w io.Writer, v uint32) error {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	_, err := w.Write(b[:])
	return err
}

func writeU64(w io.Writer, v uint64) error {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	_, err := w.Write(b[:])
	return err
}

func writeString(w io.Writer, s string) error {
	if err := writeU64(w, uint64(len(s))); err != nil {
		return err
	}
	_, err := io.WriteString(w, s)
	return err
}

var zeroPad [4096]byte

func writeZeros(w io.Writer, n uint64) error {
	for n > 0 {
		chunk := n
		if chunk > uint64(len(zeroPad)) {
			chunk = uint64(len(zeroPad))
		}
		if _, err := w.Write(zeroPad[:chunk]); err != nil {
			return err
		}
		n -= chunk
	}
	return nil
}

func writeValue(w io.Writer, vt ValueType, val any) error {
	switch vt {
	case ValUint8:
		v, ok := val.(uint8)
		if !ok {
			return fmt.Errorf("expected uint8, got %T", val)
		}
		_, err := w.Write([]byte{v})
		return err
	case ValInt8:
		v, ok := val.(int8)
		if !ok {
			return fmt.Errorf("expected int8, got %T", val)
		}
		_, err := w.Write([]byte{byte(v)})
		return err
	case ValUint16:
		v, ok := val.(uint16)
		if !ok {
			return fmt.Errorf("expected uint16, got %T", val)
		}
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], v)
		_, err := w.Write(b[:])
		return err
	case ValInt16:
		v, ok := val.(int16)
		if !ok {
			return fmt.Errorf("expected int16, got %T", val)
		}
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], uint16(v))
		_, err := w.Write(b[:])
		return err
	case ValUint32:
		v, ok := val.(uint32)
		if !ok {
			return fmt.Errorf("expected uint32, got %T", val)
		}
		return writeU32(w, v)
	case ValInt32:
		v, ok := val.(int32)
		if !ok {
			return fmt.Errorf("expected int32, got %T", val)
		}
		return writeU32(w, uint32(v))
	case ValFloat32:
		v, ok := val.(float32)
		if !ok {
			return fmt.Errorf("expected float32, got %T", val)
		}
		return writeU32(w, math.Float32bits(v))
	case ValBool:
		v, ok := val.(bool)
		if !ok {
			return fmt.Errorf("expected bool, got %T", val)
		}
		if v {
			_, err := w.Write([]byte{1})
			return err
		}
		_, err := w.Write([]byte{0})
		return err
	case ValString:
		v, ok := val.(string)
		if !ok {
			return fmt.Errorf("expected string, got %T", val)
		}
		return writeString(w, v)
	case ValUint64:
		v, ok := val.(uint64)
		if !ok {
			return fmt.Errorf("expected uint64, got %T", val)
		}
		return writeU64(w, v)
	case ValInt64:
		v, ok := val.(int64)
		if !ok {
			return fmt.Errorf("expected int64, got %T", val)
		}
		return writeU64(w, uint64(v))
	case ValFloat64:
		v, ok := val.(float64)
		if !ok {
			return fmt.Errorf("expected float64, got %T", val)
		}
		return writeU64(w, math.Float64bits(v))
	default:
		return fmt.Errorf("unsupported GGUF writer value type %d", vt)
	}
}
