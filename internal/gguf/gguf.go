package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"syscall"
)

const (
	MagicGGUF        uint32 = 0x46554747 // "GGUF" little-endian
	DefaultAlignment uint64 = 32
)

// ValueType matches GGUF v3 metadata value types.
type ValueType uint32

const (
	ValUint8   ValueType = 0
	ValInt8    ValueType = 1
	ValUint16  ValueType = 2
	ValInt16   ValueType = 3
	ValUint32  ValueType = 4
	ValInt32   ValueType = 5
	ValFloat32 ValueType = 6
	ValBool    ValueType = 7
	ValString  ValueType = 8
	ValArray   ValueType = 9
	ValUint64  ValueType = 10
	ValInt64   ValueType = 11
	ValFloat64 ValueType = 12
)

// TensorType matches GGML / GGUF tensor quantization IDs.
type TensorType uint32

const (
	TypeF32     TensorType = 0
	TypeF16     TensorType = 1
	TypeQ4_0    TensorType = 2
	TypeQ4_1    TensorType = 3
	TypeQ5_0    TensorType = 6
	TypeQ5_1    TensorType = 7
	TypeQ8_0    TensorType = 8
	TypeQ8_1    TensorType = 9
	TypeQ2_K    TensorType = 10
	TypeQ3_K    TensorType = 11
	TypeQ4_K    TensorType = 12
	TypeQ5_K    TensorType = 13
	TypeQ6_K    TensorType = 14
	TypeQ8_K    TensorType = 15
	TypeIQ2_XXS TensorType = 16
	TypeIQ2_XS  TensorType = 17
	TypeIQ3_XXS TensorType = 18
	TypeIQ1_S   TensorType = 19
	TypeIQ4_NL  TensorType = 20
	TypeIQ3_S   TensorType = 21
	TypeIQ2_S   TensorType = 22
	TypeIQ4_XS  TensorType = 23
	TypeBF16    TensorType = 30
	TypeQ2_0    TensorType = 42
)

func (t TensorType) String() string {
	switch t {
	case TypeF32:
		return "F32"
	case TypeF16:
		return "F16"
	case TypeQ4_0:
		return "Q4_0"
	case TypeQ4_1:
		return "Q4_1"
	case TypeQ5_0:
		return "Q5_0"
	case TypeQ5_1:
		return "Q5_1"
	case TypeQ8_0:
		return "Q8_0"
	case TypeQ8_1:
		return "Q8_1"
	case TypeQ2_K:
		return "Q2_K"
	case TypeQ3_K:
		return "Q3_K"
	case TypeQ4_K:
		return "Q4_K"
	case TypeQ5_K:
		return "Q5_K"
	case TypeQ6_K:
		return "Q6_K"
	case TypeQ8_K:
		return "Q8_K"
	case TypeIQ2_XXS:
		return "IQ2_XXS"
	case TypeIQ2_XS:
		return "IQ2_XS"
	case TypeIQ4_NL:
		return "IQ4_NL"
	case TypeIQ2_S:
		return "IQ2_S"
	case TypeIQ4_XS:
		return "IQ4_XS"
	case TypeBF16:
		return "BF16"
	case TypeQ2_0:
		return "Q2_0"
	default:
		return fmt.Sprintf("TYPE(%d)", uint32(t))
	}
}

// BlockSpec returns (elements per block QK, bytes per block) for all 10 supported UD-IQ2_XS types (plus F16).
func (t TensorType) BlockSpec() (qk uint64, blockBytes uint64, ok bool) {
	switch t {
	case TypeF32:
		return 1, 4, true
	case TypeF16, TypeBF16:
		return 1, 2, true
	case TypeQ5_0:
		return 32, 22, true
	case TypeQ8_0:
		return 32, 34, true
	case TypeQ6_K:
		return 256, 210, true
	case TypeIQ2_XXS:
		return 256, 66, true
	case TypeIQ4_NL:
		return 32, 18, true
	case TypeIQ2_S:
		return 256, 82, true
	case TypeIQ4_XS:
		return 256, 136, true
	case TypeQ2_0:
		return 64, 18, true
	default:
		return 0, 0, false
	}
}

// TensorInfo describes one tensor in a GGUF file.
type TensorInfo struct {
	Name       string
	Dims       []uint64 // GGUF order: ne0 (innermost/contiguous), ne1, ne2, ne3
	Type       TensorType
	Offset     uint64 // relative to DataOffset
	FileOffset uint64 // absolute file offset (DataOffset + Offset)
	SizeBytes  uint64
	File       *File
}

func (ti *TensorInfo) NumElements() uint64 {
	if len(ti.Dims) == 0 {
		return 0
	}
	n := uint64(1)
	for _, d := range ti.Dims {
		n *= d
	}
	return n
}

func (ti *TensorInfo) RowBytes() (uint64, error) {
	if len(ti.Dims) == 0 {
		return 0, fmt.Errorf("tensor %s has 0 dims", ti.Name)
	}
	qk, bb, ok := ti.Type.BlockSpec()
	if !ok {
		return 0, fmt.Errorf("unsupported tensor type %s", ti.Type)
	}
	if ti.Dims[0]%qk != 0 {
		return 0, fmt.Errorf("tensor %s dim0=%d not divisible by QK=%d", ti.Name, ti.Dims[0], qk)
	}
	return (ti.Dims[0] / qk) * bb, nil
}

// File represents a parsed read-only GGUF v2/v3 file with optional read-only mmap view.
type File struct {
	Path       string
	Version    uint32
	Alignment  uint64
	DataOffset uint64
	FileSize   int64
	Metadata   map[string]any
	Tensors    []*TensorInfo
	TensorMap  map[string]*TensorInfo

	f    *os.File
	mmap []byte
}

type OpenOptions struct {
	SkipLargeArrays bool // if true, skips arrays with > 1024 elements (fast header inspect)
	Mmap            bool // if true, maps the file read-only via syscall.Mmap (zero Go heap copy)
}

func mmapFileReadOnly(f *os.File, path string, size int64) ([]byte, error) {
	if size <= 0 {
		return nil, nil
	}
	mm, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("gguf %s: mmap(%d): %w", path, size, err)
	}
	return mm, nil
}

func readGGUFHeader(r *countingReader, path string) (version uint32, tensorCount, kvCount uint64, err error) {
	magic, err := r.u32()
	if err != nil {
		return 0, 0, 0, fmt.Errorf("gguf %s: read magic: %w", path, err)
	}
	if magic != MagicGGUF {
		return 0, 0, 0, fmt.Errorf("gguf %s: invalid magic 0x%08x", path, magic)
	}
	version, err = r.u32()
	if err != nil {
		return 0, 0, 0, err
	}
	if version < 2 || version > 3 {
		return 0, 0, 0, fmt.Errorf("gguf %s: unsupported version %d", path, version)
	}
	tensorCount, err = r.u64()
	if err != nil {
		return 0, 0, 0, err
	}
	kvCount, err = r.u64()
	if err != nil {
		return 0, 0, 0, err
	}
	return version, tensorCount, kvCount, nil
}

func readTensorInfo(r *countingReader, gf *File, idx uint64) (*TensorInfo, error) {
	name, err := r.str()
	if err != nil {
		return nil, fmt.Errorf("gguf %s: tensor[%d] name: %w", gf.Path, idx, err)
	}
	ndims, err := r.u32()
	if err != nil {
		return nil, err
	}
	dims := make([]uint64, ndims)
	for d := range ndims {
		dims[d], err = r.u64()
		if err != nil {
			return nil, err
		}
	}
	tt, err := r.u32()
	if err != nil {
		return nil, err
	}
	off, err := r.u64()
	if err != nil {
		return nil, err
	}
	ti := &TensorInfo{
		Name:   name,
		Dims:   dims,
		Type:   TensorType(tt),
		Offset: off,
		File:   gf,
	}
	if qk, bb, ok := ti.Type.BlockSpec(); ok && len(dims) > 0 && dims[0]%qk == 0 {
		rows := uint64(1)
		for _, d := range dims[1:] {
			rows *= d
		}
		ti.SizeBytes = (dims[0] / qk) * bb * rows
	}
	return ti, nil
}

func Open(path string, opts OpenOptions) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}

	// Fast-path persistent metadata cache keyed by (absPath, size, mtime, inode, ctime, SkipLargeArrays) (Spec §4.2 #6).
	if gf, ok := tryLoadCachedHeader(path, st, f, opts); ok {
		if opts.Mmap {
			mm, err := mmapFileReadOnly(f, path, gf.FileSize)
			if err != nil {
				_ = f.Close()
				return nil, err
			}
			gf.mmap = mm
		}
		return gf, nil
	}

	r := &countingReader{br: bufio.NewReaderSize(f, 1<<20)}
	version, tensorCount, kvCount, err := readGGUFHeader(r, path)
	if err != nil {
		_ = f.Close()
		return nil, err
	}

	gf := &File{
		Path:      path,
		Version:   version,
		Alignment: DefaultAlignment,
		FileSize:  st.Size(),
		Metadata:  make(map[string]any, kvCount),
		Tensors:   make([]*TensorInfo, 0, tensorCount),
		TensorMap: make(map[string]*TensorInfo, tensorCount),
		f:         f,
	}
	if err := readMetadataKVs(r, gf, kvCount, opts.SkipLargeArrays); err != nil {
		_ = f.Close()
		return nil, err
	}
	if a, ok := gf.Uint64("general.alignment"); ok && a > 0 {
		gf.Alignment = a
	}
	for i := range tensorCount {
		ti, err := readTensorInfo(r, gf, i)
		if err != nil {
			_ = f.Close()
			return nil, err
		}
		gf.Tensors = append(gf.Tensors, ti)
		gf.TensorMap[ti.Name] = ti
	}

	pos := r.n
	if rem := pos % gf.Alignment; rem != 0 {
		pos += gf.Alignment - rem
	}
	gf.DataOffset = pos
	for _, ti := range gf.Tensors {
		ti.FileOffset = gf.DataOffset + ti.Offset
	}
	saveCachedHeader(gf, st, opts)

	if opts.Mmap {
		mm, err := mmapFileReadOnly(f, path, gf.FileSize)
		if err != nil {
			_ = f.Close()
			return nil, err
		}
		gf.mmap = mm
	}
	return gf, nil
}

func readMetadataKVs(r *countingReader, gf *File, kvCount uint64, skipLarge bool) error {
	for i := range kvCount {
		key, err := r.str()
		if err != nil {
			return fmt.Errorf("gguf %s: kv[%d] key: %w", gf.Path, i, err)
		}
		vtype, err := r.u32()
		if err != nil {
			return fmt.Errorf("gguf %s: kv %q type: %w", gf.Path, key, err)
		}
		val, err := r.val(ValueType(vtype), skipLarge)
		if err != nil {
			return fmt.Errorf("gguf %s: kv %q val: %w", gf.Path, key, err)
		}
		gf.Metadata[key] = val
	}
	return nil
}

func (gf *File) Close() error {
	if gf == nil {
		return nil
	}
	if gf.mmap != nil {
		_ = syscall.Munmap(gf.mmap)
		gf.mmap = nil
	}
	if gf.f != nil {
		err := gf.f.Close()
		gf.f = nil
		return err
	}
	return nil
}

// RawBytes returns a zero-copy mmap slice for tensor ti (requires OpenOptions.Mmap == true).
func (gf *File) RawBytes(ti *TensorInfo) ([]byte, error) {
	if gf.mmap == nil {
		return nil, fmt.Errorf("gguf %s: not mmapped", gf.Path)
	}
	end := ti.FileOffset + ti.SizeBytes
	if end > uint64(len(gf.mmap)) {
		return nil, fmt.Errorf("gguf %s: tensor %s [%d:%d] out of file bounds %d", gf.Path, ti.Name, ti.FileOffset, end, len(gf.mmap))
	}
	return gf.mmap[ti.FileOffset:end], nil
}

// ReadAt reads directly via pread from the underlying file without polluting Go heap with full tensor copies.
func (gf *File) ReadAt(p []byte, off int64) (int, error) {
	return gf.f.ReadAt(p, off)
}

func (gf *File) String(key string) (string, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

func (gf *File) Uint64(key string) (uint64, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case uint64:
		return x, true
	case uint32:
		return uint64(x), true
	case uint16:
		return uint64(x), true
	case uint8:
		return uint64(x), true
	case int64:
		return uint64(x), true
	case int32:
		return uint64(x), true
	default:
		return 0, false
	}
}

func (gf *File) Float64(key string) (float64, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return 0, false
	}
	switch x := v.(type) {
	case float32:
		return float64(x), true
	case float64:
		return x, true
	default:
		return 0, false
	}
}

func (gf *File) Uint64Slice(key string) ([]uint64, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	switch a := v.(type) {
	case []uint64:
		return a, true
	case []uint32:
		out := make([]uint64, len(a))
		for i, x := range a {
			out[i] = uint64(x)
		}
		return out, true
	case []int32:
		out := make([]uint64, len(a))
		for i, x := range a {
			out[i] = uint64(x)
		}
		return out, true
	case []int64:
		out := make([]uint64, len(a))
		for i, x := range a {
			out[i] = uint64(x)
		}
		return out, true
	default:
		return nil, false
	}
}

func (gf *File) StringSlice(key string) ([]string, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	s, ok := v.([]string)
	return s, ok
}

func (gf *File) Int32Slice(key string) ([]int32, bool) {
	v, ok := gf.Metadata[key]
	if !ok {
		return nil, false
	}
	s, ok := v.([]int32)
	return s, ok
}

type countingReader struct {
	br *bufio.Reader
	n  uint64
}

func (r *countingReader) readFull(b []byte) error {
	n, err := io.ReadFull(r.br, b)
	r.n += uint64(n)
	return err
}

func (r *countingReader) skip(n uint64) error {
	for n > 0 {
		step := int(n)
		if n > 1<<20 {
			step = 1 << 20
		}
		d, err := r.br.Discard(step)
		r.n += uint64(d)
		if err != nil {
			return err
		}
		n -= uint64(d)
	}
	return nil
}

func (r *countingReader) u8() (uint8, error) {
	b, err := r.br.ReadByte()
	if err == nil {
		r.n++
	}
	return b, err
}

func (r *countingReader) u16() (uint16, error) {
	var b [2]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

func (r *countingReader) u32() (uint32, error) {
	var b [4]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (r *countingReader) u64() (uint64, error) {
	var b [8]byte
	if err := r.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (r *countingReader) str() (string, error) {
	ln, err := r.u64()
	if err != nil {
		return "", err
	}
	if ln > 64<<20 {
		return "", fmt.Errorf("string length too large: %d", ln)
	}
	b := make([]byte, ln)
	if err := r.readFull(b); err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *countingReader) skipStr() error {
	ln, err := r.u64()
	if err != nil {
		return err
	}
	return r.skip(ln)
}

func (r *countingReader) val(vt ValueType, skipLarge bool) (any, error) {
	switch vt {
	case ValUint8:
		return r.u8()
	case ValInt8:
		v, err := r.u8()
		return int8(v), err
	case ValUint16:
		return r.u16()
	case ValInt16:
		v, err := r.u16()
		return int16(v), err
	case ValUint32:
		return r.u32()
	case ValInt32:
		v, err := r.u32()
		return int32(v), err
	case ValFloat32:
		v, err := r.u32()
		return math.Float32frombits(v), err
	case ValBool:
		v, err := r.u8()
		return v != 0, err
	case ValString:
		return r.str()
	case ValUint64:
		return r.u64()
	case ValInt64:
		v, err := r.u64()
		return int64(v), err
	case ValFloat64:
		v, err := r.u64()
		return math.Float64frombits(v), err
	case ValArray:
		return r.readArray(skipLarge)
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", vt)
	}
}

func (r *countingReader) skipArray(elemType ValueType, cnt uint64) (any, bool, error) {
	switch elemType {
	case ValUint8, ValInt8, ValBool:
		return fmt.Sprintf("<skipped array[%d] of %d>", cnt, elemType), true, r.skip(cnt)
	case ValUint16, ValInt16:
		return fmt.Sprintf("<skipped array[%d] of %d>", cnt, elemType), true, r.skip(cnt * 2)
	case ValUint32, ValInt32, ValFloat32:
		return fmt.Sprintf("<skipped array[%d] of %d>", cnt, elemType), true, r.skip(cnt * 4)
	case ValUint64, ValInt64, ValFloat64:
		return fmt.Sprintf("<skipped array[%d] of %d>", cnt, elemType), true, r.skip(cnt * 8)
	case ValString:
		for range cnt {
			if err := r.skipStr(); err != nil {
				return nil, true, err
			}
		}
		return fmt.Sprintf("<skipped string[%d]>", cnt), true, nil
	default:
		return nil, false, nil
	}
}

func (r *countingReader) readArray(skipLarge bool) (any, error) {
	et, err := r.u32()
	if err != nil {
		return nil, err
	}
	cnt, err := r.u64()
	if err != nil {
		return nil, err
	}
	elemType := ValueType(et)
	if skipLarge && cnt > 1024 {
		if skipped, ok, err := r.skipArray(elemType, cnt); ok {
			return skipped, err
		}
	}
	switch elemType {
	case ValUint32:
		return readSlice(cnt, r.u32)
	case ValInt32:
		return readSlice(cnt, func() (int32, error) {
			v, err := r.u32()
			return int32(v), err
		})
	case ValUint64:
		return readSlice(cnt, r.u64)
	case ValInt64:
		return readSlice(cnt, func() (int64, error) {
			v, err := r.u64()
			return int64(v), err
		})
	case ValFloat32:
		return readSlice(cnt, func() (float32, error) {
			v, err := r.u32()
			return math.Float32frombits(v), err
		})
	case ValString:
		return readSlice(cnt, r.str)
	default:
		return readSlice(cnt, func() (any, error) { return r.val(elemType, skipLarge) })
	}
}

func readSlice[T any](cnt uint64, readFn func() (T, error)) ([]T, error) {
	out := make([]T, cnt)
	var err error
	for i := range cnt {
		if out[i], err = readFn(); err != nil {
			return nil, err
		}
	}
	return out, nil
}
