package gguf

import (
	"bufio"
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

const metaCacheMagic uint32 = 0x53494D43 // "SIMC"
const metaCacheVersion uint32 = 1

func init() {
	gob.Register([]uint8(nil))
	gob.Register([]int8(nil))
	gob.Register([]uint16(nil))
	gob.Register([]int16(nil))
	gob.Register([]uint32(nil))
	gob.Register([]int32(nil))
	gob.Register([]float32(nil))
	gob.Register([]bool(nil))
	gob.Register([]string(nil))
	gob.Register([]uint64(nil))
	gob.Register([]int64(nil))
	gob.Register([]float64(nil))
	gob.Register([]any(nil))
}

type cachedTensor struct {
	Name       string
	Dims       []uint64
	Type       TensorType
	Offset     uint64
	FileOffset uint64
	SizeBytes  uint64
}

type cachedHeader struct {
	Magic           uint32
	CacheVer        uint32
	AbsPath         string
	FileSize        int64
	MtimeNS         int64
	CtimeNS         int64
	Inode           uint64
	SkipLargeArrays bool
	GGUFVersion     uint32
	Alignment       uint64
	DataOffset      uint64
	Metadata        map[string]any
	Tensors         []cachedTensor
}

func statIdentity(path string, st os.FileInfo) (absPath string, size, mtimeNS, ctimeNS int64, inode uint64) {
	absPath, err := filepath.Abs(path)
	if err != nil {
		absPath = path
	}
	size = st.Size()
	mtimeNS = st.ModTime().UnixNano()
	if sys, ok := st.Sys().(*syscall.Stat_t); ok && sys != nil {
		inode = sys.Ino
		mtimeNS = sys.Mtim.Nano()
		ctimeNS = sys.Ctim.Nano()
	}
	return
}

func metaCacheFilePath(absPath string, size, mtimeNS, ctimeNS int64, inode uint64, skipLarge bool) (string, bool) {
	if os.Getenv("SINFERENCE_DISABLE_META_CACHE") == "1" {
		return "", false
	}
	baseDir := os.Getenv("XDG_CACHE_HOME")
	if baseDir == "" {
		home, err := os.UserHomeDir()
		if err != nil || home == "" {
			return "", false
		}
		baseDir = filepath.Join(home, ".cache")
	}
	dir := filepath.Join(baseDir, "sinference", "gguf-meta")
	key := fmt.Sprintf("v%d|%s|%d|%d|%d|%d|%v", metaCacheVersion, absPath, size, mtimeNS, ctimeNS, inode, skipLarge)
	sum := sha256.Sum256([]byte(key))
	return filepath.Join(dir, hex.EncodeToString(sum[:12])+".gob"), true
}

func tryLoadCachedHeader(path string, st os.FileInfo, f *os.File, opts OpenOptions) (*File, bool) {
	absPath, size, mtimeNS, ctimeNS, inode := statIdentity(path, st)
	cachePath, ok := metaCacheFilePath(absPath, size, mtimeNS, ctimeNS, inode, opts.SkipLargeArrays)
	if !ok {
		return nil, false
	}
	cf, err := os.Open(cachePath)
	if err != nil {
		return nil, false
	}
	defer func() { _ = cf.Close() }()

	var hdr cachedHeader
	if err := gob.NewDecoder(bufio.NewReaderSize(cf, 256<<10)).Decode(&hdr); err != nil {
		return nil, false
	}
	if hdr.Magic != metaCacheMagic || hdr.CacheVer != metaCacheVersion ||
		hdr.AbsPath != absPath || hdr.FileSize != size ||
		hdr.MtimeNS != mtimeNS || hdr.CtimeNS != ctimeNS || hdr.Inode != inode ||
		hdr.SkipLargeArrays != opts.SkipLargeArrays {
		return nil, false
	}

	gf := &File{
		Path:       path,
		Version:    hdr.GGUFVersion,
		Alignment:  hdr.Alignment,
		DataOffset: hdr.DataOffset,
		FileSize:   hdr.FileSize,
		Metadata:   hdr.Metadata,
		Tensors:    make([]*TensorInfo, len(hdr.Tensors)),
		TensorMap:  make(map[string]*TensorInfo, len(hdr.Tensors)),
		f:          f,
	}
	for i, ct := range hdr.Tensors {
		ti := &TensorInfo{
			Name:       ct.Name,
			Dims:       ct.Dims,
			Type:       ct.Type,
			Offset:     ct.Offset,
			FileOffset: ct.FileOffset,
			SizeBytes:  ct.SizeBytes,
			File:       gf,
		}
		gf.Tensors[i] = ti
		gf.TensorMap[ti.Name] = ti
	}
	return gf, true
}

func saveCachedHeader(gf *File, st os.FileInfo, opts OpenOptions) {
	absPath, size, mtimeNS, ctimeNS, inode := statIdentity(gf.Path, st)
	cachePath, ok := metaCacheFilePath(absPath, size, mtimeNS, ctimeNS, inode, opts.SkipLargeArrays)
	if !ok {
		return
	}
	if err := os.MkdirAll(filepath.Dir(cachePath), 0o755); err != nil {
		return
	}
	hdr := cachedHeader{
		Magic:           metaCacheMagic,
		CacheVer:        metaCacheVersion,
		AbsPath:         absPath,
		FileSize:        size,
		MtimeNS:         mtimeNS,
		CtimeNS:         ctimeNS,
		Inode:           inode,
		SkipLargeArrays: opts.SkipLargeArrays,
		GGUFVersion:     gf.Version,
		Alignment:       gf.Alignment,
		DataOffset:      gf.DataOffset,
		Metadata:        gf.Metadata,
		Tensors:         make([]cachedTensor, len(gf.Tensors)),
	}
	for i, ti := range gf.Tensors {
		hdr.Tensors[i] = cachedTensor{
			Name:       ti.Name,
			Dims:       ti.Dims,
			Type:       ti.Type,
			Offset:     ti.Offset,
			FileOffset: ti.FileOffset,
			SizeBytes:  ti.SizeBytes,
		}
	}
	tmpPath := fmt.Sprintf("%s.tmp.%d", cachePath, os.Getpid())
	cf, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return
	}
	bw := bufio.NewWriterSize(cf, 256<<10)
	if err := gob.NewEncoder(bw).Encode(&hdr); err != nil {
		_ = cf.Close()
		_ = os.Remove(tmpPath)
		return
	}
	if err := bw.Flush(); err != nil {
		_ = cf.Close()
		_ = os.Remove(tmpPath)
		return
	}
	if err := cf.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return
	}
	_ = os.Rename(tmpPath, cachePath)
}
