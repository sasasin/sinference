package engine

import (
	"encoding/binary"
	"os"
	"sync"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

const (
	SegmentBytes = 512 * 1024 * 1024 // 512 MiB discrete BDA / off-heap mmap segment
	madvHugePage = 14
)

type ExpertTier uint8

const (
	TierSSD   ExpertTier = 0 // Tier 3 fallback Shard 2 mmap / SSD demand-paging
	TierRAM   ExpertTier = 1 // Tier 2 off-heap 512 MiB HugePage mmap complement pool
	TierSpill ExpertTier = 2 // Tier 2b unpinned 4 KiB anon mmap D2H spill pool (hotter than regular RAM)
	TierVRAM  ExpertTier = 3 // Tier 1 discrete 512 MiB BDA VkBuffer segment
)

// ExpertLoc tracks O(1) location of a single (layer, expert) blob across the 3 tiers.
type ExpertLoc struct {
	Tier     ExpertTier
	SegIdx   int
	Offset   uint64
	GateType gguf.TensorType
	DownType gguf.TensorType
	GateSize uint64
	UpSize   uint64
	DownSize uint64

	// Tier 1 VRAM BDA addresses (valid when Tier == TierVRAM)
	BDAGate uint64
	BDAUp   uint64
	BDADown uint64

	// Tier 2 / fallback host pointers (valid when Tier != TierVRAM)
	PtrGate unsafe.Pointer
	PtrUp   unsafe.Pointer
	PtrDown unsafe.Pointer
}

// ExpertProfileEntry is a single (layer, expert) hotness rank from expert-profile.bin.
type ExpertProfileEntry struct {
	Layer  uint16
	Expert uint16
}

// LoadExpertProfile reads the 24,576-entry hotness order from expert-profile.bin (or generates layer-order fallback).
func LoadExpertProfile(path string, numLayers, numExperts int) ([]ExpertProfileEntry, error) {
	total := numLayers * numExperts
	if path != "" {
		data, err := os.ReadFile(path)
		if err == nil && len(data) >= 24+total*4 && string(data[0:4]) == "STRP" {
			out := make([]ExpertProfileEntry, total)
			for i := 0; i < total; i++ {
				off := 24 + i*4
				out[i] = ExpertProfileEntry{
					Layer:  binary.LittleEndian.Uint16(data[off : off+2]),
					Expert: binary.LittleEndian.Uint16(data[off+2 : off+4]),
				}
			}
			return out, nil
		}
	}
	// Fallback deterministic order
	out := make([]ExpertProfileEntry, 0, total)
	for l := 0; l < numLayers; l++ {
		for e := 0; e < numExperts; e++ {
			out = append(out, ExpertProfileEntry{Layer: uint16(l), Expert: uint16(e)})
		}
	}
	return out, nil
}

// SaveExpertProfile atomically writes a hotness-ranked expert profile in the exact "STRP" binary format
// accepted by LoadExpertProfile (enabling --adapt-profile-save reload on next startup).
func SaveExpertProfile(path string, entries []ExpertProfileEntry, numLayers, numExperts int) error {
	if path == "" {
		return nil
	}
	buf := make([]byte, 24+len(entries)*4)
	copy(buf[0:4], "STRP")
	binary.LittleEndian.PutUint32(buf[4:8], 1) // version
	binary.LittleEndian.PutUint32(buf[8:12], uint32(numLayers))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(numExperts))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(len(entries)))
	binary.LittleEndian.PutUint32(buf[20:24], 0)
	for i, ent := range entries {
		off := 24 + i*4
		binary.LittleEndian.PutUint16(buf[off:off+2], ent.Layer)
		binary.LittleEndian.PutUint16(buf[off+2:off+4], ent.Expert)
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// VRAMSegment is one independent 512 MiB BDA VkBuffer segment (Phase 0 Locked Decision #2).
type VRAMSegment struct {
	Buf  *vk.Buffer
	Used uint64
}

// RAMSegment is one independent 512 MiB off-heap anonymous mmap segment (zero Go GC heap pressure).
// When shrunk to Tier 3 SSD under SysRAM pressure, Mem is nil while Plan preserves its profile-ordered
// complement experts for O_DIRECT FASTLOAD recovery on grow_ram.
type RAMSegment struct {
	Mem  []byte
	Used uint64
	Plan []expertPlanEntry
}

// spillExpertItem records one expert's verbatim offset inside a contiguous SpillSegment
// so reclaimAutoSpilledPrefillVRAM can stream the entire 512 MiB segment back to VRAM in one shot.
type spillExpertItem struct {
	flat int
	off  uint64
	aG   uint64
	aU   uint64
}

// SpillSegment is one unpinned 4 KiB anonymous mmap segment holding D2H-evicted hot VRAM experts
// (Phase 0 Lock #3: NO MADV_HUGEPAGE and NO Vulkan host import -> 0 ms AMDGPU/KFD eviction stall).
type SpillSegment struct {
	ID         int
	Mem        []byte
	Cap        uint64
	Used       uint64
	LiveCount  int
	TotalCount int
	Contiguous bool
	Items      []spillExpertItem
}

// AllocUnpinnedSpillSegment allocates an unpinned 4 KiB anonymous mmap segment of sizeBytes (rounded up to 4 KiB).
func AllocUnpinnedSpillSegment(id int, sizeBytes uint64) (*SpillSegment, error) {
	if sizeBytes == 0 {
		sizeBytes = 4096
	}
	aligned := (sizeBytes + 4095) &^ 4095
	b, err := syscall.Mmap(-1, 0, int(aligned), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	return &SpillSegment{
		ID:  id,
		Mem: b,
		Cap: aligned,
	}, nil
}

func (s *SpillSegment) Free() {
	if s != nil && s.Mem != nil {
		_ = syscall.Munmap(s.Mem)
		s.Mem = nil
	}
}

// StagingUploader uploads data to pure DEVICE_LOCAL VRAM using a reusable 64 MiB ReBAR staging buffer + BDA CopyVec4Shader (28.3 GB/s).
type StagingUploader struct {
	ctx      *vk.Context
	pool     *vk.CommandPool
	cb       *vk.CommandBuffer
	copyPipe *vk.ComputePipeline
	stageBuf *vk.Buffer
	stageMem []byte
}

func NewStagingUploader(ctx *vk.Context) (*StagingUploader, error) {
	const stageSz = 64 * 1024 * 1024
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return nil, err
	}
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		ctx.DestroyCommandPool(pool)
		return nil, err
	}
	copyPipe, err := ctx.CreateComputePipeline(spirv.CopyVec4Shader(256), uint32(unsafe.Sizeof(spirv.CopyVec4PushConst{})), 32)
	if err != nil {
		ctx.DestroyCommandPool(pool)
		return nil, err
	}
	stageBuf, err := ctx.CreateBuffer(stageSz, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		ctx.DestroyComputePipeline(copyPipe)
		ctx.DestroyCommandPool(pool)
		return nil, err
	}
	ptr, err := ctx.MapBuffer(stageBuf)
	if err != nil {
		ctx.DestroyBuffer(stageBuf)
		ctx.DestroyComputePipeline(copyPipe)
		ctx.DestroyCommandPool(pool)
		return nil, err
	}
	return &StagingUploader{
		ctx:      ctx,
		pool:     pool,
		cb:       cb,
		copyPipe: copyPipe,
		stageBuf: stageBuf,
		stageMem: unsafe.Slice((*byte)(ptr), stageSz),
	}, nil
}

func (u *StagingUploader) Close() {
	if u == nil {
		return
	}
	u.ctx.DestroyBuffer(u.stageBuf)
	u.ctx.DestroyComputePipeline(u.copyPipe)
	u.ctx.DestroyCommandPool(u.pool)
}

// Upload copies src bytes to dstBuf at dstOff (dstOff and len(src) padded to 16 bytes when copying via CopyVec4).
func (u *StagingUploader) Upload(dstBuf *vk.Buffer, dstOff uint64, src []byte) error {
	chunkMax := len(u.stageMem)
	for off := 0; off < len(src); off += chunkMax {
		end := off + chunkMax
		if end > len(src) {
			end = len(src)
		}
		n := end - off
		copy(u.stageMem[:n], src[off:end])
		// Align copy length up to 16 bytes for CopyVec4Shader
		aligned := (n + 15) &^ 15
		if aligned > n {
			for i := n; i < aligned; i++ {
				u.stageMem[i] = 0
			}
		}
		pc := spirv.CopyVec4PushConst{
			SrcAddr: u.stageBuf.BDA,
			DstAddr: dstBuf.BDA + dstOff + uint64(off),
			Count:   uint32(aligned / 16),
			Stride:  512 * 256,
		}
		if err := u.ctx.BeginCmd(u.cb, vk.CmdUsageOneTime); err != nil {
			return err
		}
		u.ctx.CmdBindDispatch(u.cb, u.copyPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 512, 1, 1)
		if err := u.ctx.EndCmd(u.cb); err != nil {
			return err
		}
		if err := u.ctx.SubmitAndWait(0, u.cb); err != nil {
			return err
		}
	}
	return nil
}

// UploadNewBuffer allocates a DEVICE_LOCAL BDA buffer and uploads src into it.
func (u *StagingUploader) UploadNewBuffer(src []byte) (*vk.Buffer, error) {
	sz := uint64((len(src) + 63) &^ 63)
	if sz == 0 {
		sz = 64
	}
	buf, err := u.ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		buf, err = u.ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			return nil, err
		}
	}
	if err := u.Upload(buf, 0, src); err != nil {
		u.ctx.DestroyBuffer(buf)
		return nil, err
	}
	return buf, nil
}

// AllocRAMSegment allocates one 512 MiB off-heap anonymous mmap segment with MADV_HUGEPAGE and touches pages in parallel.
func AllocRAMSegment(touchWorkers int) (*RAMSegment, error) {
	b, err := syscall.Mmap(-1, 0, SegmentBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&b[0])), uintptr(SegmentBytes), uintptr(madvHugePage))
	if touchWorkers > 0 {
		const page = 4096
		chunk := ((SegmentBytes / touchWorkers) + page - 1) &^ (page - 1)
		var wg sync.WaitGroup
		for w := 0; w < touchWorkers; w++ {
			s := w * chunk
			if s >= SegmentBytes {
				break
			}
			e := s + chunk
			if e > SegmentBytes {
				e = SegmentBytes
			}
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				for i := start; i < end; i += page {
					b[i] = 0
				}
			}(s, e)
		}
		wg.Wait()
	}
	return &RAMSegment{Mem: b}, nil
}

func (s *RAMSegment) Free() {
	if s != nil && s.Mem != nil {
		_ = syscall.Munmap(s.Mem)
		s.Mem = nil
	}
}

func align64(n uint64) uint64 {
	return (n + 63) &^ 63
}
