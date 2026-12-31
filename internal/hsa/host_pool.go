package hsa

import (
	"sync"
	"unsafe"
)

const (
	hostPoolPageSize      uint64 = 4096
	hostPoolMaxEntryBytes uint64 = 64 * 1024 * 1024
	hostPoolMaxTotalBytes uint64 = 128 * 1024 * 1024
)

func alignHostPoolPage(n uint64) uint64 {
	if n == 0 {
		return hostPoolPageSize
	}
	return (n + hostPoolPageSize - 1) &^ (hostPoolPageSize - 1)
}

func isPooledHostKind(kind BufferKind) bool {
	return kind == BufHostFine || kind == BufKernarg
}

type hostPoolKey struct {
	kind BufferKind
	size uint64
}

type hostPoolCache struct {
	mu         sync.Mutex
	maxEntry   uint64
	maxTotal   uint64
	totalBytes uint64
	buckets    map[hostPoolKey][]unsafe.Pointer
}

func newHostPoolCache(maxEntry, maxTotal uint64) *hostPoolCache {
	return &hostPoolCache{
		maxEntry: maxEntry,
		maxTotal: maxTotal,
		buckets:  make(map[hostPoolKey][]unsafe.Pointer),
	}
}

func (c *hostPoolCache) take(kind BufferKind, allocSize uint64) (unsafe.Pointer, bool) {
	if !isPooledHostKind(kind) || allocSize == 0 || allocSize > c.maxEntry {
		return nil, false
	}
	key := hostPoolKey{kind: kind, size: allocSize}
	c.mu.Lock()
	list := c.buckets[key]
	if len(list) == 0 {
		c.mu.Unlock()
		return nil, false
	}
	ptr := list[len(list)-1]
	c.buckets[key] = list[:len(list)-1]
	c.totalBytes -= allocSize
	c.mu.Unlock()
	return ptr, true
}

func (c *hostPoolCache) put(kind BufferKind, ptr unsafe.Pointer, allocSize uint64) bool {
	if ptr == nil || !isPooledHostKind(kind) || allocSize == 0 || allocSize > c.maxEntry {
		return false
	}
	key := hostPoolKey{kind: kind, size: allocSize}
	c.mu.Lock()
	if c.totalBytes+allocSize > c.maxTotal {
		c.mu.Unlock()
		return false
	}
	c.buckets[key] = append(c.buckets[key], ptr)
	c.totalBytes += allocSize
	c.mu.Unlock()
	return true
}

var globalHostPool = newHostPoolCache(hostPoolMaxEntryBytes, hostPoolMaxTotalBytes)
