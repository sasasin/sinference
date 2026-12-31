package iouring

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/testutil"
)

func TestPLESlabCacheBasicShrinkGrowAndRace(t *testing.T) {
	sc, err := NewPLESlabCache(PLECacheConfig{
		RowBytes: 90,
		MaxMiB:   512, // 4 slabs max (2x 2g, 2x 3g)
	})
	if err != nil {
		t.Fatalf("NewPLESlabCache: %v", err)
	}
	defer sc.Close()

	st0 := sc.Stats()
	if !st0.Enabled || st0.Slabs != 0 || st0.MaxSlabs != 4 || st0.LimitSlabs != 2 {
		t.Fatalf("unexpected initial stats: %+v", st0)
	}

	// Insert deterministic 8-row sets into both 2g and 3g pools
	sb := 90 * 8
	makePayload := func(seed uint64) []byte {
		b := make([]byte, sb)
		for i := 0; i < sb; i += 8 {
			binary.LittleEndian.PutUint64(b[i:i+8], seed+uint64(i))
		}
		return b
	}

	sc.mu.Lock()
	for i := uint64(1); i <= 500; i++ {
		sc.pool2.insertLocked(i*13, makePayload(i*101), 0)
		sc.pool3.insertLocked(i*17, makePayload(i*203), 0)
	}
	sc.mu.Unlock()

	st1 := sc.Stats()
	if st1.Slabs2g != 1 || st1.Slabs3g != 1 || st1.Slabs != 2 || st1.DataBytes != 2*PLESlabBytes {
		t.Fatalf("expected 1+1 slabs allocated lazily, got %+v", st1)
	}

	// Concurrent RLock readers (-race check!)
	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			dst := make([]byte, sb)
			for r := 0; r < 5; r++ {
				for i := uint64(1); i <= 500; i++ {
					sc.mu.RLock()
					ok2 := sc.pool2.lookupRLocked(i*13, dst)
					if !ok2 || !bytes.Equal(dst, makePayload(i*101)) {
						sc.mu.RUnlock()
						t.Errorf("w=%d 2g lookup(%d) mismatch ok=%v", wid, i, ok2)
						return
					}
					ok3 := sc.pool3.lookupRLocked(i*17, dst)
					if !ok3 || !bytes.Equal(dst, makePayload(i*203)) {
						sc.mu.RUnlock()
						t.Errorf("w=%d 3g lookup(%d) mismatch ok=%v", wid, i, ok3)
						return
					}
					// Miss probe must return false without error
					if sc.pool2.lookupRLocked(0xdeadbeef0000+i, dst) {
						sc.mu.RUnlock()
						t.Errorf("unexpected hit on absent key")
						return
					}
					sc.mu.RUnlock()
				}
			}
		}(w)
	}
	wg.Wait()

	// Shrink 1 slab -> MUST evict 3-gram first, preserving 2-gram!
	shrunk, freed := sc.ShrinkSlabs(1)
	if shrunk != 1 || freed == 0 || freed > PLESlabBytes {
		t.Fatalf("ShrinkSlabs(1) = (%d, %d), want (1, 1..%d)", shrunk, freed, PLESlabBytes)
	}
	st2 := sc.Stats()
	if st2.Slabs3g != 0 || st2.Slabs2g != 1 {
		t.Fatalf("ShrinkSlabs(1) should drop 3g first and preserve 2g: got %+v", st2)
	}
	dst := make([]byte, sb)
	sc.mu.RLock()
	if !sc.pool2.lookupRLocked(13, dst) || !bytes.Equal(dst, makePayload(101)) {
		sc.mu.RUnlock()
		t.Fatalf("2g entry lost after 3g shrink")
	}
	if sc.pool3.lookupRLocked(17, dst) {
		sc.mu.RUnlock()
		t.Fatalf("3g entry still hit after 3g slab munmap")
	}
	sc.mu.RUnlock()

	// Shrink remaining slab -> 0 slabs & index cold (0 MappedBytes)
	shrunk2, _ := sc.ShrinkSlabs(4)
	if shrunk2 != 1 {
		t.Fatalf("second ShrinkSlabs(4) = %d, want 1", shrunk2)
	}
	st3 := sc.Stats()
	if st3.Slabs != 0 || st3.MappedBytes != 0 {
		t.Fatalf("expected 0 slabs & 0 mapped bytes at floor, got %+v", st3)
	}
}

func TestPLESlabCacheDemandGrowAndSaturation(t *testing.T) {
	sc, err := NewPLESlabCache(PLECacheConfig{
		RowBytes: 320, // BF16 -> 52,428 slots/slab (fast to fill in unit test)
		MaxMiB:   768, // 6 slabs max (3x 2g, 3x 3g)
	})
	if err != nil {
		t.Fatalf("NewPLESlabCache: %v", err)
	}
	defer sc.Close()

	// Initially empty -> MUST NOT request grow (demand-driven!)
	if st := sc.Stats(); st.CanGrow {
		t.Fatalf("empty cache must not report CanGrow=true")
	}
	if g, _ := sc.GrowOneSlab(); g != 0 {
		t.Fatalf("GrowOneSlab on empty cache = %d, want 0", g)
	}

	// Fill 1 slab of pool2 past capacity so slab recycling / evictions occur
	sb := 320 * 8
	payload := make([]byte, sb)
	sc.mu.Lock()
	for i := uint64(1); i <= 65000; i++ {
		binary.LittleEndian.PutUint64(payload[0:8], i)
		sc.pool2.insertLocked(i*31+7, payload, 0)
	}
	sc.mu.Unlock()

	st := sc.Stats()
	if !st.CanGrow || st.Evictions == 0 {
		t.Fatalf("expected CanGrow=true after eviction pressure, got %+v", st)
	}
	g, kind := sc.GrowOneSlab()
	if g != 1 || kind != "2g" {
		t.Fatalf("GrowOneSlab = (%d, %q), want (1, 2g)", g, kind)
	}
	if sc.pool2.limitSlabs != 2 {
		t.Fatalf("pool2.limitSlabs = %d, want 2", sc.pool2.limitSlabs)
	}
	// Right after grow (before new slab fills & evicts), CanGrow must turn false!
	if sc.Stats().CanGrow {
		t.Fatalf("CanGrow should be false immediately after grow before new slab is utilized")
	}
}

func TestPLESlabCachePersistenceAndMismatchSafety(t *testing.T) {
	dir := t.TempDir()
	cachePath := filepath.Join(dir, "ple-cache.bin")

	meta := PLECacheMeta{
		PLEType:     uint32(gguf.TypeIQ4_NL),
		RowBytes:    90,
		PLEFileSize: 28_800_138_432,
		ConfigHash:  ComputePLEConfigHash(248044, []uint64{11, 22, 33}, []uint64{100, 200}, []uint64{0, 100}),
	}

	sc1, err := NewPLESlabCache(PLECacheConfig{RowBytes: 90, MaxMiB: 512})
	if err != nil {
		t.Fatalf("NewPLESlabCache: %v", err)
	}
	defer sc1.Close()

	sb := 90 * 8
	makePayload := func(seed uint64) []byte {
		b := make([]byte, sb)
		for i := 0; i < sb; i += 8 {
			binary.LittleEndian.PutUint64(b[i:i+8], seed^uint64(i*7))
		}
		return b
	}
	sc1.mu.Lock()
	for i := uint64(1); i <= 1200; i++ {
		sc1.pool2.insertLocked(i*97, makePayload(i+1000), uint8(i%4))
		sc1.pool3.insertLocked(i*131, makePayload(i+5000), uint8(i%4))
	}
	sc1.mu.Unlock()

	saved, written, err := sc1.SaveFile(cachePath, 16, meta)
	if err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	if saved != 2400 || written <= plePersistHeaderSize {
		t.Fatalf("SaveFile = (%d, %d), want 2400 sets", saved, written)
	}
	if sc1.InsertsSinceLastSave() != 0 {
		t.Fatalf("InsertsSinceLastSave after SaveFile = %d, want 0", sc1.InsertsSinceLastSave())
	}

	// 1. Load with matching meta -> exact bit-identical recovery
	sc2, err := NewPLESlabCache(PLECacheConfig{RowBytes: 90, MaxMiB: 512})
	if err != nil {
		t.Fatalf("NewPLESlabCache(2): %v", err)
	}
	defer sc2.Close()

	var cancel atomic.Bool
	loaded, reason, err := sc2.LoadFile(cachePath, 256<<20, meta, &cancel)
	if err != nil || reason != "" || loaded != 2400 {
		t.Fatalf("LoadFile = (%d, %q, %v), want (2400, \"\", nil)", loaded, reason, err)
	}
	dst := make([]byte, sb)
	sc2.mu.RLock()
	for i := uint64(1); i <= 1200; i++ {
		if !sc2.pool2.lookupRLocked(i*97, dst) || !bytes.Equal(dst, makePayload(i+1000)) {
			sc2.mu.RUnlock()
			t.Fatalf("reloaded 2g key %d mismatch", i)
		}
		if !sc2.pool3.lookupRLocked(i*131, dst) || !bytes.Equal(dst, makePayload(i+5000)) {
			sc2.mu.RUnlock()
			t.Fatalf("reloaded 3g key %d mismatch", i)
		}
	}
	sc2.mu.RUnlock()

	// 2. Load with mismatched PLEType / ConfigHash -> safely ignored without error
	badMeta := meta
	badMeta.PLEType = uint32(gguf.TypeQ8_0)
	sc3, _ := NewPLESlabCache(PLECacheConfig{RowBytes: 90, MaxMiB: 512})
	defer sc3.Close()
	loadedBad, reasonBad, errBad := sc3.LoadFile(cachePath, 256<<20, badMeta, &cancel)
	if errBad != nil || loadedBad != 0 || reasonBad == "" {
		t.Fatalf("mismatched LoadFile = (%d, %q, %v), want (0, non-empty reason, nil)", loadedBad, reasonBad, errBad)
	}
}

func TestPLEReaderReadSetsAndReadSetsCompactBitExact(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping model-dependent test in -short mode")
	}
	variants := []string{"IQ4_NL", "Q8_0", "BF16"}
	tested := 0
	for _, v := range variants {
		p := testutil.PLEForQuant(v)
		if _, err := os.Stat(p); err != nil {
			if v == "IQ4_NL" {
				p = testutil.PLE()
				if _, err2 := os.Stat(p); err2 != nil {
					continue
				}
			} else {
				continue
			}
		}
		tested++
		t.Run(v, func(t *testing.T) {
			gf, err := gguf.Open(p, gguf.OpenOptions{SkipLargeArrays: true})
			if err != nil {
				t.Fatal(err)
			}
			defer gf.Close()
			ti := gf.TensorMap["per_layer_token_embd.weight"]
			rb, err := gguf.ValidatePLETensor(ti)
			if err != nil {
				t.Fatal(err)
			}
			numRows := ti.Dims[1]
			headSizes := make([]uint64, 16)
			headOffsets := make([]uint64, 16)
			perHead := numRows / 16
			for h := 0; h < 16; h++ {
				headSizes[h] = perHead - uint64(h*7)
				headOffsets[h] = uint64(h) * perHead
			}

			pr, err := NewPLEReader(p, ti.FileOffset, rb, 64)
			if err != nil {
				t.Fatal(err)
			}
			defer pr.Close()
			sc, err := NewPLESlabCache(PLECacheConfig{RowBytes: rb, MaxMiB: 512})
			if err != nil {
				t.Fatal(err)
			}
			pr.SetSlabCache(sc)

			// T=96 with 60 unique 2g + 80 unique 3g = 1120 missed rows (>512 -> exercises multi-worker compactPool path!)
			const T = 96
			keys2 := make([]uint64, T)
			keys3 := make([]uint64, T)
			allRows := make([]uint64, T*16)
			for i := 0; i < T; i++ {
				keys2[i] = uint64((i%60)*999983 + 12345)
				keys3[i] = uint64((i%80)*777767 + 54321)
				for h := 0; h < 8; h++ {
					allRows[i*16+h] = headOffsets[h] + (keys2[i] % headSizes[h])
				}
				for h := 8; h < 16; h++ {
					allRows[i*16+h] = headOffsets[h] + (keys3[i] % headSizes[h])
				}
			}

			ref := make([]byte, T*16*int(rb))
			if err := pr.ReadRows(allRows, ref); err != nil {
				t.Fatalf("ref ReadRows: %v", err)
			}

			// 1. Cold ReadSetsCompact (>512 missed rows -> exercises compactPool & fills slab cache)
			uRaw1, mapIdx1, uCnt1, err := pr.ReadSetsCompact(keys2, keys3, headSizes, headOffsets)
			if err != nil {
				t.Fatalf("cold ReadSetsCompact: %v", err)
			}
			sc.WaitPendingInserts()
			if uCnt1 != (60+80)*8 || len(mapIdx1) != T*16 {
				t.Fatalf("unexpected cold ReadSetsCompact counts: uCnt=%d len(mapIdx)=%d", uCnt1, len(mapIdx1))
			}
			for i := 0; i < T*16; i++ {
				u := int(mapIdx1[i])
				if !bytes.Equal(uRaw1[u*int(rb):(u+1)*int(rb)], ref[i*int(rb):(i+1)*int(rb)]) {
					t.Fatalf("cold ReadSetsCompact row %d mismatch", i)
				}
			}

			// 2. Warm ReadSetsCompact (100% cache hit -> parallel RLock lookup)
			uRaw2, mapIdx2, _, err := pr.ReadSetsCompact(keys2, keys3, headSizes, headOffsets)
			if err != nil {
				t.Fatalf("warm ReadSetsCompact: %v", err)
			}
			for i := 0; i < T*16; i++ {
				u := int(mapIdx2[i])
				if !bytes.Equal(uRaw2[u*int(rb):(u+1)*int(rb)], ref[i*int(rb):(i+1)*int(rb)]) {
					t.Fatalf("warm ReadSetsCompact row %d mismatch", i)
				}
			}

			// 3. Warm ReadSets (Decode path, 100% hit) + Cold ReadSets (new keys -> miss path)
			got := make([]byte, T*16*int(rb))
			if err := pr.ReadSets(keys2, keys3, headSizes, headOffsets, got); err != nil {
				t.Fatalf("warm ReadSets: %v", err)
			}
			if !bytes.Equal(got, ref) {
				t.Fatalf("warm ReadSets mismatch against ReadRows")
			}

			if sc.Stats().Hits == 0 {
				t.Fatalf("expected cache hits, got %+v", sc.Stats())
			}

			// 4. ReadSetsCompactStaged (off-heap 2-slot staging + compact [T*2] SetMap) matches ref bit-for-bit!
			staged, err := pr.ReadSetsCompactStaged(keys2, keys3, headSizes, headOffsets)
			if err != nil {
				t.Fatalf("ReadSetsCompactStaged: %v", err)
			}
			if len(staged.SetMap) != T*2 {
				staged.Release()
				t.Fatalf("SetMap len=%d, want %d", len(staged.SetMap), T*2)
			}
			for tok := 0; tok < T; tok++ {
				s2 := int(staged.SetMap[tok*2+0])
				s3 := int(staged.SetMap[tok*2+1])
				for h := 0; h < 8; h++ {
					u := s2*8 + h
					if !bytes.Equal(staged.UniqRaw[u*int(rb):(u+1)*int(rb)], ref[(tok*16+h)*int(rb):(tok*16+h+1)*int(rb)]) {
						staged.Release()
						t.Fatalf("ReadSetsCompactStaged tok=%d head=%d mismatch", tok, h)
					}
				}
				for h := 8; h < 16; h++ {
					u := s3*8 + (h - 8)
					if !bytes.Equal(staged.UniqRaw[u*int(rb):(u+1)*int(rb)], ref[(tok*16+h)*int(rb):(tok*16+h+1)*int(rb)]) {
						staged.Release()
						t.Fatalf("ReadSetsCompactStaged tok=%d head=%d mismatch", tok, h)
					}
				}
			}
			staged.Release()

			// 5. TryReadSetsDirect + ReadMissedSets (Decode fast path, T=16): both 100% hit and partial miss match ref!
			const decT = 16
			sb := int(rb) * 8
			gotDirect := make([]byte, decT*2*sb)
			scatterDirect := func(is3g bool, uniqIdx int, rawSet []byte, tokMap []int) error {
				for tok, u := range tokMap {
					if u != uniqIdx {
						continue
					}
					off := tok * 2 * sb
					if is3g {
						off += sb
					}
					copy(gotDirect[off:off+sb], rawSet[:sb])
				}
				return nil
			}
			mHit, allHit, err := pr.TryReadSetsDirect(keys2[:decT], keys3[:decT], scatterDirect)
			if err != nil || !allHit || mHit.NMiss2 != 0 || mHit.NMiss3 != 0 {
				t.Fatalf("TryReadSetsDirect warm: allHit=%v m=%+v err=%v", allHit, mHit, err)
			}
			if !bytes.Equal(gotDirect, ref[:decT*2*sb]) {
				t.Fatalf("TryReadSetsDirect warm mismatch")
			}

			// Partial miss: mix cached keys (even) and brand-new uncached keys (odd)
			mixK2 := make([]uint64, decT)
			mixK3 := make([]uint64, decT)
			mixRows := make([]uint64, decT*16)
			for i := 0; i < decT; i++ {
				if i%2 == 0 {
					mixK2[i] = keys2[i]
					mixK3[i] = keys3[i]
				} else {
					mixK2[i] = uint64(0x123456789 + i*997)
					mixK3[i] = uint64(0x987654321 + i*991)
				}
				for h := 0; h < 8; h++ {
					mixRows[i*16+h] = headOffsets[h] + (mixK2[i] % headSizes[h])
				}
				for h := 8; h < 16; h++ {
					mixRows[i*16+h] = headOffsets[h] + (mixK3[i] % headSizes[h])
				}
			}
			mixRef := make([]byte, decT*2*sb)
			if err := pr.ReadRows(mixRows, mixRef); err != nil {
				t.Fatalf("mix ref ReadRows: %v", err)
			}
			clear(gotDirect)
			mPart, allHitPart, err := pr.TryReadSetsDirect(mixK2, mixK3, scatterDirect)
			if err != nil || allHitPart || mPart.NMiss2 == 0 || mPart.NMiss3 == 0 {
				t.Fatalf("TryReadSetsDirect partial: allHit=%v nMiss=(%d,%d) err=%v", allHitPart, mPart.NMiss2, mPart.NMiss3, err)
			}
			missBuf := make([]byte, (mPart.NMiss2+mPart.NMiss3)*sb)
			if err := pr.ReadMissedSets(&mPart, headSizes, headOffsets, missBuf); err != nil {
				t.Fatalf("ReadMissedSets: %v", err)
			}
			off := 0
			for i := 0; i < mPart.NMiss2; i++ {
				_ = scatterDirect(false, mPart.Miss2[i], missBuf[off:off+sb], mPart.Map2[:mPart.T])
				off += sb
			}
			for i := 0; i < mPart.NMiss3; i++ {
				_ = scatterDirect(true, mPart.Miss3[i], missBuf[off:off+sb], mPart.Map3[:mPart.T])
				off += sb
			}
			if !bytes.Equal(gotDirect, mixRef) {
				t.Fatalf("TryReadSetsDirect+ReadMissedSets partial mismatch")
			}

			// Verify EstimateHitRate accurately detects warm vs cold sets
			warmRate := sc.EstimateHitRate(keys2, keys3)
			coldK2 := make([]uint64, 64)
			coldK3 := make([]uint64, 64)
			for i := range coldK2 {
				coldK2[i] = uint64(0xfeedface0000 + i*19)
				coldK3[i] = uint64(0xcafebabe0000 + i*23)
			}
			coldRate := sc.EstimateHitRate(coldK2, coldK3)
			if warmRate < 0.95 || coldRate > 0.05 {
				t.Fatalf("EstimateHitRate warm=%.2f cold=%.2f", warmRate, coldRate)
			}
		})
	}
	if tested == 0 {
		t.Skip("no PLE files present")
	}
}

func TestPLESlabCacheDoorkeeperAndGrowDemand(t *testing.T) {
	sc, err := NewPLESlabCache(PLECacheConfig{
		RowBytes: 320, // BF16 -> 52,428 slots/slab
		MaxMiB:   768, // 6 slabs max (3x 2g, 3x 3g)
	})
	if err != nil {
		t.Fatalf("NewPLESlabCache: %v", err)
	}
	defer sc.Close()

	sb := 320 * 8
	payload := make([]byte, sb)

	// 1. Fill pool3 initial slab (52,428 entries) -> all admitted directly while slab has free space.
	sc.mu.Lock()
	for i := uint64(1); i <= 52428; i++ {
		binary.LittleEndian.PutUint64(payload[0:8], i)
		if !sc.admit3gLocked(i*37+1, 1) {
			sc.mu.Unlock()
			t.Fatalf("expected direct admission before initial slab full at i=%d", i)
		}
		sc.pool3.insertLocked(i*37+1, payload, 0)
	}
	// 2. One-off keys after slab is full MUST be filtered by Doorkeeper on 1st sighting and admitted on 2nd sighting!
	oneOffKey := uint64(999999999)
	if sc.admit3gLocked(oneOffKey, 1) {
		sc.mu.Unlock()
		t.Fatalf("expected 1st sighting of one-off 3-gram to be filtered by Doorkeeper once full")
	}
	if !sc.admit3gLocked(oneOffKey, 1) {
		sc.mu.Unlock()
		t.Fatalf("expected 2nd sighting of 3-gram to pass Doorkeeper")
	}
	// Batch-repeated key (batchFreq >= 2) MUST pass Doorkeeper immediately even on 1st sighting!
	batchRepKey := uint64(888888888)
	if !sc.admit3gLocked(batchRepKey, 2) {
		sc.mu.Unlock()
		t.Fatalf("expected batch-repeated (freq>=2) 3-gram to bypass Doorkeeper immediately")
	}
	// Trigger evictions in both pool2 and pool3 via repeated keys to verify GrowDemandSlabs expands both!
	for i := uint64(1); i <= 65000; i++ {
		sc.pool2.insertLocked(i*41+3, payload, 0)
	}
	for i := uint64(1); i <= 20000; i++ {
		k := uint64(1000000) + i*53
		if sc.admit3gLocked(k, 2) {
			sc.pool3.insertLocked(k, payload, 0)
		}
	}
	sc.mu.Unlock()

	st := sc.Stats()
	if st.DoorkeeperFiltered == 0 {
		t.Fatalf("expected DoorkeeperFiltered > 0, got %+v", st)
	}
	if !sc.CanGrow() {
		t.Fatalf("expected CanGrow=true after eviction pressure")
	}
	g2, g3 := sc.GrowDemandSlabs(2)
	if g2 != 1 || g3 != 1 {
		t.Fatalf("GrowDemandSlabs(2) = (%d, %d), want (1, 1)", g2, g3)
	}
}
