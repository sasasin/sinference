# Phase 0: Vulkan 1.4 / Mesa RADV マイクロプローブ実測結果と設計確定事項

実施日: 2026-12-12  
実行バイナリ: `cmd/vkprobe`（`internal/vk` + `internal/spirv`、純 Go SPIR-V 1.6 + `libvulkan.so.1` 動的ロード）  
対象実機: **AMD Radeon AI PRO R9700 (`RADV GFX1201`, `deviceID=0x7551`)** / Mesa RADV 26.2.4 / Vulkan 1.4.354 / Ryzen 9 3900XT / 60.7 GiB DDR4 (`MemAvailable ~50 GiB`)

---

## 0. デバイス機能・物理制限の確定値

| 項目 | 実測値 | 備考 |
|---|---|---|
| Queue Family 1 | `COMPUTE \| TRANSFER \| SPARSE_BINDING`, `queueCount = 4` | `timestampValidBits = 64` |
| `timestampPeriod` | `10.00 ns` (100 MHz) | `maxPushConstantsSize = 256 B`, `maxComputeSharedMemorySize = 65,536 B` |
| 拡張・機能有効化 | `CoopMat`, `FP8`, `FP8Coop`, `BF16`, `BF16Coop`, `MemBudget`, `ExtHost`, `SparseRes`, `SubgroupCtrl` | 全項目 `true`（`minImportedHostPointerAlignment = 0x1000`） |
| Memory Heaps | Heap 0 (GTT): `48.00 GiB` / Heap 1 (VRAM): `31.86 GiB` | `memType[0/1]` VRAM、`memType[3/4]` ReBAR (31.86 GiB 全可視)、`memType[2]` GTT WC、`memType[5]` GTT Cached |
| PCIe リンク | `32.0 GT/s x16` (GPU) / PCIe 4.0 x16 (MB) | 実測上限 H2D **28.31 GB/s** / D2H **28.52 GB/s** |

---

## 1. Probe 1: `VK_KHR_cooperative_matrix` 形状・実測スループット

RADV 26.2.4 は計 **20 種類**の Cooperative Matrix 構成をすべて **`16×16×16`・`Subgroup` スコープ**で公開している（`16×16×32` は非公開）。  
Wave32 強制（`VK_EXT_subgroup_size_control` + `REQUIRE_FULL_SUBGROUPS_BIT`）、2×2 レジスタタイル（4 WMMA/subgroup/iter）、`4096 WGs × 4096 iters` の実測値（5 回中央値、GPU タイムスタンプ計測）は以下のとおり。

| 演算モード | `local_size_x = 128` (4 waves) | `local_size_x = 256` (8 waves) | 比較（Strata HIP 実測） | 採用判断 |
|---|---:|---:|---:|---|
| **`S8 × S8 → S32`** | **396.4 TOPS** (5.55 ms) | 389.6 TOPS (11.29 ms) | 345.3 TOPS (+14.8%) | **Dense Prefill & Decode MMVQ 主力** |
| **`U8 × S8 → S32`** | 386.5 TOPS (5.69 ms) | **389.8 TOPS** (11.28 ms) | — | **QSA Prompt Attention `P·V` 主力** |
| **`FP8_E4M3 × FP8_E4M3 → FP32`** | 381.6 TFLOPS (5.76 ms) | **382.0 TFLOPS** (11.51 ms) | 369.3 TFLOPS (+3.4%) | **MoE Routed Experts Prefill 主力確定** |
| `FP8_E5M2 × FP8_E5M2 → FP32` | 378.0 TFLOPS (5.82 ms) | 380.0 TFLOPS (11.57 ms) | — | 予備 |
| `BF16 × BF16 → FP32` | **198.3 TFLOPS** (11.09 ms) | 194.4 TFLOPS (22.62 ms) | — | Router / Vision / MTP Dense |
| `FP16 × FP16 → FP32` | 180.3 TFLOPS (12.19 ms) | **197.1 TFLOPS** (22.31 ms) | 170.7 TFLOPS (+15.5%) | QSA Indexer Scorer v2 等 |
| `FP16 × FP16 → FP16` | 129.0 TFLOPS (17.05 ms) | 125.3 TFLOPS (35.09 ms) | — | **不採用（FP32 累積より 36% 遅い罠）** |

> **設計ロック #1**: RADV 26.2.4 上の `FP8_E4M3` (382 TFLOPS) および `S8`/`U8×S8` (390–396 TOPS) は HIP/ROCm を上回る性能で全 7 モード数値検証合格。MoE Prefill は **FP8 E4M3 CoopMatrix**、Dense Prefill・Decode MMVQ は **S8 CoopMatrix**、QSA `P·V` は **U8×S8 CoopMatrix** を採用する。累積器は常に `F32`/`S32` とし、`F16` 累積器は禁止する。

---

## 2. Probe 2 & 2B: VRAM 512 MiB VMM 伸縮方式比較（重大な RADV 罠を回避）

| 方式 | 16 GiB VA 予約 | 2 GiB (4×512 MiB) 確保/マップ | 2 GiB 解放/アンマップ | 100 ms 後の残余 VRAM (`budget` / `sysfs`) | 判定 |
|---|---:|---:|---:|---:|---|
| `SPARSE_BINDING \| SPARSE_RESIDENCY` | **31,261 ms** | 4.05 ms | **7,212 ms** | +9 MiB / +287 MiB | **却下**（RADV が 64 KiB PRT ゼロページ 262,144 枚を逐次更新する致命的遅延） |
| `SPARSE_BINDING` のみ（`RESIDENCY` なし） | 0.074 ms | 0.24 ms | 0.20 ms | +0 MiB / +1536 MiB（TTM 遅延解放残） | 次点 |
| **独立 512 MiB BDA `VkBuffer` セグメント** | **0.000 ms**（不要） | **0.09 ms** | **0.10 ms** | **+0 MiB / −2 MiB（リーク 0 MiB・即時返却）** | **採用確定** |

> **設計ロック #2**: Tier 1 VRAM Expert キャッシュは Sparse Binding を用いず、**独立 512 MiB BDA `VkBuffer` セグメント配列（最大 64 枠の `uint64_t seg_bda[64]` テーブル、512 B）** で管理する。VA 予約遅延ゼロ、2 GiB 確保 `0.09 ms`・解放 `0.10 ms`、`VK_EXT_memory_budget` および sysfs の双方でリーク `0 MiB` を確認。

---

## 3. Probe 3 & 3E: ホストメモリ・PCIe 転送帯域・GTT ピン上限の確定

### 3.1 PCIe H2D / D2H・GDDR6 帯域（512 MiB 実測中央値）

| 転送経路 | `vkCmdCopyBuffer` (RADV CP DMA) | **BDA `uvec4` Compute Copy シェーダ** | 備考 |
|---|---:|---:|---|
| VRAM → VRAM (片道 / R+W 合計) | 127.4 / 254.8 GB/s | **193.8 / 387.6 GB/s** | 128-bit ロード/ストア |
| H2D (`GTT WC` / `GTT Cached` / `ExtHost THP`) | 8.19–8.32 GB/s | **28.29–28.31 GB/s** | **3.4× 高速**（HIP 26.7–28.0 GB/s 超え） |
| D2H (`GTT WC` / `GTT Cached` / `ExtHost THP`) | 8.76–8.79 GB/s | **28.45–28.52 GB/s** | **3.2× 高速** |
| CPU → ReBAR (`memType=3`, 1t / 4t / 12t) | — | 19.86 / 21.23 / **21.49 GB/s** | Go `copy()` 実測（GPU CU 消費 0） |

- `VK_EXT_external_memory_host` 512 MiB THP: 12 スレッド並列タッチ `32.4 ms`、インポート `4.85 ms`、解放＋`munmap` **`3.05 ms`**（目標 `< 20 ms` 達成）。
- 非ピン留め 4 KiB `mmap` + 16 MiB バウンスバッファ D2H（2 GiB）: `vkCmdCopyBuffer` 経由で `1.38 s (1.55 GB/s)`（BDA Copy シェーダ化でさらに高速化可）、`munmap(2 GiB) = 186.5 ms`。

### 3.2 GTT ホストインポート・ピン上限（Probe 3D）

512 MiB THP セグメントを逐次インポートし 4 GiB ごとに 64 MiB D2H を計測した結果：
- `4 GiB`: import `4.91 ms`, 64 MiB D2H `14.95 ms`
- `24 GiB`: import `4.62 ms`, 64 MiB D2H `29.66 ms`
- `36 GiB`: import `8.73 ms`, 64 MiB D2H `38.86 ms`
- **`40 GiB`**: import `8.55 ms`, 64 MiB D2H **`208.05 ms`**（**36〜40 GiB で 5.4 倍の TTM/GTT 崖が出現**）
- 40 GiB 一括解放: `284.5 ms`、`MemAvailable` 完全復帰。

> **設計ロック #3**:
> 1. RADV の `vkCmdCopyBuffer` は CP DMA で ~8.3 GB/s に頭打ちするため、一括 H2D/D2H（起動時 FASTLOAD・Elastic D2H スピル等）には **BDA `uvec4` Copy シェーダ（28.3–28.5 GB/s）** を用いる。
> 2. GPU ピン留め（`VK_EXT_external_memory_host` / GTT）総量は安全マージン込みで **32〜34 GiB 未満**に制限し、Elastic D2H スピルセグメントは設計書どおり **非ピン留め 4 KiB `mmap`＋16 MiB バウンスバッファ** とする。

---

## 4. Probe 4 / 4B / 4C: 計算＋H2D 転送の真の並列オーバーラップ検証

GPU 上の重い FP8 CoopMatrix 計算（Q0、`135.3 ms`）と 4 GiB H2D 転送の同時実行を比較：

| H2D 転送方式 | 単体 Compute | 単体 H2D (4 GiB) | 同時実行 Wall | 直列換算 | **隠蔽時間 (Overlap 効果)** | 判定 |
|---|---:|---:|---:|---:|---:|---|
| Q1 `vkCmdCopyBuffer` | 51.4 ms | 623.3 ms (6.9 GB/s) | 565.1 ms | 674.7 ms | 109.6 ms（ただし H2D 自体が低速） | 不十分 |
| Q1 `BDA Vec4 Shader` (32–256 WG) | 135.9 ms | 152.0 ms (28.3 GB/s) | 293.8 ms | 287.9 ms | **0 ms**（同一 GPU CU を時分割競合） | 重複計算時は不適 |
| **CPU (12t) → ReBAR VRAM リング** | 135.3 ms | 196.8 ms (21.8 GB/s) | **196.8 ms** | 332.1 ms | **135.3 ms（Compute を 100.0% 完全隠蔽！）** | **Prefill 並列転送に採用確定** |

> **設計ロック #4**: RADV 26.2.4 は独立 SDMA 転送キューファミリーを持たず、Queue Family 1 の Q0 と Q1 は同一 CU 群を共有する。一方、R9700 は全 31.86 GiB VRAM が **ReBAR (`memType=3`)** でホスト可視であり、**CPU マルチスレッド → ReBAR 256-slot ストリーミングリング** を使うことで **GPU CU 競合ゼロ・GTT ピン消費ゼロ・Compute 100% オーバーラップ（21.8 GB/s、AVX2 NT ストアでさらに向上見込）** を実現できる。

---

## 5. Probe 5: 事前録画 `VkCommandBuffer` ディスパッチ間ギャップ

1,000 回の Compute ディスパッチ（Wave32 強制）を単一 `VkCommandBuffer`（`SIMULTANEOUS_USE_BIT`）に事前録画し、ウォームアップ 5 回＋30 回反復の中央値を計測：

| ケース | GPU 合計時間 | **1 ディスパッチあたり (GPU)** | Wall 合計 (Submit→Wait) | 比較（HIP 実測） |
|---|---:|---:|---:|---|
| **5A: 1,000 Noop + Compute MemoryBarrier2** | 403.9 µs | **0.404 µs / disp** | 546.2 µs (0.546 µs/disp) | **2.6 µs の 1/6.4** |
| 5B: 1,000 Noop (バリアなし) | 86.2 µs | **0.086 µs / disp** | 228.6 µs (0.229 µs/disp) | — |
| **5C: 1,000 Small BDA Store (32u) + Barrier2** | 358.1 µs | **0.358 µs / disp** | 498.4 µs (0.498 µs/disp) | **2.6 µs の 1/7.3** |

> **設計ロック #5**: RADV Vulkan の事前録画 `VkCommandBuffer` ディスパッチ間ギャップは **0.36〜0.40 µs/dispatch**（HIP/ROCm の 2.6 µs と比べ **6.5〜7.3 倍高速**）。Decode 1 窓（~1,100 ディスパッチ）の切り替え損失は HIP の `3.0–3.5 ms` から **`~0.44 ms`** へ構造的に激減するため、Phase 4 時点から極めて高い Decode スループットが期待できる。Phase 7 の常駐メガカーネルは残りの `~0.4 ms` と中間 VRAM 読み書き削減を狙う仕上げとして位置づける。
