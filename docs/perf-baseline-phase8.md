# Phase 8 定量プロファイリング・ベースライン分析（R9700 / Mesa RADV 26.2.4）

測定日: 2026-12-12  
環境: AMD Radeon AI PRO R9700 (`gfx1201`, 64 CU, 48 GiB GDDR6 640 GB/s) / Mesa RADV 26.2.4 (Vulkan 1.4.354) / Ryzen 9 3900XT (12c/24t, 60.7 GiB DDR4 ~40 GB/s)  
対象モデル: `Qwen3.8-Flash-Next (qwen4exp) UD-IQ2_XS` + `mtp-q2_0.gguf` (58,625 語ドラフト語彙)  
計測ツール:
- `VK_KHR_pipeline_executable_properties`（全 113 パイプラインの RADV ACO コンパイル統計）
- `internal/engine/gpu_profiler.go`（10 ns 精度 Vulkan `QueryPool` 全ディスパッチ計測 + CPU/Sync イベント計測 + `VK_EXT_debug_utils` RGP ラベル）
- Mesa RADV `MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1`（ヘッドレス Compute SQTT トレース生成確認済）

---

## 1. 全 113 パイプライン静的コンパイル統計（RADV ACO 抜粋）

`TestPhase8PipelineStaticStats` より、注目すべきホットカーネルおよび警告対象：

| Pipeline | SGPR | VGPR | Spill | CodeB | LDSB | W/SM | Instr | VALU | VMEM | 診断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Prefill_GemmFP16F16X` | 108 | 96 | 0 | 9,816 | 14,336 | 8 | 1,721 | 843 | 100 | 64×64 単バッファ FP16（実効 65 TFLOPS 止まり） |
| `Prefill_QSAAttn` | 108 | **256** | 0 | 13,012 | 22,528 | **4** | 2,159 | 1,302 | 80 | **LOW_OCC**（最大 VGPR 張り付き） |
| `Prefill_GDNScan` | 108 | 216 | 0 | 6,672 | 17,408 | 6 | 1,190 | 581 | 102 | 192 WG 直列トークンループ |
| `Prefill_QSAScorer` | 108 | 96 | 0 | 1,356 | 3,072 | 16 | 257 | 105 | 8 | スカラ実装・208K WG 起動で激重 |
| `MatVecQ8_SoA_CoopFP16` | 108 | **168** | 0 | 7,744 | 14,336 | **4** | 1,269 | 691 | 58 | **LOW_OCC**（実測 95 GB/s、T=4 スカラより 3 倍遅い） |
| `MatVecQ6K_CoopFP16` | 108 | 192 | 0 | 12,952 | 16,384 | 8 | 2,044 | 1,259 | 83 | WideSuffix Q6_K |
| `Mega_FFNPrep_T2` | 108 | 192 | 0 | **33,112** | 1,024 | 8 | 5,203 | 2,849 | 587 | **L0I$>32KB**（32,768 B を 344 B 超過） |
| `Mega_FFNPrep_T4` | 108 | 120 | 0 | 27,868 | 1,024 | 12 | 4,556 | 2,345 | 424 | L0 I$ 内、12 W/SM |
| `Mega_HCRead_T4` | 108 | 120 | 0 | 23,868 | 1,024 | 12 | 3,917 | 1,997 | 386 | L0 I$ 内、12 W/SM |
| `UniqGateUp_IQ2_S` | 108 | 96 | 0 | 6,116 | 1,024 | 16 | 1,175 | 609 | 56 | 実効帯域 ~44%（命令/メモリアクセス改善余地大） |
| `UniqDown_IQ4_NL` | 108 | 96 | 0 | 2,236 | 2,048 | 16 | 439 | 192 | 21 | 実効帯域 ~29%（最優先チューニング対象） |
| `GDNRecurrence`（旧 T=1） | 108 | 256 | **142** | 23,756 | 2,048 | 5 | 3,966 | 2,125 | 678 | 未使用フォールバック（`GDNRecurrenceBatch` は Spill=0） |

---

## 2. Prefill 18K (`18,432 tok`) 完全分解

- **環境**: VRAM 12,171 experts (39 segs, `KeepVRAMMiB=5120`), RAM 12,405 experts
- **Clean ベースライン**:
  - 4K (`4,096 tok`): `3,912.8 ms` → **`1,046.8 tok/s`**
  - 18K (`18,432 tok`): `12,116.2 ms` → **`1,521.3 tok/s`**（目標: **`≥ 6,000 tok/s` = `≤ 3,072 ms`**）
- **10 ns GPU プロファイル（18K）**: `Wall = 12,200.7 ms`, `GPU_DispatchSum = 10,146.7 ms` (`GPU/Wall = 83.2%`), `CBs = 1,173`, `Barriers = 41,670`, `Overflow = false`

### Scope 別内訳（18K）
| Scope | Dispatches | GPU_ms | GPU Share | 備考 |
|---|---:|---:|---:|---|
| `Prefill/MoE_OffVRAM` | 179,648 | **2,077.5** | 20.5% | 3 チャンク重複展開＋超細切れ GEMM |
| `Prefill/MoE_VRAM` | 174,028 | **1,945.1** | 19.2% | 同上（MoE 計 **4,022.5 ms / 353,676 disps**） |
| `Prefill/QSA_Attn` | 1,080 | **1,558.7** | 15.4% | うち `Prefill_QSAAttn` 単体 **1,026.0 ms** (`28.5 ms/call`) |
| `Prefill/GDN_Scan` | 540 | **965.5** | 9.5% | うち `Prefill_GDNScan` **749.8 ms** (36 層 × 3 チャンク = 108 回) |
| `Prefill/GDN_Proj` | 864 | **758.4** | 7.5% | Dense FP16 GEMM (`attnQKV`, `attnGate`, `alpha/beta`) |
| `Prefill/FFNPrep` | 2,592 | **668.0** | 6.6% | HC_FFN + Router + Shared Expert |
| `Prefill/QSA_Score` | 816 | **635.1** | 6.3% | `QSAScorer` **516.4 ms** + `QSATopK` **118.8 ms** |
| `Prefill/GDN_HC` | 1,512 | **487.1** | 4.8% | `HCWriteNormQ16` + `hcAttnDown/Up` + `HCMixUp` |
| `Prefill/GDN_SSMOut` | 540 | **484.5** | 4.8% | `K=6144` Dense FP16 GEMM |
| `Prefill/QSA_Proj` | 396 | **259.9** | 2.6% | `attnQ/K/V`, `idxQ/K` |
| `Prefill/QSA_HC` | 504 | **161.8** | 1.6% | QSA HC_Attn |
| `Prefill/PLE` | 2,334 | **116.2** | 1.1% | 16-tok スライス 1,152 回起動 |

### CPU / Sync イベント（18K）
| Event | Calls | Total_ms | Avg_us | 診断 |
|---|---:|---:|---:|---|
| `ReBAR_Stream12t` | 842 | **2,254.7** | 2,677.8 | 3 チャンク分割のため全オフ VRAM 重みを **3 回転送** |
| `WaitGPU_AfterStream` | 842 | **1,937.6** | 2,301.2 | GPU MoE 完了待ち |
| `IndexerCPU` | 36 | **440.0** | 12,223.4 | CPU 上の Block Indexer（GPU 化で ~2 ms） |
| `Router+BucketCPU` | 144 | **417.8** | 2,901.2 | CPU 上の Top-10 & バケット構築（3 チャンクで 144 回） |
| `WaveRedTableCPU` | 6,438 | **106.4** | 16.5 | 各 wave の CPU 側 Reduce テーブル構築 |

### 特定された Prefill 5 大ボトルネック（18K: `12,116 ms → < 3,000 ms` への道筋）
1. **18K が `6,144 × 3 チャンク` に分割されていた**: `EstimateWorkspaceBytes(18432)` が空き VRAM 予算を超過して 6,144 に縮小され、PCIe ReBAR 転送 (`2,255 ms`)・MoE Dequant (`1,542 ms`)・Router CPU (`418 ms`) が 3 倍化。→ **20K 1 チャンク化**で転送・展開を一撃 1/3。
2. **MoE が 353,676 ディスパッチ / `4,022 ms`（別カーネル FP16 展開 + 12 µs 細切れ GEMM）**: `DequantExpF16_*` 単体で **`1,542 ms`**、`GemmFP16F16X` (MoE 分) **`1,788 ms`**、`WaveReduce` **`384 ms`**、`GatherFP16` **`207 ms`**。→ **オンザフライ展開 Grouped Fused FP8 E4M3 CoopMatrix (382 TFLOPS, 16 KB single-buffer LDS)** で `4,022 ms → ~600–800 ms`。
3. **Dense FP16 GEMM が実効 65.2 TFLOPS 止まり（`2,184 ms`）**: 理論 INT8 396 TOPS の 16.5%。→ **Double-Buffered `128×128` INT8 CoopMatrix (`S8×S8→S32`) + `XCACHE` + `K=6144` per-256 ブロック INT8** で `2,184 ms → ~550–650 ms`。
4. **QSA 合計 `2,101 ms`（`QSAAttn` `1,026 ms` + `QSAScorer` `516 ms` + `IndexerCPU` `440 ms` + `QSATopK` `119 ms`）**: `QSAAttn` が `VGPR=256 / 4 W/SM` の低占有、Scorer がスカラ 208K WG、Indexer が CPU。→ **GPU Indexer + 高占有 CoopMatrix Scorer v2 + 低 VGPR 最適化 QSA Attn** で `2,101 ms → ~300 ms`。
5. **GDN Scan (`750 ms`) + HC/Convert (`955 ms`) = `1,705 ms`**: `ConvertF32ToFP16` (`314 ms`) + `HCWriteNormQ16` (`349 ms`) + `HCMixUpBatch` (`292 ms`) の帯域往復と、`GDNScan` の 6,144 ステップ直列走査。→ **HC Write→INT8 直出力 + 融合 + Chunkwise/FP16 直結 GDN** で `1,705 ms → ~450 ms`。

---

## 3. Decode 完全分解

- **環境**: VRAM 13,739 experts (44 segs = 55.9%), RAM 10,837 experts (35 segs, DDR4 常駐)
- **Clean ベースライン**:
  | シナリオ | 速度 | ms/tok (ms/win) | VRAM Hit | tok/win | 主な内訳 (`ms/win`) |
  |---|---:|---:|---:|---:|---|
  | `Prose T=1` | **51.80 tok/s** | 19.3 ms/tok | 93.8% | 1.00 | GDN=11.71, QSA=5.14, CPU=2.39, LM=0.96 |
  | `Prose MTP+Suffix` | **71.39 tok/s** | 14.0 ms/tok (37.0 ms/win) | 94.5% | 2.64 | GDN=17.96, QSA=7.60, NonMegaMoE=3.22, CPU=6.98, LM=1.44, MTP≈3.8 |
  | `JSON Edit T=1` | **26.54 tok/s** | 37.7 ms/tok | 74.5% | 1.00 | GDN=24.65, QSA=10.54, **CPU=17.32**, LM=1.46 |
  | `JSON Edit WideSuffix` | **62.63 tok/s** | 16.0 ms/tok (190 ms/win) | 75.0% | 11.88 | GDN=41.33, QSA=14.41, MoE=115.61, **CPU=121.99**, LM=2.33 |

### 10 ns GPU プロファイルで判明した Decode 4 大ボトルネック
1. **CPU ミス AVX2 が DDR4 理論値の 3 倍遅い**:
   - 1 Expert ≈ 1.6 MB → DDR4 40 GB/s なら理論 `40 µs/expert`。
   - 実測: `Prose T=1` 平均 **`123.7 µs`**、`Prose MTP+Suffix (T=4)` **`248.3 µs`** (`6.98 ms/win`)、`JSON WideSuffix (T=16)` **`1,893.7 µs/層`** (`122 ms/win`, `WaitGPU_AfterCPUMiss = 26 µs` → 完全 CPU 律速)。
   - 原因: FP32 FMA スカラ/ベクトル展開 (`_mm256_fmadd_ps`) を使用しており、`Q8_K` 入力量子化による AVX2 INT8 積和 (`_mm256_maddubs_epi16`/`_mm256_madd_epi16`) と `T>1` ユニーク Expert 集約読み込みが未実装。
2. **GPU MoE (`UniqGateUp`/`UniqDown`) の実効帯域が理論の 29〜44% 止まり**:
   - `T=4` で 1 層 ~25 ユニーク Expert (`40 MB`) に対し、`UniqGateUp_IQ2_S = 91.4 µs` (~280 GB/s, 44%)、`UniqDown_IQ4_NL = 76.0 µs` (~184 GB/s, 29%)、`UniqDown_Q2_0 = 66.4 µs`。48 層で ~`5 ms/win` の伸びしろ。
3. **`MatVecQ8_SoA_CoopFP16` (`T>4` WideSuffix 経路) の 3 倍性能劣化**:
   - `VGPR=168 / 4 W/SM (LOW_OCC)` により `attnQKV` (`27.85 MB`) に **`167.5–291.8 µs`**（実効わずか **95 GB/s**）。`MatVecQ8_SoA_T4` (`23.2 µs`) の 4 回起動より 3 倍遅い。また `T>4` でメガカーネルが外れ Non-Mega 経路へフォールバックしている。
4. **`MTP 3-step Draft` (`3.84 ms/win`, GPU `3.07 ms/win`) の明確な無駄**:
   - `ArgmaxTop1Prob`: **1 WG のみ**で 58,625 要素を直列スキャンし **`123.1 µs/step`**（3 ステップ `369 µs` → 並列化で `9 µs`）。
   - `QSAAttentionBatch`: 短文なのに **`132.6 µs/step`**（3 ステップ `398 µs` → Split-KV 化で `<50 µs`）。
   - MTP の Dense 重みが `MatVecBF16_T1`（`8.77 ms / 10 runs = 0.88 ms/win`）のまま → `Q8_0` T32-SoA 化で帯域半減。
   - `MatVecQ6K_T1` (Draft Head `268 µs/step` = 459 GB/s) も 600 GB/s へ引き上げ＋事前録画 CB 化で **`3.84 ms → ~1.5 ms/win`**。

### `Prose T=1` の GPU 実時間（物理下限との距離）
- `T=1` の純 GPU 時間合計は既に **`13.41 ms/tok`**（74.6 tok/s 相当；うち `LMHead = 841 µs` = **619.5 GB/s**, 理論の 96.8%）。
- ここから GPU MoE 高速化・CPU ミス 3 倍速化・MTP `<1.5 ms`・層間ゼロバブル徹底を組み合わせることで、1 窓 `37.0 ms → ~16–17 ms`（`2.64+ tok/win`）＝ **`155–165+ tok/s`** の到達が物理計算上成立する。

---

## 4. RGP (SQTT) ハードウェアトレース取得コマンド（確認済み）

```bash
# ヘッドレス Compute でも submit 単位で .rgp を直接生成可能（Mesa RADV 26.2.4 確認済）
MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 MESA_VK_TRACE_FRAME=1 \
  RADV_THREAD_TRACE_INSTRUCTION_TIMING=1 \
  go test -count=1 -run TestMegaBarrierProbe ./internal/spirv

# 取得した /tmp/*.rgp を AMD Radeon GPU Profiler v2.7.1 で開く
rgp /tmp/<file>.rgp

# RGA によるオフライン RDNA4 (gfx1201) ISA / ライブレジスタ解析
rga -s vk-offline -c gfx1201 --isa out.isa --livereg out.livereg --comp shader.spv
```
