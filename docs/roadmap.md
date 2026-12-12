# sinference 開発ロードマップ

`Qwen3.8-Flash-Next (qwen4exp) UD-IQ2_XS` 特化 Go + Vulkan 1.4 LLM 推論エンジン（対象環境: AMD Radeon AI PRO R9700 `gfx1201` / Mesa RADV + Ryzen 9 3900XT + 60 GiB DDR4 + NVMe LUKS）の段階的構築ロードマップ。

設計根拠: `design-spec-qwen38fn-go-vulkan.md`。
運用ルール: 各 Phase ごとに最新の `main` HEAD から作業ブランチを新規作成し、完了ゲート検証後に GitHub PR を作成・マージする。

---

## Phase 一覧

| Phase | ブランチ名 | 主な成果物 | 完了ゲート |
|---|---|---|---|
| **Phase 0** | `phase-0-vulkan-probes` | Go モジュール初期化、`libvulkan.so.1` 動的ロード Vulkan 1.4 基盤 (`internal/vk`)、純 Go SPIR-V 1.6 ビルダー (`internal/spirv`)、5 種マイクロプローブ (`cmd/vkprobe`) | 実機 R9700 上で 5 プローブ全実測完了、`docs/phase0-probe-results.md` に結果と設計確定事項（CoopMatrix 精度選択・Sparse VMM・外部ホストメモリ上限・非同期 DMA・ディスパッチ遅延）をロック |
| **Phase 1** | `phase-1-gguf-oracle` | GGUF v3 ゼロコピーパーサ（3 シャード + MTP + Vision + ESP Control Vector）、全 10 量子化形式デコーダ（`F32`, `BF16`, `Q8_0`, `Q6_K`, `Q5_0`, `IQ4_NL` split-half, `IQ4_XS`, `Q2_0` type 42, `IQ2_XXS`, `IQ2_S`）、`qwen35` BPE トークナイザ（248,320 語彙）、CPU FP32/FP64 参照順伝播オラクル（HC / PLE / GDN / QSA / MoE / ESP） | 全 10 量子化・トークナイザ単体テスト合格。実モデルで短文生成し自然な日本語・英語を出力、PLE/GDN/QSA の全クリティカル仕様を数値照合 |
| **Phase 2** | `phase-2-vulkan-engine` | Vulkan Compute 基本シェーダ群（Wave32 強制、BDA + PushConstants）、Tier 1 VRAM Expert キャッシュ + Tier 2 オフヒープ `mmap` 補完プール + Tier 3 純 Go `io_uring` PLE、物理コア固定 CPU ミスプール（AVX2/FMA）+ Doorbell、INT8 KV ストリーミング + プレフィックスキャッシュ / 16K チェックポイント、OpenAI/Anthropic 互換 SSE HTTP サーバー | `UD-IQ2_XS` が 1M コンテキスト設定で E2E 起動・会話・ツール呼び出し可能。ゲート A (0-ULP) / ゲート B (KL) の参照ベースライン確立 |
| **Phase 3** | `phase-3-fast-startup` | ワンパス並列 O_DIRECT FASTLOAD、2 段階起動（Phase 1 VRAM 先行 READY → Phase 2 RAM 裏展開）、12 スレッド Huge Page 並列確保 + `VK_EXT_external_memory_host` 一括登録 + 条件付き `DONTNEED`、27 層 ViT Vision エンコーダ＋ゲート付き並行起動、`lazy-load` / `idle-unload` / `/v1/load` / `/v1/unload` | ウォーム起動→初回応答 ≤ 22 秒、`lazy-load` + Vision GPU の自動ロード・完全解放 E2E 合格 |
| **Phase 4** | `phase-4-decode-opt` | 事前記録 `VkCommandBuffer` (`T=1..16`)、Wave32 INT8 CoopMatrix `Q6_K`/`Q8_0` MMVQ、ロード時インプレース `Q8_0` T32-SoA（本体＋MTP）、低 VGPR GPU Expert デコード、0-ULP 融合群、`ADAPT_LAG=2` 適応スワップ、MTP (`spec=3`, `MTP_CUM=0.2`, 58,625 語語彙) + Wide Suffix (`T=16`, V2, Shadow Automaton) + `thinking_temperature` | ゲート A（5,000 tok ビット一致）維持しつつ通常 Decode ≥ 105–110 tok/s、編集/JSON/diff 系 +24% 以上、`lm_head` ≥ 580 GB/s |
| **Phase 5** | `phase-5-prefill-opt` | 20K チャンク、256-slot ストリーミングリング＋専用 Async Transfer Queue、MoE CoopMatrix（Phase 0 実測に基づく FP8/INT8 選択、16 KB LDS）、自作 INT8 CoopMatrix Dense GEMM（`XCACHE`, `K=6144` per-256-block, router 保護）、`Dm` & 残差 `R` の per-32-col 15-bit Q16 圧縮、HC Write/Down+SiLU + ESP インレジスタ融合、GDN FP16 直結、QSA 高占有 FP16 スコアラー v2 + 2 パス Top-K + INT8/UINT8 (`rintf`) Attention、専用 `own_region` + 非同期チャンク Refill、非同期 KV 先読み、`io_uring` PLE 重複排除＋GPU デコード | 128K `kl_first` 8/8 top-1 一致・平均 KL ≤ 0.0025、空 18K ≥ 6,000 tok/s、128K 一括 ≥ 5,700 tok/s、146K+18K ≥ 5,500 tok/s |
| **Phase 6** | `phase-6-elastic-memory` | 512 MiB `vkQueueBindSparse` VRAM セグメント + 第 2 段階 `own_region` シェッド、512 MiB 独立 `mmap` SysRAM セグメント + 非ピン留め 4 KiB D2H スピル + 16 MiB ピン留めバウンスバッファ + 50% 未満自動コンパクション、3 閾値ヒステリシス 500 ms 監視（VRAM 優先復帰）、Phase 4 極限圧迫早期 `idle-unload`、`GET /v1/elastic` | 実 VRAM (+3〜6 GiB) / SysRAM (+8 GiB) 圧迫下で自動縮小・Eviction 0 ms・自動復帰・早期アンロード＆自動リロード全パス合格 |
| **Phase 7** | `phase-7-megakernel` | Decode 検証窓における層内常駐 Vulkan Compute メガカーネル（Vulkan Memory Model ロックフリー `GlobalBarrier` `1.236 µs/barrier`、`MegaHCRead` `<16 KB` + `GDNConvL2` + `MegaFFNPrep` `<22 KB`、GPU 完結 `GPURouterPlan` + HOST_COHERENT Doorbell、Indirect MoE、ゼロバブル `vkQueueSubmit2` タイムライン連結） | ゲート A（`esp=false/true`, `T=1/4` `KL=0.00000000`, `maxDiff=4e-6`, 48 tok E2E `exactMatch=true`）、R9700 フル VRAM Decode: `Prose T=1` `44.60 -> 52.08 tok/s` (+16.8%)、`Prose MTP+Suffix` `66.25 -> 71.56 tok/s` (+8.0%)、`GDN Layer 2 (T=1)` `264.3 -> 180.7 µs` (`1.46×`) |

---

## 進捗状況（全 8 Phase 完了）

- **Phase 0** (`phase-0-vulkan-probes` / PR #1): 完了・マージ済
- **Phase 1** (`phase-1-gguf-oracle` / PR #2): 完了・マージ済
- **Phase 2** (`phase-2-vulkan-engine` / PR #3): 完了・マージ済
- **Phase 3** (`phase-3-fast-startup` / PR #4): 完了・マージ済
- **Phase 4** (`phase-4-decode-opt` / PR #5): 完了・マージ済
- **Phase 5** (`phase-5-prefill-opt` / PR #6): 完了・マージ済
- **Phase 6** (`phase-6-elastic-memory` / PR #7): 完了・マージ済
- **Phase 7** (`phase-7-megakernel` / PR #8): 完了・R9700 実機検証済

---

## 性能目標達成ロードマップ（Phase 8〜13：Prefill ≥ 6,000 tok/s ＆ Decode ≥ 160 tok/s）

Phase 8 の 10 ns 精度 GPU/CPU 定量プロファイル（[perf-baseline-phase8.md](perf-baseline-phase8.md)）にもとづき、推論品質ゲート（Gate A: 0-ULP / Gate B: `8/8 top1` & `meanKL ≤ 0.0025`）を厳守しつつ目標性能の達成・超越を目指す段階的最適化ロードマップ。

| Phase | ブランチ名 | 主な施策 | 期待効果（R9700 実測ベース） | 完了ゲート |
|---|---|---|---|---|
| **Phase 8** | `phase-8-profiler-baseline` | `VK_EXT_debug_utils`（RGP ラベル・パイプライン命名）、`VK_KHR_pipeline_executable_properties`（全 113 パイプライン RADV 静的統計）、10 ns 精度 `GPUProfiler`（Prefill / Decode / MTP 全ディスパッチ＋CPU/Sync 計測・Perfetto JSON 出力）、定量ボトルネック分析レポート | 全ボトルネックを 10 ns 精度で完全特定 | 全既存テスト PASS、[perf-baseline-phase8.md](perf-baseline-phase8.md) 確定 |
| **Phase 9** | `phase-9-prefill-20k-fused-moe` | **Prefill 20K 1 チャンク完結 ＋ 396-TOPS S8 Grouped Fused MoE**: `Workspace` 省メモリ化（`RQ16` を `RFull` にインプレースエイリアス・`WExp*FP16` 廃止・`Buf6K/10K/12K` エイリアス）で 18K を 3 チャンク→1 チャンク化（ReBAR 転送 1/3）、オンザフライ展開 Grouped Fused `S8×S8→S32` CoopMatrix MoE（`M_tile=128`, 256 スレッド統合 `smemB`, ブロック単位 S8 量子化, `Down` 0-ULP 重みロスレス, `vec4` `MoEWaveReduce`、35 万ディスパッチ→1,067 へ削減） | 空 18K Prefill `1,521 → 2,031.5 tok/s`（+33.5%, 1 チャンク完結）、空 4K `1,047 → 1,675.4 tok/s`（+60.0%）、MoE `4,942 → 1,937 ms`（2.55×）、ReBAR `2,255 → 767 ms`（2.94×） | Gate B（`8/8 top1`, `prefill meanKL = 0.001739 ≤ 0.0025`, `+1tok meanKL = 0.001205`）、Gate A（`KL = 0.00000000`, `exactMatch = true`） |
| **Phase 10** | `phase-10-prefill-int8-dense-qsa-gdn` | **Prefill Dense INT8 CoopMatrix ＋ QSA/GDN/HC/MoE V2/Emb 刷新**: `ForU32DontUnroll` 128×128 Per-256 S8 Dense GEMM (`566 ms`) + `FusedHCDownInj` 12-Wave Single-Read + `FusedHCUpMixQ256` + 128-bit `HCWriteNormQ16`、Fused MoE S8 V2 + 1-Flush `MoEWaveReduceF16Q16` + 非同期 `cbShExp` オーバーラップ、8-Wave `GDNChunkPrepF16` + パイプライン化 `GDNChunkStateF16`/`OutNormF16` + Double-Buffered `GDNConvL2`、1-Term S8 Q `QSAPrefillAttnV5` + GPU Indexer、GPU `BroadcastEmbIQ4XS` + 非同期 PLE ハッシュ＆タイムライン連結 | 空 18K Prefill `2,032 →` **`6,013.8 tok/s`**（`3,064.9 ms`, GPU/Wall 98.0%, ベースライン比 **3.95×**）、空 4K `1,675 → 4,005.9 tok/s` | Gate B（`8/8 top1`, `prefill meanKL = 0.001376 ≤ 0.0025`, `+1tok meanKL = 0.001815`）、Gate A（`KL = 0.00000000`, `exactMatch = true`）、空 18K **6,013.8 tok/s ≥ 6,000 tok/s** |
| **Phase 11** | `phase-11-decode-gpu-moe-dense` | **Decode GPU カーネル極限最適化 ＋ MTP 高速化**: 4-Way Split-K Cooperative `MatVecQ8_SoA_CoopFP16V3` (`158.5 → 67.1 µs`, `2.36×`) & `MatVecQ6K_CoopFP16V2` (`LMHead T=4: 1,455 → 912 µs`, `1.60×`)、純 FP32 共有 `smemX` `MatVecQ8_SoA_BatchV2` (`T=1..4`)、0% アイドルレーン ＆ FP16 LUT 高帯域 GPU MoE V2（`UniqGateUpV2`/`UniqDownV2`/`BatchGateUpV2`/`BatchDownV2`, `UniqDown_IQ4_NL 2.50×`, `UniqDown_Q2_0 2.66×`）、8-Wave Split-KV `QSAAttentionBatchV2`（MTP `130 → 13 µs` `9.9×`, `T=1` `39 → 2.4 µs` `16.4×`）、MTP 高速化（2 段階 64-WG `ArgmaxTop1Prob` `122 → 7 µs` `17.4×`, `QuantizeBF16ToQ8_0SoA`, `BasePosPtr` 事前録画 CB）、`Mega_FFNPrep_T2` L0-I$ 32 KB 収容（`33,112 → 28,952 B`, 警告ゼロ） | `Prose T=1` `51.8 → 55.4 tok/s` (+6.9%)、`Prose MTP+Suffix` `68.9 → 80.4 tok/s` (+16.7%)、`JSON WideSuffix` `57.1 → 67.0 tok/s` (+17.3%, `GDN 42.8 → 29.0 ms/win`, `QSA1 14.8 → 10.6 ms/win`)、`MTP 3-step` `36.6 → 28.1 ms`（実機 CPU ミス分は Phase 12 で 3× 削減） | Gate A（`KL = 0.00000000`, `exactMatch = true`）、Gate B（`8/8 top1`, `prefill meanKL = 0.001410 ≤ 0.0025`）、全 137 パイプライン L0-I$ 警告ゼロ |
| **Phase 12** | `phase-12-decode-cpu-miss-spec` | **Decode CPU ミス 2.95× 化 ＋ フルグリッド融合カーネル ＋ T=1..16 Doorbell チェーン ＋ 投機/AdaptiveCache 最適化**: `internal/cpuexec` 0-ULP 純 FP32 10 KB L1D$ 常駐 LUT + シーケンシャル Down + AVX2 `Q5_0`（`IQ2_S 2.95×`, `T=16 26.7 GB/s = 物理 DDR4 35.4 GB/s の 76%`）+ WC ReBAR 直接書き出し、Pure-VRAM `scLogitsDev` + 2 段階 GPU Greedy Argmax（`Copy+Ver 10.23 → 0.05 ms/win`）、Queue 1 非同期 `CommitBatch` + 192-WG 1-Pass `GDNStateCommitV2`（`Com 0.99 → 0.07 ms/win`）、全グリッド融合カーネル群（`Decode_HCDownSiLU` / `Decode_HCUpMix` / `Decode_RouterShDot` / `Decode_ShGateUpSwi`, `T=1..5` 純 FP32 事前記録 + `T=6..16` GPU Doorbell & ダブルバッファ Timeline Chaining + 並列 8-Wave `GPURouterPlanDyn`）、GPU 常駐 MTP `cbPreNext` + Lazy KV + `MTPDefaultSpec=4`、O(N) 走査＋4 並列コピー＋プロンプト事前スコア連携 `AdaptiveCache`（`ADAPT_LAG=2` 厳守） | `Prose T=1` `55.4 → 56.5 tok/s`、`Prose MTP+Suffix` `80.4 →` **`106.5 tok/s`**（ベースライン比 **+54.5%**, `3.06 tok/win`）、`JSON WideSuffix` `67.0 →` **`148.4 tok/s`**（ベースライン比 **+159.9% / 2.60×**, `hit 91.9%`, 200+ tok/s 級 GPU 帯域）、`MTP 3-step` `28.1 → 24.5 ms` | Gate A（`TestPhase4MTPAcceptanceAndGateA` EN/JA/JSON 全完全一致、`TestPhase7` `KL=0.00000000`, `exactMatch=true`）、Gate B（`8/8 top1`, `prefill meanKL = 0.001646 ≤ 0.0025`）、全 179 パイプライン L0-I$ 警告ゼロ |
| **Phase 13** | `phase-13-longctx-final-verify` | **長文脈（128K 一括 / 146K+18K）最適化 ＆ E2E 総合ゲート検証**: 純 `DEVICE_LOCAL` GDDR6 `ws.QSAPooledKDev` による QSA Indexer ブロックスコアの PCIe ボトルネック解消（`2,806.7 → 204.4 ms`, **13.7×**）、`PlanChunks` 4 の倍数アラインメントによる 128K 一括全チャンクゼロ同期 GPU Indexer 化（`QSAIdx 1,133.4 → 0.0 ms`）、128×128 タイル・`smemC` 廃止・パック FP16 `QSAScores` 出力 `QSABlockScorerCoopV2Shader` + 128-bit `LoadVec4U32`・`bkt==0` アトミック回避・単一パス Pass 2 `QSATopKSelectV2Shader`（`123.5 → 62.0 ms`, **1.99×**, `QSAScoreBatch=1024`）、8 スレッド並列プレフィックスステージング、さらに `AdaptiveCache` の Queue 3 DMA 上書き前の即時 `cold` 降格＋`PrefillChunk` 冒頭 `FlushPending` によるデータ競合完全根絶と全ゲート回帰検証 | 空 18K **`6,033.5 tok/s`**（`3,054.9 ms`, 目標 `≥ 6,000` 達成）、128K 一括 **`5,827.3 tok/s`**（`22,492.9 ms`, 目標 `≥ 5,700` 超越）、146K+18K **`5,555.3 tok/s`**（`3,317.9 ms`, GPU/Wall `98.3%`, 目標 `≥ 5,500` 超越） | Gate A（EN/JA/JSON 全完全一致 & `KL=0.00000000`）、Gate B（`8/8 top1`, `meanKL=0.001709 ≤ 0.0025`, `LongContext_QSA_TopK_2150tok` PASS）、Elastic Memory PASS、Decode（Prose `106.2 tok/s`, JSON `149.3 tok/s`）PASS、全 179 パイプライン L0-I$ 警告ゼロ、全パッケージ単体テスト ＆ `go vet` PASS |

### Phase 8〜13 進捗
- **Phase 8** (`phase-8-profiler-baseline` / PR #9): 完了・マージ済
- **Phase 9** (`phase-9-prefill-20k-fused-moe` / PR #10): 完了・マージ済（18K `1,521 → 2,032 tok/s`, MoE `4,942 → 1,937 ms`, Gate B `meanKL=0.001739` PASS）
- **Phase 10** (`phase-10-prefill-int8-dense-qsa-gdn` / PR #11): 完了・マージ済（空 18K `2,032 → 6,013.8 tok/s` (`3,064.9 ms`), 4K `4,005.9 tok/s`, Gate B `8/8 top1, meanKL=0.001376` PASS, Gate A `KL=0.00000000` PASS）
- **Phase 11** (`phase-11-decode-gpu-moe-dense` / PR #12): 完了・マージ済（`Prose T=1 55.4 tok/s`, `Prose MTP+Suffix 80.4 tok/s`, `JSON WideSuffix 67.0 tok/s`, Gate A `KL=0.00000000` & `exactMatch=true`, Gate B `8/8 top1, meanKL=0.001410` PASS, L0-I$ 警告ゼロ）
- **Phase 12** (`phase-12-decode-cpu-miss-spec` / PR #13): 完了・マージ済（`Prose T=1 56.5 tok/s`, `Prose MTP+Suffix 106.5 tok/s`, `JSON WideSuffix 148.4 tok/s`, Gate A EN/JA/JSON 全完全一致 & `KL=0.00000000`, Gate B `8/8 top1, meanKL=0.001646` PASS, 全 179 パイプライン L0-I$ 警告ゼロ）
- **Phase 13** (`phase-13-longctx-final-verify` / PR #14): 完了・R9700 実機検証済（空 18K `6,033.5 tok/s` / 128K 一括 `5,827.3 tok/s` / 146K+18K `5,555.3 tok/s`, Gate A/B・Elastic・Decode・全 179 パイプライン L0-I$ 警告ゼロ全合格）

---

## 仕様書完全準拠ロードマップ（Phase 14〜19：A・B・C 群全ギャップ解消）

設計仕様書（`design-spec-qwen38fn-go-vulkan.md`）とソースコードの全領域突き合わせ監査で特定された A・B・C 群（Phase 0 実機ピボット済みの D 群を除く全項目）を 100% 解消する 6 Phase ロードマップ。

| Phase | ブランチ名 | 主な実装項目 | 完了ゲート |
|---|---|---|---|
| **Phase 14** | `phase-14-kv-streaming-yarn` | **SysRAM KV ストリーミング（32K VRAM 窓＋ゼロコピー GTT 全長 KV＋Queue 2 非同期先読み）＋ページ化レイアウト `[vPage][kv_head][4][...]` ＋ 1M YaRN（3 項 Cody-Waite 高精度 RoPE、`factor=4.0, mscale=1.1386`）＋ Hadamard 回転 `K8V4` (`-22.3%`) / `Q4_0` (`-44.6%`) KV 量子化** | `KVResidentCells=32768` のまま **134K Needle-in-a-Haystack** で先頭付近の秘密コードを完全再現、`200K FullVRAM vs 32K Streaming` Prefill `top1` 一致・`KL ≤ 1e-3` & Decode `11/11` 完全一致 (`maxKL=1.4e-5`)、`k8v4`/`q4_0`/1M YaRN 全合格、18K `6,010 tok/s`・128K `5,720 tok/s`・146K+18K `5,400 tok/s`・183 パイプライン L0-I$ 警告ゼロ |
| **Phase 15** | `phase-15-prefix-checkpoint-qsa-bugs` | 16K 刻みオフヒープチェックポイント（GDN/Conv/PLE/Indexer/KV）＋ロールバック＆マルチターン `<think>` プレフィックス一致修正、`OPTIN=0` 0-ULP 決定論 Prefill スイッチ＋`idxDead` (`+1e9`) 結線、MTP 1-token KV ホール修正＋MTP Indexer 結線、`TopK<=0` バグ修正＋確率的投機棄却サンプリング | チェックポイント復元 KL 0.00000、128K `OPTIN=0` 決定論 KL 0.00000、MTP ホール＆`TopK=0` 回帰テスト合格 |
| **Phase 16** | `phase-16-vision-gpu-mrope-e2e` | 27 層 ViT + `qwen3vl_merger` の Vulkan Compute GPU 化（CPU オラクル照合）＋独立アンロード、3D M-RoPE (`[11, 11, 10, 0]`)、画像トークン注入と OpenAI `image_url` / Anthropic `image` E2E 結線 | GPU ViT vs CPU オラクル数値一致、実画像入力 E2E 生成合格、Vision 独立アンロード VRAM 解放確認 |
| **Phase 17** | `phase-17-http-multiproto-stream-template` | UTF-8 安全ステートフル `<think>`/`<tool_call>` ストリームパーサ、`/v1/chat/completions`・`/v1/responses`・`/v1/messages` 3 API 完全 SSE・ツール・温度/停止/ペナルティ対応、`r.Context()` 生成即時中断、GGUF `chat_template.jinja` 準拠、`GET /metrics` Prometheus (`vllm:*` + 層別 + 階層ヒット率) | 全 3 プロトコル SSE/ツール/キャンセル/ペナルティ/`/metrics` 統合テスト合格 |
| **Phase 18** | `phase-18-esp-cli-startup-adapt-persist` | ESP CLI 完全対応（複数 `--control-vector-scaled` 加算・`--control-vector-layer-range`・`--cvec-dir`・`--cvec-mode project|add`・プレフィックスキー化）、AdaptiveCache プロファイル永続化＋`--adapt-decay`/`--adapt-every`、高速起動残項目（`io_uring` 64-blob `O_DIRECT`、Dense/MTP 並行先読み＋MTP `DONTNEED`、GGUF/GPU メタデータキャッシュ） | ESP `project`/`add`・複数ベクトル・永続キャッシュ・高速起動テスト合格 |
| **Phase 19** | `phase-19-decode-prefill-tail-auxcpus-final` | Prefill 末尾＋Decode 初手コアレッシング、Decode `ROUTE_V4=2` ミス専用活性転送、`--aux-cpus auto` コア固定、Wide Suffix `T=6..16` 遅延事前録画 CB＋`--mtp-spec`/`--mtp-cum`、全仕様 E2E 総合検証 | Gate A/B・134K Streaming・Vision・HTTP 3 API・Elastic・Prefill/Decode ベンチマーク全項目最終合格 |

### Phase 14〜19 進捗
- **Phase 14** (`phase-14-kv-streaming-yarn` / PR #15): 完了・R9700 実機検証済（134K Needle `"ZETA-94827-KRYPTON"` 完全再現 @ `5,507 tok/s` (`KVResidentCells=32768`, 4.10× 超過)、200K FullVRAM vs 32K Streaming Prefill `top1` 一致 `KL=1.82e-4` & Decode `11/11` 完全一致 `maxKL=1.40e-5`、`k8v4` (`-22.3%`, `KL=0.0003`) / `q4_0` (`-44.6%`, `KL=0.0003`) / 1M YaRN (`factor=4.0, mscale=1.1386`) 全合格、空 18K `6,010.2 tok/s` / 128K 一括 `5,720.5 tok/s` / 146K+18K `5,400.3 tok/s`、Decode Prose `104.8 tok/s` / JSON `157.0 tok/s`、Gate A/B・全 183 パイプライン L0-I$ 警告ゼロ全合格）
- **Phase 15** (`phase-15-prefix-checkpoint-qsa-bugs` / PR #16): 完了・R9700 実機検証済（16K オフヒープ `mmap` チェックポイント保存・復元＋ESP ダイジェスト分離・マルチターン `<think>` プレフィックス一致、決定論的 `QSATopKSelectV2` により 134K FullVRAM vs 32K Streaming Prefill/Decode とも **`KL=0.000e+00`** 完全一致達成、`OPTIN=0` (`--optin 0`) 0-ULP 決定論 Prefill (`KL=0.000e+00, maxDiff=0.000e+00`)、MTP 1-token KV ホール修正＋長文脈 Block Indexer 結線、`TopK<=0` フル語彙修正＋ロスレス Leviathan/Chen 確率的棄却サンプリング (`TVD ≤ 0.0033`) 全合格）
- **Phase 16** (`phase-16-vision-gpu-mrope-e2e` / PR #17): 完了・R9700 実機検証済（27 層 ViT + 双線形 2D 位置埋め込み + 2D Vision RoPE + 2×2 `qwen3vl_merger` の Vulkan Compute GPU 化 `cos=1.0000000 / maxDiff=1.17e-06`・0 VGPR spills、`384×384` `285.5ms`・`768×768` `1500.9ms`、3D Interleaved M-RoPE `[11, 11, 10, 0]` 全 5 QSA RoPE シェーダ結線 `maxDiff=6.56e-07`、Engine `ImageSpans` 注入＋`ImageDigest` 分離、HTTP OpenAI `/v1/chat/completions`・`/v1/responses`・Anthropic `/v1/messages` マルチモーダル E2E 結線＆独立 `/v1/vision/unload`・`/v1/vision/load` 実装。実機画像認識 SolidRed/Blue/Green/Yellow 100% 正答＋Gate A/B・Static RADV 全合格）
