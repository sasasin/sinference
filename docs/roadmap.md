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
