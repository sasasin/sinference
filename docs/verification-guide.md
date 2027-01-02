# 品質ゲート・ベンチマーク検証ガイド

`sinference-qwen38fn-r9700` の品質ゲートとベンチマークは、プロジェクト非依存の汎用検証工場 [`tools/verify`](../tools/verify/main.go) に統一されています。並列 GPU 実行の排他ロック、`.env` 自動読込（既存環境変数は非上書き）、衛生ゲート（[`hygiene_test.go`](../tools/verify/hygiene_test.go)・[`short_guard_test.go`](../tools/verify/short_guard_test.go)）、エンジン系ゲートのステップ別実行、`verifylogs/` へのログ保存、`summary.md` の自動生成・差分比較まで 1 コマンドで完結します。

ハードウェア／ROCm 固有の監査（ABI 実ヘッダ突合、ISA 照合、3 層デッドコード検知、外界接点カバレッジ）は [`github.com/sasasin/sinference-rdna4/cmd/rdna4audit`](https://github.com/sasasin/sinference-rdna4) に責務分離しています。

---

## 1. 運用ポリシー

### ログ規約（`verifylogs/`）

- 実行ごとに `verifylogs/<YYYYMMDD_HHMMSS>_<git-sha>_<mode>/` を自動作成し、`verifylogs/latest` シンボリックリンクを更新します（`/verifylogs/` は `.gitignore` 対象）。
- 同時実行を防ぐため `verifylogs/.lock` で排他ロック（`flock`）を取ります。
- 各ランのフォルダに以下を保存します。
  - `01_<step>.log`, `02_<step>.log`, ... : ステップごとの生ログ
  - `meta.json` : コミット、ブランチ、dirty 有無、`power1_cap`、ROCm バージョン、プロファイラ ON/OFF、各ステップの結果と実測秒数
  - `summary.md` : 健全性チェック・品質ゲート証跡・ベンチマーク主要指標・GPU プロファイル要約

### 統一環境変数（[`internal/testutil/bench_config.go`](../internal/testutil/bench_config.go)）

全ベンチマークスイートが共通の環境変数とデフォルト値を参照します。`go run ./tools/verify` を使う場合はフラグから自動設定されます。

| 環境変数 | デフォルト | 内容 |
|---|---|---|
| `SINFERENCE_KV_QUANT` | `int8` | KV キャッシュ量子化モード（`int8` / `sealkv42` 等）。`Startup` や `Phase8` も含め全スイートで参照 |
| `SINFERENCE_GPUPROF` | `0`（OFF） | `1`（または `true`/`yes`/`on`）のとき 10 ns `GPUProfiler` 計測を実行 |
| `SINFERENCE_BENCH_DEPTHS` | スイート既定 | カンマ区切りのコンテキスト深度フィルタ（例: `4096,983040`）。`issue17` / `issue18` / `issue63` 共通 |
| `HF_HOME` / `SINFERENCE_MODELS_DIR` | HF 既定キャッシュ | モデル探索基点。Hugging Face 既定キャッシュ外にモデルを配置する場合は `SINFERENCE_MODELS_DIR`（`go test` 時は各パッケージ直下で実行されるため絶対パス、例: `"$PWD/models"`）を環境変数または `.env` で指定 |

### 品質ゲートの 3 ティア

| ティア | フラグ | 用途 | 対象 |
|---|---|---|---|
| **Tier 1** | `--fast` | 実装中の確認（モデル不要） | `vet`, `unit`（`go test -short -count=1 ./...`: 全パッケージの単体・`short_guard`・`hygiene`（`gofmt -s` 含む）・`quality` 構造品質ゲート・Kernarg レイアウト）, `isa` |
| **Tier 2** | （既定） | 日常 PR マージ前の回帰ゲート | Tier 1 ＋ エンジン系 8 本（`Issue23`, `Issue24`, `Phase4`, `Phase5` `OPTIN=0/1`, `Phase6`, `Phase7`, `SealKV`） |
| **Tier 3** | `--full` | リリース前・長文 / QSA 改修時 | Tier 2 ＋ `Issue39`（132K 5 ドメイン Needle+KL, `OPTIN=0`）＋ `Issue18` GPU Indexer 一致検証 |

※ モデル読込または GPU 実行を伴うテストには `testing.Short()` ガードが入っているため、`go test -short -count=1 ./...` は純 CPU・モデル不要のテストだけを高速実行します（`testutil.*` 経由のモデル参照を含めガード漏れを [`short_guard_test.go`](../tools/verify/short_guard_test.go) で検知）。
※ リポジトリ直下に `.env`（`.gitignore` 対象）を置くと `tools/verify` 起動時に自動読込します（既に環境変数に設定済みの項目は上書きしません）。

---

## 2. 実行コマンド

すべてのコマンドはリポジトリルートで実行します。

```bash
# 利用できるゲート・ベンチマーク ID の確認
go run ./tools/verify list

# 実行せず計画だけ確認
go run ./tools/verify gate --full --dry-run
go run ./tools/verify bench --dry-run

# 品質ゲート
go run ./tools/verify gate --fast     # Tier 1（約 1 分）
go run ./tools/verify gate            # Tier 1〜2（既定・約 6 分）
go run ./tools/verify gate --full     # Tier 1〜3（約 11 分）

# ベンチマーク単体（既定はクリーン計測: SINFERENCE_GPUPROF=0）
go run ./tools/verify bench

# プロファイラ ON で特定項目だけピンポイント計測
go run ./tools/verify bench --prof --only issue18,issue63-aiperf --kv int8 --depths 983040
go run ./tools/verify bench --prof --only pi-1 --kv int8

# 完全品質ゲート + ベンチマーク（1 ランフォルダに連続記録）
go run ./tools/verify all

# ログ再集計・過去ランとの差分比較
go run ./tools/verify report
go run ./tools/verify report --diff verifylogs/<base> verifylogs/latest
```

`--only` で指定できる主なベンチマーク別名:
- `pi-1` / `pi-2` / `pi-3`（`SINFERENCE_PI_SUITE` を設定）
- `issue63-empty` / `issue63-depth` / `issue63-aiperf`（`SINFERENCE_ISSUE63_BENCH` を設定）

---

## 3. 所要時間の目安と内訳

以下は環境変数統一前の `main`（`88621d3`, AMD Radeon AI PRO R9700, `power1_cap=275 W`, ROCm 10.2.0）で実測した目安です。統一後は `SINFERENCE_GPUPROF=0` で `phase8` / `issue17` / `issue18` の GPUProf フェーズが省かれるため、クリーン計測はさらに短くなります。

### ベンチマーク（統一前の実測: 12 実行 = 約 30.9 分）

| スイート ID | `kvQuant` | 実測時間 |
|---|---|---:|
| `phase8-prefill` | `int8` | `28.5 s` |
| `phase8-decode` | `int8` | `44.1 s` |
| `startup` | `int8`（Run 1 / Run 2※） | `85.9 s` / `73.9 s` |
| `pi` | `int8` / `sealkv42` | `103.2 s` / `104.5 s` |
| `issue17` | `int8` / `sealkv42` | `106.8 s` / `94.2 s` |
| `issue18` | `int8` / `sealkv42` | `70.8 s` / `65.7 s` |
| `issue63`（`BENCH=all`, `GPUPROF=0`） | `int8` / `sealkv42` | `522.5 s` / `551.8 s` |

※ 統一前は `startup` が `SINFERENCE_KV_QUANT` 未参照でした。統一後は `int8` と `sealkv42` の両方を正しく計測します。

### 品質ゲート（実測合計: 約 10.8 分）

| 項目 | 実測時間 |
|---|---:|
| `vet` + `unit` | 約 `5 s` |
| `isa` | `41.7 s` |
| `gate-issue23` | `35.7 s` |
| `gate-issue24` | `34.8 s` |
| `gate-phase4` | `40.5 s` |
| `gate-phase5-optin0` / `gate-phase5-optin1` | `63.4 s` / `35.4 s` |
| `gate-phase6` | `40.2 s` |
| `gate-phase7` | `34.9 s` |
| `gate-sealkv` | `76.5 s` |
| `gate-issue39`（`OPTIN=0`） | `242.9 s` |

---

## 4. 実行後の分析手順

1. **`verifylogs/latest/summary.md` の Health Check を確認する**
   - `Steps PASS / FAIL` に FAIL がないこと
   - `Coherence PASSED / FAILED` に FAILED がないこと、`Max worker_errors` が `0` であること
   - `GPUProfiler Overflow=true` が `0` であること（`1` 以上ならディスパッチが欠落しているためクエリ上限を見直す）
   - `Min observed freeVRAM` に極端な落ち込み（TTM 退避の兆候）がないこと
2. **改善前後を比較する**
   - 必ず同一 `power1_cap`・同一 `kvQuant`・同一クリーン条件（`GPUPROF=0`）のラン同士を `go run ./tools/verify report --diff` で比較します（`power_cap` が異なる場合は警告が表示されます）。
3. **ボトルネックを切り分ける（`--prof` ランの生ログ / `summary.md`）**
   - `GPU/Wall % >= 90〜99%`: GPU 計算・帯域・電力上限律速。`Top Kernels` 上位のカーネル最適化・融合・VOPD 化を検討します（18K Prefill は `275 W` 上限付近）。
   - `GPU/Wall % < 80〜85%`: CPU 側待ち・同期・転送の隙間あり。`[CPU / Sync Events]`、`CBs`、`Barriers`、ステージ内訳の `CPU` / `Ready` / `Recl` / `Adapt` を確認します。
   - `Calls` が多く `Avg_us` / `AvgWGs` が小さいカーネルは呼び出し削減・隣接融合の候補、`Calls` が少なく `Avg_us` が大きいカーネルは計算・帯域効率の改善候補です。

### 補足ツール

- **Chrome Trace / Perfetto タイムライン出力**: `TestPiSessionProfileBench` に `SINFERENCE_PI_TRACE_OUT=/tmp/trace.json` を指定します（[`pi_session_bench_test.go`](../internal/engine/pi_session_bench_test.go#L515)）。
- **パイプライン静的統計（VGPR / SGPR / LDS 等）**: `TestPhase8PipelineStaticStats`（[`phase8_profile_test.go`](../internal/engine/phase8_profile_test.go#L14)）。
- **ROCm / ドライバ更新時の仕様差分・機能台帳**: `go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit all --consumer-dir .` と `sinference-rdna4` リポジトリの `docs/rdna4-hardware-guide.md`。
- **外界接点カバレッジ一覧（GPU 不要）**: `go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit boundary --consumer-dir .`（`--json` 可）。7 カテゴリの定義カバレッジと直近環境フィンガープリント照合結果を確認できます。
- **起動時自己診断**: `go run ./cmd/sinference-qwen38fn-r9700 doctor -strict`（OS/BIOS/FW/`io_uring`・副作用プローブ・7 項目 GPU POST）。
- **環境更新後スモークゲート（約 1〜2 分）**: OS・カーネル・`linux-firmware`・ROCm・GCC・Go・BIOS 設定を更新した直後は `go run ./tools/verify gate --env-check` を実行します（`vet` → `unit` → `rdna4audit check-abi` → `sinference-qwen38fn-r9700 doctor -strict` → `gate-phase7`）。PASS すると `verifylogs/last_verified_env.json`（`.gitignore` 対象）に環境フィンガープリントが記録され、以降 `sinference-qwen38fn-r9700 serve` / `doctor` / `rdna4audit all` 実行時に 1 項目でも変化があれば差分付きで警告されます。
- **任意の Ubuntu `apt` フック例**（`/etc/apt/apt.conf.d/99sinference-env-notify`）:
  ```text
  DPkg::Post-Invoke { "if [ -x /usr/bin/echo ]; then echo '[sinference] パッケージ更新後は再起動後に go run ./tools/verify gate --env-check を実行してください'; fi"; };
  ```

---

## 5. テスト・ベンチマークの追加判断基準

ティアが肥大化して日常的に回せなくなるのを防ぐため、新規のテスト・ベンチマークは「既存テストが見逃す新しい契約か」「時間予算に収まるか」の 2 軸で配置先を決めます。

### 品質ゲートへの追加基準

時間予算の目安は **Tier 1: 〜1 分、Tier 2: 合計 6〜8 分（1 本 60 秒以内）、Tier 3: 合計 12〜15 分** です。

| 行き先 | 入れる条件 | 入れないもの |
|---|---|---|
| **Tier 1 (`--fast`)** | モデル不要で数秒〜数十秒以内に終わり、決定的に PASS/FAIL するテスト（量子化、IR/ISA、カーネル単体差分、純 Go ロジック、ランナー）。新しいモデル不要パッケージを作ったら原則 `unit` に追加 | モデルファイルが必要なテスト、数分かかる探索テスト |
| **Tier 2（既定 `gate`）** | 実モデルが必要で **1 本 60 秒以内** に終わり、日常改修で壊れたら致命的かつ Tier 1 では検知できない本番契約（MTP/Greedy 一致、Prefill vs Decode の KL、Elastic 伸縮、SealKV / チェックポイント整合性など） | 特定バグだけの再現テスト（既存ゲートへのケース追加または単体テストに落とす）、1 本 2 分以上かかる長文テスト |
| **Tier 3 (`--full`)** | **1 本 1〜5 分** かかり、長文（32K〜960K）や大規模コーパスでしか露出しない品質契約（Needle-in-a-Haystack、長文 KL、長文 KV ストリーミング / GPU Indexer 一致など） | 一過性の実験評価 |
| **ティアに入れない（`*_test.go` のみ）** | 原因調査プローブ（`*_probe_test.go`）、特定 Issue の再現テスト（`*_repro_test.go`）、手動環境変数ガード付きのオフライン評価（PPL 計測など） | — |

迷ったときは、新ゲートを 1 本足す前に Tier 1 単体テストまたは既存ゲートへの 1 ケース追加で済まないかを先に検討します。

### ベンチマーク（`bench`）への追加基準

次の 3 つをすべて満たす場合のみ追加します。

1. 既存の 7 スイートが測っていない **新しいワークロード軸** である（例: `concurrency > 1`、Vision/MMProj 推論など）。
2. 今後も継続して回帰監視したい本番ユースケースである。
3. [`internal/testutil/bench_config.go`](../internal/testutil/bench_config.go) の統一環境変数（`SINFERENCE_KV_QUANT` / `SINFERENCE_GPUPROF` / `SINFERENCE_BENCH_DEPTHS`）に従い、[`tools/verify/report.go`](../tools/verify/report.go) で自動抽出・`--diff` 比較できるログを出せる。

単一カーネルのマイクロベンチ（必要時だけ `go test -run`）、一時的な A/B 比較テスト、既存スイートの条件違い（`--kv` / `--depths` / `--only` 別名で表現できるもの）は追加しません。

### 追加・更新時の最小チェックリスト

1. モデル読込または GPU 実行を伴うテストには冒頭に `if testing.Short() { t.Skip(...) }` を必ず入れる。
2. 単発の調査・再現ならティアに入れず、継続監視する契約なら上記基準で配置先を選ぶ。
3. `tools/verify` へ登録するときは [`suites.go`](../tools/verify/suites.go)（定義）、[`report.go`](../tools/verify/report.go)＋[`report_test.go`](../tools/verify/report_test.go)（指標抽出と単体テスト）、本ドキュメント（目安表）の 3 点セットで更新する。
4. 時間予算（Tier 2 が 8 分超、または `bench` が 35 分超）を超えたら、重複ケースの統合や Tier 3 への移設で棚卸しする。

---

## 6. 最適化サイクル後の引き算・衛生チェック手順

高速化フェーズで死蔵カーネル・未使用パイプライン・実験用環境変数が堆積しないよう、最適化の区切りで以下を順に確認します。

1. **3 層デッドコード棚卸し**: `go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit unused --consumer-dir .`
   - 層 1（`*Asm`）: 本番 0 回のうち [rdna4-hardware-guide.md](rdna4-hardware-guide.md) の待機登録済み（`parked`）以外（`unclassified`）を点検する。
   - 層 2（`internal/isa` `*Spec` / `*hsa.Kernel`）: `dead` / `test-only` の `*Spec` と未使用 `*hsa.Kernel` フィールドが `0` 件であることを確認する（差分テスト用リファレンス `diff-ref` は維持）。
   - 層 3（本番 `os.Getenv`）: 未登録の実験ノブが残っていないか確認し、勝敗確定済みのものは既定挙動を保ったまま撤去する。
2. **衛生・ガード・構造品質・全パッケージ単体テスト**: `go run ./tools/verify gate --fast`
   - `TestShortGuardCoverage`（`testing.Short()` 漏れゼロ）、`TestHygieneGofmt`、`TestHygieneNoLocalPaths`、`TestHygieneNoLegacyTerms`、`TestHygieneDocCLISync`、`TestHygieneProdEnvVarsRegistered`、`TestQualityNoNolint`、`TestQualityNoInternalFmtPrint`、`TestQualityStructuralLimits`、`TestPushConstLayoutAllKernels` を一括検証する。
   - 構造品質基準とリンタ選定の詳細は [code-quality-guide.md](code-quality-guide.md) を参照する。
3. **外界接点カバレッジ確認**: 環境更新後や ABI/PM4 変更時は `go run ./tools/verify gate --env-check` に続けて `go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit boundary --consumer-dir .` を実行し、全 7 カテゴリで定義 `100.0%`・`MATCH / PASS` を確認する。

---

## 7. `internal/engine` テストファイル分類一覧（40 本）

ファイル名が開発単位のままのものも含め、契約・用途別に整理しています。ゲート・ベンチマーク・ガイドから参照される `Test*` 名は維持しています。

| 分類 | ファイル |
|---|---|
| **Tier 2 品質ゲート（`gate`）** | `mtp_early_stop_test.go` (`gate-issue23`), `zero_miss_sync_test.go` (`gate-issue24`), `phase4_test.go` (`gate-phase4`), `phase5_test.go` (`gate-phase5-optin0/1`), `phase6_test.go` (`gate-phase6`), `phase7_test.go` (`gate-phase7`), `sealkv_quality_eval_test.go` (`gate-sealkv`) |
| **Tier 3 品質ゲート（`gate --full`）** | `issue39_quality_test.go` (`gate-issue39`), `issue18_longctx_decode_bench_test.go` (`gate-issue18-idx`) |
| **統一ベンチマーク（`bench`）** | `phase8_profile_test.go`, `prefill_startup_bench_test.go`, `pi_workload_bench_test.go`, `issue17_longctx_prefill_bench_test.go`, `issue18_longctx_decode_bench_test.go` |
| **純 CPU / `-short` 単体・テストデータ** | `elastic_budget_test.go`, `idx_raw_tail_test.go`, `phase17_sampler_stop_test.go`, `ple_tasks_data_test.go`, `qsa_topk_test.go`, `phase14_kv_stream_test.go`（一部）, `phase15_checkpoint_qsa_test.go`（一部）, `phase16_vision_mrope_test.go`（一部）, `ple_quant_test.go`（一部） |
| **個別統合・品質・回帰テスト** | `adapt_swap_test.go`, `dgc_commit_test.go`, `elastic_sdma_test.go`, `engine_test.go`, `gpu_sampling_test.go`, `phase14_kv_stream_test.go`, `phase15_checkpoint_qsa_test.go`, `phase16_vision_mrope_test.go`, `phase18_esp_fastload_test.go`, `phase19_final_test.go`, `prefill_head_align_test.go`, `ple_quant_test.go` |
| **調査プローブ・再現・オフライン評価** | `gtt_miss_probe_test.go`, `issue128_repro_test.go`, `longctx_bench_test.go`, `mtp_quant_bench_test.go`, `phase4_bench_test.go`, `phase13_longctx_test.go`, `pi_session_bench_test.go`, `ple_eval_test.go`, `ple_hot_cache_bench_test.go`, `ple_tasks_eval_test.go` |
