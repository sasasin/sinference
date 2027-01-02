# AGENTS.md

`sinference-qwen38fn-r9700` で作業するエージェント向けの前提・制約・検証手順です。詳細は `docs/` 配下に委譲しています。

## 1. プロジェクト前提と非目標

- **対象特化**: `Qwen3.8-Flash-Next (UD-IQ2_XS, 48 層・512 Expert・PLE Engram BF16・MTP iq4_nl)` × AMD Radeon AI PRO R9700（`gfx1201`, ROCm 10.2+）。
- **外部 Go 依存ゼロ**: `go.mod` に外部モジュールを追加しない。
- **ビルド時 SDK 不要**: ROCm SDK ヘッダ・LLVM・HIP コンパイラを使わず、Raw HSA 動的ロード（`dlopen("libhsa-runtime64.so.1")`）と純 Go `.hsaco` / `PM4_IB` 直接生成を維持する。
- **やらないこと**: 他モデル・他量子化・他 GPU 向けの汎用抽象化を入れない。
- **歴史的経緯を書かない**: README・ドキュメント・コメントに過去の実装方式との比較や移行経緯を残さない。

## 2. リポジトリの地図

- `cmd/sinference-qwen38fn-r9700`: 単一バイナリ CLI（`serve` / `mtpconvert` / `oracle` / `hsaprobe` / `doctor`）
- 共有基盤モジュール（外部 Go 依存ゼロ・第一者モジュール）:
  - [`github.com/sasasin/sinference-rdna4`](https://github.com/sasasin/sinference-rdna4): `rdna4` / `rdna4/ir`（純 Go RDNA4 アセンブラ・SSA IR・`.hsaco` 生成）、`hsa`（Raw HSA / `PM4_IB` / SDMA）、`hsacheck`（GPU 健全性・環境フィンガープリント）、`cmd/rdna4audit`（RDNA4 固有監査ツール）
  - [`github.com/sasasin/sinference-core`](https://github.com/sasasin/sinference-core): `server`（OpenAI / Anthropic HTTP サーバ）、`lifecycle`、`elastic`、`chat` / `chat/qwen`、`diag`、`speculative`、`iouring`、`osenv`、`gguf`、`hfcache`、`verify`
- `internal/isa`: `Qwen3.8-Flash-Next` 向け推論カーネル群と静的 / 差分検証
- `internal/engine`, `internal/prefill`, `internal/plecache`: 推論本体、3 階層メモリ（VRAM / SysRAM / SSD）、SealKV、PLE Engram キャッシュ
- `internal/server`, `internal/lifecycle`, `internal/envcheck`, `internal/cpuexec`: `sinference-core` / `sinference-rdna4` への薄い接続層と AVX2 ミスワーカー
- `internal/modelpath`: `-model-dir` / `SINFERENCE_MODELS_DIR` / Hugging Face キャッシュ自動探索・変換済み MTP 既定配置（`sinference-core/hfcache` 利用）
- `internal/testutil`: テスト用モデルパス解決（`internal/modelpath` 経由）・ベンチマーク統一環境変数（[`bench_config.go`](internal/testutil/bench_config.go)）
- `tools/verify`: Qwen3.8 向け検証カタログ・衛生ゲート（`sinference-core/verify` 利用）
- `docs/verification-guide.md`: 検証ポリシー・所要時間内訳・分析手順・ティア追加基準
- `docs/code-quality-guide.md`: Go 静的監査・フォーマッタ・リンタ選定・構造複雑度基準と分割指針
- `.golangci.yml`: 単体 CLI 用 `golangci-lint` v2 設定（本番コード除外ルールなし・構造 4 リンタのみ `_test.go` 対象外）

## 3. 検証・ベンチマークコマンド

すべてのコマンドはリポジトリルートで実行します。

```bash
# 実装中（モデル不要・高速）
gofmt -s -l .
go vet ./...
go test -short -count=1 ./...
go run ./tools/verify gate --fast
# 単体 CLI 導入環境での静的リンタ監査
golangci-lint run ./...

# PR マージ前（Tier 1〜2） / 長文・QSA 改修時（Tier 1〜3） / 環境更新後スモーク
go run ./tools/verify gate
go run ./tools/verify gate --full
go run ./tools/verify gate --env-check

# ベンチマーク（既定はクリーン計測: SINFERENCE_GPUPROF=0）
go run ./tools/verify bench
go run ./tools/verify bench --prof --only issue18,issue63-aiperf --kv int8 --depths 983040

# 集計・過去ラン比較（ログ保存先: verifylogs/）
go run ./tools/verify report
go run ./tools/verify report --diff verifylogs/<base> verifylogs/latest

# RDNA 4 仕様・ROCm 差分棚卸し・外界接点カバレッジ（GPU 不要、保存先: verifylogs/rdna4audit/）
go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit check-abi
go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit boundary --consumer-dir .
go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit all --consumer-dir .
go run github.com/sasasin/sinference-rdna4/cmd/rdna4audit diff verifylogs/rdna4audit/<base> verifylogs/rdna4audit/latest
```

詳細・ティア定義・環境変数・分析手順は [docs/verification-guide.md](docs/verification-guide.md)、静的品質・構造基準は [docs/code-quality-guide.md](docs/code-quality-guide.md) を参照してください。`gfx1201` 機能台帳と ROCm 更新時の再点検手順は `sinference-rdna4` リポジトリの `docs/rdna4-hardware-guide.md` を参照してください。

## 4. GPU・計測・テストの厳守ルール

- **GPU テスト・ベンチマークは絶対に並列実行しない**（直列実行。`tools/verify` の `verifylogs/.lock` で排他する）。
- GPU テストには必ず `-count=1` を付ける。
- `power1_cap`（基準計測 `275 W`）を明示指示なく変更しない。
- 性能比較は **同一 `power1_cap`・同一 `kvQuant`・クリーン条件（`SINFERENCE_GPUPROF=0`）** の結果同士で行う。
- 既存ベンチマークのワークロード（プロンプト・トークン数・採点条件）を勝手に改変しない。
- モデル読込または GPU 実行を伴うテストには冒頭に `if testing.Short() { t.Skip(...) }` を必ず入れる（`go test -short -count=1 ./...` の並列 GPU 競合を防止し、`tools/verify/short_guard_test.go` で `testutil.*` 経由のモデル参照を含め漏れを検知する）。
- 衛生ルール（`gofmt -s` 準拠・ローカル絶対パス禁止・退職済み用語禁止・CLI サブコマンドと `README.md` / `AGENTS.md` の同期・本番 `os.Getenv` 登録制）は `tools/verify/hygiene_test.go` で自動検査される。
- 静的品質ルール（`//nolint` 禁止・`internal/` 本番 `fmt.Print*` 禁止・関数／ファイルの構造複雑度基準）は `tools/verify/quality_test.go` と [docs/code-quality-guide.md](docs/code-quality-guide.md) に従う。指摘を `//nolint` や除外ルール追加で回避せず、コード・構造修正で解消する。
- `internal/isa` の構造分割では `.hsaco` バイナリ一致検証で機械語不変を確認する。
- 最適化サイクルの区切りでは `docs/verification-guide.md` セクション 6 の引き算・衛生チェック（`rdna4audit unused`・`hygiene_test.go`・`rdna4audit boundary`）を実施する。
- 新規ベンチマークは [`internal/testutil/bench_config.go`](internal/testutil/bench_config.go) の統一環境変数（`SINFERENCE_KV_QUANT` / `SINFERENCE_GPUPROF` / `SINFERENCE_BENCH_DEPTHS`）に従う。ティア追加の判断基準は [docs/verification-guide.md](docs/verification-guide.md) セクション 5 を参照。

## 5. 品質の不変条件

- 速度最適化でも品質（FP32 Oracle との KL・Top-1 一致・0-ULP・Coherence）を崩さない。
- 推測で数値を語らず、実測ログ（`verifylogs/`）に基づく値だけを報告する。
- `GPUProfiler` 出力で `Overflow=true` が出た計測や `worker_errors > 0` の計測は性能比較に使わない。

## 6. Git / PR / ライセンス運用

- 作業は `main` から作成した作業ブランチで行う。`push`・PR 作成・マージは明示指示があるときに実施する。
- PR のタイトル・説明文および Issue への報告コメントは自然な日本語で、変更内容を噛み砕いて書く。
- 量子化テーブルや第三者由来コードの出入りがある場合は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を更新する。
- `/models/`・`/verifylogs/`・`*.test` をコミットしない。
