# Go 静的コード品質ガイド

`sinference` の Go コード品質基準・リンタ選定・リファクタリング時の検証手順を定めます。数値の正本は [`tools/verify/quality_limits.go`](../tools/verify/quality_limits.go) と [`.golangci.yml`](../.golangci.yml) に置きます。

---

## 1. 基本方針

- **除外ルール・`//nolint` を原則設けない**: リンタや構造監査の指摘は、除外設定や抑制コメントで回避せず、コードや構造を直して解消します。
- **外部 Go 依存ゼロとの両立**: `go.mod` には外部モジュールを追加しません。常設の静的検査は Go 標準ツール（`gofmt -s`, `go vet`）と [`tools/verify`](../tools/verify/quality.go) の純 Go AST 検査で `gate --fast` に組み込み、`golangci-lint` は単体 CLI として併用します。
- **安全ネットとセットで構造を整理する**: ホットパスやコンパイラ・カーネル記述の分割は、機械語一致または品質・速度ゲートで無退行を確認しながら進めます。

---

## 2. ツールと選定基準

### 常設必須ゲート（`tools/verify gate --fast`）

- `gofmt -s` 差分ゼロ（[`tools/verify/hygiene_test.go`](../tools/verify/hygiene_test.go) の `TestHygieneGofmt`）
- `go vet ./...`（Go 標準アナライザ）
- 純 Go 構造品質・禁止事項検査（[`tools/verify/quality_test.go`](../tools/verify/quality_test.go)）: `//nolint` ゼロ、`internal/` 本番の `fmt.Print*` ゼロ、ファイル長・関数 5 指標の上限／ラチェット検査

### 単体 CLI リンタ（`golangci-lint` v2）

| 区分 | 対象 | 目的 |
|---|---|---|
| **有効化** | `gofmt`（simplify）, `goimports`, `govet`, `staticcheck`（`SA*`/`S1*`/`QF*`）, `errcheck`, `ineffassign`, `unused`, `errorlint`, `bodyclose`, `noctx`, `nilerr`, `unconvert`, `misspell`, `gocritic`, `revive`（バグ・保守性系） | 正確性・バグ予防・イディオム統一を除外ルールなしで通す |
| **最終固定** | `funlen`, `gocyclo`, `gocognit`, `nestif` | 全パッケージのラチェット撤去後に `.golangci.yml` 側でもハードロック |

### 意図的に採用しない検査と理由

| 検査 | 採用しない理由 |
|---|---|
| `govet` の `fieldalignment` | GPU Kernarg や `hsa_abi.h` 突合構造体のバイト配置契約を壊すため |
| `gosec` の `G103` (`unsafe`) / `G115`（整数幅変換） | Raw HSA・Kernarg・RDNA4 エンコードと構造的に衝突し、契約は `check-abi` と `TestPushConstLayoutAllKernels` で直接検証しているため |
| `mnd`（マジックナンバー禁止） | RDNA4 オペコード・ビットマスク・タイル定数と不適合のため |
| `revive` の `exported` 全強制 / `staticcheck` の `ST*` | `internal/` 主体のコードベースに定型コメントを強制するとノイズが大きくなるため |
| `exhaustruct`, `varnamelen`, `wrapcheck`, `ireturn`, `godot` | 過度なスタイル強制により `//nolint` の温床になるため |
| `gocritic` の `commentedOutCode` | RDNA4 アセンブリ・数式コメントをコメントアウトコードと誤検知するため |
| `gocritic` の `captLocal` | 行列・テンソル次元名（`T`, `M`, `N`, `K`, `D`, `C`）と衝突するため |
| `gocritic` の `dupSubExpr` / `uncheckedInlineErr` | CGO 展開コード（`pool.go` / `hsa.go`）で偽陽性を出すため |

---

## 3. 粒度別の構造・複雑度基準

### 本番コード（非 `*_test.go`）

| 粒度 | 指標 | 目標上限 | 備考 |
|---|---|---:|---|
| 関数 | 最大ネスト深度 | `4` | 早期リターン・ガード節・ヘルパ抽出で解消 |
| 関数 | 認知複雑度 | `25` | ネストと分岐の複合負荷（フラットな `switch` を過大評価しない） |
| 関数 | 循環複雑度 | `25` | Op カテゴリ別やフェーズ別のメソッド分割で解消 |
| 関数 | 関数行数 | `120` | `decl.Pos()`〜`decl.End()` の行数 |
| 関数 | 引数数 | `6` | 超過時は `Config` / `Args` 構造体へ集約 |
| ファイル | ファイル行数 | `1000` | 責務単位のファイル分割で解消 |
| ディレクティブ | `//nolint` | `0` | テストコードを含む全 `.go` で禁止 |
| ログ出力 | `internal/` の `fmt.Print*` | `0` | 本番 `internal/` のみ禁止（CLI `cmd/` は可） |

### テストコード（`*_test.go`）

- フォーマット（`gofmt -s`）・正確性系（`go vet`, `staticcheck`, `errcheck`, `ineffassign`）と `//nolint` 禁止は本番と同一基準で適用します。
- 行数・複雑度の構造上限は本番コードを優先適用します。

### 過渡期のラチェット運用

既存の超過項目は [`tools/verify/quality_limits.go`](../tools/verify/quality_limits.go) の `fileLineBaselines` / `funcQualityBaselines` に現在値で記録し、以下の 3 ルールで段階的にゼロへ収束させます。

1. **新規混入禁止**: ベースライン未登録のファイル・関数が目標上限を超えると FAIL。
2. **悪化禁止**: 登録済み項目がいずれかの指標でベースラインを上回ると FAIL。
3. **残置禁止**: 全指標が目標上限以下へ改善された項目、または削除された項目がベースラインに残っていると FAIL（撤去を強制）。

---

## 4. 地層別の分割指針と安全ネット

| 地層 | 主な対象 | 分割パターン | 安全ネット |
|---|---|---|---|
| **制御・基盤層** | `cmd/`, `internal/engine`, `elastic`, `iouring`, `server`, `oracle`, `tools/` | 早期リターン、フェーズ別ヘルパ抽出、引数構造体化、責務別ファイル分割 | `go test -short`、Tier 1〜2 `gate`、ホットパス変更時はクリーン `bench`（`SINFERENCE_GPUPROF=0`, `275 W`） |
| **SSA IR コンパイラ層** | `internal/rdna4/ir` | Op カテゴリ別メソッド分割（算術・メモリ・制御・WMMA 等） | `.hsaco` SHA-256 完全一致テスト + `gate --fast` |
| **RDNA4 カーネル記述層** | `internal/isa` | プロローグ／メインループ／エピローグのステージ別ヘルパ分割 | `.hsaco` SHA-256 完全一致テスト + `TestPushConstLayoutAllKernels` + `gate --fast` |

`.hsaco` 生成ロジックは起動時のみ実行されるため、Go 側のヘルパ分割で生成バイナリの SHA-256 が一致すれば、GPU 推論速度・精度への影響がないことを CPU 側で確認できます。

---

## 5. 確認コマンド

```bash
# フォーマット確認（差分 0 件であること）
gofmt -s -l .

# 標準静的解析・全パッケージ短時間検証（構造ラチェット・hygiene・short_guard 含む）
go vet ./...
go test -short -count=1 ./...

# 単体 CLI リンタ（導入環境）
golangci-lint run ./...
```
