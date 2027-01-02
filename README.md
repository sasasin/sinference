# sinference-qwen38fn-r9700

`Qwen3.8-Flash-Next (UD-IQ2_XS)` と AMD Radeon AI PRO R9700 (`gfx1201`) に特化した、外部 Go 依存ゼロの Raw HSA + 純 Go RDNA4 ISA 推論エンジンです。ビルド時に ROCm SDK ヘッダも LLVM / HIP コンパイラも使わず、Go から RDNA4 のネイティブ機械語（`.hsaco`）と `PM4_IB` コマンド列を直接生成して、最大 1M 文脈を単一バイナリで高速に推論します。

## 何を解決しようとしたか

`Qwen3.8-Flash-Next (UD-IQ2_XS)` は本体約 47 GB（512 Expert × 48 層）と PLE（Engram、約 28.8 GB〜）を持つ MoE モデルで、32 GiB VRAM の GPU 単体には収まりません。推論エンジン専用サーバーではない、GUI や他アプリが共存するデスクトップ機上で、VRAM / RAM を分け合いながら常駐運用したい。

一般的な推論エンジンは多モデル・多 GPU 対応のため、Python / PyTorch や巨大なコンパイラ・抽象化層を抱えがちです。また、汎用シェーダコンパイラにレジスタ割り付けや命令スケジューリングを委ねると、物理レジスタ境界で意図しない occupancy 低下や性能劣化が起きやすくなります。さらに、数十 GB の読み込みによる起動遅延や、2K・32K・256K〜960K と文脈が伸びるにつれ KV 転送・ブロック検索・メモリ再確保で速度が急落する「長文の崖」も実運用上の壁になります。

品質劣化ゼロとデスクトップ常用を守ったまま、起動時間・短文速度・1M 長文速度を、実機の物理限界近くまで引き上げることが、 sinference-qwen38fn-r9700 の目標です。

## どのように解決を試みているか

汎用性を捨て「1 モデル・量子化 10 種・R9700 実機（`gfx1201`）」に特化して抽象化層を排除しました。外部依存ゼロの Go 標準ライブラリを軸に、ROCm SDK ヘッダ不要の動的ローダ（`dlopen("libhsa-runtime64.so.1")`）と、純 Go で RDNA4 (`gfx1201`) 機械語および AMDHSA Code Object v6（`.hsaco`）を直接生成する自前アセンブラ・構造化 SSA IR コンパイラを採用しています。Go 自体をカーネル特殊化のメタ言語として使い、C++ テンプレートや外部コンパイラなしで RDNA4 の 16×16×16 WMMA（INT8 / FP16）や GPU 側 `PACKET3_DISPATCH_INDIRECT`・`PM4_IB` を直接駆動し、CPU の AVX2 計算と薄い HSA ローダのみ最小限の C に分離しました。

メモリは VRAM（独立 512 MiB スラブ）・SysRAM（オフヒープ HugePage）・NVMe SSD（純 Go `io_uring` + `O_DIRECT`）の 3 階層で管理し、VRAM ↔ SysRAM の非同期転送には独立 SDMA エンジンを使います。起動時はホットな VRAM 層をファイル順に並列読み込みして短時間で READY とし、残りを裏で展開します。運用中は DRM sysfs の空き VRAM 予算を監視しながら、発火頻度に応じた非同期スワップと 512 MiB 単位の自律伸縮を行います。

10 ns GPU タイムスタンプ計測と、`.hsaco` 物理資源バリデータ・SSA IR Verifier・PushConst レイアウト自動照合を内製し、FP32 Oracle との KL / 0-ULP 検証を守りつつ性能改善に取り組んでいます。48 層単一 `PM4_IB` サブミット、GPU-driven 間接ディスパッチ、固定セグメント GTT、2 段 Coarse-to-Fine QSA、SealKV 量子化キャッシュにより、短文から 1M 長文文脈まで安定したスループットと推論品質を両立しています。

## やらないこと

他のモデルに対応すること、他の量子化形式に対応すること、他のハードウェアに対応することは、やりません。

## 前提ツール

- Ubuntu 26.04 (x86-64)
- Go（1.23 以降）
- ROCm HSA ランタイム（`libhsa-runtime64.so.1`、ROCm 10.2 以降で検証済み。ビルド時の ROCm SDK ヘッダや `hipcc` は不要）
- `uv`（`uvx hf download` で Hugging Face からモデルを取得するため）

## セットアップ

```bash
git clone https://github.com/sasasin/sinference-qwen38fn-r9700
cd sinference-qwen38fn-r9700
go install ./cmd/sinference-qwen38fn-r9700
```

単一バイナリ `sinference-qwen38fn-r9700`（`serve` / `mtpconvert` / `oracle` / `hsaprobe` / `doctor` サブコマンド同梱）がインストールされます（リモートから直接入れる場合は `go install github.com/sasasin/sinference-qwen38fn-r9700/cmd/sinference-qwen38fn-r9700@latest`、インストールせず実行する場合は `sinference-qwen38fn-r9700 ...` を `go run ./cmd/sinference-qwen38fn-r9700 ...` に読み替えてください）。

## モデルファイルの準備

[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) からモデル一式を `uvx hf download` で取得します（標準構成で約 78 GiB）。

```bash
uvx hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf \
  UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf \
  mmproj-BF16.gguf \
  engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file \
  MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf
```

`sinference-qwen38fn-r9700` は Hugging Face の既定キャッシュ（`$HF_HOME/hub` または `~/.cache/huggingface/hub`）を自動探索します。任意のディレクトリに配置する場合は `-model-dir` または環境変数 `SINFERENCE_MODELS_DIR` で指定してください（個別ファイルは `-shard1` / `-shard2` / `-ple` / `-mmproj` / `-mtp` で上書きできます）。

### PLE（n-gram / Engram テーブル）形式の選択（任意）

[unsloth/Qwen3.8-Flash-Next-GGUF/engram](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/engram) から別の量子化形式を取得した場合も、`-ple` 未指定時は `IQ4_NL` → `Q8_0` → `BF16` の順で自動選択されます。`sinference-qwen38fn-r9700` は GGUF ヘッダから形式を自動判別し、NVMe SSD から直接 `O_DIRECT` で読み込むため、どの形式を選んでも VRAM 消費は増えません。

| 形式 | ファイル名 | サイズ（目安） | 1 行（160 要素） | 特徴・選び方 |
|---|---|---:|---:|---|
| `IQ4_NL` | `engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file` | 約 28.8 GB（26.8 GiB） | 90 B | **標準推奨**（最小ディスク容量。`UD-IQ2_XS` 本体では QA / Tool / Code 正答率は上位形式と同等） |
| `Q8_0` | `engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file` | 約 54.4 GB（50.7 GiB） | 170 B | 高精度バランス（コード・英語 PPL で `BF16` 改善幅の約 8〜10 割を半分の容量で回収、速度低下なし） |
| `BF16` | `engram/Qwen3.8-Flash-Next-engram-BF16.gguf_file` | 約 102.4 GB（95.4 GiB） | 320 B | 無劣化リファレンス（検証用途向け。速度低下なし） |

> **Note:** 5-bit 系（`Q5_0` / `Q5_1`）は非対応です。未対応形式のファイルを `-ple` に渡した場合は起動時にエラーで終了します。

複数形式を取得済みの場合は `-ple q8_0` / `-ple bf16` / `-ple iq4_nl` のように量子化名で切り替えられます。

### MTP ドラフトモデルの量子化形式変更（任意）

初回 `sinference-qwen38fn-r9700 serve` 起動時に、Hugging Face キャッシュの `MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf` を推奨の `iq4_nl` 形式へ自動変換し、`$XDG_CACHE_HOME/sinference/mtp/`（既定 `~/.cache/sinference/mtp/`）へキャッシュします（2 回目以降はそのまま再利用します）。

`q2_0` や `q8_0` など別の形式へ事前変換・切り替えしたい場合のみ `sinference-qwen38fn-r9700 mtpconvert` を実行してください（既定 `-expert-type` は `iq4_nl`、`-in` / `-out` は省略可能です）。

```bash
# 例: q2_0 形式を事前変換して指定起動する
sinference-qwen38fn-r9700 mtpconvert -expert-type q2_0
sinference-qwen38fn-r9700 serve -mtp q2_0
```

| `-expert-type` | 生成サイズ | 特徴・推奨用途 |
|---|---:|---|
| `q2_0` | 約 848 MiB | 最小 VRAM（本体 MoE の VRAM 確保や JSON 編集重視向け） |
| `iq4_nl`（既定・推奨） | 約 1.49 GiB | 採択率と本体 VRAM 消費のバランスが最良（通常会話・コード生成向け） |
| `q8_0` | 約 2.66 GiB | 採択率上限確認・高品質ドラフト向け（VRAM 消費大） |

## sinference-qwen38fn-r9700 を起動/停止する

```bash
# 各オプションの表示
sinference-qwen38fn-r9700 help
sinference-qwen38fn-r9700 serve -help

# 環境・モデル検出の確認
sinference-qwen38fn-r9700 doctor

# 推論サーバー起動（OpenAI / Anthropic 互換 API）
sinference-qwen38fn-r9700 serve
```

ctrl+c で停止します。

### メモリ管理オプション

通常運用で意識するメモリ関連フラグは **`-elastic-vram-keep-mib`（既定 `1280` MiB）** と **`-elastic-sysram-keep-mib`（既定 `4096` MiB）** の 2 つだけです（必要に応じて長文上限の `-max-ctx` を指定）。
`sinference-qwen38fn-r9700` は指定された OS/他アプリ向けの空き枠を守りつつ、内側の利用可能予算内で「計算作業領域・KV キャッシュ ＞ ホットなエキスパートキャッシュ ＞ コールドなエキスパートキャッシュ ＞ Prefix チェックポイント ＞ PLE ホットキャッシュ」の優先順位で自動調停します。

PLE（Engram）のホットキャッシュは、空き SysRAM と追い出し圧に応じて 128 MiB 独立スラブ単位で自動伸縮し（既定上限：`IQ4_NL` / `Q8_0` は 4 GiB、`BF16` は 6 GiB）、SysRAM 逼迫時は MoE 補完セグメントより先に最優先で解放されます。上限変更や無効化は `-ple-cache-max-mib`（`-1`＝自動、`0`＝無効）、再起動後もホットな 2-gram / 3-gram を引き継ぎたい場合はオプトインで `-ple-cache-file ~/.local/share/sinference/ple-cache.bin` を指定できます（Phase 2 完了後の完全バックグラウンドでシーケンシャル先読み）。

`-max-vram-segs`（既定 `0`）、`-kv-resident`（既定 `32768`）、`-kv-quant`（既定 `int8`）、`-copy-ram-experts`（既定 `true`）は固定既定値を持つ上級者向けの手動上書きオプションです（詳細は `sinference-qwen38fn-r9700 serve -h` を参照）。

### 環境変数

- `HF_HOME`: Hugging Face キャッシュ基点ディレクトリ（`$HF_HOME/hub` を探索）
- `SINFERENCE_MODELS_DIR`: モデル探索ディレクトリ（`-model-dir` 指定時はフラグが優先）
- `XDG_CACHE_HOME`: GGUF メタデータキャッシュおよび自動変換済み MTP（`sinference/mtp/`）の保存基点
- `XDG_DATA_HOME`: `expert-profile.bin` / `draft_vocab_ja_en_code.bin` / `ple-cache.bin` 等の任意ファイルの保存基点（既定 `~/.local/share`）

## 接続設定例

Pi coding agent から接続するなら、たとえばこのように。

<details>
<summary>Pi coding agent 接続設定例</summary>

```
❯ cat ~/.pi/agent/models.json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "sinference": {
      "name": "sinference",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsDeveloperRole": true,
        "supportsReasoningEffort": false,
        "supportsStore": false,
        "maxTokensField": "max_tokens",
        "supportsUsageInStreaming": true,
        "supportsFinishReason": true,
        "thinkingFormat": "qwen",
        "supportsStrictMode": false,
        "promptCacheKeyMode": "disabled"
      },
      "models": [
        {
          "id": "Qwen3.8-Flash-Next-UD-IQ2_XS",
          "name": "Qwen3.8 Flash Next (sinference)",
          "input": ["text", "image"],
          "inputLimits": {
            "images": {
              "resize": {
                "maxWidth": 1568,
                "maxHeight": 1568,
                "maxBytes": 4194304,
                "jpegQuality": 75
              }
            }
          },
          "contextWindow": 1048576,
          "maxTokens": 16384,
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "none",
            "minimal": null,
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": null
          },
          "samplingParamsByThinkingLevel": {
            "low": { "reasoning_effort": "low" },
            "medium": { "reasoning_effort": "medium" },
            "high": { "reasoning_effort": "high" },
            "xhigh": { "reasoning_effort": "xhigh" }
          },
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

</details>


## 発展した使い方

### 1. Expert ホットネスプロファイル（`profile`）の生成と利用

`sinference-qwen38fn-r9700` は MoE の 512 Expert × 48 層のうち、使用頻度の高い Expert を優先して Tier 1（VRAM）へ配置します。
プロファイルファイル（`STRP` バイナリ形式）を事前に生成して `-profile` に指定すると、サーバー起動直後から VRAM ヒット率が高い状態で高速に Decode できます。

#### 生成方法（`-adapt-profile-save`）

`-adapt-profile-save` に出力先パスを指定してサーバーを起動し、普段使うプロンプト（日本語・英語・コードなど）で数回推論を実行します。AdaptiveCache が実際の Expert 発火頻度を学習し、64 デコード窓ごとおよびサーバー終了時に `~/.local/share/sinference/expert-profile.bin` へ自動保存します（親ディレクトリは自動作成されます）。

```bash
sinference-qwen38fn-r9700 serve -adapt-profile-save ~/.local/share/sinference/expert-profile.bin
```

#### `-profile` への指定例

生成したプロファイルを `-profile` に指定して起動します（`-adapt-profile-save` も同時に指定しておくと、運用しながら最新の発火傾向へ継続更新されます）。

```bash
sinference-qwen38fn-r9700 serve \
  -profile ~/.local/share/sinference/expert-profile.bin \
  -adapt-profile-save ~/.local/share/sinference/expert-profile.bin
```

### 2. 絞り込みドラフト語彙（`draft-vocab`）の生成と利用

MTP の Draft Head（`output.weight`）はデフォルトでは全 248,320 語彙（約 500 MiB）を走査します。
よく使う言語・コード・特殊トークンに絞った語彙 ID リスト（ヘッダなしの `uint32` little-endian 配列）を `-draft-vocab` に指定すると、MTP の Draft Head の VRAM 消費と計算時間を約 1/4（約 118 MiB）に削減できます（本体検証は全語彙で行うため推論品質は劣化しません）。

#### 生成例

以下は、Shard 1 の `tokenizer.ggml.tokens` から高頻度トークン・ASCII（英語／コード）・日本語（ひらがな／カタカナ／JIS 漢字／全角記号）・特殊トークン（約 59,000 語）を抽出して `~/.local/share/sinference/draft_vocab_ja_en_code.bin` を生成する一例です（Python 3 標準ライブラリのみ）。Shard 1 は Hugging Face キャッシュから自動検出します（別ディレクトリに置く場合は引数でパスを渡せます）。
`sinference-qwen38fn-r9700` が要求するのは「ヘッダなしの `uint32` little-endian トークン ID 配列」のみのため、対象言語や語彙数の選定基準は用途に合わせて自由に変更できます。

<details>
<summary>コードサンプル</summary>

```bash
python3 - <<'EOF'
import glob, os, struct, sys

rel = "UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
if len(sys.argv) > 1:
    shard1 = sys.argv[1]
else:
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    matches = sorted(glob.glob(os.path.join(hub, "models--unsloth--Qwen3.8-Flash-Next-GGUF", "snapshots", "*", rel)))
    if not matches:
        raise SystemExit("shard1 not found in HF cache; pass path as argument")
    shard1 = matches[-1]

out_path = os.path.expanduser("~/.local/share/sinference/draft_vocab_ja_en_code.bin")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

with open(shard1, "rb") as f:
    magic, _, _, kvc = struct.unpack("<IIQQ", f.read(24))
    assert magic == 0x46554747
    rstr = lambda: f.read(struct.unpack("<Q", f.read(8))[0])
    sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    def skip(vt):
        if vt in sizes: f.seek(sizes[vt], 1)
        elif vt == 8: rstr()
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in sizes: f.seek(sizes[et] * cnt, 1)
            else:
                for _ in range(cnt): skip(et)
    tokens = []
    for _ in range(kvc):
        k = rstr().decode("utf-8")
        vt = struct.unpack("<I", f.read(4))[0]
        if k == "tokenizer.ggml.tokens":
            et, cnt = struct.unpack("<IQ", f.read(12))
            tokens = [rstr() for _ in range(cnt)]
            break
        skip(vt)

bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = list(bs)
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
b2u = {chr(c): b for b, c in zip(bs, cs)}

ids = []
for tid, raw in enumerate(tokens):
    if tid < 30000 or tid >= 248040:
        ids.append(tid)
        continue
    try:
        dec = bytes(b2u[c] for c in raw.decode("utf-8")).decode("utf-8")
    except Exception:
        continue
    if not dec:
        continue
    if tid < 50000 and dec.isascii():
        ids.append(tid)
    elif any(0x3000 <= ord(c) <= 0x30FF or 0xFF00 <= ord(c) <= 0xFFEF for c in dec):
        ids.append(tid)
    elif len(dec) == 1 and 0x4E00 <= ord(dec) <= 0x9FFF:
        try:
            dec.encode("cp932")
            ids.append(tid)
        except UnicodeEncodeError:
            pass

with open(out_path, "wb") as f:
    f.write(struct.pack(f"<{len(ids)}I", *ids))
print(f"Wrote {len(ids)} token IDs ({len(ids)*4} bytes) -> {out_path}")
EOF
```
</details>


#### `-draft-vocab` / `-ple-cache-file` への指定例

```bash
sinference-qwen38fn-r9700 serve \
  -profile ~/.local/share/sinference/expert-profile.bin \
  -draft-vocab ~/.local/share/sinference/draft_vocab_ja_en_code.bin \
  -ple-cache-file ~/.local/share/sinference/ple-cache.bin
```

## 品質ゲート・ベンチマーク

品質ゲート（Tier 1〜3）およびベンチマークは `go run ./tools/verify` に統一されています。ログは `verifylogs/` 配下に自動保存され、`summary.md` の生成・差分比較まで行えます。手順・環境変数・所要時間の目安は [docs/verification-guide.md](docs/verification-guide.md) を参照してください。

## ライセンス

本リポジトリは [MIT License](LICENSE) の下で公開されています。
量子化テーブル・コードブック等の第三者由来コンテンツおよび著作権表記については [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
