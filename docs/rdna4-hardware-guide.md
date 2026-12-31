# RDNA 4 (`gfx1201`) ハードウェア機能台帳・棚卸し運用ガイド

AMD Radeon AI PRO R9700（`gfx1201`, 64 CU / 32 WGP, 64 MB L2 Infinity Cache, ROCm 10.2+）で確定している命令・ランタイム機能の判定台帳と、ROCm / ドライバ更新時に差分を再点検する手順です。

棚卸しは純 Go・GPU 不要の [`tools/rdna4audit`](../tools/rdna4audit/main.go) にまとめています。品質ゲートとベンチマーク実行については [verification-guide.md](verification-guide.md) を参照してください。

---

## 1. 点検を回すタイミング

- ROCm をアップデートしたとき（例: `10.2` → `10.x`）
- `amdgpu` カーネルドライバを更新したとき（`nvd.h` や KFD 側の挙動確認）
- 新しい高速化サイクルを始めるとき（未活用の命令・API の再発掘）
- `internal/rdna4/asm.go` に命令を追加したあとの呼び出し漏れ点検

---

## 2. `tools/rdna4audit` の使い方と保存先

すべてのコマンドはリポジトリルートで実行します（GPU 不要、外部 Go 依存ゼロ）。

```bash
# 埋蔵資産点検・ROCm 差分をまとめて実行し、スナップショットを保存
go run ./tools/rdna4audit all

# 過去の ROCm スナップショットとの差分だけを表示
go run ./tools/rdna4audit diff verifylogs/rdna4audit/<base> verifylogs/rdna4audit/latest

# サブコマンド単体実行
go run ./tools/rdna4audit unused          # 3 層デッドコード検知（*Asm・isa *Spec・未使用 Kernel・本番 os.Getenv）
go run ./tools/rdna4audit unused --all    # 全 *Asm メソッド
go run ./tools/rdna4audit rocm-diff       # hipBLASLt/rocBLAS .hsaco・HSA ヘッダ・nvd.h 差分
go run ./tools/rdna4audit rocm-diff --all-hsaco --top 60
go run ./tools/rdna4audit check-abi       # hsa_abi.h / loader 構造体と ROCm 実ヘッダの突合
go run ./tools/rdna4audit boundary        # 全 7 外界接点の定義カバレッジ × 現環境検証状態（--json 可）
go run ./tools/rdna4audit check-isa "global_load_tr_b128 v[4:7], v1, s[4:5]" "ds_load_tr16_b128 v[4:7], v1"
```

### 保存先規約（`verifylogs/rdna4audit/`）

- `all` は `/verifylogs/rdna4audit/<YYYYMMDD_HHMMSS>_<git-sha>_rocm<ver>/` に `snapshot.json` と `report.md` を出力し、`verifylogs/rdna4audit/latest` シンボリックリンクを更新します（`--out-dir` で変更可）。
- `/verifylogs/` 配下にあるため `.gitignore` 対象です。
- `tools/verify` が使う `verifylogs/latest` とはディレクトリが分離されており、互いに上書きしません。
- スナップショットから確定した新しい事実（非対応命令、見送り判定、待機中プリミティブ）は本ドキュメントの台帳に反映します。

### 4 つの点検軸

1. **`unused`（3 層デッドコード・棚卸し）**:
   - 層 1: `go/ast` で `internal/rdna4/asm.go` の公開 `*Asm` 命令メソッドと、`internal/isa/`（本番 / テスト分離）・`internal/rdna4/ir/` からの呼び出し回数を集計し、本ガイドセクション C の待機登録済み（`parked`）と未分類（`unclassified`）を区別して表示します。
   - 層 2: 外部本番パッケージからの推移的到達性で `internal/isa` の `*Spec` 関数（`prod` / `diff-ref` / `test-only` / `dead`）を分類し、`internal/engine` / `internal/vision` の未使用 `*hsa.Kernel` 構造体フィールドも検出します。
   - 層 3: 本番 Go コードの `os.Getenv("<LITERAL>")` 参照一覧を集計します。
2. **`rocm-diff`（AMD 公式バイナリ・ヘッダとの差分）**:
   - `<rocm>/lib/hipblaslt/library/gfx1201/*.hsaco` と `<rocm>/lib/rocblas/library/Kernels.so-000-gfx1201.hsaco`（ELF マジックを確認し、非 ELF バンドルはスキップ）を `llvm-objdump -d --mcpu=gfx1201` でストリーミング走査し、`asm.go`・`asm_test.go`・`vopd_test.go` の実装済み語彙と突合します。
   - `<rocm>/include/hsa/*.h` の `HSA_API` 関数一覧と `internal/hsa/hsa_loader.c` の `LOAD_SYM` / `dlsym` を突合します。
   - `/usr/src/amdgpu-*/amd/amdgpu/nvd.h`（`--nvd` で指定可）の `PACKET3_*` 定数と `internal/hsa/pm4.go` の `pkt3*` 定数を突合します。
3. **`check-isa`（`gfx1201` 実在・エンコード検証）**: 候補命令を `llvm-mc -arch=amdgcn -mcpu=gfx1201 -show-encoding` に通し、別 SKU（`gfx1250` 等）専用命令の混入を除外して機械語エンコードを確認します。
4. **`boundary`（外界接点カバレッジの 2 軸集計）**: HSA ABI・`dlsym` シンボル・PM4 / SH レジスタ・GPU Kernarg 構造体・OS/BIOS/sysfs/syscall・GPU POST（キャッシュ一貫性／時計／カナリア／回収）・CPU 0-ULP / Oracle / テレメトリの 7 カテゴリについて、「定義カバレッジ（`Used` / `Defined` / `Def%` / `Gaps`）」と「現環境検証状態（`verifylogs/last_verified_env.json` との照合: `MATCH` / `STALE` / `NO_BASELINE`、および `unit` が `./...` を通した場合の `GPU Kernarg structs` 連動）」を一覧化します（`--json` 対応、`all` にも自動統合）。

---

## 3. `gfx1201` 機能判定台帳（R9700 × ROCm `10.2.0`）

### A. `gfx1201` 非対応（再調査不要）

`llvm-mc -arch=amdgcn -mcpu=gfx1201` で非対応が確定している命令群です。

| 候補命令 | 補足 |
|---|---|
| `ds_load_tr16_b128`, `ds_load_tr8_b64`, `ds_load_tr4_b64`, `ds_load_tr6_b96` | `gfx1250` 専用。`gfx1201` は `global_load_tr_b128` / `global_load_tr_b64` のみ対応 |
| `global_prefetch_b8` | 代替は `s_prefetch_data` / `s_prefetch_inst` |
| `buffer_load_{b32,b64,b128,u8,u16} ... lds` | Direct Global→LDS DMA は非対応 |
| `v_pk_fma_bf16`, `v_pk_mul_f32`, `v_pk_fma_f32` | `v_pk_fma_f16` / `v_pk_add_f16` / `v_pk_mul_f16` は対応 |
| `v_cvt_pk_bf16_f32`, `v_cvt_scalef32_pk_fp8_f32` | `v_cvt_pk_fp8_f32` / `v_cvt_pk_bf8_f32` は対応 |
| `v_permlane16_swap_b32`, `v_permlane32_swap_b32` | `v_permlane64_b32` / `v_permlane16_b32` / `x16` は対応 |
| `v_tanh_f32`, `v_tanh_f16` | ハードウェア超越関数には無い |
| `v_dot2c_f32_f16`, `v_dot4c_i32_i8` | 非 `c` 版（`v_dot2_f32_f16`, `v_dot4_i32_i8` 等）は対応 |
| `s_set_vgpr_msb` | `gfx1201` は最大 256 VGPR |

### B. 現行環境で見送り（ROCm / ドライバ更新時の再確認対象）

| 機能 | 現行実測の理由 | 再検証プローブ |
|---|---|---|
| HSA Ext 1.33 `PersistingL2` | `QueryPersistingL2CacheSize()` が `cur=0 MiB, max=0 MiB`（ドライバ未対応／無効） | `internal/hsa`: `TestProbeROCm10_PersistingL2Cache` |
| `hsa_amd_ais_file_read` | 全 8 条件で `rc=0x1000, ais_status=-19 (-ENODEV)`。`io_uring` `O_DIRECT` を維持 | `internal/hsa`: `TestProbeROCm10_AISFileRead` |
| `VWmmaFP8F32`（スケール無し FP8） | 速度 `1.03〜1.09×` に対し実モデル重み RMSE `2.94×`・最大誤差 `4.59×`・行列積 RMSE `1.65×` 悪化 | `internal/isa`: `TestProbeROCm10_FP8WMMA` |
| `PACKET3_WAIT_REG_MEM` PCIe ポーリング | Decode が `1.0〜3.5%` 悪化。`CondExec + hsa_event_wait_host` を維持 | `internal/hsa`: `TestProbeGPUCtrl_PM4Primitives` |
| `hsa_amd_memory_async_batch_copy` | 完了シグナルとデータ一致は正常だが、4 条件すべて `SDMACopyAsync` ループより `+1.72%〜+37.22%` 遅い | `internal/hsa`: `TestProbeIssue135Sub6_HSAFillAndBatchCopy` |
| `PACKET3_DMA_DATA` (`0x50`) fill | KFD MEC 受理・一致は正常だが、`ZeroBuf` カーネル比で全サイズ遅い（`32 B`: `+78.57%`, `1 MiB`: `+1183.67%`） | `internal/isa`: `TestProbeIssue135Sub6_DMADataFillVsZeroBuf` |
| Prefill 2D Interleave / `WAVES_PER_SH` / `TH_LOAD_NT` | R9700 実測で既存設定を上回らず | `internal/isa`: `TestProbeIssue135Sub1_*` |
| 短命 Decode カーネルの `s_delay_alu` | 長い依存鎖では `-25%〜-32%` 効くが、`decode_hc_down_silu` 適用時は `JSON Edit T=1` が悪化 | `internal/isa`: `TestProbeIssue135Sub3_DelayAlu` |
| `VPkFmaF16` による直列 FP32 積和置換 | マイクロベンチで短縮なし（`39.00 -> 39.36 us`）・FP32 精度低下 | `internal/isa`: `TestProbeIssue135Sub4` |
| `hsakmt` ホストプール解放（`cpu_fine_pool` / `cpu_kernarg_pool`） | `__fmm_release_locked` と `mmap_aperture_release` が同一領域へ連続 2 回の `munmap`（間に `mbind` `EFAULT`）を発行し、別スレッドの新規 `mmap` を壊す。`internal/hsa/host_pool.go` の再利用キャッシュ・`CmdPool` 共有スラブ・`kvLayerStore.Reset` 基本セグメント保持で回避中 | `go run ./tools/rdna4audit rocm-diff` / `internal/hsa`: `TestProbeROCm10_HostPoolFreeDoubleMunmap` |

### C. 実装済み・待機中プリミティブ（今後のカーネル設計向け）

| プリミティブ | 実装箇所 | 確認済みの事実（R9700, `275 W`） |
|---|---|---|
| `GlobalLoadTrB128` / `GlobalLoadTrB64` | `internal/rdna4/asm.go` | 16×16 転置 256/256 一致。`B128` は `L0=[(0,0),(0,8),(1,0),(1,8),(2,0),(2,8),(3,0),(3,8)]`, `L16=[(8,0),(8,8),(9,0),(9,8),(10,0),(10,8),(11,0),(11,8)]`、`B64` は `L0=[(0,0),(0,8),(1,0),(1,8),(4,0),(4,8),(5,0),(5,8)]`。`B128` 対 `GlobalLoadB128`: `iters=64` `-13.10%`, `iters=256` `-2.16%`。LDS レス化検討は #161 |
| `BufferLoadB32` / `B64` / `B128` | `internal/rdna4/asm.go` | `DW3=0x30020000` で分岐なし OOB 0 埋め完全一致。境界述語付き `GlobalLoadB128` 比で `full_tile`: `-46.15%`, `tail_304B`: `-46.54%` |
| `MemoryFill`（`hsa_amd_memory_fill`） | `internal/hsa/hsa.go` | 4 KiB〜16 MiB 完全一致。`16 MiB` で `39.88 us (420.6 GB/s)`（小サイズは固定オーバーヘッド約 `22.6 us`） |
| `CopyData64`（`PACKET3_COPY_DATA` `0x40`） | `internal/hsa/pm4.go` | KFD MEC 受理。`imm32` → `TC_L2`、64-bit `TC_L2 -> TC_L2` ともに一致 |
| `SALU Float` / `VPk*F16` / `VMin3`・`VMax3` / `VMadCoU64U32` / `DSLoad2AddrStride64B64` | `internal/rdna4/asm.go` | `llvm-objdump --mcpu=gfx1201` 一致済み。`SALU Float` と `Stride64+B32` は実機プローブでビット一致確認済み |

---

## 4. R9700 実機プローブ実行コマンド

GPU プローブは必ず **直列・`-count=1`・`power1_cap=275 W` 維持** で実行します。

```bash
# HSA / ROCm / PM4 系（internal/hsa）
go test -v -count=1 -timeout 60s -run TestProbeROCm10 ./internal/hsa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub6_HSAFillAndBatchCopy ./internal/hsa/
go test -v -count=1 -timeout 30s -run TestProbeIssue135Sub6_PM4 ./internal/hsa/
go test -v -count=1 -timeout 60s -run TestProbeGPUCtrl ./internal/hsa/

# ISA 命令・スケジューリング系（internal/isa）
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub1 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub2 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub3 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub4 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub5 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeIssue135Sub6 ./internal/isa/
go test -v -count=1 -timeout 60s -run TestProbeROCm10_FP8WMMA ./internal/isa/
```
