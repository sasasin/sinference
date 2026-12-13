# sinference

`Qwen3.8-Flash-Next (qwen4exp) UD-IQ2_XS` 特化 Go + Vulkan 1.4 LLM 推論エンジン（AMD Radeon AI PRO R9700 / Mesa RADV 向け）。

## クイックスタート

```bash
# 全パッケージのテスト実行（R9700 GPU 実機テスト含む）
go test -v ./...

# Phase 0: Vulkan RADV マイクロプローブ
go run ./cmd/vkprobe -probe 1
go run ./cmd/vkprobe -probe 2b
go run ./cmd/vkprobe -probe 3e
go run ./cmd/vkprobe -probe 4c
go run ./cmd/vkprobe -probe 5

# Phase 1: CPU FP32/FP64 参照オラクル
go run ./cmd/oracle -prompt "日本の首都はどこですか？一文で簡潔に答えてください。"

# Phase 2: 3 階層 Vulkan 推論サーバー（OpenAI / Anthropic 互換 API）
go run ./cmd/sinference -listen 127.0.0.1:8080 -vram-keep-mib 2048

# Unsloth BF16 MTP GGUF から sinference 互換 MTP GGUF を生成（-expert-type: q2_0 | iq4_nl | q8_0）
uvx hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf
go run ./cmd/mtpconvert -in <path/to/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf> -out <path/to/mtp-iq4_nl.gguf> -expert-type iq4_nl
```
