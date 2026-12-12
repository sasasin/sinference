# sinference

`Qwen3.8-Flash-Next (qwen4exp) UD-IQ2_XS` 特化 Go + Vulkan 1.4 LLM 推論エンジン（AMD Radeon AI PRO R9700 / Mesa RADV 向け）。

## ドキュメント

- [開発ロードマップ](docs/roadmap.md)
- [Phase 0: Vulkan RADV マイクロプローブ実測結果](docs/phase0-probe-results.md)

## クイックテスト（Phase 0）

```bash
go test -v ./...
go run ./cmd/vkprobe -probe 1
go run ./cmd/vkprobe -probe 2b
go run ./cmd/vkprobe -probe 3e
go run ./cmd/vkprobe -probe 4c
go run ./cmd/vkprobe -probe 5
```
