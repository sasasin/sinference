# Third-Party Notices

This project (`sinference`) is licensed under the MIT License (see [LICENSE](LICENSE)).  
It incorporates lookup tables, codebooks, and format-compatible definitions derived from or conforming to the following third-party projects and open specifications.

---

## ggml / llama.cpp

- **Repositories**:
  - https://github.com/ggml-org/ggml (commit `4b326040f9303c302abf1ab9703261be2286b167`)
  - https://github.com/ggml-org/llama.cpp (commit `d6affb538d63b02a8d7166b8a0ff3a1add18d522`)
- **License**: MIT License
- **Copyright**: `Copyright (c) 2023-2026 The ggml authors`

### Derived Tables & Constants
- `internal/quant/iq_tables.go`: `iq2xxsGrid` (256-entry `IQ2_XXS` E8 lattice grid), `iq2sGrid` (1,024-entry `IQ2_S` E8 lattice grid), `ksignsIQ2XS` (128-entry sign parity table), `kmaskIQ2XS` (8-entry bitmask table) — derived from `src/ggml-quants.c` / `ggml/src/ggml-quants.c`.
- `internal/quant/quant.go`: `kvaluesIQ4NL` (16-entry non-linear `IQ4_NL` / `IQ4_XS` codebook).
- `internal/quant/q2_0.go`: `iq4nlMidpoints` (15-entry quantization threshold midpoints derived from `kvaluesIQ4NL`).
- `internal/quant/tables_export.go`: FP16 GPU lookup-table packing helpers (`IQ2XXSGridF16`, `IQ2SGridF16`, `IQ2XXSSignMaskF16`) over the above tables.

### Format & Layout Compatibility
The following files contain independent Go / C / SPIR-V implementations conforming to the GGUF v3 format, GGML quantization block layouts (`Q4_0`, `Q5_0`, `Q8_0`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_S`), and llama.cpp GGUF tensor/tokenizer metadata conventions:
- `internal/gguf/gguf.go`, `internal/gguf/writer.go`
- `internal/quant/quant.go`, `internal/quant/q8_soa.go`, `internal/quant/q2_0.go`
- `internal/cpuexec/cpu_kernels.c`
- `internal/spirv/` (GGML quantization compute shaders)
- `internal/mtpconvert/convert.go`
- `internal/tokenizer/tokenizer.go`

### MIT License Text (ggml / llama.cpp)

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Open Specifications & Standards Referenced

The following files define minimal ABI structures, enum values, or opcode numbers conforming to public Khronos Group specifications:

- **Khronos Vulkan 1.4 API Specification** (https://github.com/KhronosGroup/Vulkan-Headers, Apache-2.0 / MIT): `internal/vk/vk_abi.h`
- **Khronos SPIR-V 1.6 & GLSL.std.450 Specifications** (https://github.com/KhronosGroup/SPIRV-Headers, MIT): `internal/spirv/ir.go`, `internal/spirv/builder.go`
