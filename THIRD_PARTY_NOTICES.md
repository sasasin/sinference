# Third-Party Notices

This project (`sinference-qwen38fn-r9700`) is licensed under the MIT License (see [LICENSE](LICENSE)).  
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
The following files contain independent Go / C / RDNA4 ISA implementations conforming to the GGUF v3 format, GGML quantization block layouts (`Q4_0`, `Q5_0`, `Q8_0`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_S`), and llama.cpp GGUF tensor/tokenizer metadata conventions:
- `internal/quant/quant.go`, `internal/quant/q8_soa.go`, `internal/quant/q2_0.go`
- `internal/cpuexec/cpu_kernels.c`
- `internal/isa/` (GGML quantization RDNA4 compute kernels)
- `internal/mtpconvert/convert.go`
- `internal/tokenizer/tokenizer.go`

(Note: GGUF v3 parser/writer/cache live in [`github.com/sasasin/sinference-core`](https://github.com/sasasin/sinference-core), Linux `io_uring` UAPI definitions live in `sinference-core/iouring`, and ROCR-Runtime / AMDGPU ABI definitions live in [`github.com/sasasin/sinference-rdna4`](https://github.com/sasasin/sinference-rdna4); see each module's `THIRD_PARTY_NOTICES.md`.)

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

## AMD ROCR-Runtime (HSA Runtime 1.x / AMD Extensions) & AMDGPU ABI

- **Repositories & Specifications**:
  - https://github.com/ROCm/ROCR-Runtime (`NCSA` / University of Illinois/NCSA Open Source License)
  - HSA Foundation Runtime Specification 1.x (https://hsafoundation.com/)
  - AMD RDNA4 (`gfx1201`) Instruction Set Architecture Reference Guide & LLVM AMDGPU Usage / Code Object v6 ABI (https://llvm.org/docs/AMDGPUUsage.html, `Apache-2.0 WITH LLVM-exception`)
  - Linux Kernel `amdgpu` gfx1201 Compute MEC PM4 packet & SH register definitions (`drivers/gpu/drm/amd/include/`, MIT-licensed AMD register header definitions)
- **Copyright**:
  - `ROCR-Runtime`: `Copyright (c) 2014-2026, Advanced Micro Devices, Inc. All rights reserved.`

### ABI Structures, Constants & Machine-Code Metadata
The following files define minimal self-contained C ABI declarations, AMDHSA Code Object v6 ELF64 / kernel descriptor layouts, RDNA4 (`gfx1201`) machine-code encodings, or Compute MEC PM4 packet constants conforming to the public specifications above (no ROCm SDK headers or LLVM libraries are required at build time; `libhsa-runtime64.so.1` is loaded dynamically via `dlopen()` at runtime):
- `github.com/sasasin/sinference-rdna4`: `hsa/hsa_abi.h`, `hsa/hsa_loader.c`: minimal HSA 1.x / `hsa_ext_amd` C ABI structs, enum values, AQL packet layouts, and dynamic loader for `libhsa-runtime64.so.1`.
- `github.com/sasasin/sinference-rdna4`: `hsa/pm4.go`: Compute MEC PM4 Type-3 packet encodings (`AMD_AQL_FORMAT_PM4IB`, `DISPATCH_DIRECT`, `DISPATCH_INDIRECT`, `ACQUIRE_MEM`, `RELEASE_MEM`) and `gfx1201` SH register offsets.
- `github.com/sasasin/sinference-rdna4`: `rdna4/`: pure-Go RDNA4 (`gfx1201`) Wave32 instruction encoder, AMDHSA Code Object v6 ELF64 (`.hsaco`) emitter, and structured SSA IR compiler (`rdna4/ir/`).

### University of Illinois / NCSA Open Source License Text (ROCR-Runtime)

```text
University of Illinois/NCSA Open Source License

Copyright (c) 2014-2026, Advanced Micro Devices, Inc. All rights reserved.

Developed by:
    Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of Advanced Micro Devices, Inc., nor the names of its
      contributors may be used to endorse or promote products derived from this
      Software without specific prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
---

## Linux Kernel UAPI (`io_uring`)

- **References**:
  - `include/uapi/linux/io_uring.h` (https://github.com/torvalds/linux, dual-licensed `(GPL-2.0 WITH Linux-syscall-note) OR MIT`; elected under the MIT License)
  - `arch/x86/entry/syscalls/syscall_64.tbl` (https://github.com/torvalds/linux, `GPL-2.0 WITH Linux-syscall-note`)
- **Copyright** (`io_uring.h`):
  - `Copyright (C) 2019 Jens Axboe`
  - `Copyright (C) 2019 Christoph Hellwig`

### Kernel UAPI Definitions
- `github.com/sasasin/sinference-core`: `iouring/iouring.go`: minimal Linux x86_64 `io_uring` syscall numbers (`425`, `426`), ring `mmap` offset constants, opcodes/flags, and Go struct layouts for direct kernel UAPI interaction without `liburing`. User-space programs invoking Linux system calls are exempt from GPL copyleft under `Linux-syscall-note`, and `io_uring.h` is additionally dual-licensed under the MIT License.

### MIT License Text (Linux `io_uring` UAPI Header)

```text
Copyright (C) 2019 Jens Axboe
Copyright (C) 2019 Christoph Hellwig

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

## SealKV (`Dao-AILab/sealkv-kv-quant-inference`)

- **Repository**: https://github.com/Dao-AILab/sealkv-kv-quant-inference (commit `b14f5c5a4f69509e5a3bbfba4e23798498c2fac1`)
- **Paper**: `arXiv:2612.02036` (*SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*)
- **License**: Apache License, Version 2.0
- **Copyright**: `Copyright 2026 The SealKV Authors`

### Derived Codebook Construction
- `internal/isa/sealkv_codebook.go`: `BuildSealKVCodebookL10` is a Go port and re-implementation derived from `sealkv/codebook.py` in `Dao-AILab/sealkv-kv-quant-inference`, reproducing the exact 1,024-entry `L=10` BF16 CPTC codebook (`sealkv/data/codebook_L10_bf16.bin`, SHA-256 `508e632a14d78a9bac147662e749bd85015c93f8066dd3d825b413ba4c8c341d`).

### Algorithm & Specification Compatibility
The following files contain independent pure-Go and RDNA4 ISA implementations written from scratch following the SealKV paper (`arXiv:2612.02036`) and codebook/codec specification (no upstream CUDA/HIP kernels, vLLM hooks, or NVIDIA RULER benchmark files are incorporated):
- `internal/isa/kernels_kv_sealkv.go`
- `internal/isa/kernels_kv_sealkv_fast.go`
- `internal/engine/kv_sealkv.go`
- `internal/engine/sealkv_quality_eval_test.go`

### Upstream NOTICE Excerpt
Per Section 4(d) of the Apache License, Version 2.0, the applicable attribution from the upstream `NOTICE` file is reproduced below (third-party vLLM and NVIDIA RULER components referenced in the upstream `NOTICE` are not used in `sinference-qwen38fn-r9700`):

```text
SealKV
Licensed under the Apache License, Version 2.0 (see LICENSE).
```

### Apache License, Version 2.0 Text (SealKV)

```text
Copyright 2026 The SealKV Authors

The SealKV code is licensed under the Apache License, Version 2.0 (below). Third-party files keep their own
licences; see THIRD_PARTY.md and NOTICE.


                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
