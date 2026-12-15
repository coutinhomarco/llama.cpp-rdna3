# llama.cpp (RDNA3 `gfx1100` Custom-Kernel Fork)

> **Fork Notice:** This is an AMD **RDNA3 (`gfx1100` — Radeon RX 7900 XT / XTX)** optimized fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), merged through `upstream/master` (`758aae5ae`, branch `rdna3-opt`, Waves 1–26).
>
> RDNA3 kernels and runtime paths are controlled via `GGML_RDNA3_*` environment variables (set `=0` to disable individual optimizations and fall back to stock `llama.cpp`), verified for **0 B VGPR register spill** (`llvm-readobj --notes`), **0-ULP greedy bit-exactness** on exact/`OwnDispatch` paths, and **zero VRAM-to-GTT spill** inside 20 GiB VRAM through 256K context + Vision. Full write-ups, raw benchmark JSONs, `DFlash2` on-policy post-training scripts, and launchers live in [**`coutinhomarco/rdna3-customkernel`**](https://github.com/coutinhomarco/rdna3-customkernel).

### Headline Benchmarks (`AMD Radeon RX 7900 XT 20 GB`, ROCm/HIP 7.x, HIP Graphs `CHUNK=512`, `K=q5_0 / V=q4_0`)

| Model & Speculative Stack | Context | Stock / Baseline | **This Fork (`rdna3-opt`, Waves 24–26)** | Step Latency | Peak VRAM / GTT |
|---|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + `v5-gsq` (`W26`) | `63.3K` (`ctx=64K`) | `56.2 t/s` *(W6)* | **`273.6–286.4 t/s`** avg · **`3,093–3,120 t/s`** prefill | `12.86–12.93 ms` | `17,444 MiB` / `86.1 MiB` |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + `v5-gsq` (`W26`) | `120.0K` (`ctx=128K`) | `41.3 t/s` *(W6)* | **`279.1 t/s`** *(W25 peak `289.6`, **`7.01×`**)* · **`2,939 t/s`** prefill | **`12.13 ms`** | `18,046 MiB` / `86.1 MiB` |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + `v5-gsq` (`W26`) | `REAL-12` Held-Out (`12`) | `207.7 t/s` *(Base v2)* | **`238.7 t/s`** *(W25 peak `243.8`)* · `coding_long 258.7` · `pt_br 226.0` | **`11.76 ms`** (`-0.30 ms` vs off) | `17,344 MiB` / `94.1 MiB` |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + `v5-gsq` (`W25`) | `Agent-12` Replay (`12`) | `237.5 t/s` *(Base v2)* | **`268.0 t/s`** (`AL 3.247`, `+12.8%`) | `11.94 ms` | `17,396 MiB` / `0` spill |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S`) + Vision (`W24`) | `256K` (`ctx=256K`) | — | **`283.2 t/s`** · `2,867 t/s` prefill (`AL 3.68`) | `11.92 ms` | `19,987 MiB` / `0` spill |
| **Qwen4-35B-A3B** (`UD-IQ3_S` `v4` / `GSQ` `v5`) | `0K` (`ctx=64K`) | `66.0 t/s` *(plain)* / `92.6` *(MTP)* | **`293.4–305.4 t/s`** avg · **`344.7–411.6 t/s`** reasoning | `11.62 ms` | `0` GTT spill |

### Key RDNA3 (`gfx1100`) Additions (Waves 1–26)
- **Wave 26 (`#94` Prefill WMMA Stack & `#95` Direct HSA AQL `OwnDispatch` + `KACQ`):** Replays captured kernel-only HIP graph chunks directly on the stream's HSA queue with in-kernel `GGML_RDNA3_KACQ()` (`3.57%` keeps acquire at `63K` across `257` chunks, COv4 Tensile `HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE` support, SDMA/cross-stream fence, `0-ULP` greedy `sha256` parity at `8K`/`63K`, `REAL-12` **`11.76 ms/step`**); adds `BT=64` chunked BF16 WMMA GDN (`GGML_RDNA3_GDN_CHUNKED_BF16=1`), dense-only `MMB` (`Q4_K`/`Q5_K`/`IQ4_XS` on; `Q8_0`/`Q6_K`/`BF16W` off for `rocBLAS`), and FA anti-spill `q_lds`.
- **Waves 20–25 (`GSQ-RCO IQ3_S`, `Adaptive-K`, `VocabTrim LUT v5` & Upstream `758aae5ae` Merge):** 0-ULP NT-load GDN 8-lane replay (`-222 µs`), zero-LDS `BF16` MMVF, custom `IQ1_M`/`IQ2_S`/`IQ2_XS`/`IQ3_S` MMQ/MMVQ kernels (`mmq_syncthreads_lds` with `0` `buffer_gl0_inv`, `107–168` VGPRs, `0 B` spill), `hc_up_pre_q8_0` (`600/600`), confidence-gated `Adaptive-K ∈ {2..5}` (`T=1.2`), frequency-remapped `VocabTrim=98304` LUT, exact GPU top-K readback, and merged `upstream/master` `758aae5ae` (`ggml-alloc` view reuse **`-524…-535 MiB` VRAM**).
- **Waves 1–19 (Fusion, Long-Context QSA & Speculative Runtime):** `2,459 → ~1,020` GPU ops/cycle (GDN, MoE 256-WG atomic last-block router+TopK, 80× HC DPP fusions, `DFlash2` fusions), indirect NT `Q5_0` `lightning_indexer` (`95 VGPR`) + persistent `kpool` + compact Top-K + GQA=8 `Q5_0/Q4_0` sparse FA (`84 VGPR`, `3,190 → 468 µs`), 32-slot LRU HIP Graph pool (`GGML_CUDA_GRAPH_CHUNK_SIZE=512`), 2-stage GPU greedy argmax, pinned H2D + batched D2D scatter, zero-VRAM batched HIP checkpoints, shared target/draft compute scratch arena, and zero-copy `ngram-mod,draft-dflash2` chaining.

### Build & Run on RX 7900 XT / XTX (`gfx1100`)

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGPU_TARGETS=gfx1100 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q4_0-q4_0;q5_0-q4_0;q5_1-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3"
cmake --build build --target llama-server -j$(nproc)
```

For the complete `GGML_RDNA3_*` environment flag set and ready-to-use `64K`/`128K`/`256K` launcher (`scripts/run-qwen4.sh`), see [`coutinhomarco/rdna3-customkernel`](https://github.com/coutinhomarco/rdna3-customkernel) and [`docs/ENV_FLAGS.md`](https://github.com/coutinhomarco/rdna3-customkernel/blob/main/docs/ENV_FLAGS.md).

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
