# Qwen3.8-Flash-Next on DGX Spark

Run Qwen3.8-Flash-Next on one NVIDIA DGX Spark or ASUS GX10 with **vLLM 0.33**.
The default profile, **`mtp-fast`**, serves the NVIDIA hybrid checkpoint at up
to **500k tokens**. Optional profiles support **1M tokens**. The image reads the
large PLE embedding table from NVMe via `mmap` to leave memory for the KV cache.

## Quickstart

You need a GB10 system with 128 GB of unified memory, Docker with the NVIDIA
runtime, and roughly 140 GB of free disk for the weights plus 13 GB for the
hybrid layout. Use NVMe for the weight cache.

```bash
git clone https://github.com/blazux/qwen3.8-Flash-DGX.git
cd qwen3.8-Flash-DGX
./flash doctor
./flash setup
./flash serve
./flash wait
./flash test
```

`setup` builds the image, downloads the weights and prepares the hybrid layout.
The download is resumable. Startup loads roughly 75 GiB of weights and typically
takes a few minutes.

The OpenAI-compatible API defaults to `http://localhost:18300/v1` with the
model name `qwen3.8-flash-next`.

```bash
curl http://localhost:18300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Explain prefix caching in two sentences."}],"max_tokens":512}'
```

The server listens on all interfaces without authentication by default. On a
shared network, use an authenticated gateway or set vLLM's `--api-key`. See
[API connection and TLS](docs/SERVING.md#api-connection-and-tls).

## Choose a profile

| What you need | Profile |
| --- | --- |
| General serving up to 500k tokens | `default` / `mtp-fast` |
| Fastest real-world coding & general decode at 500k (Marlin W4A16 MoE + W8A16 Marlin FP8 side + online NVFP4 MTP MoE + 3 GiB Lemire C++ PLE cache, vision enabled) | `extreme-coding` |
| Fastest single-checkpoint MTP decode at 500k (Marlin W4A16 MoE + online NVFP4/FP8 + C++ PLE cache, vision enabled) | `extreme-fast` |
| Cold-prefill & 4x-batch priority at 500k (FlashInfer Cutlass MoE + online NVFP4/FP8 + C++ PLE cache, vision enabled) | `extreme-max` |
| 100% lossless at 500k (C++ PLE cache + NVFP4 MTP, zero target-weight changes, vision enabled) | `extreme-lossless` |
| Faster greedy and sampled solo decode near 1M | `dflash-1m` |
| More shared KV capacity at 1M | `mtp4-1m` |
| Shorter interruptions to active streams during long prefills | `shared` |
| Previous MTP2 recipe, with reduced draft vocabulary | `mtp-standard` |
| Opt-in prefix-cache checkpoint workaround at native 262k context | `prefix-cache-safe` |

```bash
./flash profiles
./flash setup dflash-1m
./flash serve dflash-1m
```

Profiles share port `18300` by default. `./flash serve` recreates the named
container. Use `NAME` and `PORT` to select a separate instance if the host has
enough memory. Environment variables override the profile, and `KEY=VALUE`
arguments override both.

## vLLM v0.33 upgrade

**`mtp-fast` is the default profile on vLLM 0.33.** Running `./flash serve`,
`./flash serve default`, or `./flash serve mtp-fast` selects the same recipe.
It uses an NVFP4 copy of the MTP proposal head, three speculative tokens, a 16k
prefill batch, BF16 recurrent state, a 13 GiB FP8 KV cache, and a 500k context limit.

| GX10 workload | vLLM 0.32 MTP3 | vLLM 0.33 `mtp-fast` | Change |
| --- | ---: | ---: | ---: |
| Cold prefill at 8k | 3,153 tok/s | 3,516 tok/s | +11.5% |
| Cold prefill at 32k | 3,182 tok/s | 3,459 tok/s | +8.7% |
| Cold prefill at 100k | 3,120 tok/s | 3,392 tok/s | +8.7% |
| Sampled decode, one request | 35.1 tok/s | 42.6 tok/s | +21.3% |
| Sampled decode, eight concurrent requests | 111.6 tok/s | 128.3 tok/s | +15.0% |

These measurements used the same NVIDIA hybrid checkpoint on one GB10.
The profile passed tool calling, Responses, vision and retrieval checks at
263k and 499k tokens. The larger prefill batch uses more memory.
Use `./flash serve BATCH_TOKENS=8192` to reduce the batch budget, or
`./flash serve mtp-standard` for the previous MTP2 recipe on vLLM 0.33.
See the [port notes and workload measurements](docs/VLLM-033.md).

After updating the checkout, run `./flash setup`, then `./flash serve` to
recreate the container. Existing prepared hybrid checkpoints can be reused.

## GB10 extreme optimization profiles

For single-GB10 serving at **500k context** (vision enabled), four opt-in
profiles in `profiles/` build on **vLLM 0.34.0** (`torch 2.14.0+cu130`):

- **`extreme-coding`** *(recommended real-world coding & daily driver, image `qwen38-flash-dgx:v0.34-extreme-coding`)*:
  Builds on `extreme-fast` (`MOE_BACKEND=marlin`, `MTP=3`, vision enabled, 500k
  ctx) with three 100% lossless real-world decode upgrades — no extra draft
  checkpoint needed:
  1. **`SIDE_FP8_MARLIN=1` (`SIDE_FP8_MARLIN_SKIP_SUBSTRS=in_proj_qkvz`)**:
     Runs 156 of the loaded 128×128 Block-FP8 dense side layers (`out_proj`,
     `qkv_proj`, `o_proj`, `shared_expert`) through **Marlin W8A16 FP8**
     (keeps activations in BF16 — higher precision than W8A8 Cutlass — while
     skipping `in_proj_qkvz` to preserve long-context prefill speed).
  2. **`MTP_MOE_NVFP4=1`**: Online-quantizes the MTP drafter's 512 Block-FP8
     experts to **NVFP4 W4A16 Marlin** during weight loading (`2,401 -> 1,350 MiB`,
     `-1.05 GiB` VRAM freed, `1.47×` faster MTP MoE, 100% lossless via target
     verification).
  3. **3 GiB Lemire fast-range C++17 PLE row cache (`PLE_CACHE_MB=3072`)**:
     Reinvests the freed VRAM into **19.15M cached PLE rows** (`~73 GiB` OS
     page-cache equivalent, `87.2%` warm hit rate, parallel multi-miss gather).
- **`extreme-fast`** *(single-checkpoint daily driver, image `qwen38-flash-dgx:v0.34-extreme`)*: `MOE_BACKEND=marlin` (W4A16
  BF16-activation MoE), per-quant kernel routing (`b12x` for NVFP4 W4A16 +
  Cutlass for Block-FP8 side layers), online NVFP4 on target `lm_head` / 97
  HyperConnections / PLE `kv_proj` / MTP dense layers, online FP8 `embed_tokens`,
  and a native C++17 compact 4-way CLOCK PLE row cache (`2048` MiB cap). Pass
  `LANGUAGE_MODEL_ONLY=1` if you want to skip the ~856 MiB vision tower.
- **`extreme-max`** *(cold-prefill priority)*: Same as `extreme-fast` with the
  stock `FLASHINFER_CUTLASS` W4A4 MoE backend to preserve peak cold long-context
  prefill speed.
- **`extreme-lossless`** *(100% lossless)*: C++ PLE row cache + NVFP4 MTP dense/head
  with stock MoE and zero target-weight quantization.

Measured on a single DGX Spark (NVIDIA GB10, `sm_121a`, 500k context, vision
enabled, matched 6-task real-world coding & prose streaming suite at `T=0.0`:
Rust Hello World no-think/think, Python async rate limiter, Go concurrency debug
think, DB MVCC prose, Rust parallel CLI):

| Real-World Metric (500k ctx, vision ON) | `v0.34 extreme-fast` (`MTP=3`) | **`v0.34 extreme-coding` (`MTP=3`)** | Change |
| --- | ---: | ---: | ---: |
| Run 1 Cold — Mean Decode (Weighted) | 60.69 (60.02w) tok/s | **60.96 (60.61w) tok/s** | +0.6 tok/s |
| Run 2 Warm — Mean Decode (Weighted) | 62.30 (61.78w) tok/s | **62.60 (62.38w) tok/s** | +0.6 tok/s |
| Run 3 Hot — Mean Decode (Weighted) | 62.69 (61.82w) tok/s | **63.61 (62.85w) tok/s** | **+1.0 tok/s (+1.7%)** |
| Run 3 Hot — Mean E2E | 61.48 tok/s | **62.33 tok/s** | **+0.85 tok/s** |
| Hot `python_ratelimit` / `rust_cli` | 73.96 / 71.41 tok/s | **77.70 / 71.46 tok/s** | **+5.1% / parity** |
| Hot `rust_hello_t` / `go_debug_t` (think) | 62.71 / 50.28 tok/s | **64.34 / 53.17 tok/s** | **+2.6% / +5.7%** |
| 35.8k-tok prefill speed | ~2,650 tok/s | **2,575 tok/s** (`13.9s`) | preserved |
| Loaded model weights VRAM | 74.00 GiB | **72.95 GiB** | **-1.05 GiB** |
| Hot PLE cache hit rate | 77.0% (`8.39M` rows) | **87.2% (`19.15M` rows)** | **+10.2 pp** |

`extreme-coding` passed **6/6** on `bench_tool_json.py`, **18/18 (0 tool errors)**
on `bench_swe_micro.py`, and live vision image verification (`Red`).

```bash
./flash setup extreme-coding
./flash serve extreme-coding
```

## Choosing a 1M-context profile

Choose `dflash-1m` for faster single-stream generation, especially greedy
decoding. Choose `mtp4-1m` when KV capacity matters more, for example when
other requests share the server with a long prompt. For workloads within
500k context, start with `mtp-fast`, the default profile.

| GX10 workload | `mtp4-1m` | `dflash-1m` | DFlash change |
| --- | ---: | ---: | ---: |
| KV capacity | 1.52M tokens | 1.11M tokens | −27% |
| Cold prefill, 8k | 3,132 tok/s | 2,751 tok/s | −12% |
| Cold prefill, 512k | 2,722 tok/s | 2,779 tok/s | +2% |
| Cold prefill, 900k | 2,385 tok/s | 2,438 tok/s | +2% |
| Greedy decode, one request | 36.6 tok/s | 46.4 tok/s | +27% |
| Sampled decode, one request, T=0.7 | 37.0 tok/s | 40.2 tok/s | +9% |
| Sampled throughput, eight requests, T=0.7 | 109.8 tok/s | 112.2 tok/s | +2% |

Both profiles passed retrieval at 990k tokens and a follow-up generation.
The matched run used vLLM 0.33, the NVIDIA hybrid checkpoint and 21 GiB of
fixed FP8 KV on one GX10. Prefill rates are medians of two cold runs per
size, so the small differences at 512k and 900k are indicative. Capacity
refers to the shared KV pool. The per-request limit is 1M tokens.
[PR #66](https://github.com/blazux/qwen3.8-Flash-DGX/pull/66)

## The `flash` command

| Command | Purpose |
| --- | --- |
| `./flash doctor [profile]` | Check the host, image, checkpoint and profile prerequisites |
| `./flash setup [profile]` | Build the image and prepare the selected checkpoint and drafter |
| `./flash serve [profile] [KEY=VALUE…]` | Recreate the container using the selected recipe |
| `./flash wait` and `./flash test` | Wait for the API and run a smoke test |
| `./flash status` and `./flash logs` | Inspect the server and follow its logs |
| `./flash stop` and `./flash start` | Stop or restart the existing container |

For low-memory starts, first check `./flash doctor` and the engine log.
`./flash serve BATCH_TOKENS=8192` lowers the default batch budget.
With `published`, lower `CTX` if the engine reports a smaller KV ceiling.

## Recent changes

| Date | Change |
| --- | --- |
| 2026-12-01 | **vLLM 0.34.0 port + GB10 extreme profiles (`extreme-fast`, `extreme-max`, `extreme-lossless`).** Native C++17 PLE row cache, Marlin W4A16 MoE, per-quant `b12x`/Cutlass routing, and online NVFP4/FP8 quantization (+20–37% long-context decode, −5.5 GB peak memory, 2× faster weight load at 500k context). [Details and benchmarks](#gb10-extreme-optimization-profiles). |
| 2026-11-15 | **Opt-in prefix-cache checkpoint workaround for vLLM 0.33.** [Configuration, cache-hit checks and validation limits](docs/PREFIX-CACHE-WORKAROUND.md). |
| 2026-11-04 | **vLLM 0.33 and `mtp-fast` by default.** [Upgrade and measurements](#vllm-v033-upgrade). |
| 2026-11-04 | **1M-context profiles.** `dflash-1m` and `mtp4-1m` passed retrieval at 990k. [Results and profile choice](#choosing-a-1m-context-profile). |

## Documentation

- [Serving reference](docs/SERVING.md) for the full profile list, tuning, TLS, diagnostics and benchmarks.
- [vLLM 0.33](docs/VLLM-033.md) for upgrade details and measured workloads.
- [Prefix-cache checkpoint workaround](docs/PREFIX-CACHE-WORKAROUND.md) for activation, fresh/cache-hit probes and validation limits.
- [GB10 0.31 to 0.33 comparison](docs/GB10-031-033-20261110.md) for paired
  deployment results and raw data.
- [How it works](docs/HOW-IT-WORKS.md) for PLE offload, hybrid weights and GB10 patches.
- [Tool calling and Responses](docs/SAFE-OUTPUT.md) for parser behavior and validation.
- [Project history](docs/HISTORY.md) for previous releases and benchmarks.
- [Archived README](docs/README-ARCHIVE.md) for the full documentation before the rewrite.
- [Credits](docs/SERVING.md#credits) and [Apache-2.0 license](LICENSE). The model weights have their own license.
