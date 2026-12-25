# llama-autotune

**Finds the fastest llama.cpp settings for your model on your own graphics card, by measuring them.**

[![tests](https://github.com/nri99/llama-autotune/actions/workflows/tests.yml/badge.svg)](https://github.com/nri99/llama-autotune/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/nri99/llama-autotune)](https://github.com/nri99/llama-autotune/releases/latest)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Point it at `llama-server` and a GGUF file. It tries the settings that matter, keeps the winner and prints a command
you can paste:

```powershell
llama-autotune tune --server .\llama-server.exe --model D:\models\my-model.gguf
```

**Download:** [Windows or Linux, one file, nothing to install](https://github.com/nri99/llama-autotune/releases/latest).

## Why measure?

Because one card can need different settings for every model. These are the winners it found on one PC (Radeon RX 6650 XT
8 GB, 32 GB RAM, Vulkan, 32K context, December 2026):

| Model | Winning settings | Writing speed | Reading speed |
|---|---|---|---|
| Qwen3.5-9B, IQ4_XS | `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 1024 --load-mode none` | 41.9 tok/s | 322 tok/s |
| Qwen3.6-35B-A3B, IQ3_S (MoE) | `--n-cpu-moe 36 --moe-cache-mib 2560 -fa on --spec-type ngram-mod -b 4096 -ub 2048 --load-mode none` | 25.4 tok/s | 265 tok/s |
| Qwen3.8 Flash Next, IQ1_S (large MoE, read from disk) | `--n-cpu-moe 46 -fa on -b 4096 -ub 1024 --load-mode mmap`, with `GGML_OP_OFFLOAD_MIN_BATCH=64` | 5.8 tok/s | 29 tok/s |

One winner uses a smaller KV cache (`q8_0`) and two don't. One MoE winner uses the expert cache and the other doesn't.
These numbers show the winners only. They aren't a before-and-after comparison with llama.cpp's defaults.

**How is this different from `--fit`?** llama.cpp's own `--fit` picks values that *fit* in memory, without running the
model. This runs each candidate and keeps the one that's *fastest*, for the kind of work you choose: `agent`, `chat`
or `bulk`.

**It's careful with your PC.** It checks free memory before each try, keeps 1 GB of graphics memory and 4 GB of RAM
free by default, only stops the servers it started, and runs only when you start it.

More on what each setting does: [Fastest llama.cpp settings for an 8 GB graphics card](https://nri99.github.io/fastest-llama-cpp-settings/).

## Features

- **Pure-Rust GGUF header inspection**: Detects model architecture, layer count, context length, file size, and MoE vs. dense structure directly from the GGUF header (no Python required).
- **Automatic hardware detection**: Reads GPU names and total/free VRAM from `llama-server --list-devices` (Vulkan, CUDA, Metal, ROCm, SYCL, etc.), plus system RAM and CPU core count.
- **Targeted search (not a full grid)**: Runs short real measurements within a configurable time budget:
  - **MoE models**: `--n-cpu-moe`, `--moe-cache-mib`, and `GGML_OP_OFFLOAD_MIN_BATCH` (when experts are in RAM)
  - **Dense models**: `-ngl` (GPU layer offload)
  - **All models**: Flash Attention (`-fa on|off`), KV cache quantization (`--cache-type-k/v` `f16` vs `q8_0`), batch sizes (`-b` / `-ub`), load mode (`--load-mode none` vs `mmap`), and speculative decoding (`--spec-type ngram-mod`)
- **Real workload measurements**: Benchmarks via `llama-server`'s OpenAI-compatible API (`/v1/chat/completions`), measuring:
  1. Cold prompt-processing throughput (`tok/s`)
  2. Generation throughput (`tok/s`)
  3. Cached agent append latency (`ms` to append a ~64-token turn onto a cached ~8K context)
- **Workload scoring modes**: `agent` (default), `chat`, and `bulk`.
- **Saved profiles & JSON output**: Saves winning profiles per `(model + GPU)` in your OS config directory and supports `--json` for integration with other tools.

## Installation

**Download (easiest):** get the Windows `.zip` or Linux `.tar.gz` from the
[latest release](https://github.com/nri99/llama-autotune/releases/latest) and unpack it. Each release lists SHA-256
checksums. The Windows program isn't code-signed, so SmartScreen may warn you the first time.

**From source** (Rust 1.75 or newer):

```bash
cargo install --git https://github.com/nri99/llama-autotune
```

You also need a recent [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases), one whose `llama-server --help`
lists `--load-mode`.

## Usage

### 1. Autotune a model

```bash
llama-autotune tune \
  --server /path/to/llama-server \
  --model /path/to/model.gguf \
  --budget-secs 600 \
  --ctx-size 16384 \
  --score agent
```

On Windows (PowerShell):

```powershell
llama-autotune tune `
  --server .\llama-server.exe `
  --model D:\models\example-moe.gguf `
  --budget-secs 600 `
  --ctx-size 16384 `
  --score agent
```

Useful options:
- `--score <agent|chat|bulk>`: Choose what to optimize for (`agent` is the default).
- `--vram-margin-mib <N>`: Keep at least `N` MiB of VRAM free while the model is loaded (default: `1024`).
- `--port <PORT>`: Localhost port for temporary `llama-server` instances (default: `18111`).
- `--json`: Print the full structured report as JSON.

### 2. Show saved profiles

```bash
llama-autotune show
llama-autotune show qwen
llama-autotune show --json
```

### 3. Benchmark a single command line

Pass any `llama-server` flags after `--`:

```bash
llama-autotune bench \
  --server /path/to/llama-server \
  --model /path/to/model.gguf \
  --ctx-size 16384 \
  -- --n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on -b 4096 -ub 2048
```

### 4. On-demand batch sweep (`sweep`)

`sweep` runs **only when you invoke it** (it never creates scheduled tasks, background services, or startup entries). It discovers every `.gguf` model in the provided files/directories (for multi-part splits, only `-00001-of-*.gguf` is selected) and tunes each `(model x context size)` pair, seeding from any existing saved profile:

```bash
llama-autotune sweep \
  --server /path/to/llama-server \
  --models /path/to/models-dir \
  --ctx 16384,32768 \
  --budget-per-run-secs 900 \
  --repeats 5
```

Useful sweep flags:
- `--recheck`: Re-measures saved winners and keeps them unless a neighbour beats them under the non-overlapping / median-vs-spread rule.
- `--busy-file /path/to/status.json`: Optional generic guard; skips a run if the JSON file's top-level `"phase"` is `"testing"`. Competing `llama-server` or `magnitude` processes are also checked before every run.
- `--deadline HH:MM`: Local 24h wall-clock deadline; never starts a trial that cannot finish before it and stops cleanly at it.
- `--require-idle-mins N`: Before each trial, checks that the user has been idle at least `N` minutes (Windows `GetLastInputInfo`; skipped with a note on Linux) and that external GPU utilization is `<= 20%`, otherwise stops cleanly for the night.
- `--goal largest:15`: Prioritizes the largest model (by GGUF parameter count, multi-part aware) until its median generation reaches `>= 15 tok/s`, records `goal_reached` + the winning command in `sweep-state.json`, and thereafter rechecks it once a week.
- **Nightly logs**: Appends progress to `nightly-YYYY-MM-DD.log` and a one-line summary to `nightly-summary.log` in the profile directory.
- **Ctrl+C resume**: Pressing Ctrl+C stops only the `llama-server` PID started by `llama-autotune` and saves progress to `sweep-state.json` so the next `sweep` resumes where it left off.
- `--json`: Prints the full sweep summary as JSON.

### 5. Apply saved MoE profiles (`apply`)

Explicitly merge saved MoE profiles for a chosen context size (default `32768`) into a Ruvo `settings.json` file. All unrelated keys are preserved, and a timestamped `.bak` copy is written first:

```bash
llama-autotune apply \
  --ruvo-settings /path/to/data/settings.json \
  --ctx 32768
```

## How the Search Works

`llama-autotune` uses a staged, budget-aware coordinate-descent search rather than an exhaustive grid:

1. **Offload & Baseline**: Estimates a starting `--n-cpu-moe` (for MoE) or `-ngl` (for dense) from the GGUF size, layer count, and free VRAM minus the safety margin. If a candidate OOMs or exceeds the VRAM margin, it backs off safely until a working baseline is found, then probes neighboring offload counts and `--moe-cache-mib` sizes (including trading a couple of CPU MoE layers for a larger GPU MoE cache).
2. **Flash Attention & KV Cache**: Compares `-fa on` with `f16` vs `q8_0` KV cache, and `-fa off`.
3. **Batch Sizes**: Tests practical `(-b, -ub)` pairs (`2048/512`, `2048/1024`, `4096/1024`, `4096/2048`).
4. **Load Mode**: Compares `--load-mode none` vs `--load-mode mmap`.
5. **Speculative Decoding**: Toggles `--spec-type ngram-mod`.
6. **CPU/GPU Offload Threshold (MoE in RAM)**: Tests `GGML_OP_OFFLOAD_MIN_BATCH` (`32`, `64`, `128`, `256`).

Each candidate is scored using a scale-invariant weighted geometric mean of `gen_tps`, cached `append_tps`, and `cold_pp_tps`:
- `agent`: 45% generation, 35% cached append, 20% cold prompt processing
- `chat`: 65% generation, 20% cached append, 15% cold prompt processing
- `bulk`: 65% cold prompt processing, 25% generation, 10% cached append

## Safety Notes

- **Free RAM pre-flight & between-candidate guard**: Before loading any model (and between every candidate), `llama-autotune` estimates the RAM needed (`model weights in RAM + host KV/compute buffers + --min-free-ram-mib`, default `4096 MiB`) against live available physical memory (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` `MemAvailable` on Linux). If RAM is insufficient, the model/candidate is skipped cleanly without launching `llama-server`.
- **VRAM safety margin**: By default, `llama-autotune` reserves `1024 MiB` (1 GiB) of free VRAM and rejects configurations that drop below that margin or trigger WDDM VRAM spill after loading.
- **File & binary pre-flight**: Verifies the GGUF model is readable and `llama-server --version` succeeds before launching any trial.
- **OOM & crash resilience**: Out-of-memory errors, VRAM-margin violations, timeouts, and server crashes are recorded as failed candidates and never abort the search.
- **Process cleanup**: Every spawned `llama-server` process is guarded by its exact PID and terminated automatically after each trial or on Ctrl+C (never touches other `llama-server` processes).
- **Exit codes**: `0` = ran normally, `3` = skipped cleanly because pre-flight/runtime conditions weren't met (low RAM, busy file, competing process, user active, GPU busy, or deadline), nonzero (`1`) = error.
- **No concurrent GPU load**: Run `llama-autotune` when your GPU is otherwise idle for accurate and stable measurements.

## Credits & License

- Licensed under the [MIT License](LICENSE).
- Built to tune [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License).
- The idea of automated per-machine inference tuning was inspired by [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0 License). No code was copied from either project.
