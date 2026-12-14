# llama-autotune

A standalone Rust CLI that automatically finds the fastest `llama.cpp` runtime flags for a GGUF model on your own hardware, then prints a ready-to-paste `llama-server` command and saves the profile locally.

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

Requires Rust 1.75+ (`cargo`).

```bash
cargo install --path .
```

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

- **VRAM safety margin**: By default, `llama-autotune` reserves `1024 MiB` (1 GiB) of free VRAM and rejects configurations that drop below that margin after loading.
- **OOM & crash resilience**: Out-of-memory errors, VRAM-margin violations, timeouts, and server crashes are recorded as failed candidates and never abort the search.
- **Process cleanup**: Every spawned `llama-server` process is guarded and terminated automatically after each trial, including on errors or timeouts.
- **No concurrent GPU load**: Run `llama-autotune` when your GPU is otherwise idle for accurate and stable measurements.

## Credits & License

- Licensed under the [MIT License](LICENSE).
- Built to tune [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License).
- The idea of automated per-machine inference tuning was inspired by [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0 License). No code was copied from either project.
