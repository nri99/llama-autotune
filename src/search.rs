use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::config::{CandidateConfig, FlashAttn, KvCacheType, LoadMode, SpecType};
use crate::gguf::GgufInfo;
use crate::hardware::{
    check_ram_sufficiency, estimate_required_ram_mib, must_use_mmap, query_available_ram_mib,
    HardwareInfo,
};
use crate::scoring::{compute_score, Metrics, ScoreMode};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    OutOfMemory,
    VramMarginExceeded,
    VramSpill,
    InsufficientRam,
    EarlyAbort,
    ProcessCrashed,
    Timeout,
    HttpError,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementFailure {
    pub kind: FailureKind,
    pub message: String,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    pub trial_index: usize,
    pub stage: String,
    pub config: CandidateConfig,
    pub metrics: Option<Metrics>,
    pub score: Option<f64>,
    pub failure: Option<MeasurementFailure>,
}

impl TrialResult {
    pub fn succeeded(&self) -> bool {
        self.metrics.is_some() && self.failure.is_none()
    }
}

/// Abstraction over running a single candidate measurement so search can be unit-tested without a GPU.
pub trait Measurer {
    fn measure(&mut self, config: &CandidateConfig) -> Result<Metrics, MeasurementFailure>;

    /// Fast short screening pass (smaller prompt/gen, aborts early if gen < 80% of `best_gen_tps`).
    /// Defaults to `measure` so existing unit-test fake measurers work unchanged.
    fn measure_screen(
        &mut self,
        config: &CandidateConfig,
        _best_gen_tps: f64,
    ) -> Result<Metrics, MeasurementFailure> {
        self.measure(config)
    }
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub ctx_size: u32,
    pub score_mode: ScoreMode,
    pub budget: Duration,
    pub vram_margin_mib: u64,
    pub verbose: bool,
    /// Optional user-provided seed configuration measured first; search hill-climbs around it.
    pub seed: Option<CandidateConfig>,
    /// Number of measurements per finalist for median & noise-spread verification (default: 3).
    pub finalist_repeats: usize,
    /// Optional wall-clock deadline (`Instant`) after which no new trial may start.
    pub deadline: Option<Instant>,
    /// Optional minimum user idle minutes (and external GPU <= 20%) checked before each trial.
    pub require_idle_mins: Option<u64>,
    /// Optional busy-file JSON path checked before each trial.
    pub busy_file: Option<PathBuf>,
    /// Whether to check for competing llama-server/magnitude processes before each trial.
    pub check_competing_procs: bool,
    /// Minimum free physical RAM (MiB) to keep available (default: 4096).
    pub min_free_ram_mib: u64,
    /// Total model size on disk in bytes (summing all parts for multi-part GGUFs).
    pub total_model_bytes: u64,
    /// Whether to enforce live OS RAM checks before each trial (set false in unit tests unless using `fake_available_ram_mib`).
    pub check_live_ram: bool,
    /// Optional fake available RAM (MiB) for deterministic unit tests.
    pub fake_available_ram_mib: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinalistVerification {
    pub seed_scores: Vec<f64>,
    pub seed_median: f64,
    pub seed_spread: f64,
    pub challenger_trial_index: Option<usize>,
    pub challenger_scores: Vec<f64>,
    pub challenger_median: Option<f64>,
    pub challenger_spread: Option<f64>,
    pub noise_threshold: f64,
    pub seed_is_optimal: bool,
    pub verdict: String,
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub trials: Vec<TrialResult>,
    pub winner_index: Option<usize>,
    pub elapsed_secs: f64,
    pub budget_exhausted: bool,
    pub verification: Option<FinalistVerification>,
    /// Non-empty if the search stopped early due to `--deadline` or `--require-idle-mins`.
    pub stop_reason: Option<String>,
}

/// Compute the median of a non-empty slice of scores.
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// Compute the run-to-run spread (`max - min`) of a slice of scores.
pub fn spread_f64(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (max - min).max(0.0)
}

/// Evaluate whether `challenger_scores` reliably beats `seed_scores`.
///
/// A challenger wins if EITHER:
/// 1. Median beats seed by more than the measured run-to-run spread:
///    `median(challenger) > median(seed) + max(spread(seed), spread(challenger))`, OR
/// 2. Strictly non-overlapping ranges across repeated runs (`>= 2` runs each):
///    `min(challenger) > max(seed)`.
pub fn challenger_beats_seed(seed_scores: &[f64], challenger_scores: &[f64]) -> bool {
    if seed_scores.is_empty() || challenger_scores.is_empty() {
        return false;
    }
    let seed_med = median_f64(seed_scores);
    let chall_med = median_f64(challenger_scores);
    let noise_threshold = spread_f64(seed_scores).max(spread_f64(challenger_scores));

    if chall_med > seed_med + noise_threshold {
        return true;
    }

    if seed_scores.len() >= 2 && challenger_scores.len() >= 2 {
        let seed_max = seed_scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let chall_min = challenger_scores
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if chall_min > seed_max {
            return true;
        }
    }

    false
}

impl SearchOutcome {
    pub fn winner(&self) -> Option<&TrialResult> {
        self.winner_index.and_then(|i| self.trials.get(i))
    }
}

/// Fraction of an MoE GGUF file assumed to be non-expert GPU-resident weights
/// (token embeddings, output head, attention projections, norms, shared experts).
const MOE_NON_EXPERT_FRACTION: f64 = 0.15;

/// Relative score threshold below which a search direction is considered clearly worse
/// and stopped early (3% drop from current best).
const EARLY_STOP_RATIO: f64 = 0.97;

/// Estimate usable VRAM (MiB) after reserving the safety margin.
pub fn usable_vram_mib(hw: &HardwareInfo, vram_margin_mib: u64) -> u64 {
    hw.primary_gpu()
        .map(|g| g.free_vram_mib.saturating_sub(vram_margin_mib))
        .unwrap_or(0)
}

/// Conservative VRAM pre-fit check: skips candidates that obviously cannot fit in `usable_vram_mib`
/// (without spawning `llama-server`), while letting borderline configs be tested on real hardware.
pub fn will_candidate_fit_vram(
    model_layers: u32,
    per_layer_expert_mib: f64,
    cfg: &CandidateConfig,
    usable_vram_mib: u64,
) -> Result<(), String> {
    if usable_vram_mib == 0 {
        return Ok(());
    }
    let cache_mib = cfg.moe_cache_mib.unwrap_or(0) as u64;
    if cache_mib > usable_vram_mib {
        return Err(format!(
            "estimated VRAM overflow: --moe-cache-mib {cache_mib} exceeds usable VRAM {usable_vram_mib} MiB"
        ));
    }
    if let Some(ncmoe) = cfg.n_cpu_moe {
        let gpu_layers = model_layers.saturating_sub(ncmoe) as f64;
        // Conservative lower bound on GPU expert + cache footprint (use 0.5x per_layer for pruned/lazy models)
        let min_gpu_mib = gpu_layers * (per_layer_expert_mib * 0.5) + cache_mib as f64;
        if min_gpu_mib > (usable_vram_mib as f64) * 1.15 {
            return Err(format!(
                "estimated VRAM overflow: ncmoe={ncmoe} + mcache={cache_mib} needs >= {:.0} MiB > usable {usable_vram_mib} MiB",
                min_gpu_mib
            ));
        }
    }
    Ok(())
}

/// Estimate the per-layer MoE expert weight footprint (MiB) from the GGUF file size and layer count.
pub fn estimate_per_layer_expert_mib(model: &GgufInfo) -> f64 {
    let layers = model.block_count.max(1) as f64;
    let model_mib = model.file_size_mib().max(1) as f64;
    (model_mib * (1.0 - MOE_NON_EXPERT_FRACTION)) / layers
}

/// Compute the VRAM-neutral increase in `--n-cpu-moe` required to offset an increase in
/// `--moe-cache-mib`: `ceil(cache_increase_mib / per_layer_expert_mib)`.
pub fn vram_neutral_layer_delta(cache_increase_mib: u32, per_layer_expert_mib: f64) -> u32 {
    if cache_increase_mib == 0 || per_layer_expert_mib <= 0.0 {
        return 0;
    }
    ((cache_increase_mib as f64) / per_layer_expert_mib).ceil() as u32
}

/// Estimate a safe initial `--n-cpu-moe` value from VRAM math so the first candidate fits
/// cleanly in dedicated VRAM without spilling into shared system memory.
///
/// Accounts for:
/// - Non-expert weights kept on GPU (~15% of MoE GGUF size)
/// - Compute scratch buffers (~512 MiB) + KV cache (~1.25 MiB per layer per 1K context)
/// - Initial `--moe-cache-mib` allocation
/// - Per-layer expert size for the remaining GPU-resident layers
pub fn estimate_initial_n_cpu_moe(
    model: &GgufInfo,
    usable_vram_mib: u64,
    ctx_size: u32,
    initial_moe_cache_mib: u32,
) -> u32 {
    let layers = model.block_count.max(1);
    if usable_vram_mib == 0 {
        return layers;
    }

    let model_mib = model.file_size_mib().max(1) as f64;
    let non_expert_mib = model_mib * MOE_NON_EXPERT_FRACTION;
    let per_layer_expert_mib = estimate_per_layer_expert_mib(model);
    let compute_and_kv_mib = 512.0 + (ctx_size as f64 / 1024.0) * (layers as f64) * 1.25;
    let fixed_vram_mib = non_expert_mib + compute_and_kv_mib + initial_moe_cache_mib as f64;

    let avail_for_experts_mib = (usable_vram_mib as f64 - fixed_vram_mib).max(0.0);
    let gpu_expert_layers = (avail_for_experts_mib / per_layer_expert_mib).floor() as u32;
    layers.saturating_sub(gpu_expert_layers)
}

/// Speculative decoding candidates for a model.
/// Includes `draft-mtp` and `draft-mtp,ngram-mod` when GGUF metadata reports MTP / next-N layers.
pub fn candidate_spec_types(model: &GgufInfo) -> Vec<SpecType> {
    if model.has_mtp_head() {
        vec![
            SpecType::None,
            SpecType::NgramMod,
            SpecType::DraftMtp,
            SpecType::DraftMtpNgramMod,
        ]
    } else {
        vec![SpecType::None, SpecType::NgramMod]
    }
}

/// Base configuration sized from VRAM math (or Ruvo's big-model mmap shape when the model exceeds
/// physical RAM) so the first trial fits cleanly without spilling.
pub fn build_initial_candidate(
    model: &GgufInfo,
    usable_vram: u64,
    ctx_size: u32,
    force_mmap: bool,
) -> CandidateConfig {
    let layers = model.block_count.max(1);
    if force_mmap {
        // Larger-than-RAM models page experts from disk: keep micro-batch at 512 (avoid re-streaming
        // paged-out experts), use flash attention + mmap, enable speculative decoding (MTP+ngram if
        // present, else ngram), and seed a 2 GiB MoE cache + a couple GPU expert layers when VRAM allows.
        let mcache = if usable_vram >= 3500 {
            2048
        } else {
            default_moe_cache_mib(usable_vram)
        };
        let ncmoe = if usable_vram >= 2500 {
            layers.saturating_sub(2).max(1)
        } else {
            layers
        };
        return CandidateConfig {
            ctx_size,
            n_cpu_moe: if model.is_moe { Some(ncmoe) } else { None },
            moe_cache_mib: if model.is_moe { Some(mcache) } else { None },
            n_gpu_layers: if model.is_moe { None } else { Some(999) },
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            spec_type: if model.has_mtp_head() {
                SpecType::DraftMtpNgramMod
            } else {
                SpecType::NgramMod
            },
            load_mode: LoadMode::Mmap,
            op_offload_min_batch: None,
        };
    }

    let initial_cache = default_moe_cache_mib(usable_vram);
    CandidateConfig {
        ctx_size,
        n_cpu_moe: if model.is_moe {
            Some(estimate_initial_n_cpu_moe(
                model,
                usable_vram,
                ctx_size,
                initial_cache,
            ))
        } else {
            None
        },
        moe_cache_mib: if model.is_moe {
            Some(initial_cache)
        } else {
            None
        },
        n_gpu_layers: if model.is_moe { None } else { Some(999) },
        batch_size: 2048,
        ubatch_size: 1024,
        flash_attn: FlashAttn::On,
        cache_type_k: KvCacheType::F16,
        cache_type_v: KvCacheType::F16,
        spec_type: SpecType::None,
        load_mode: LoadMode::None,
        op_offload_min_batch: None,
    }
}

/// Cross-platform silent VRAM spill detector based on a sharp performance cliff compared to a
/// non-spilling reference measurement (>= 30% drop in generation speed or >= 35% drop in cold PP).
pub fn is_perf_cliff_spill(candidate: &Metrics, reference: &Metrics) -> bool {
    let gen_cliff = reference.gen_tps > 0.0 && candidate.gen_tps < reference.gen_tps * 0.70;
    let pp_cliff =
        reference.cold_pp_tps > 0.0 && candidate.cold_pp_tps < reference.cold_pp_tps * 0.65;
    gen_cliff || pp_cliff
}

/// Run a staged coordinate-descent search within the given time budget.
pub fn run_search<M: Measurer>(
    measurer: &mut M,
    model: &GgufInfo,
    hw: &HardwareInfo,
    opts: &SearchOptions,
) -> SearchOutcome {
    let start = Instant::now();
    let usable_vram = usable_vram_mib(hw, opts.vram_margin_mib);
    let initial_cache = default_moe_cache_mib(usable_vram);

    let total_model_bytes = opts.total_model_bytes.max(model.file_size_bytes);
    let avail_ram_for_mode = opts
        .fake_available_ram_mib
        .or_else(|| {
            if opts.check_live_ram {
                query_available_ram_mib()
            } else {
                None
            }
        })
        .unwrap_or(hw.available_ram_mib);
    let force_mmap = must_use_mmap(
        total_model_bytes,
        model.block_count,
        if model.is_moe {
            Some(estimate_initial_n_cpu_moe(
                model,
                usable_vram,
                opts.ctx_size,
                initial_cache,
            ))
        } else {
            None
        },
        usable_vram,
        opts.ctx_size,
        hw.total_ram_mib,
        avail_ram_for_mode,
        opts.min_free_ram_mib,
    );

    let mut runner = SearchState {
        measurer,
        opts,
        start,
        seen: HashSet::new(),
        trials: Vec::new(),
        best_idx: None,
        best_score: -1.0,
        best_screen_idx: None,
        best_screen_score: -1.0,
        budget_exhausted: false,
        verification: None,
        stop_reason: None,
        avg_trial_secs: 90,
        model_layers: model.block_count,
        per_layer_expert_mib: estimate_per_layer_expert_mib(model),
        usable_vram_mib: usable_vram,
        total_ram_mib: hw.total_ram_mib,
        total_model_bytes,
        best_screen_gen_tps: 0.0,
    };

    // Seeded hill-climb mode: always measure the user's seed first, explore neighbours around
    // best-so-far, and verify finalists with 3x median runs against measured run-to-run spread.
    if let Some(mut seed_cfg) = opts.seed.clone() {
        if force_mmap && seed_cfg.load_mode == LoadMode::None {
            seed_cfg.load_mode = LoadMode::Mmap;
        }
        return run_seeded_hill_climb(runner, seed_cfg, model, usable_vram);
    }

    // Base configuration sized from VRAM math (or Ruvo's big-model mmap shape when larger than RAM).
    let mut base = build_initial_candidate(model, usable_vram, opts.ctx_size, force_mmap);

    // Stage 1: Establish a working baseline and tune GPU/CPU offload
    if model.is_moe {
        let layers = model.block_count.max(1);
        let init_n = base.n_cpu_moe.unwrap_or(layers);
        let mut working_n: Option<u32> = None;

        if runner
            .try_candidate("baseline", base.clone(), false)
            .succeeded()
        {
            working_n = Some(init_n);
        } else {
            // If baseline failed/spilled, drop moe_cache_mib to 0 first, then step n_cpu_moe upward.
            let mut probe = base.clone();
            probe.moe_cache_mib = Some(0);
            if probe != base
                && runner
                    .try_candidate("baseline-fallback", probe.clone(), false)
                    .succeeded()
            {
                working_n = Some(init_n);
            } else {
                let step = (layers / 10).max(2);
                let mut n = (init_n + step).min(layers);
                loop {
                    if runner.out_of_budget() {
                        break;
                    }
                    probe.n_cpu_moe = Some(n);
                    if runner
                        .try_candidate("baseline-fallback", probe.clone(), false)
                        .succeeded()
                    {
                        working_n = Some(n);
                        break;
                    }
                    if n >= layers {
                        break;
                    }
                    n = (n + step).min(layers);
                }
            }
        }

        if let Some(wn) = working_n {
            // Reserve at least 65% of total budget for moe-cache, batch sizes, spec-type, kv-cache, etc.
            let offload_stage_cap = runner.opts.budget.mul_f64(0.35);

            // Probe UPWARD first (+2, +4) to find non-spilling headroom, stopping early if worse.
            let base_for_probes = runner.best_config().unwrap_or(base.clone());
            for delta in [2u32, 4] {
                if runner.out_of_budget() || runner.elapsed() >= offload_stage_cap {
                    break;
                }
                let cand_n = (wn + delta).min(layers);
                if cand_n == wn {
                    break;
                }
                let mut c = base_for_probes.clone();
                c.n_cpu_moe = Some(cand_n);
                let prev_best = runner.best_score;
                let res = runner.try_candidate("moe-offload-up", c, false);
                if !res.succeeded() || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO {
                    break;
                }
            }

            // Probe DOWNWARD (-2, -4) with spill detection, stopping immediately on spill/OOM or regression.
            let downward_origin = runner
                .best_config()
                .and_then(|c| c.n_cpu_moe)
                .unwrap_or(wn)
                .min(wn);
            for delta in [2u32, 4] {
                if runner.out_of_budget() || runner.elapsed() >= offload_stage_cap {
                    break;
                }
                if downward_origin < delta {
                    break;
                }
                let cand_n = downward_origin - delta;
                let mut c = runner.best_config().unwrap_or(base_for_probes.clone());
                c.n_cpu_moe = Some(cand_n);
                let prev_best = runner.best_score;
                let res = runner.try_candidate("moe-offload-down", c, true);
                if !res.succeeded() || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO {
                    break;
                }
            }

            // Stage 1b: Tune --moe-cache-mib using VRAM-neutral layer trades
            let cache_stage_cap = runner.opts.budget.mul_f64(0.55);
            let per_layer_mib = estimate_per_layer_expert_mib(model);
            if runner.best_config().and_then(|c| c.n_cpu_moe).unwrap_or(0) > 0 {
                let max_cache = ((usable_vram as f64) * 0.70) as u32;
                for target_cache in [2048u32, 2560, 3072, 4096] {
                    if target_cache > max_cache.max(1024)
                        || runner.out_of_budget()
                        || runner.elapsed() >= cache_stage_cap
                    {
                        break;
                    }
                    let cur_best = runner.best_config().unwrap_or(base_for_probes.clone());
                    let cur_cache = cur_best.moe_cache_mib.unwrap_or(0);
                    let cur_n = cur_best.n_cpu_moe.unwrap_or(wn);
                    if target_cache <= cur_cache {
                        continue;
                    }

                    let delta = vram_neutral_layer_delta(target_cache - cur_cache, per_layer_mib);
                    let neutral_n = (cur_n + delta).min(layers);
                    let prev_best = runner.best_score;

                    // 1) Try the VRAM-neutral (cur_n + delta, target_cache) first to avoid guaranteed spills
                    let mut neutral = cur_best.clone();
                    neutral.n_cpu_moe = Some(neutral_n);
                    neutral.moe_cache_mib = Some(target_cache);
                    let neutral_res = runner.try_candidate("moe-cache-tradeoff", neutral, true);

                    let mut best_in_step = neutral_res.score.unwrap_or(0.0);
                    let mut any_ok = neutral_res.succeeded();

                    // 2) If VRAM-neutral succeeded and delta >= 2, also try one layer tighter (neutral_n - 1)
                    //    since ceil() rounds up (e.g. 3.69 -> 4, so +3 often still fits cleanly).
                    if neutral_res.succeeded()
                        && delta >= 2
                        && neutral_n > cur_n
                        && !runner.out_of_budget()
                        && runner.elapsed() < cache_stage_cap
                    {
                        let mut tighter = cur_best.clone();
                        tighter.n_cpu_moe = Some(neutral_n - 1);
                        tighter.moe_cache_mib = Some(target_cache);
                        let tight_res = runner.try_candidate("moe-cache-tight", tighter, true);
                        if tight_res.succeeded() {
                            any_ok = true;
                            best_in_step = best_in_step.max(tight_res.score.unwrap_or(0.0));
                        }
                    }

                    if !any_ok || best_in_step < prev_best * EARLY_STOP_RATIO {
                        break;
                    }
                }
            }
        }
    } else {
        // Dense model: try full offload first, then step down -ngl if OOM/spill
        let layers = model.block_count.max(1);
        if !runner
            .try_candidate("baseline", base.clone(), false)
            .succeeded()
        {
            let step = (layers / 6).max(4);
            let mut ngl = layers.saturating_sub(step);
            loop {
                if runner.out_of_budget() {
                    break;
                }
                base.n_gpu_layers = Some(ngl);
                if runner
                    .try_candidate("dense-offload", base.clone(), false)
                    .succeeded()
                    || ngl == 0
                {
                    break;
                }
                ngl = ngl.saturating_sub(step);
            }
        }
    }

    // If we couldn't even find a single working config, stop here.
    if runner.best_config().is_none() {
        return runner.finish();
    }

    // Stage 2: Batch sizes (-b, -ub) — test larger batches first (biggest PP win)
    let mut best_batch_pair: (u32, u32) = runner
        .best_config()
        .map(|c| (c.batch_size, c.ubatch_size))
        .unwrap_or((2048, 1024));
    let batch_pairs = [(4096, 2048), (4096, 1024), (2048, 512)];
    for (b, ub) in batch_pairs {
        if runner.out_of_budget() {
            break;
        }
        if let Some(mut c) = runner.best_config() {
            c.batch_size = b;
            c.ubatch_size = ub;
            let prev_best = runner.best_score;
            let res = runner.try_candidate("batch-size", c, true);
            if res.succeeded() && res.score.unwrap_or(0.0) > prev_best {
                best_batch_pair = (b, ub);
            }
            // If (4096, 2048) already beat (2048, 1024), and (4096, 1024) is strictly worse,
            // skip testing even smaller (2048, 512).
            if b == 4096 && ub == 1024 && res.score.unwrap_or(0.0) < prev_best {
                break;
            }
        }
    }

    // Stage 3: Speculative decoding (ngram-mod, plus draft-mtp / draft-mtp,ngram-mod when MTP head exists)
    for st in candidate_spec_types(model) {
        if runner.out_of_budget() {
            break;
        }
        if let Some(mut c) = runner.best_config() {
            if c.spec_type == st {
                continue;
            }
            c.spec_type = st;
            runner.try_candidate("spec-decoding", c, false);
        }
    }

    // Stage 4: GGML_OP_OFFLOAD_MIN_BATCH when MoE experts are in RAM
    if model.is_moe {
        let experts_in_ram = runner.best_config().and_then(|c| c.n_cpu_moe).unwrap_or(0) > 0;
        if experts_in_ram {
            for min_batch in [64u32, 128, 32, 256] {
                if runner.out_of_budget() {
                    break;
                }
                if let Some(mut c) = runner.best_config() {
                    let prev_best = runner.best_score;
                    c.op_offload_min_batch = Some(min_batch);
                    let res = runner.try_candidate("offload-min-batch", c, false);
                    if min_batch != 64
                        && (!res.succeeded()
                            || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO)
                    {
                        break;
                    }
                }
            }
        }
    }

    // Stage 5: KV Cache Quantization, Load Mode, and Flash Attention
    if let Some(best) = runner.best_config() {
        if !runner.out_of_budget() {
            let mut q8 = best.clone();
            q8.flash_attn = FlashAttn::On;
            q8.cache_type_k = KvCacheType::Q8_0;
            q8.cache_type_v = KvCacheType::Q8_0;
            runner.try_candidate("kv-cache", q8, false);
        }
        if !runner.out_of_budget() && !force_mmap {
            if let Some(mut lm) = runner.best_config() {
                lm.load_mode = match lm.load_mode {
                    LoadMode::None => LoadMode::Mmap,
                    LoadMode::Mmap => LoadMode::None,
                };
                runner.try_candidate("load-mode", lm, false);
            }
        }
        if !runner.out_of_budget() {
            let mut fa_off = runner.best_config().unwrap_or(best);
            fa_off.flash_attn = FlashAttn::Off;
            fa_off.cache_type_k = KvCacheType::F16;
            fa_off.cache_type_v = KvCacheType::F16;
            runner.try_candidate("flash-attn", fa_off, true);
        }
    }

    // Stage 6: Interaction re-check — ensure best -b/-ub and spec=ngram are verified
    // against the final winner's (ncmoe, mcache, kv, minb) combination (deduplicated via `seen`).
    if !runner.out_of_budget() {
        if let Some(final_best) = runner.best_config() {
            if (final_best.batch_size, final_best.ubatch_size) != best_batch_pair {
                let mut recheck_batch = final_best.clone();
                recheck_batch.batch_size = best_batch_pair.0;
                recheck_batch.ubatch_size = best_batch_pair.1;
                runner.try_candidate("recheck-batch", recheck_batch, true);
            }
        }
    }
    for st in candidate_spec_types(model) {
        if runner.out_of_budget() {
            break;
        }
        if let Some(mut recheck_spec) = runner.best_config() {
            if recheck_spec.spec_type == st {
                continue;
            }
            recheck_spec.spec_type = st;
            runner.try_candidate("recheck-spec", recheck_spec, false);
        }
    }

    runner.finish()
}

fn run_seeded_hill_climb<M: Measurer>(
    mut runner: SearchState<'_, M>,
    seed_cfg: CandidateConfig,
    model: &GgufInfo,
    usable_vram: u64,
) -> SearchOutcome {
    let layers = model.block_count.max(1);
    let per_layer_mib = estimate_per_layer_expert_mib(model);
    let repeats = runner.opts.finalist_repeats.max(1);
    // Reserve ~38% of budget for 3x median verification of seed + top challenger.
    let explore_cap = if repeats > 1 {
        runner.opts.budget.mul_f64(0.62)
    } else {
        runner.opts.budget
    };

    // 1. Always measure the user's seed first!
    let seed_res = runner.try_candidate("seed", seed_cfg.clone(), false);
    if !seed_res.succeeded() {
        return runner.finish();
    }
    let seed_idx = 0usize;

    // 2. Coarse-to-fine fast screening around best-so-far
    if model.is_moe {
        // 2a. Coarse pass: n-cpu-moe in steps of 4, moe-cache 1024/2048/3072, spec-type variants
        let seed_n = seed_cfg.n_cpu_moe.unwrap_or(0);
        let mut coarse_candidates: Vec<(f64, CandidateConfig)> = vec![(
            runner.trials[seed_idx].score.unwrap_or(0.0),
            seed_cfg.clone(),
        )];

        // Coarse moe-cache 0 / 1024 / 2048 / 3072 first so dropping a thrashing cache frees VRAM
        // before stepping n-cpu-moe down in steps of 4.
        for target_cache in [0u32, 1024, 2048, 3072] {
            if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                break;
            }
            let cur = runner
                .best_explore_config()
                .unwrap_or_else(|| seed_cfg.clone());
            if cur.moe_cache_mib == Some(target_cache) {
                continue;
            }
            let mut c = cur;
            c.moe_cache_mib = Some(target_cache);
            let res = runner.try_screen_candidate("coarse-mcache", c.clone(), true);
            if res.succeeded() {
                coarse_candidates.push((res.score.unwrap_or(0.0), c));
            }
        }
        // Coarse n_cpu_moe downward in steps of 4 from current best (e.g. 46 -> 42 -> 38 -> 34)
        let ncmoe_base = runner
            .best_explore_config()
            .unwrap_or_else(|| seed_cfg.clone());
        let ncmoe_start = ncmoe_base.n_cpu_moe.unwrap_or(seed_n);
        for step_idx in 1u32..=4 {
            if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                break;
            }
            let delta = step_idx * 4;
            if ncmoe_start < delta {
                break;
            }
            let mut c = ncmoe_base.clone();
            c.n_cpu_moe = Some(ncmoe_start - delta);
            let res = runner.try_screen_candidate("coarse-ncmoe", c.clone(), true);
            if res.succeeded() {
                coarse_candidates.push((res.score.unwrap_or(0.0), c));
            } else {
                break;
            }
        }
        // Coarse spec-type (none / ngram-mod / draft-mtp / draft-mtp,ngram-mod)
        for st in candidate_spec_types(model) {
            if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                break;
            }
            let cur = runner
                .best_explore_config()
                .unwrap_or_else(|| seed_cfg.clone());
            if cur.spec_type == st {
                continue;
            }
            let mut c = cur;
            c.spec_type = st;
            let res = runner.try_screen_candidate("coarse-spec", c.clone(), false);
            if res.succeeded() {
                coarse_candidates.push((res.score.unwrap_or(0.0), c));
            }
        }

        // Keep top 2 distinct coarse configs for fine refinement
        coarse_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut top2: Vec<CandidateConfig> = Vec::new();
        for (_, cfg) in coarse_candidates {
            if !top2.contains(&cfg) {
                top2.push(cfg);
            }
            if top2.len() >= 2 {
                break;
            }
        }

        // 2b. Fine refinement around top 2 (+/-1 and +/-2 ncmoe)
        for base_cfg in top2 {
            let base_n = base_cfg.n_cpu_moe.unwrap_or(seed_n);
            for delta in [1u32, 2] {
                if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                    break;
                }
                let cand_n = (base_n + delta).min(layers);
                if cand_n == base_n {
                    break;
                }
                let mut c = base_cfg.clone();
                c.n_cpu_moe = Some(cand_n);
                let prev_best = runner.best_score;
                let res = runner.try_screen_candidate("hill-ncmoe-up", c, false);
                if !res.succeeded() || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO {
                    break;
                }
            }
            for delta in [1u32, 2] {
                if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                    break;
                }
                if base_n < delta {
                    break;
                }
                let cand_n = base_n - delta;
                let mut c = base_cfg.clone();
                c.n_cpu_moe = Some(cand_n);
                let prev_best = runner.best_score;
                let res = runner.try_screen_candidate("hill-ncmoe-down", c, true);
                if !res.succeeded() || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO {
                    break;
                }
            }
        }

        // 2a-kv. Toggle KV cache quantization (q8_0 vs f16) before cache trade: freeing VRAM via
        //        q8_0 can unlock larger --moe-cache-mib within the safety margin.
        if !runner.out_of_budget() && runner.elapsed() < explore_cap {
            if let Some(mut c) = runner.best_explore_config() {
                let target_kv = if c.cache_type_k == KvCacheType::F16 {
                    KvCacheType::Q8_0
                } else {
                    KvCacheType::F16
                };
                c.cache_type_k = target_kv;
                c.cache_type_v = target_kv;
                runner.try_screen_candidate("hill-kv-cache", c, true);
            }
        }

        // 2c. Cache sizes 1536 / 1792 / 2048 / 2560 / 1024 within margin using VRAM-neutral layer trade
        let max_cache = ((usable_vram as f64) * 0.75) as u32;
        for target_cache in [1536u32, 1792, 2048, 2560, 1024] {
            if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                break;
            }
            if target_cache > max_cache.max(2048) {
                continue;
            }
            let cur = runner
                .best_explore_config()
                .unwrap_or_else(|| seed_cfg.clone());
            let cur_cache = cur.moe_cache_mib.unwrap_or(0);
            let cur_n = cur.n_cpu_moe.unwrap_or(0);
            if target_cache == cur_cache {
                continue;
            }

            if target_cache > cur_cache {
                let delta = vram_neutral_layer_delta(target_cache - cur_cache, per_layer_mib);
                let neutral_n = (cur_n + delta).min(layers);

                let mut neutral = cur.clone();
                neutral.n_cpu_moe = Some(neutral_n);
                neutral.moe_cache_mib = Some(target_cache);
                let res = runner.try_screen_candidate("hill-cache-trade", neutral, true);

                if res.succeeded()
                    && neutral_n > cur_n
                    && !runner.out_of_budget()
                    && runner.elapsed() < explore_cap
                {
                    let mut tighter = cur.clone();
                    tighter.n_cpu_moe = Some(neutral_n - 1);
                    tighter.moe_cache_mib = Some(target_cache);
                    runner.try_screen_candidate("hill-cache-tight", tighter, true);
                }
            } else {
                // Decreasing cache frees VRAM: try VRAM-neutral downward ncmoe trade
                let freed = cur_cache - target_cache;
                let delta_down = ((freed as f64) / per_layer_mib).floor() as u32;
                let mut traded = cur.clone();
                traded.n_cpu_moe = Some(cur_n.saturating_sub(delta_down));
                traded.moe_cache_mib = Some(target_cache);
                runner.try_screen_candidate("hill-cache-trade", traded, true);
            }
        }
    }

    // 2d. -ub 512 / 1024 / 2048 / 4096 around best-so-far
    for ub in [512u32, 4096, 1024, 2048] {
        if runner.out_of_budget() || runner.elapsed() >= explore_cap {
            break;
        }
        if let Some(mut c) = runner.best_explore_config() {
            if c.ubatch_size == ub {
                continue;
            }
            c.ubatch_size = ub;
            c.batch_size = c.batch_size.max(ub);
            runner.try_screen_candidate("hill-ubatch", c, true);
        }
    }

    // 2e. Speculative decoding variants on current best
    for st in candidate_spec_types(model) {
        if runner.out_of_budget() || runner.elapsed() >= explore_cap {
            break;
        }
        if let Some(mut c) = runner.best_explore_config() {
            if c.spec_type == st {
                continue;
            }
            c.spec_type = st;
            runner.try_screen_candidate("hill-spec", c, false);
        }
    }

    // 2f. GGML_OP_OFFLOAD_MIN_BATCH when experts are in RAM
    if model.is_moe {
        let experts_in_ram = runner
            .best_explore_config()
            .and_then(|c| c.n_cpu_moe)
            .unwrap_or(0)
            > 0;
        if experts_in_ram {
            for min_batch in [64u32, 128, 32, 256] {
                if runner.out_of_budget() || runner.elapsed() >= explore_cap {
                    break;
                }
                if let Some(mut c) = runner.best_explore_config() {
                    if c.op_offload_min_batch == Some(min_batch) {
                        continue;
                    }
                    let prev_best = runner.best_score;
                    c.op_offload_min_batch = Some(min_batch);
                    let res = runner.try_screen_candidate("hill-min-batch", c, false);
                    if min_batch != 64
                        && (!res.succeeded()
                            || res.score.unwrap_or(0.0) < prev_best * EARLY_STOP_RATIO)
                    {
                        break;
                    }
                }
            }
        }
    }

    // 3. Noise-aware 3x median finalist verification
    // Find best non-seed challenger that succeeded
    let challenger_idx = runner
        .trials
        .iter()
        .enumerate()
        .filter(|(idx, t)| *idx != seed_idx && t.succeeded())
        .max_by(|(_, a), (_, b)| a.score.unwrap_or(-1.0).total_cmp(&b.score.unwrap_or(-1.0)))
        .map(|(idx, _)| idx);

    let seed_initial_score = runner.trials[seed_idx].score.unwrap_or(0.0);
    let seed_initial_metrics = runner.trials[seed_idx].metrics.clone();

    // Always collect up to `repeats` runs for seed, and for the top challenger if it beat seed
    let mut seed_runs: Vec<(f64, Metrics)> = Vec::new();
    if let Some(m) = seed_initial_metrics {
        seed_runs.push((seed_initial_score, m));
    }
    let extra_needed = repeats.saturating_sub(1);
    for rep in 2..=repeats {
        if runner.out_of_budget() {
            break;
        }
        if runner.opts.verbose {
            eprintln!("[verify seed {rep}/{repeats}] {}", seed_cfg.short_summary());
        }
        if let Ok(m) = runner.measurer.measure(&seed_cfg) {
            let s = compute_score(&m, runner.opts.score_mode);
            if runner.opts.verbose {
                eprintln!(
                    "  -> OK: pp={:.1} tok/s, gen={:.1} tok/s, score={:.2}",
                    m.cold_pp_tps, m.gen_tps, s
                );
            }
            seed_runs.push((s, m));
        }
    }

    let seed_scores: Vec<f64> = seed_runs.iter().map(|(s, _)| *s).collect();
    let seed_median = median_f64(&seed_scores);
    let seed_spread = spread_f64(&seed_scores);

    // Update seed trial with median run metrics/score
    if let Some((med_s, med_m)) = pick_median_run(&seed_runs) {
        runner.trials[seed_idx].score = Some(med_s);
        runner.trials[seed_idx].metrics = Some(med_m);
    }

    let mut challenger_scores = Vec::new();
    let mut challenger_median = None;
    let mut challenger_spread = None;
    let mut verified_challenger_trial_index = None;
    let mut seed_is_optimal = true;
    let mut final_winner_idx = seed_idx;

    if let Some(c_idx) = challenger_idx {
        let c_cfg = runner.trials[c_idx].config.clone();
        let c_init_score = runner.trials[c_idx].score.unwrap_or(0.0);
        let c_init_metrics = runner.trials[c_idx].metrics.clone();
        verified_challenger_trial_index = Some(runner.trials[c_idx].trial_index);

        let mut c_runs: Vec<(f64, Metrics)> = Vec::new();
        let was_screen_only = c_init_metrics
            .as_ref()
            .map(|m| m.agent_append_ms.is_none())
            .unwrap_or(false);
        if !was_screen_only {
            if let Some(m) = c_init_metrics {
                c_runs.push((c_init_score, m));
            }
        }
        // Only spend extra repeat runs on the challenger if it beat the seed's initial run (or was screen-only)
        let start_rep = if was_screen_only { 1 } else { 2 };
        if (was_screen_only || c_init_score > seed_initial_score)
            && (was_screen_only || extra_needed > 0)
        {
            for rep in start_rep..=repeats {
                if runner.out_of_budget() {
                    break;
                }
                if runner.opts.verbose {
                    eprintln!(
                        "[verify challenger #{} {rep}/{repeats}] {}",
                        runner.trials[c_idx].trial_index,
                        c_cfg.short_summary()
                    );
                }
                if let Ok(m) = runner.measurer.measure(&c_cfg) {
                    let s = compute_score(&m, runner.opts.score_mode);
                    if runner.opts.verbose {
                        eprintln!(
                            "  -> OK: pp={:.1} tok/s, gen={:.1} tok/s, score={:.2}",
                            m.cold_pp_tps, m.gen_tps, s
                        );
                    }
                    c_runs.push((s, m));
                }
            }
        }

        challenger_scores = c_runs.iter().map(|(s, _)| *s).collect();
        let c_med = median_f64(&challenger_scores);
        let c_spr = spread_f64(&challenger_scores);
        challenger_median = Some(c_med);
        challenger_spread = Some(c_spr);

        if let Some((med_s, med_m)) = pick_median_run(&c_runs) {
            runner.trials[c_idx].score = Some(med_s);
            runner.trials[c_idx].metrics = Some(med_m);
        }

        if challenger_beats_seed(&seed_scores, &challenger_scores) {
            seed_is_optimal = false;
            final_winner_idx = c_idx;
        }
    }

    let noise_threshold = seed_spread.max(challenger_spread.unwrap_or(0.0));
    let verdict = if seed_is_optimal {
        if let Some(c_med) = challenger_median {
            let delta = c_med - seed_median;
            format!(
                "seed is already optimal (best challenger median {c_med:.2} vs seed median {seed_median:.2}, delta {delta:+.2} <= spread {noise_threshold:.2})"
            )
        } else {
            format!(
                "seed is already optimal (seed median {seed_median:.2}, spread {seed_spread:.2})"
            )
        }
    } else {
        let c_med = challenger_median.unwrap_or(seed_median);
        let delta = c_med - seed_median;
        if c_med > seed_median + noise_threshold {
            format!(
                "new winner beats seed median ({c_med:.2} vs {seed_median:.2}, delta +{delta:.2} > spread {noise_threshold:.2})"
            )
        } else {
            let c_min = challenger_scores
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let s_max = seed_scores
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            format!(
                "new winner beats seed with non-overlapping ranges (challenger min {c_min:.2} > seed max {s_max:.2}, median {c_med:.2} vs {seed_median:.2})"
            )
        }
    };

    runner.best_idx = Some(final_winner_idx);
    runner.best_score = runner.trials[final_winner_idx].score.unwrap_or(seed_median);
    runner.verification = Some(FinalistVerification {
        seed_scores,
        seed_median,
        seed_spread,
        challenger_trial_index: verified_challenger_trial_index,
        challenger_scores,
        challenger_median,
        challenger_spread,
        noise_threshold,
        seed_is_optimal,
        verdict,
    });

    runner.finish()
}

fn pick_median_run(runs: &[(f64, Metrics)]) -> Option<(f64, Metrics)> {
    if runs.is_empty() {
        return None;
    }
    let mut indexed: Vec<(usize, f64)> =
        runs.iter().enumerate().map(|(i, (s, _))| (i, *s)).collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mid_idx = indexed[indexed.len() / 2].0;
    let med_score = median_f64(&runs.iter().map(|(s, _)| *s).collect::<Vec<_>>());
    Some((med_score, runs[mid_idx].1.clone()))
}

fn default_moe_cache_mib(usable_vram_mib: u64) -> u32 {
    if usable_vram_mib >= 4096 {
        1024
    } else if usable_vram_mib >= 2048 {
        512
    } else {
        0
    }
}

struct TrialOutcome {
    score: Option<f64>,
    ok: bool,
}

impl TrialOutcome {
    fn succeeded(&self) -> bool {
        self.ok
    }
}

struct SearchState<'a, M: Measurer> {
    measurer: &'a mut M,
    opts: &'a SearchOptions,
    start: Instant,
    seen: HashSet<CandidateConfig>,
    trials: Vec<TrialResult>,
    best_idx: Option<usize>,
    best_score: f64,
    best_screen_idx: Option<usize>,
    best_screen_score: f64,
    budget_exhausted: bool,
    verification: Option<FinalistVerification>,
    stop_reason: Option<String>,
    avg_trial_secs: u64,
    model_layers: u32,
    per_layer_expert_mib: f64,
    usable_vram_mib: u64,
    total_ram_mib: u64,
    total_model_bytes: u64,
    best_screen_gen_tps: f64,
}

impl<'a, M: Measurer> SearchState<'a, M> {
    fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    fn current_available_ram_mib(&self) -> Option<u64> {
        if let Some(fake) = self.opts.fake_available_ram_mib {
            return Some(fake);
        }
        if self.opts.check_live_ram {
            query_available_ram_mib()
        } else {
            None
        }
    }

    fn out_of_budget(&mut self) -> bool {
        if crate::sweep::is_cancelled() {
            self.budget_exhausted = true;
            if self.stop_reason.is_none() {
                self.stop_reason = Some("cancelled by Ctrl+C".into());
            }
            return true;
        }
        if let Some(deadline) = self.opts.deadline {
            let now = Instant::now();
            if now >= deadline
                || !crate::sweep::can_fit_before_deadline(
                    deadline.saturating_duration_since(now),
                    self.avg_trial_secs,
                )
            {
                self.budget_exhausted = true;
                if self.stop_reason.is_none() {
                    self.stop_reason = Some(format!(
                        "reached --deadline (insufficient time for ~{}s trial)",
                        self.avg_trial_secs
                    ));
                }
                return true;
            }
        }
        if let Some(reason) = crate::sweep::check_idle_and_gpu(self.opts.require_idle_mins) {
            self.budget_exhausted = true;
            if self.stop_reason.is_none() {
                self.stop_reason = Some(reason);
            }
            return true;
        }
        if let Some(ref bf) = self.opts.busy_file {
            if let Some(reason) = crate::sweep::check_busy_file(bf) {
                self.budget_exhausted = true;
                if self.stop_reason.is_none() {
                    self.stop_reason = Some(reason);
                }
                return true;
            }
        }
        if self.opts.check_competing_procs {
            if let Some(reason) = crate::sweep::check_competing_processes() {
                self.budget_exhausted = true;
                if self.stop_reason.is_none() {
                    self.stop_reason = Some(reason);
                }
                return true;
            }
        }
        if self.opts.min_free_ram_mib > 0 {
            if let Some(avail_mib) = self.current_available_ram_mib() {
                if avail_mib < self.opts.min_free_ram_mib {
                    self.budget_exhausted = true;
                    if self.stop_reason.is_none() {
                        self.stop_reason = Some(format!(
                            "available RAM fell below margin ({avail_mib} MiB < {} MiB)",
                            self.opts.min_free_ram_mib
                        ));
                    }
                    return true;
                }
            }
        }
        if self.start.elapsed() >= self.opts.budget {
            self.budget_exhausted = true;
            true
        } else {
            false
        }
    }

    fn best_config(&self) -> Option<CandidateConfig> {
        self.best_idx.map(|i| self.trials[i].config.clone())
    }

    /// Best config for screen-mode exploration (compares screen-normalized scores apples-to-apples
    /// so a faster screen trial without 8K append isn't shadowed by a full-measured seed).
    fn best_explore_config(&self) -> Option<CandidateConfig> {
        self.best_screen_idx
            .or(self.best_idx)
            .map(|i| self.trials[i].config.clone())
    }

    fn best_metrics(&self) -> Option<&Metrics> {
        self.best_idx.and_then(|i| self.trials[i].metrics.as_ref())
    }

    /// Measure `config` with full 8K+append workload if it hasn't been tried yet.
    fn try_candidate(
        &mut self,
        stage: &str,
        config: CandidateConfig,
        check_perf_spill: bool,
    ) -> TrialOutcome {
        self.try_candidate_inner(stage, config, check_perf_spill, false)
    }

    /// Fast short screening pass (smaller prompt/gen + 80% early abort) if not tried yet.
    fn try_screen_candidate(
        &mut self,
        stage: &str,
        config: CandidateConfig,
        check_perf_spill: bool,
    ) -> TrialOutcome {
        self.try_candidate_inner(stage, config, check_perf_spill, true)
    }

    fn try_candidate_inner(
        &mut self,
        stage: &str,
        config: CandidateConfig,
        check_perf_spill: bool,
        use_screen: bool,
    ) -> TrialOutcome {
        if self.seen.contains(&config) {
            if let Some(prev) = self.trials.iter().find(|t| t.config == config) {
                return TrialOutcome {
                    score: prev.score,
                    ok: prev.succeeded(),
                };
            }
            return TrialOutcome {
                score: None,
                ok: false,
            };
        }
        if self.out_of_budget() {
            return TrialOutcome {
                score: None,
                ok: false,
            };
        }
        self.seen.insert(config.clone());

        let trial_index = self.trials.len() + 1;
        if self.opts.verbose {
            eprintln!("[trial {trial_index} | {stage}] {}", config.short_summary());
        }

        // Pre-flight RAM check for this specific candidate before spawning llama-server
        if let Some(avail_ram) = self.current_available_ram_mib() {
            let req_ram = estimate_required_ram_mib(
                self.total_model_bytes,
                self.model_layers,
                config.n_cpu_moe,
                self.usable_vram_mib,
                config.ctx_size,
                self.total_ram_mib,
                config.load_mode,
                self.opts.min_free_ram_mib,
            );
            if let Err(msg) = check_ram_sufficiency(avail_ram, req_ram, self.opts.min_free_ram_mib)
            {
                let failure = MeasurementFailure {
                    kind: FailureKind::InsufficientRam,
                    message: msg,
                    elapsed_secs: 0.0,
                };
                if self.opts.verbose {
                    eprintln!("  -> SKIPPED ({:?}): {}", failure.kind, failure.message);
                }
                self.trials.push(TrialResult {
                    trial_index,
                    stage: stage.to_string(),
                    config,
                    metrics: None,
                    score: None,
                    failure: Some(failure),
                });
                return TrialOutcome {
                    score: None,
                    ok: false,
                };
            }
        }

        // Pre-flight VRAM fit check before spawning llama-server
        if let Err(msg) = will_candidate_fit_vram(
            self.model_layers,
            self.per_layer_expert_mib,
            &config,
            self.usable_vram_mib,
        ) {
            let failure = MeasurementFailure {
                kind: FailureKind::VramMarginExceeded,
                message: msg,
                elapsed_secs: 0.0,
            };
            if self.opts.verbose {
                eprintln!("  -> SKIPPED ({:?}): {}", failure.kind, failure.message);
            }
            self.trials.push(TrialResult {
                trial_index,
                stage: stage.to_string(),
                config,
                metrics: None,
                score: None,
                failure: Some(failure),
            });
            return TrialOutcome {
                score: None,
                ok: false,
            };
        }

        let measure_res = if use_screen {
            self.measurer
                .measure_screen(&config, self.best_screen_gen_tps)
        } else {
            self.measurer.measure(&config)
        };
        match measure_res {
            Ok(metrics) => {
                if metrics.gen_tps > self.best_screen_gen_tps {
                    self.best_screen_gen_tps = metrics.gen_tps;
                }
                if metrics.elapsed_secs >= 10.0 {
                    self.avg_trial_secs = (metrics.elapsed_secs.ceil() as u64).max(30);
                }
                if check_perf_spill {
                    if let Some(ref_metrics) = self.best_metrics() {
                        let spill = if use_screen && metrics.agent_append_ms.is_none() {
                            // Short 1K-prompt screens naturally have lower PP than 8K full runs;
                            // only flag a gen-speed cliff during screening.
                            ref_metrics.gen_tps > 0.0
                                && metrics.gen_tps < ref_metrics.gen_tps * 0.70
                        } else {
                            is_perf_cliff_spill(&metrics, ref_metrics)
                        };
                        if spill {
                            let failure = MeasurementFailure {
                                kind: FailureKind::VramSpill,
                                message: format!(
                                    "perf cliff indicates silent VRAM spill (pp={:.1} vs {:.1}, gen={:.1} vs {:.1})",
                                    metrics.cold_pp_tps,
                                    ref_metrics.cold_pp_tps,
                                    metrics.gen_tps,
                                    ref_metrics.gen_tps
                                ),
                                elapsed_secs: metrics.elapsed_secs,
                            };
                            if self.opts.verbose {
                                eprintln!("  -> FAILED ({:?}): {}", failure.kind, failure.message);
                            }
                            self.trials.push(TrialResult {
                                trial_index,
                                stage: stage.to_string(),
                                config,
                                metrics: None,
                                score: None,
                                failure: Some(failure),
                            });
                            return TrialOutcome {
                                score: None,
                                ok: false,
                            };
                        }
                    }
                }

                let score = compute_score(&metrics, self.opts.score_mode);
                let mut screen_metrics = metrics.clone();
                screen_metrics.agent_append_ms = None;
                let screen_score = compute_score(&screen_metrics, self.opts.score_mode);
                if self.opts.verbose {
                    let app = metrics
                        .agent_append_ms
                        .map(|ms| format!("{ms:.0}ms"))
                        .unwrap_or_else(|| "n/a".into());
                    eprintln!(
                        "  -> OK: pp={:.1} tok/s, gen={:.1} tok/s, append={}, score={:.2}",
                        metrics.cold_pp_tps, metrics.gen_tps, app, score
                    );
                }
                let idx = self.trials.len();
                self.trials.push(TrialResult {
                    trial_index,
                    stage: stage.to_string(),
                    config,
                    metrics: Some(metrics),
                    score: Some(score),
                    failure: None,
                });
                if score > self.best_score {
                    self.best_score = score;
                    self.best_idx = Some(idx);
                }
                if screen_score > self.best_screen_score {
                    self.best_screen_score = screen_score;
                    self.best_screen_idx = Some(idx);
                }
                TrialOutcome {
                    score: Some(score),
                    ok: true,
                }
            }
            Err(failure) => {
                if self.opts.verbose {
                    eprintln!("  -> FAILED ({:?}): {}", failure.kind, failure.message);
                }
                self.trials.push(TrialResult {
                    trial_index,
                    stage: stage.to_string(),
                    config,
                    metrics: None,
                    score: None,
                    failure: Some(failure),
                });
                TrialOutcome {
                    score: None,
                    ok: false,
                }
            }
        }
    }

    fn finish(self) -> SearchOutcome {
        SearchOutcome {
            trials: self.trials,
            winner_index: self.best_idx,
            elapsed_secs: self.start.elapsed().as_secs_f64(),
            budget_exhausted: self.budget_exhausted,
            verification: self.verification,
            stop_reason: self.stop_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuDevice;

    fn fake_moe_model_13gb() -> GgufInfo {
        GgufInfo {
            version: 3,
            tensor_count: 300,
            metadata_kv_count: 20,
            file_size_bytes: 13043 * 1024 * 1024, // 13043 MiB (same geometry as 35B-A3B IQ3_S)
            file_hash: "abcdef0123456789".into(),
            architecture: "qwen35moe".into(),
            name: Some("Synthetic-MoE-35B".into()),
            size_label: Some("35B-A3B".into()),
            parameter_count: None,
            file_type: Some(12),
            block_count: 40,
            context_length: Some(32768),
            embedding_length: Some(2048),
            expert_count: 256,
            expert_used_count: 8,
            is_moe: true,
            nextn_predict_layers: 0,
        }
    }

    fn fake_hw_8gb() -> HardwareInfo {
        HardwareInfo {
            gpus: vec![GpuDevice {
                id: "Vulkan0".into(),
                backend: "Vulkan".into(),
                name: "Test GPU 8GB".into(),
                total_vram_mib: 8176,
                free_vram_mib: 7378,
            }],
            total_ram_mib: 32768,
            available_ram_mib: 24000,
            cpu_logical_cores: 16,
            cpu_physical_cores: 8,
        }
    }

    #[test]
    fn start_point_vram_math_matches_hand_calculation() {
        let model = fake_moe_model_13gb(); // 13043 MiB, 40 layers
                                           // Hand calculation:
                                           // non_expert_mib = 13043 * 0.15 = 1956.45
                                           // total_expert_mib = 13043 * 0.85 = 11086.55
                                           // per_layer_expert_mib = 11086.55 / 40 = 277.16375
        let per_layer = estimate_per_layer_expert_mib(&model);
        assert!((per_layer - 277.16375).abs() < 1e-6);

        // usable_vram = 7378 - 1024 = 6354 MiB, ctx = 16384, initial_moe_cache = 1024 MiB
        // compute_and_kv_mib = 512 + (16384/1024)*40*1.25 = 512 + 800 = 1312.0
        // fixed_vram_mib = 1956.45 + 1312.0 + 1024.0 = 4292.45
        // avail_for_experts = 6354.0 - 4292.45 = 2061.55
        // gpu_expert_layers = floor(2061.55 / 277.16375) = 7
        // n_cpu_moe = 40 - 7 = 33
        let est = estimate_initial_n_cpu_moe(&model, 6354, 16384, 1024);
        assert_eq!(est, 33);

        // 24 GB GPU: usable = 22800 -> fits all 40 layers on GPU -> n_cpu_moe = 0
        assert_eq!(estimate_initial_n_cpu_moe(&model, 22800, 16384, 1024), 0);

        // 4 GB GPU: usable = 3000 < fixed_vram -> 0 expert layers on GPU -> n_cpu_moe = 40
        assert_eq!(estimate_initial_n_cpu_moe(&model, 3000, 16384, 1024), 40);
    }

    #[test]
    fn vram_neutral_layer_delta_matches_hand_calculation() {
        // per_layer = 277.16375 MiB (13043 MiB * 0.85 / 40 layers)
        let per_layer = 277.16375;
        // 1024 -> 2048 (+1024 MiB): 1024 / 277.16375 = 3.69456... -> ceil = 4
        assert_eq!(vram_neutral_layer_delta(1024, per_layer), 4);
        // 2048 -> 2560 (+512 MiB): 512 / 277.16375 = 1.84728... -> ceil = 2
        assert_eq!(vram_neutral_layer_delta(512, per_layer), 2);
        // 1024 -> 2560 (+1536 MiB): 1536 / 277.16375 = 5.54185... -> ceil = 6
        assert_eq!(vram_neutral_layer_delta(1536, per_layer), 6);
        // Exact multiple: 500 / 250.0 = 2.0 -> ceil = 2
        assert_eq!(vram_neutral_layer_delta(500, 250.0), 2);
        // Zero increase -> 0 layers
        assert_eq!(vram_neutral_layer_delta(0, per_layer), 0);
    }

    #[test]
    fn perf_cliff_spill_detection_matches_hand_thresholds() {
        let reference = Metrics {
            cold_pp_tps: 250.0,
            gen_tps: 25.0,
            agent_append_ms: Some(1000.0),
            agent_append_tokens: Some(64),
            agent_cached_tokens: Some(8000),
            free_vram_mib_loaded: Some(1500),
            elapsed_secs: 30.0,
        };
        // Normal slight regression (gen 20.0 >= 17.5, pp 200.0 >= 162.5) -> NOT a spill
        let normal = Metrics {
            cold_pp_tps: 200.0,
            gen_tps: 20.0,
            ..reference.clone()
        };
        assert!(!is_perf_cliff_spill(&normal, &reference));

        // Gen cliff (16.0 < 25.0 * 0.70 = 17.5) -> spill
        let gen_spill = Metrics {
            cold_pp_tps: 240.0,
            gen_tps: 16.0,
            ..reference.clone()
        };
        assert!(is_perf_cliff_spill(&gen_spill, &reference));

        // PP cliff (150.0 < 250.0 * 0.65 = 162.5) -> spill
        let pp_spill = Metrics {
            cold_pp_tps: 150.0,
            gen_tps: 24.0,
            ..reference.clone()
        };
        assert!(is_perf_cliff_spill(&pp_spill, &reference));
    }

    struct FakeSpillingMoEMeasurer {
        /// Below this (ncmoe + cache/1024), GPU silently spills into shared RAM (slow cliff!).
        spill_threshold_ncmoe: u32,
        recorded_ncmoe_order: Vec<(String, u32, u32)>,
    }

    impl Measurer for FakeSpillingMoEMeasurer {
        fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
            let ncmoe = cfg.n_cpu_moe.unwrap_or(0);
            let cache = cfg.moe_cache_mib.unwrap_or(0);
            self.recorded_ncmoe_order.push((
                format!("b={}/{}", cfg.batch_size, cfg.ubatch_size),
                ncmoe,
                cache,
            ));

            // Simulate silent WDDM spill (returns slow metrics instead of OOM!)
            let required_ncmoe = self.spill_threshold_ncmoe + (cache / 1024);
            if ncmoe < required_ncmoe {
                return Ok(Metrics {
                    cold_pp_tps: 55.0,
                    gen_tps: 10.0,
                    agent_append_ms: Some(4500.0),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(6500),
                    elapsed_secs: 0.1,
                });
            }

            // Optimal at ncmoe=33/34, moe_cache=2048, b=4096/ub=2048, spec=ngram, kv=q8_0, minb=64
            let mut gen = 20.0 + (40.0 - ncmoe as f64) * 0.35;
            let mut pp = 230.0 + (40.0 - ncmoe as f64) * 2.0;
            let mut append_ms: f64 = 1200.0;

            if cache == 2048 {
                gen += 3.0;
                append_ms -= 200.0;
            } else if cache == 1024 {
                gen += 1.5;
                append_ms -= 100.0;
            }
            if cfg.batch_size == 4096 && cfg.ubatch_size == 2048 {
                pp += 60.0;
                append_ms -= 100.0;
            }
            if cfg.spec_type != SpecType::None {
                gen += 4.0;
            }
            if cfg.flash_attn == FlashAttn::On && cfg.cache_type_k == KvCacheType::Q8_0 {
                gen += 0.8;
                append_ms -= 50.0;
            }
            if cfg.op_offload_min_batch == Some(64) {
                pp += 25.0;
            }

            Ok(Metrics {
                cold_pp_tps: pp,
                gen_tps: gen,
                agent_append_ms: Some(append_ms.max(100.0)),
                agent_append_tokens: Some(64),
                agent_cached_tokens: Some(8000),
                free_vram_mib_loaded: Some(1400),
                elapsed_secs: 0.1,
            })
        }
    }

    #[test]
    fn search_probes_upward_first_detects_silent_spill_and_tunes_cache_and_batch() {
        let model = fake_moe_model_13gb();
        let hw = fake_hw_8gb();
        // Start point is ncmoe=33 with cache=1024.
        // With spill_threshold_ncmoe=32:
        // - ncmoe=33, cache=1024 -> required=33 -> OK!
        // - upward probe ncmoe=35 -> OK, slightly slower (gen drops from 23.95 to 23.25)
        // - downward probe ncmoe=31, cache=1024 -> required=33 -> SILENT SPILL (pp=55, gen=10)!
        //   Must be flagged as VramSpill and stop downward (never tries ncmoe=29)!
        // - moe-cache=2048 at ncmoe=33 -> required=34 -> SILENT SPILL -> trades +2 to ncmoe=35, cache=2048 -> OK and WINS!
        let mut measurer = FakeSpillingMoEMeasurer {
            spill_threshold_ncmoe: 32,
            recorded_ncmoe_order: Vec::new(),
        };
        let opts = SearchOptions {
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 1024,
            verbose: false,
            seed: None,
            finalist_repeats: 1,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &model, &hw, &opts);
        let winner = outcome.winner().expect("should find a winner");

        // 1. Verify start point was 33 and upward (+2 -> 35) was probed BEFORE downward (-2 -> 31)
        assert_eq!(outcome.trials[0].stage, "baseline");
        assert_eq!(outcome.trials[0].config.n_cpu_moe, Some(33));
        assert_eq!(outcome.trials[1].stage, "moe-offload-up");
        assert_eq!(outcome.trials[1].config.n_cpu_moe, Some(35));

        // 2. Verify downward spill at ncmoe=31 was classified as VramSpill and stopped early (never probed 29)
        assert!(outcome.trials.iter().any(|t| {
            t.config.n_cpu_moe == Some(31)
                && matches!(&t.failure, Some(f) if f.kind == FailureKind::VramSpill)
        }));
        assert!(
            !outcome
                .trials
                .iter()
                .any(|t| t.config.n_cpu_moe == Some(29)),
            "should have stopped downward probing after spill at 31"
        );

        // 3. Verify VRAM-neutral trade tried both ncmoe=37 (33+4) and tight ncmoe=36 (33+3) for mcache=2048,
        //    and also tried mcache=2560, then found batch-size, spec-decoding, kv-cache, and offload-min-batch.
        assert!(outcome.trials.iter().any(|t| {
            t.stage == "moe-cache-tradeoff"
                && t.config.moe_cache_mib == Some(2048)
                && t.config.n_cpu_moe == Some(37)
        }));
        assert!(outcome.trials.iter().any(|t| {
            t.stage == "moe-cache-tight"
                && t.config.moe_cache_mib == Some(2048)
                && t.config.n_cpu_moe == Some(36)
        }));
        assert!(outcome
            .trials
            .iter()
            .any(|t| t.config.moe_cache_mib == Some(2560)));
        assert_eq!(winner.config.moe_cache_mib, Some(2048));
        assert_eq!(winner.config.n_cpu_moe, Some(36));
        assert_eq!(winner.config.batch_size, 4096);
        assert_eq!(winner.config.ubatch_size, 2048);
        assert_eq!(winner.config.spec_type, SpecType::NgramMod);
        assert_eq!(winner.config.cache_type_k, KvCacheType::Q8_0);
        assert_eq!(winner.config.op_offload_min_batch, Some(64));
    }

    #[test]
    fn dense_search_steps_down_ngl_on_oom_and_skips_moe_flags() {
        struct DenseMeasurer {
            max_ngl: u32,
        }
        impl Measurer for DenseMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                assert!(cfg.n_cpu_moe.is_none());
                assert!(cfg.moe_cache_mib.is_none());
                assert!(cfg.op_offload_min_batch.is_none());

                let ngl = cfg.n_gpu_layers.unwrap_or(0);
                if ngl > self.max_ngl {
                    return Err(MeasurementFailure {
                        kind: FailureKind::OutOfMemory,
                        message: "dense OOM".into(),
                        elapsed_secs: 0.05,
                    });
                }
                Ok(Metrics {
                    cold_pp_tps: 400.0 + ngl as f64 * 5.0,
                    gen_tps: 25.0 + ngl as f64 * 0.5,
                    agent_append_ms: Some(300.0),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(1500),
                    elapsed_secs: 0.05,
                })
            }
        }

        let dense_model = GgufInfo {
            version: 3,
            tensor_count: 200,
            metadata_kv_count: 15,
            file_size_bytes: 8 * 1024 * 1024 * 1024,
            file_hash: "1122334455667788".into(),
            architecture: "llama".into(),
            name: Some("Synthetic-Dense-14B".into()),
            size_label: Some("14B".into()),
            parameter_count: None,
            file_type: Some(12),
            block_count: 32,
            context_length: Some(8192),
            embedding_length: Some(5120),
            expert_count: 0,
            expert_used_count: 0,
            is_moe: false,
            nextn_predict_layers: 0,
        };
        let hw = fake_hw_8gb();
        let mut measurer = DenseMeasurer { max_ngl: 24 };
        let opts = SearchOptions {
            ctx_size: 8192,
            score_mode: ScoreMode::Chat,
            budget: Duration::from_secs(60),
            vram_margin_mib: 1024,
            verbose: false,
            seed: None,
            finalist_repeats: 1,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &dense_model, &hw, &opts);
        let winner = outcome.winner().expect("dense winner");
        assert!(winner.config.n_gpu_layers.unwrap() <= 24);
        assert!(winner.config.n_cpu_moe.is_none());
    }

    #[test]
    fn median_and_spread_match_hand_calculation() {
        assert!((median_f64(&[55.0, 53.0, 54.0]) - 54.0).abs() < 1e-9);
        assert!((spread_f64(&[55.0, 53.0, 54.0]) - 2.0).abs() < 1e-9);
        assert!((median_f64(&[10.0, 20.0]) - 15.0).abs() < 1e-9);
        assert!((spread_f64(&[10.0]) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn seeded_winner_is_never_below_seed() {
        struct SeedIsBestMeasurer {
            seed: CandidateConfig,
        }
        impl Measurer for SeedIsBestMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                let (pp, gen, append) = if cfg == &self.seed {
                    (270.0, 26.0, 1150.0)
                } else {
                    (240.0, 22.0, 1350.0)
                };
                Ok(Metrics {
                    cold_pp_tps: pp,
                    gen_tps: gen,
                    agent_append_ms: Some(append),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(900),
                    elapsed_secs: 0.05,
                })
            }
        }

        let seed = CandidateConfig::from_seed_args(
            "--n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on --spec-type ngram-mod -ub 2048 -b 4096",
            16384,
            true,
        )
        .unwrap();
        let mut measurer = SeedIsBestMeasurer { seed: seed.clone() };
        let opts = SearchOptions {
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed.clone()),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &fake_moe_model_13gb(), &fake_hw_8gb(), &opts);
        let winner = outcome.winner().expect("winner");
        assert_eq!(winner.config, seed);
        let ver = outcome.verification.as_ref().expect("verification");
        assert!(ver.seed_is_optimal);
        assert!(ver.verdict.contains("seed is already optimal"));
        assert_eq!(ver.seed_scores.len(), 3);
    }

    #[test]
    fn noise_level_gains_are_not_declared_wins() {
        // Seed has run-to-run noise: gen_tps cycles [25.0, 27.0, 23.0] -> large spread.
        // Challenger (ncmoe=35) is only +0.4 gen_tps better on average -> within seed's spread!
        // Must keep seed and report "seed is already optimal".
        struct NoisyMeasurer {
            seed: CandidateConfig,
            seed_call: usize,
            challenger_call: usize,
        }
        impl Measurer for NoisyMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                let gen = if cfg == &self.seed {
                    let seq = [25.0, 27.0, 23.0];
                    let g = seq[self.seed_call % seq.len()];
                    self.seed_call += 1;
                    g
                } else if cfg.n_cpu_moe == Some(35) && cfg.moe_cache_mib == Some(2048) {
                    let seq = [25.4, 25.6, 25.2];
                    let g = seq[self.challenger_call % seq.len()];
                    self.challenger_call += 1;
                    g
                } else {
                    20.0
                };
                Ok(Metrics {
                    cold_pp_tps: 268.0,
                    gen_tps: gen,
                    agent_append_ms: Some(1180.0),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(900),
                    elapsed_secs: 0.05,
                })
            }
        }

        let seed = CandidateConfig::from_seed_args(
            "--n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on --spec-type ngram-mod -ub 2048 -b 4096",
            16384,
            true,
        )
        .unwrap();
        let mut measurer = NoisyMeasurer {
            seed: seed.clone(),
            seed_call: 0,
            challenger_call: 0,
        };
        let opts = SearchOptions {
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed.clone()),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &fake_moe_model_13gb(), &fake_hw_8gb(), &opts);
        let winner = outcome.winner().expect("winner");
        let ver = outcome.verification.as_ref().expect("verification");

        assert_eq!(ver.seed_scores.len(), 3);
        assert_eq!(ver.challenger_scores.len(), 3);
        // Challenger median is slightly higher than seed median, but delta <= noise_threshold
        assert!(ver.challenger_median.unwrap() > ver.seed_median);
        assert!(ver.challenger_median.unwrap() - ver.seed_median <= ver.noise_threshold);
        assert!(ver.seed_is_optimal);
        assert!(ver.verdict.contains("seed is already optimal"));
        assert_eq!(winner.config, seed);
    }

    #[test]
    fn clear_gain_above_noise_spread_is_declared_winner() {
        struct ClearGainMeasurer {
            seed: CandidateConfig,
            seed_call: usize,
        }
        impl Measurer for ClearGainMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                let (pp, gen, append) = if cfg == &self.seed {
                    let seq = [25.0, 25.2, 24.8]; // tiny spread
                    let g = seq[self.seed_call % seq.len()];
                    self.seed_call += 1;
                    (268.0, g, 1180.0)
                } else if cfg.moe_cache_mib == Some(2560) && cfg.n_cpu_moe == Some(35) {
                    (280.0, 29.0, 1000.0) // clear real gain well above spread
                } else {
                    (240.0, 22.0, 1300.0)
                };
                Ok(Metrics {
                    cold_pp_tps: pp,
                    gen_tps: gen,
                    agent_append_ms: Some(append),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(800),
                    elapsed_secs: 0.05,
                })
            }
        }

        let seed = CandidateConfig::from_seed_args(
            "--n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on --spec-type ngram-mod -ub 2048 -b 4096",
            16384,
            true,
        )
        .unwrap();
        let mut measurer = ClearGainMeasurer {
            seed: seed.clone(),
            seed_call: 0,
        };
        let opts = SearchOptions {
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &fake_moe_model_13gb(), &fake_hw_8gb(), &opts);
        let winner = outcome.winner().expect("winner");
        let ver = outcome.verification.as_ref().expect("verification");

        assert!(!ver.seed_is_optimal);
        assert_eq!(winner.config.moe_cache_mib, Some(2560));
        assert_eq!(winner.config.n_cpu_moe, Some(35));
        assert!(ver.challenger_median.unwrap() > ver.seed_median + ver.noise_threshold);
    }

    #[test]
    fn win_rule_accepts_either_median_vs_spread_or_non_overlapping_ranges() {
        // Case 1 (non-overlapping ranges win despite upward outlier widening challenger spread):
        // Seed:       [54.55, 54.56, 54.65] -> median 54.56, max 54.65, spread 0.10
        // Challenger: [56.35, 55.52, 55.20] -> median 55.52, min 55.20, spread 1.15
        // delta = +0.96 <= max_spread (1.15), BUT min(55.20) > max(54.65) -> WIN
        assert!(challenger_beats_seed(
            &[54.55, 54.56, 54.65],
            &[56.35, 55.52, 55.20]
        ));

        // Case 2 (median-vs-spread win):
        // Seed:       [54.0, 54.5, 53.5] -> median 54.0, spread 1.0
        // Challenger: [56.0, 56.5, 57.0] -> median 56.5, spread 1.0 -> delta +2.5 > 1.0 -> WIN
        assert!(challenger_beats_seed(
            &[54.0, 54.5, 53.5],
            &[56.0, 56.5, 57.0]
        ));

        // Case 3 (overlapping noise — neither rule holds):
        // Seed:       [53.0, 54.0, 55.0] -> median 54.0, max 55.0, spread 2.0
        // Challenger: [54.8, 55.0, 55.2] -> median 55.0, min 54.8, spread 0.4
        // delta +1.0 <= 2.0 AND min(54.8) <= max(55.0) -> NOT a win
        assert!(!challenger_beats_seed(
            &[53.0, 54.0, 55.0],
            &[54.8, 55.0, 55.2]
        ));
    }

    #[test]
    fn non_overlapping_challenger_wins_in_seeded_search_despite_upward_outlier() {
        struct NonOverlappingOutlierMeasurer {
            seed: CandidateConfig,
            seed_call: usize,
            chall_call: usize,
        }
        impl Measurer for NonOverlappingOutlierMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                let (pp, gen, append) = if cfg == &self.seed {
                    let seq = [25.4, 25.4, 25.5];
                    let g = seq[self.seed_call % seq.len()];
                    self.seed_call += 1;
                    (268.0, g, 1157.0)
                } else if cfg.n_cpu_moe == Some(33)
                    && cfg.moe_cache_mib == Some(2048)
                    && cfg.ubatch_size == 2048
                    && cfg.cache_type_k == KvCacheType::F16
                    && cfg.spec_type == SpecType::NgramMod
                    && cfg.op_offload_min_batch.is_none()
                {
                    // Upward outlier on run 1 (27.4), then 26.4 and 25.9:
                    // Every run beats seed's best (25.5), even though spread is wide!
                    let seq = [27.4, 26.4, 25.9];
                    let g = seq[self.chall_call % seq.len()];
                    self.chall_call += 1;
                    (269.0, g, 1155.0)
                } else {
                    (240.0, 22.0, 1300.0)
                };
                Ok(Metrics {
                    cold_pp_tps: pp,
                    gen_tps: gen,
                    agent_append_ms: Some(append),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(890),
                    elapsed_secs: 0.05,
                })
            }
        }

        let seed = CandidateConfig::from_seed_args(
            "--n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on --spec-type ngram-mod -ub 2048 -b 4096",
            16384,
            true,
        )
        .unwrap();
        let mut measurer = NonOverlappingOutlierMeasurer {
            seed: seed.clone(),
            seed_call: 0,
            chall_call: 0,
        };
        let opts = SearchOptions {
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 0,
            total_model_bytes: 0,
            check_live_ram: false,
            fake_available_ram_mib: None,
        };

        let outcome = run_search(&mut measurer, &fake_moe_model_13gb(), &fake_hw_8gb(), &opts);
        let winner = outcome.winner().expect("winner");
        let ver = outcome.verification.as_ref().expect("verification");

        assert!(!ver.seed_is_optimal);
        assert_eq!(winner.config.n_cpu_moe, Some(33));
        assert_eq!(winner.config.moe_cache_mib, Some(2048));
        assert!(ver.verdict.contains("non-overlapping ranges"));
    }

    #[test]
    fn low_ram_skips_candidates_without_spawning_measurer() {
        struct PanicMeasurer;
        impl Measurer for PanicMeasurer {
            fn measure(&mut self, _cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                panic!("measurer must never be called when RAM is insufficient");
            }
        }

        let seed = CandidateConfig::from_seed_args(
            "--n-cpu-moe 36 --moe-cache-mib 2560 --load-mode none -fa on --spec-type ngram-mod -b 4096 -ub 2048",
            32768,
            true,
        )
        .unwrap();
        let model = fake_moe_model_13gb();
        // Required RAM for 35B MoE at ncmoe=36, ctx=32768, margin=4096:
        // - LoadMode::None -> 15098 MiB
        // - LoadMode::Mmap -> min(9978, 8192) + 1024 + 4096 = 13312 MiB
        // Give fake_available_ram_mib = 12000 MiB (above 4096 margin, below 13312 mmap requirement).
        let opts = SearchOptions {
            ctx_size: 32768,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 4096,
            total_model_bytes: model.file_size_bytes,
            check_live_ram: false,
            fake_available_ram_mib: Some(12_000),
        };

        let mut measurer = PanicMeasurer;
        let outcome = run_search(&mut measurer, &model, &fake_hw_8gb(), &opts);
        assert!(outcome.winner().is_none());
        assert_eq!(outcome.trials.len(), 1);
        assert!(matches!(
            &outcome.trials[0].failure,
            Some(f) if f.kind == FailureKind::InsufficientRam
        ));
    }

    #[test]
    fn available_ram_below_margin_stops_search_immediately() {
        struct PanicMeasurer;
        impl Measurer for PanicMeasurer {
            fn measure(&mut self, _cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                panic!("measurer must never be called when available RAM < margin");
            }
        }

        let seed =
            CandidateConfig::from_seed_args("--n-cpu-moe 36 --moe-cache-mib 2560", 32768, true)
                .unwrap();
        let model = fake_moe_model_13gb();
        let opts = SearchOptions {
            ctx_size: 32768,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: Some(seed),
            finalist_repeats: 3,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 4096,
            total_model_bytes: model.file_size_bytes,
            check_live_ram: false,
            fake_available_ram_mib: Some(2_500),
        };

        let mut measurer = PanicMeasurer;
        let outcome = run_search(&mut measurer, &model, &fake_hw_8gb(), &opts);
        assert!(outcome.winner().is_none());
        assert!(outcome.trials.is_empty());
        assert!(outcome
            .stop_reason
            .as_deref()
            .unwrap_or("")
            .contains("available RAM fell below margin"));
    }

    #[test]
    fn large_62gb_model_forces_mmap_and_never_tries_load_mode_none() {
        struct AssertMmapMeasurer {
            calls: usize,
        }
        impl Measurer for AssertMmapMeasurer {
            fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
                assert_eq!(
                    cfg.load_mode,
                    LoadMode::Mmap,
                    "62 GB model on 32 GB RAM must NEVER use --load-mode none"
                );
                self.calls += 1;
                Ok(Metrics {
                    cold_pp_tps: 120.0,
                    gen_tps: 10.5,
                    agent_append_ms: Some(1500.0),
                    agent_append_tokens: Some(64),
                    agent_cached_tokens: Some(8000),
                    free_vram_mib_loaded: Some(1200),
                    elapsed_secs: 0.05,
                })
            }
        }

        let model_62gb = GgufInfo {
            version: 3,
            tensor_count: 600,
            metadata_kv_count: 25,
            file_size_bytes: 62 * 1024 * 1024 * 1024, // 62 GiB (3-part total)
            file_hash: "feedface12345678".into(),
            architecture: "qwen35moe".into(),
            name: Some("Synthetic-62GB-MoE".into()),
            size_label: Some("397B-A17B".into()),
            parameter_count: None,
            file_type: Some(18),
            block_count: 60,
            context_length: Some(32768),
            embedding_length: Some(4096),
            expert_count: 256,
            expert_used_count: 8,
            is_moe: true,
            nextn_predict_layers: 0,
        };
        let hw = fake_hw_8gb(); // 32768 MiB RAM, 8176 MiB VRAM
        let opts = SearchOptions {
            ctx_size: 32768,
            score_mode: ScoreMode::Agent,
            budget: Duration::from_secs(60),
            vram_margin_mib: 600,
            verbose: false,
            seed: None,
            finalist_repeats: 1,
            deadline: None,
            require_idle_mins: None,
            busy_file: None,
            check_competing_procs: false,
            min_free_ram_mib: 4096,
            total_model_bytes: model_62gb.file_size_bytes,
            check_live_ram: false,
            fake_available_ram_mib: Some(22_000), // 22 GB free >= 13312 MiB mmap need
        };

        let mut measurer = AssertMmapMeasurer { calls: 0 };
        let outcome = run_search(&mut measurer, &model_62gb, &hw, &opts);
        assert!(
            measurer.calls > 0,
            "62 GB model should be attempted, not skipped"
        );
        let winner = outcome.winner().expect("should produce a winner");
        assert_eq!(winner.config.load_mode, LoadMode::Mmap);
        assert_eq!(winner.config.ubatch_size, 512);
    }

    #[test]
    fn mtp_metadata_enables_draft_mtp_candidates_and_big_model_start_shape() {
        let mut model = fake_moe_model_13gb();
        assert_eq!(
            candidate_spec_types(&model),
            vec![SpecType::None, SpecType::NgramMod]
        );

        model.nextn_predict_layers = 1;
        assert!(model.has_mtp_head());
        assert_eq!(
            candidate_spec_types(&model),
            vec![
                SpecType::None,
                SpecType::NgramMod,
                SpecType::DraftMtp,
                SpecType::DraftMtpNgramMod,
            ]
        );

        // Big mmap model with MTP head starts with Ruvo's shape: -ub 512, mmap, draft-mtp,ngram-mod, ncmoe < layers
        let init = build_initial_candidate(&model, 6778, 32768, true);
        assert_eq!(init.load_mode, LoadMode::Mmap);
        assert_eq!(init.ubatch_size, 512);
        assert_eq!(init.batch_size, 2048);
        assert_eq!(init.spec_type, SpecType::DraftMtpNgramMod);
        assert_eq!(init.moe_cache_mib, Some(2048));
        assert_eq!(init.n_cpu_moe, Some(38)); // 40 - 2
    }

    #[test]
    fn vram_prefit_skips_obviously_oversized_configs() {
        let mut cfg = CandidateConfig::from_seed_args(
            "--n-cpu-moe 48 --moe-cache-mib 8192 --load-mode mmap -fa on -b 2048 -ub 512",
            32768,
            true,
        )
        .unwrap();
        // 8192 MiB cache > 6778 MiB usable VRAM -> skipped without spawning
        assert!(will_candidate_fit_vram(48, 700.0, &cfg, 6778).is_err());

        // 2048 MiB cache with ncmoe=46 (2 GPU layers * 350 MiB + 2048 = 2748 <= 6778*1.15) -> allowed
        cfg.n_cpu_moe = Some(46);
        cfg.moe_cache_mib = Some(2048);
        assert!(will_candidate_fit_vram(48, 700.0, &cfg, 6778).is_ok());

        // ncmoe=10 (38 GPU layers * 350 MiB = 13300 + 2048 = 15348 > 7794) -> skipped
        cfg.n_cpu_moe = Some(10);
        assert!(will_candidate_fit_vram(48, 700.0, &cfg, 6778).is_err());
    }
}
