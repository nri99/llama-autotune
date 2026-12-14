use std::collections::HashSet;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::config::{CandidateConfig, FlashAttn, KvCacheType, LoadMode};
use crate::gguf::GgufInfo;
use crate::hardware::HardwareInfo;
use crate::scoring::{compute_score, Metrics, ScoreMode};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    OutOfMemory,
    VramMarginExceeded,
    VramSpill,
    ProcessCrashed,
    Timeout,
    HttpError,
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
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub ctx_size: u32,
    pub score_mode: ScoreMode,
    pub budget: Duration,
    pub vram_margin_mib: u64,
    pub verbose: bool,
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub trials: Vec<TrialResult>,
    pub winner_index: Option<usize>,
    pub elapsed_secs: f64,
    pub budget_exhausted: bool,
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

    let mut runner = SearchState {
        measurer,
        opts,
        start,
        seen: HashSet::new(),
        trials: Vec::new(),
        best_idx: None,
        best_score: -1.0,
        budget_exhausted: false,
    };

    // Base configuration sized from VRAM math so it fits cleanly without spilling.
    let mut base = CandidateConfig {
        ctx_size: opts.ctx_size,
        n_cpu_moe: if model.is_moe {
            Some(estimate_initial_n_cpu_moe(
                model,
                usable_vram,
                opts.ctx_size,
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
        spec_ngram_mod: false,
        load_mode: LoadMode::None,
        op_offload_min_batch: None,
    };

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

    // Stage 3: Speculative decoding (--spec-type ngram-mod) — high impact on agent/chat
    if !runner.out_of_budget() {
        if let Some(mut c) = runner.best_config() {
            c.spec_ngram_mod = !c.spec_ngram_mod;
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
        if !runner.out_of_budget() {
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
    if !runner.out_of_budget() {
        if let Some(final_best) = runner.best_config() {
            let mut recheck_spec = final_best;
            recheck_spec.spec_ngram_mod = !recheck_spec.spec_ngram_mod;
            runner.try_candidate("recheck-spec", recheck_spec, false);
        }
    }

    runner.finish()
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
    budget_exhausted: bool,
}

impl<'a, M: Measurer> SearchState<'a, M> {
    fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    fn out_of_budget(&mut self) -> bool {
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

    fn best_metrics(&self) -> Option<&Metrics> {
        self.best_idx.and_then(|i| self.trials[i].metrics.as_ref())
    }

    /// Measure `config` if it hasn't been tried yet.
    /// When `check_perf_spill` is true, a sharp gen/PP cliff vs the current best is treated
    /// as a silent VRAM spill (`FailureKind::VramSpill`) and rejected.
    fn try_candidate(
        &mut self,
        stage: &str,
        config: CandidateConfig,
        check_perf_spill: bool,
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
        if self.out_of_budget() && !self.trials.is_empty() {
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

        match self.measurer.measure(&config) {
            Ok(metrics) => {
                if check_perf_spill {
                    if let Some(ref_metrics) = self.best_metrics() {
                        if is_perf_cliff_spill(&metrics, ref_metrics) {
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
            file_type: Some(12),
            block_count: 40,
            context_length: Some(32768),
            embedding_length: Some(2048),
            expert_count: 256,
            expert_used_count: 8,
            is_moe: true,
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
            if cfg.spec_ngram_mod {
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
        assert!(winner.config.spec_ngram_mod);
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
            file_type: Some(12),
            block_count: 32,
            context_length: Some(8192),
            embedding_length: Some(5120),
            expert_count: 0,
            expert_used_count: 0,
            is_moe: false,
        };
        let hw = fake_hw_8gb();
        let mut measurer = DenseMeasurer { max_ngl: 24 };
        let opts = SearchOptions {
            ctx_size: 8192,
            score_mode: ScoreMode::Chat,
            budget: Duration::from_secs(60),
            vram_margin_mib: 1024,
            verbose: false,
        };

        let outcome = run_search(&mut measurer, &dense_model, &hw, &opts);
        let winner = outcome.winner().expect("dense winner");
        assert!(winner.config.n_gpu_layers.unwrap() <= 24);
        assert!(winner.config.n_cpu_moe.is_none());
    }
}
