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

/// Estimate usable VRAM (MiB) after reserving the safety margin.
pub fn usable_vram_mib(hw: &HardwareInfo, vram_margin_mib: u64) -> u64 {
    hw.primary_gpu()
        .map(|g| g.free_vram_mib.saturating_sub(vram_margin_mib))
        .unwrap_or(0)
}

/// Estimate a sensible initial `--n-cpu-moe` value from model size, layer count, and usable VRAM.
pub fn estimate_initial_n_cpu_moe(model: &GgufInfo, usable_vram: u64) -> u32 {
    let layers = model.block_count.max(1);
    let size_mib = model.file_size_mib().max(1);
    if usable_vram == 0 {
        return layers;
    }
    // Leave ~30% of usable VRAM for non-expert layers, KV cache, compute buffers, and moe-cache.
    let expert_budget = (usable_vram as f64) * 0.70;
    if (size_mib as f64) <= expert_budget {
        return 0;
    }
    let frac_cpu = (1.0 - expert_budget / (size_mib as f64)).clamp(0.0, 1.0);
    let est = (frac_cpu * (layers as f64)).ceil() as u32;
    est.min(layers)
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

    // Base configuration
    let mut base = CandidateConfig {
        ctx_size: opts.ctx_size,
        n_cpu_moe: if model.is_moe {
            Some(estimate_initial_n_cpu_moe(model, usable_vram))
        } else {
            None
        },
        moe_cache_mib: if model.is_moe {
            let initial_cache = default_moe_cache_mib(usable_vram);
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

    // Stage 1: Find a valid working baseline and tune GPU/CPU offload
    if model.is_moe {
        let layers = model.block_count.max(1);
        let init_n = base.n_cpu_moe.unwrap_or(layers);
        let mut working_n: Option<u32> = None;

        // First try initial estimate; if it fails, step up toward `layers` (and try moe_cache=0).
        if runner.try_candidate("baseline", base.clone()) {
            working_n = Some(init_n);
        } else {
            // Try with moe_cache_mib = 0 at init_n, then step n_cpu_moe up.
            let mut probe = base.clone();
            probe.moe_cache_mib = Some(0);
            if probe != base && runner.try_candidate("baseline-fallback", probe.clone()) {
                working_n = Some(init_n);
            } else {
                let step = (layers / 8).max(2);
                let mut n = (init_n + step).min(layers);
                loop {
                    if runner.out_of_budget() {
                        break;
                    }
                    probe.n_cpu_moe = Some(n);
                    if runner.try_candidate("baseline-fallback", probe.clone()) {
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
            // Refine n_cpu_moe around working point (try pushing more layers to GPU, and slightly fewer)
            let mut cur = runner.best_config().unwrap_or(base.clone());
            let mut probe_n = wn;
            for delta in [-4i32, -2, 2, 4] {
                if runner.out_of_budget() {
                    break;
                }
                let cand_n = (probe_n as i32 + delta).clamp(0, layers as i32) as u32;
                let mut c = cur.clone();
                c.n_cpu_moe = Some(cand_n);
                runner.try_candidate("moe-offload", c);
                if let Some(best) = runner.best_config() {
                    cur = best;
                    if let Some(bn) = cur.n_cpu_moe {
                        probe_n = bn;
                    }
                }
            }

            // Stage 1b: Tune --moe-cache-mib (only meaningful when experts are in RAM)
            if cur.n_cpu_moe.unwrap_or(0) > 0 {
                let max_cache = ((usable_vram as f64) * 0.70) as u32;
                let cache_candidates: Vec<u32> = [0, 512, 1024, 2048, 3072, 4096]
                    .into_iter()
                    .filter(|&c| c == 0 || c <= max_cache.max(512))
                    .collect();

                for cache_mib in cache_candidates {
                    if runner.out_of_budget() {
                        break;
                    }
                    let mut c = runner.best_config().unwrap_or(cur.clone());
                    c.moe_cache_mib = Some(cache_mib);
                    let ok = runner.try_candidate("moe-cache", c.clone());
                    if !ok && cache_mib > 0 {
                        // If larger cache OOMed, try trading +2 CPU MoE layers for this cache size
                        if let Some(n) = c.n_cpu_moe {
                            if n + 2 <= layers && !runner.out_of_budget() {
                                let mut traded = c.clone();
                                traded.n_cpu_moe = Some(n + 2);
                                let traded_ok = runner.try_candidate("moe-cache-tradeoff", traded);
                                if !traded_ok {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Dense model: try full offload first, then step down -ngl if OOM
        let layers = model.block_count.max(1);
        if !runner.try_candidate("baseline", base.clone()) {
            let step = (layers / 6).max(4);
            let mut ngl = layers.saturating_sub(step);
            loop {
                if runner.out_of_budget() {
                    break;
                }
                base.n_gpu_layers = Some(ngl);
                if runner.try_candidate("dense-offload", base.clone()) || ngl == 0 {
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

    // Stage 2: Flash Attention & KV Cache Quantization
    if let Some(best) = runner.best_config() {
        if !runner.out_of_budget() {
            let mut q8 = best.clone();
            q8.flash_attn = FlashAttn::On;
            q8.cache_type_k = KvCacheType::Q8_0;
            q8.cache_type_v = KvCacheType::Q8_0;
            runner.try_candidate("kv-cache", q8);
        }
        if !runner.out_of_budget() {
            let mut fa_off = runner.best_config().unwrap_or(best);
            fa_off.flash_attn = FlashAttn::Off;
            fa_off.cache_type_k = KvCacheType::F16;
            fa_off.cache_type_v = KvCacheType::F16;
            runner.try_candidate("flash-attn", fa_off);
        }
    }

    // Stage 3: Batch sizes (-b, -ub)
    let batch_pairs = [(2048, 512), (2048, 1024), (4096, 1024), (4096, 2048)];
    for (b, ub) in batch_pairs {
        if runner.out_of_budget() {
            break;
        }
        if let Some(mut c) = runner.best_config() {
            c.batch_size = b;
            c.ubatch_size = ub;
            runner.try_candidate("batch-size", c);
        }
    }

    // Stage 4: Load mode (none vs mmap)
    if !runner.out_of_budget() {
        if let Some(mut c) = runner.best_config() {
            c.load_mode = match c.load_mode {
                LoadMode::None => LoadMode::Mmap,
                LoadMode::Mmap => LoadMode::None,
            };
            runner.try_candidate("load-mode", c);
        }
    }

    // Stage 5: Speculative decoding (--spec-type ngram-mod)
    if !runner.out_of_budget() {
        if let Some(mut c) = runner.best_config() {
            c.spec_ngram_mod = !c.spec_ngram_mod;
            runner.try_candidate("spec-decoding", c);
        }
    }

    // Stage 6: GGML_OP_OFFLOAD_MIN_BATCH when MoE experts are in RAM
    if model.is_moe {
        let experts_in_ram = runner.best_config().and_then(|c| c.n_cpu_moe).unwrap_or(0) > 0;
        if experts_in_ram {
            for min_batch in [32u32, 64, 128, 256] {
                if runner.out_of_budget() {
                    break;
                }
                if let Some(mut c) = runner.best_config() {
                    c.op_offload_min_batch = Some(min_batch);
                    runner.try_candidate("offload-min-batch", c);
                }
            }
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

    /// Measure `config` if it hasn't been tried yet. Returns `true` if measurement succeeded.
    fn try_candidate(&mut self, stage: &str, config: CandidateConfig) -> bool {
        if self.seen.contains(&config) {
            return self
                .trials
                .iter()
                .find(|t| t.config == config)
                .map(TrialResult::succeeded)
                .unwrap_or(false);
        }
        if self.out_of_budget() && !self.trials.is_empty() {
            return false;
        }
        self.seen.insert(config.clone());

        let trial_index = self.trials.len() + 1;
        if self.opts.verbose {
            eprintln!("[trial {trial_index} | {stage}] {}", config.short_summary());
        }

        match self.measurer.measure(&config) {
            Ok(metrics) => {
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
                true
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
                false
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

    struct FakeMoEMeasurer {
        /// Minimum n_cpu_moe that fits in VRAM when moe_cache_mib == 0.
        min_ncmoe_no_cache: u32,
        calls: usize,
    }

    impl Measurer for FakeMoEMeasurer {
        fn measure(&mut self, cfg: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
            self.calls += 1;
            let ncmoe = cfg.n_cpu_moe.unwrap_or(0);
            let cache = cfg.moe_cache_mib.unwrap_or(0);
            // Larger cache requires slightly more layers on CPU to fit in VRAM
            let required_ncmoe = self.min_ncmoe_no_cache + (cache / 1024);
            if ncmoe < required_ncmoe {
                return Err(MeasurementFailure {
                    kind: FailureKind::OutOfMemory,
                    message: "simulated OOM".into(),
                    elapsed_secs: 0.1,
                });
            }

            // Synthetic performance model where:
            // - lower ncmoe (while fitting) is faster
            // - moe_cache = 2048 gives a boost
            // - q8_0 KV cache gives a small boost
            // - b=4096, ub=2048 gives a PP boost
            // - spec_ngram_mod gives a gen boost
            // - GGML_OP_OFFLOAD_MIN_BATCH=64 gives a small boost
            let mut gen = 15.0 + (40.0 - ncmoe as f64) * 0.4;
            let mut pp = 240.0 + (40.0 - ncmoe as f64) * 3.0;
            let mut append_ms: f64 = 600.0;

            if cache == 2048 {
                gen += 3.0;
                append_ms -= 120.0;
            } else if cache == 1024 {
                gen += 1.5;
                append_ms -= 60.0;
            }
            if cfg.flash_attn == FlashAttn::On && cfg.cache_type_k == KvCacheType::Q8_0 {
                gen += 1.0;
                append_ms -= 40.0;
            }
            if cfg.batch_size == 4096 && cfg.ubatch_size == 2048 {
                pp += 80.0;
            }
            if cfg.spec_ngram_mod {
                gen += 2.5;
            }
            if cfg.op_offload_min_batch == Some(64) {
                pp += 40.0;
                append_ms -= 30.0;
            }

            Ok(Metrics {
                cold_pp_tps: pp,
                gen_tps: gen,
                agent_append_ms: Some(append_ms.max(50.0)),
                agent_append_tokens: Some(64),
                agent_cached_tokens: Some(8000),
                free_vram_mib_loaded: Some(1200),
                elapsed_secs: 0.1,
            })
        }
    }

    fn fake_moe_model() -> GgufInfo {
        GgufInfo {
            version: 3,
            tensor_count: 300,
            metadata_kv_count: 20,
            file_size_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB
            file_hash: "abcdef0123456789".into(),
            architecture: "qwen3moe".into(),
            name: Some("Synthetic-MoE-35B".into()),
            file_type: Some(12),
            block_count: 40,
            context_length: Some(32768),
            embedding_length: Some(2048),
            expert_count: 128,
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
                total_vram_mib: 8192,
                free_vram_mib: 7400,
            }],
            total_ram_mib: 32768,
            available_ram_mib: 24000,
            cpu_logical_cores: 16,
            cpu_physical_cores: 8,
        }
    }

    #[test]
    fn initial_n_cpu_moe_estimate_is_reasonable() {
        let model = fake_moe_model(); // 16384 MiB, 40 layers
                                      // usable_vram = 6376 MiB -> expert_budget = 4463.2 MiB
                                      // frac_cpu = 1 - 4463.2 / 16384 = 0.7276 -> ceil(29.1) = 30
        let est = estimate_initial_n_cpu_moe(&model, 6376);
        assert_eq!(est, 30);

        // If model fits easily on 24GB GPU:
        let est_big = estimate_initial_n_cpu_moe(&model, 24000);
        assert_eq!(est_big, 0);
    }

    #[test]
    fn search_recovers_from_oom_and_finds_optimal_moe_settings() {
        let model = fake_moe_model();
        let hw = fake_hw_8gb();
        let mut measurer = FakeMoEMeasurer {
            min_ncmoe_no_cache: 32, // forces initial ncmoe=30 to OOM and recover!
            calls: 0,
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

        // Verify OOM was handled gracefully as a failed trial (not fatal)
        assert!(outcome
            .trials
            .iter()
            .any(|t| matches!(&t.failure, Some(f) if f.kind == FailureKind::OutOfMemory)));

        // Verify the search discovered the boosted settings
        assert_eq!(winner.config.moe_cache_mib, Some(2048));
        assert_eq!(winner.config.cache_type_k, KvCacheType::Q8_0);
        assert_eq!(winner.config.batch_size, 4096);
        assert_eq!(winner.config.ubatch_size, 2048);
        assert!(winner.config.spec_ngram_mod);
        assert_eq!(winner.config.op_offload_min_batch, Some(64));
        // Must not be a huge full grid search
        assert!(measurer.calls < 30, "too many trials: {}", measurer.calls);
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
