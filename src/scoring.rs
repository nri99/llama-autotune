use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ScoreMode {
    /// Agentic loops: balanced generation speed, fast ~64-token append to cached ~8K context, and cold PP.
    Agent,
    /// Interactive chat: prioritizes token generation speed.
    Chat,
    /// Bulk ingestion / summarization: prioritizes cold prompt-processing throughput.
    Bulk,
}

impl ScoreMode {
    /// Returns `(w_gen, w_append, w_pp)` summing to 1.0.
    pub fn weights(self) -> (f64, f64, f64) {
        match self {
            ScoreMode::Agent => (0.45, 0.35, 0.20),
            ScoreMode::Chat => (0.65, 0.20, 0.15),
            ScoreMode::Bulk => (0.25, 0.10, 0.65),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ScoreMode::Agent => "agent",
            ScoreMode::Chat => "chat",
            ScoreMode::Bulk => "bulk",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Metrics {
    /// Cold prompt-processing throughput (tokens / second).
    pub cold_pp_tps: f64,
    /// Token generation throughput (tokens / second).
    pub gen_tps: f64,
    /// Milliseconds to append a short (~64 token) turn to a cached ~8K context.
    /// `None` when measured with a backend that does not support cached append (e.g. llama-bench).
    pub agent_append_ms: Option<f64>,
    /// Number of new prompt tokens in the agent append turn (typically ~64).
    pub agent_append_tokens: Option<u32>,
    /// Number of cached prompt tokens reused in the agent append turn.
    pub agent_cached_tokens: Option<u32>,
    /// Observed free VRAM (MiB) while the model was loaded, if reported.
    pub free_vram_mib_loaded: Option<u64>,
    /// Total wall-clock seconds spent measuring this candidate.
    pub elapsed_secs: f64,
}

impl Metrics {
    /// Effective token-processing rate for the cached agent append turn (tokens/sec).
    pub fn append_tps(&self) -> Option<f64> {
        let ms = self.agent_append_ms?;
        if ms <= 0.0 {
            return None;
        }
        let tokens = self.agent_append_tokens.unwrap_or(64).max(1) as f64;
        Some(tokens / (ms / 1000.0))
    }
}

/// Compute a scale-invariant weighted geometric mean score for a candidate's metrics.
/// Higher is always better.
pub fn compute_score(metrics: &Metrics, mode: ScoreMode) -> f64 {
    let gen = metrics.gen_tps.max(0.0);
    let pp = metrics.cold_pp_tps.max(0.0);
    if gen <= 0.0 || pp <= 0.0 {
        return 0.0;
    }

    let (w_gen, w_app, w_pp) = mode.weights();
    if let Some(app_tps) = metrics.append_tps().filter(|&v| v > 0.0) {
        gen.powf(w_gen) * app_tps.powf(w_app) * pp.powf(w_pp)
    } else {
        // Re-normalize gen and pp weights when cached append is unavailable.
        let total = w_gen + w_pp;
        gen.powf(w_gen / total) * pp.powf(w_pp / total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn agent_score_matches_hand_calculation() {
        // gen = 16.0, pp = 256.0, append = 64 tokens in 500 ms -> append_tps = 128.0
        // Using powers of 2 so exact hand calculation is trivial:
        // gen = 2^4, app = 2^7, pp = 2^8
        // agent weights: (0.45, 0.35, 0.20)
        // exponent = 4*0.45 + 7*0.35 + 8*0.20 = 1.80 + 2.45 + 1.60 = 5.85
        // expected = 2^5.85 = 57.6800...
        let m = Metrics {
            cold_pp_tps: 256.0,
            gen_tps: 16.0,
            agent_append_ms: Some(500.0),
            agent_append_tokens: Some(64),
            agent_cached_tokens: Some(8000),
            free_vram_mib_loaded: Some(1500),
            elapsed_secs: 30.0,
        };
        let expected = 2.0_f64.powf(5.85);
        let actual = compute_score(&m, ScoreMode::Agent);
        assert!(
            approx_eq(actual, expected, 1e-9),
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn chat_and_bulk_modes_rank_tradeoffs_correctly() {
        let fast_gen = Metrics {
            cold_pp_tps: 200.0,
            gen_tps: 30.0,
            agent_append_ms: Some(400.0),
            agent_append_tokens: Some(64),
            agent_cached_tokens: Some(8000),
            free_vram_mib_loaded: None,
            elapsed_secs: 20.0,
        };
        let fast_pp = Metrics {
            cold_pp_tps: 600.0,
            gen_tps: 18.0,
            agent_append_ms: Some(400.0),
            agent_append_tokens: Some(64),
            agent_cached_tokens: Some(8000),
            free_vram_mib_loaded: None,
            elapsed_secs: 20.0,
        };

        // Chat prefers fast generation
        assert!(
            compute_score(&fast_gen, ScoreMode::Chat) > compute_score(&fast_pp, ScoreMode::Chat)
        );
        // Bulk prefers fast prompt processing
        assert!(
            compute_score(&fast_pp, ScoreMode::Bulk) > compute_score(&fast_gen, ScoreMode::Bulk)
        );
    }

    #[test]
    fn fallback_without_agent_append_renormalizes_weights() {
        // gen = 16 (2^4), pp = 256 (2^8), no append.
        // Bulk weights: w_gen = 0.25, w_pp = 0.65 -> total = 0.90
        // exponent = 4*(0.25/0.90) + 8*(0.65/0.90) = (1.0 + 5.2) / 0.9 = 6.2 / 0.9
        let m = Metrics {
            cold_pp_tps: 256.0,
            gen_tps: 16.0,
            agent_append_ms: None,
            agent_append_tokens: None,
            agent_cached_tokens: None,
            free_vram_mib_loaded: None,
            elapsed_secs: 10.0,
        };
        let expected = 2.0_f64.powf(6.2 / 0.9);
        let actual = compute_score(&m, ScoreMode::Bulk);
        assert!(approx_eq(actual, expected, 1e-9));
    }

    #[test]
    fn zero_metrics_score_zero() {
        let m = Metrics {
            cold_pp_tps: 0.0,
            gen_tps: 20.0,
            agent_append_ms: Some(300.0),
            agent_append_tokens: Some(64),
            agent_cached_tokens: Some(8000),
            free_vram_mib_loaded: None,
            elapsed_secs: 5.0,
        };
        assert_eq!(compute_score(&m, ScoreMode::Agent), 0.0);
    }
}
