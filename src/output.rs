use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;

use crate::config::CandidateConfig;
use crate::gguf::GgufInfo;
use crate::hardware::HardwareInfo;
use crate::profile::SavedProfile;
use crate::scoring::{Metrics, ScoreMode};
use crate::search::{FinalistVerification, SearchOutcome, TrialResult};

#[derive(Debug, Serialize)]
pub struct TuneJsonReport {
    pub model: GgufInfo,
    pub hardware: HardwareInfo,
    pub score_mode: ScoreMode,
    pub elapsed_secs: f64,
    pub budget_exhausted: bool,
    pub trials: Vec<TrialResult>,
    pub verification: Option<FinalistVerification>,
    pub winner: Option<WinnerJson>,
    pub saved_profile_path: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
pub struct WinnerJson {
    pub trial_index: usize,
    pub score: f64,
    pub config: CandidateConfig,
    pub server_flags: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub command: String,
    pub metrics: Metrics,
}

#[derive(Debug, Serialize)]
pub struct BenchJsonReport {
    pub model: GgufInfo,
    pub hardware: HardwareInfo,
    pub ctx_size: u32,
    pub score_mode: ScoreMode,
    pub score: f64,
    pub flags: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub metrics: Metrics,
}

pub fn format_trials_table(outcome: &SearchOutcome) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<4} {:<16} {:<44} {:>8} {:>7} {:>9} {:>7} {:<12}\n",
        "#", "Stage", "Settings", "PP t/s", "Gen t/s", "Append", "Score", "Status"
    ));
    out.push_str(&"-".repeat(114));
    out.push('\n');

    for (idx, t) in outcome.trials.iter().enumerate() {
        let is_winner = outcome.winner_index == Some(idx);
        let settings = truncate(&t.config.short_summary(), 44);
        let stage = truncate(&t.stage, 16);

        if let (Some(m), Some(score)) = (&t.metrics, t.score) {
            let append = m
                .agent_append_ms
                .map(|ms| format!("{ms:.0}ms"))
                .unwrap_or_else(|| "n/a".into());
            let status = if is_winner { "WINNER *" } else { "ok" };
            out.push_str(&format!(
                "{:<4} {:<16} {:<44} {:>8.1} {:>7.1} {:>9} {:>7.2} {:<12}\n",
                t.trial_index, stage, settings, m.cold_pp_tps, m.gen_tps, append, score, status
            ));
        } else if let Some(f) = &t.failure {
            let reason = format!("{:?}", f.kind);
            out.push_str(&format!(
                "{:<4} {:<16} {:<44} {:>8} {:>7} {:>9} {:>7} {:<12}\n",
                t.trial_index,
                stage,
                settings,
                "-",
                "-",
                "-",
                "-",
                truncate(&reason, 12)
            ));
        }
    }

    out
}

pub fn format_profiles_table(profiles: &[(PathBuf, SavedProfile)]) -> String {
    if profiles.is_empty() {
        return "No saved profiles found.\n".to_string();
    }
    let mut out = String::new();
    out.push_str(&format!(
        "{:<42} {:<22} {:>7} {:<6} {:>7} {:>8} {:>7}\n",
        "Profile ID", "GPU", "Ctx", "Mode", "Score", "PP t/s", "Gen t/s"
    ));
    out.push_str(&"-".repeat(106));
    out.push('\n');
    for (_, p) in profiles {
        let ctx = if p.ctx_size > 0 {
            p.ctx_size
        } else {
            p.winner.ctx_size
        };
        out.push_str(&format!(
            "{:<42} {:<22} {:>7} {:<6} {:>7.2} {:>8.1} {:>7.1}\n",
            truncate(&p.profile_id, 42),
            truncate(&p.gpu_name, 22),
            ctx,
            p.score_mode.as_str(),
            p.score,
            p.metrics.cold_pp_tps,
            p.metrics.gen_tps
        ));
    }
    out
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else if max_len > 1 {
        let mut t: String = s.chars().take(max_len - 1).collect();
        t.push('~');
        t
    } else {
        s.chars().take(max_len).collect()
    }
}
