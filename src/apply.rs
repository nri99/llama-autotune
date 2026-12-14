use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::profile::{list_profiles, SavedProfile};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct AppliedModelEntry {
    pub model_stem: String,
    pub cpu_moe: u32,
    pub cache_mib: u32,
    pub profile_id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApplyReport {
    pub settings_path: PathBuf,
    pub backup_path: PathBuf,
    pub ctx_size: u32,
    pub applied: Vec<AppliedModelEntry>,
}

/// Apply saved MoE tuning profiles for `ctx_size` into a Ruvo `settings.json` file.
///
/// - Writes a timestamped `.bak` copy of the original settings file before modifying it.
/// - Preserves all unrelated top-level keys and any existing `moeTuning` entries for other models.
/// - Updates `moeTuning["<model file stem>"] = { "cpuMoe": N, "cacheMib": M }`.
pub fn apply_to_ruvo_settings(
    settings_path: &Path,
    profile_dir: &Path,
    ctx_size: u32,
) -> io::Result<ApplyReport> {
    let profiles = list_profiles(profile_dir)?;
    let selected = select_moe_entries_for_ctx(&profiles, ctx_size);

    let original_bytes = fs::read(settings_path)?;
    let mut root: Value = serde_json::from_slice(&original_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let root_obj = root.as_object_mut().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "settings.json root must be a JSON object",
        )
    })?;

    // Write timestamped .bak before modifying settings.json
    let backup_path = build_backup_path(settings_path, current_utc_timestamp());
    fs::write(&backup_path, &original_bytes)?;

    let moe_tuning = root_obj
        .entry("moeTuning".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !moe_tuning.is_object() {
        *moe_tuning = Value::Object(Map::new());
    }
    let moe_obj = moe_tuning.as_object_mut().expect("object ensured above");

    for entry in &selected {
        let mut val = Map::new();
        val.insert("cpuMoe".into(), Value::from(entry.cpu_moe));
        val.insert("cacheMib".into(), Value::from(entry.cache_mib));
        moe_obj.insert(entry.model_stem.clone(), Value::Object(val));
    }

    let formatted = serde_json::to_string_pretty(&root)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(settings_path, formatted)?;

    Ok(ApplyReport {
        settings_path: settings_path.to_path_buf(),
        backup_path,
        ctx_size,
        applied: selected,
    })
}

fn select_moe_entries_for_ctx(
    profiles: &[(PathBuf, SavedProfile)],
    ctx_size: u32,
) -> Vec<AppliedModelEntry> {
    // If multiple profiles share a model_stem for the same ctx, keep the highest-scoring one.
    let mut by_stem: BTreeMap<String, (f64, AppliedModelEntry)> = BTreeMap::new();
    for (_, p) in profiles {
        let effective_ctx = if p.ctx_size > 0 {
            p.ctx_size
        } else {
            p.winner.ctx_size
        };
        if effective_ctx != ctx_size {
            continue;
        }
        let Some(cpu_moe) = p.winner.n_cpu_moe else {
            continue;
        };
        let cache_mib = p.winner.moe_cache_mib.unwrap_or(0);
        let stem = p
            .model_file_stem
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&p.model_name)
            .to_string();

        let replace = by_stem
            .get(&stem)
            .map(|(old_score, _)| p.score > *old_score)
            .unwrap_or(true);
        if replace {
            by_stem.insert(
                stem.clone(),
                (
                    p.score,
                    AppliedModelEntry {
                        model_stem: stem,
                        cpu_moe,
                        cache_mib,
                        profile_id: p.profile_id.clone(),
                    },
                ),
            );
        }
    }
    by_stem.into_values().map(|(_, e)| e).collect()
}

fn build_backup_path(settings_path: &Path, timestamp: String) -> PathBuf {
    let fname = settings_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("settings.json");
    settings_path.with_file_name(format!("{fname}.{timestamp}.bak"))
}

/// Format current UTC wall-clock time as `YYYYMMDD-HHMMSS` using Howard Hinnant's civil-from-days
/// algorithm (no extra datetime crate needed).
fn current_utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc_timestamp(secs)
}

fn format_utc_timestamp(epoch_secs: u64) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Civil date from days since 1970-01-01
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}{m:02}{d:02}-{hour:02}{min:02}{sec:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CandidateConfig, FlashAttn, KvCacheType, LoadMode};
    use crate::hardware::HardwareInfo;
    use crate::profile::save_profile;
    use crate::scoring::{Metrics, ScoreMode};

    fn make_profile(stem: &str, ctx: u32, ncmoe: u32, cache: u32, score: f64) -> SavedProfile {
        let cfg = CandidateConfig {
            ctx_size: ctx,
            n_cpu_moe: Some(ncmoe),
            moe_cache_mib: Some(cache),
            n_gpu_layers: None,
            batch_size: 4096,
            ubatch_size: 2048,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            spec_type: crate::config::SpecType::NgramMod,
            load_mode: LoadMode::None,
            op_offload_min_batch: None,
        };
        SavedProfile {
            profile_id: format!("{stem}--gpu--c{ctx}"),
            model_name: stem.to_string(),
            model_file_stem: Some(stem.to_string()),
            model_file_hash: "0123456789abcdef".into(),
            model_architecture: "qwen35moe".into(),
            is_moe: true,
            gpu_name: "Test GPU".into(),
            ctx_size: ctx,
            score_mode: ScoreMode::Agent,
            score,
            server_flags: cfg.to_server_flags(),
            env_vars: cfg.env_vars(),
            command: "llama-server ...".into(),
            winner: cfg,
            metrics: Metrics {
                cold_pp_tps: 265.0,
                gen_tps: 25.0,
                agent_append_ms: Some(1170.0),
                agent_append_tokens: Some(64),
                agent_cached_tokens: Some(8000),
                free_vram_mib_loaded: Some(900),
                elapsed_secs: 60.0,
            },
            hardware: HardwareInfo {
                gpus: vec![],
                total_ram_mib: 32768,
                available_ram_mib: 24000,
                cpu_logical_cores: 16,
                cpu_physical_cores: 8,
            },
        }
    }

    #[test]
    fn merges_moe_tuning_preserving_other_keys_and_writing_backup() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let prof_dir = tmp.path().join("profiles");
        let settings_path = tmp.path().join("settings.json");

        // Save one 16K profile (should be ignored when applying 32768) and one 32K profile
        save_profile(
            &prof_dir,
            &make_profile("Example-MoE-IQ3_S", 16384, 33, 2048, 55.5),
        )
        .expect("save 16k");
        save_profile(
            &prof_dir,
            &make_profile("Example-MoE-IQ3_S", 32768, 36, 2560, 53.5),
        )
        .expect("save 32k");

        let original_json = r#"{
  "theme": "dark",
  "port": 9000,
  "moeTuning": {
    "Other-Model": { "cpuMoe": 20, "cacheMib": 1024 }
  }
}"#;
        fs::write(&settings_path, original_json).expect("write settings");

        let report = apply_to_ruvo_settings(&settings_path, &prof_dir, 32768).expect("apply");
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].model_stem, "Example-MoE-IQ3_S");
        assert_eq!(report.applied[0].cpu_moe, 36);
        assert_eq!(report.applied[0].cache_mib, 2560);

        // Verify timestamped .bak exists and matches original bytes exactly
        assert!(report.backup_path.exists());
        assert!(report
            .backup_path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .ends_with(".bak"));
        assert_eq!(
            fs::read_to_string(&report.backup_path).unwrap(),
            original_json
        );

        // Verify merged settings.json preserves all other keys and other moeTuning entries
        let merged: Value =
            serde_json::from_str(&fs::read_to_string(&settings_path).unwrap()).unwrap();
        assert_eq!(merged["theme"], "dark");
        assert_eq!(merged["port"], 9000);
        assert_eq!(merged["moeTuning"]["Other-Model"]["cpuMoe"], 20);
        assert_eq!(merged["moeTuning"]["Other-Model"]["cacheMib"], 1024);
        assert_eq!(merged["moeTuning"]["Example-MoE-IQ3_S"]["cpuMoe"], 36);
        assert_eq!(merged["moeTuning"]["Example-MoE-IQ3_S"]["cacheMib"], 2560);
    }

    #[test]
    fn formats_known_utc_epoch_timestamp() {
        // 2026-01-01 00:00:00 UTC = 1767225600
        assert_eq!(format_utc_timestamp(1_767_225_600), "20260101-000000");
    }
}
