use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::CandidateConfig;
use crate::gguf::GgufInfo;
use crate::hardware::HardwareInfo;
use crate::scoring::{Metrics, ScoreMode};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedProfile {
    pub profile_id: String,
    pub model_name: String,
    #[serde(default)]
    pub model_file_stem: Option<String>,
    pub model_file_hash: String,
    pub model_architecture: String,
    pub is_moe: bool,
    pub gpu_name: String,
    #[serde(default)]
    pub ctx_size: u32,
    pub score_mode: ScoreMode,
    pub score: f64,
    pub winner: CandidateConfig,
    pub server_flags: Vec<String>,
    pub env_vars: BTreeMap<String, String>,
    pub command: String,
    pub metrics: Metrics,
    pub hardware: HardwareInfo,
}

/// Build a stable, filesystem-safe profile identifier from model identity, primary GPU name,
/// and target context size (`-c`) so profiles are stored per context size.
pub fn build_profile_id(
    model: &GgufInfo,
    model_filename: &str,
    gpu_name: &str,
    ctx_size: u32,
) -> String {
    let model_slug = sanitize_slug(
        model
            .name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(model_filename),
    );
    let gpu_slug = sanitize_slug(gpu_name);
    let hash_prefix: String = model.file_hash.chars().take(8).collect();
    format!("{model_slug}-{hash_prefix}--{gpu_slug}--c{ctx_size}")
}

fn sanitize_slug(input: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else if trimmed.len() > 48 {
        trimmed[..48].trim_end_matches('-').to_string()
    } else {
        trimmed.to_string()
    }
}

/// Default profile directory in the user's OS config directory.
pub fn default_profile_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llama-autotune")
        .join("profiles")
}

/// Save a profile as JSON in `dir/<profile_id>.json`.
pub fn save_profile(dir: &Path, profile: &SavedProfile) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.json", profile.profile_id));
    let json = serde_json::to_string_pretty(profile)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(&path, json)?;
    Ok(path)
}

/// Load a single profile JSON file.
pub fn load_profile(path: &Path) -> io::Result<SavedProfile> {
    let text = fs::read_to_string(path)?;
    serde_json::from_str(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// List all saved profiles in `dir`, sorted by `profile_id`.
pub fn list_profiles(dir: &Path) -> io::Result<Vec<(PathBuf, SavedProfile)>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(profile) = load_profile(&path) {
                results.push((path, profile));
            }
        }
    }
    results.sort_by(|a, b| a.1.profile_id.cmp(&b.1.profile_id));
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FlashAttn, KvCacheType, LoadMode};
    use crate::hardware::GpuDevice;

    fn sample_gguf() -> GgufInfo {
        GgufInfo {
            version: 3,
            tensor_count: 100,
            metadata_kv_count: 10,
            file_size_bytes: 1024 * 1024 * 1024,
            file_hash: "0123456789abcdef".into(),
            architecture: "qwen3moe".into(),
            name: Some("Qwen3-MoE 35B".into()),
            size_label: Some("35B-A3B".into()),
            parameter_count: None,
            file_type: Some(12),
            block_count: 40,
            context_length: Some(32768),
            embedding_length: Some(2048),
            expert_count: 128,
            expert_used_count: 8,
            is_moe: true,
            nextn_predict_layers: 0,
        }
    }

    #[test]
    fn builds_clean_profile_id_per_context_size() {
        let id_16k = build_profile_id(&sample_gguf(), "model.gguf", "AMD Radeon RX 6650 XT", 16384);
        let id_32k = build_profile_id(&sample_gguf(), "model.gguf", "AMD Radeon RX 6650 XT", 32768);
        assert_eq!(
            id_16k,
            "qwen3-moe-35b-01234567--amd-radeon-rx-6650-xt--c16384"
        );
        assert_eq!(
            id_32k,
            "qwen3-moe-35b-01234567--amd-radeon-rx-6650-xt--c32768"
        );
        assert_ne!(id_16k, id_32k);
    }

    #[test]
    fn saves_and_reloads_profiles_per_context_size() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = CandidateConfig {
            ctx_size: 16384,
            n_cpu_moe: Some(34),
            moe_cache_mib: Some(2048),
            n_gpu_layers: None,
            batch_size: 4096,
            ubatch_size: 2048,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::Q8_0,
            cache_type_v: KvCacheType::Q8_0,
            spec_type: crate::config::SpecType::NgramMod,
            load_mode: LoadMode::None,
            op_offload_min_batch: Some(64),
        };
        let profile = SavedProfile {
            profile_id: "qwen3-moe-35b-01234567--amd-radeon-rx-6650-xt--c16384".into(),
            model_name: "Qwen3-MoE 35B".into(),
            model_file_stem: Some("Qwen3-MoE-35B".into()),
            model_file_hash: "0123456789abcdef".into(),
            model_architecture: "qwen3moe".into(),
            is_moe: true,
            gpu_name: "AMD Radeon RX 6650 XT".into(),
            ctx_size: 16384,
            score_mode: ScoreMode::Agent,
            score: 72.5,
            server_flags: cfg.to_server_flags(),
            env_vars: cfg.env_vars(),
            command: "llama-server -m model.gguf ...".into(),
            winner: cfg.clone(),
            metrics: Metrics {
                cold_pp_tps: 350.0,
                gen_tps: 20.5,
                agent_append_ms: Some(420.0),
                agent_append_tokens: Some(64),
                agent_cached_tokens: Some(8000),
                free_vram_mib_loaded: Some(1200),
                elapsed_secs: 35.0,
            },
            hardware: HardwareInfo {
                gpus: vec![GpuDevice {
                    id: "Vulkan0".into(),
                    backend: "Vulkan".into(),
                    name: "AMD Radeon RX 6650 XT".into(),
                    total_vram_mib: 8176,
                    free_vram_mib: 7378,
                }],
                total_ram_mib: 32768,
                available_ram_mib: 24000,
                cpu_logical_cores: 16,
                cpu_physical_cores: 8,
            },
        };

        let mut profile_32k = profile.clone();
        profile_32k.profile_id = "qwen3-moe-35b-01234567--amd-radeon-rx-6650-xt--c32768".into();
        profile_32k.ctx_size = 32768;
        profile_32k.winner.ctx_size = 32768;

        let saved_path = save_profile(tmp.path(), &profile).expect("save 16k");
        let saved_32k = save_profile(tmp.path(), &profile_32k).expect("save 32k");
        assert!(saved_path.exists());
        assert!(saved_32k.exists());

        let loaded = load_profile(&saved_path).expect("load");
        assert_eq!(loaded.profile_id, profile.profile_id);
        assert_eq!(loaded.ctx_size, 16384);
        assert_eq!(loaded.winner, cfg);
        assert_eq!(loaded.score, 72.5);

        let all = list_profiles(tmp.path()).expect("list");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].1.ctx_size, 16384);
        assert_eq!(all[1].1.ctx_size, 32768);
    }
}
