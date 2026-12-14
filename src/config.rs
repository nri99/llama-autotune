use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum FlashAttn {
    On,
    Off,
}

impl FlashAttn {
    pub fn as_flag_value(self) -> &'static str {
        match self {
            FlashAttn::On => "on",
            FlashAttn::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    F16,
    Q8_0,
}

impl KvCacheType {
    pub fn as_flag_value(self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum LoadMode {
    None,
    Mmap,
}

impl LoadMode {
    pub fn as_flag_value(self) -> &'static str {
        match self {
            LoadMode::None => "none",
            LoadMode::Mmap => "mmap",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct CandidateConfig {
    /// Target context size (`-c`).
    pub ctx_size: u32,
    /// MoE only: `--n-cpu-moe N` (number of layers whose MoE experts stay on CPU).
    pub n_cpu_moe: Option<u32>,
    /// MoE only: `--moe-cache-mib N` (GPU cache in MiB for CPU-resident MoE experts).
    pub moe_cache_mib: Option<u32>,
    /// Dense only (or explicit override): `-ngl N`.
    pub n_gpu_layers: Option<u32>,
    /// Logical batch size (`-b`).
    pub batch_size: u32,
    /// Physical micro-batch size (`-ub`).
    pub ubatch_size: u32,
    /// Flash attention (`-fa on|off`).
    pub flash_attn: FlashAttn,
    /// KV cache K type (`--cache-type-k`).
    pub cache_type_k: KvCacheType,
    /// KV cache V type (`--cache-type-v`).
    pub cache_type_v: KvCacheType,
    /// Speculative decoding with `--spec-type ngram-mod`.
    pub spec_ngram_mod: bool,
    /// Model load mode (`--load-mode none|mmap`).
    pub load_mode: LoadMode,
    /// `GGML_OP_OFFLOAD_MIN_BATCH` env var (relevant when MoE experts are in RAM).
    pub op_offload_min_batch: Option<u32>,
}

impl CandidateConfig {
    /// Build the llama-server CLI arguments (excluding binary name, `-m`, `--host`, `--port`).
    pub fn to_server_flags(&self) -> Vec<String> {
        let mut args = Vec::new();

        args.push("-c".into());
        args.push(self.ctx_size.to_string());

        if let Some(ngl) = self.n_gpu_layers {
            args.push("-ngl".into());
            args.push(ngl.to_string());
        }

        if let Some(ncmoe) = self.n_cpu_moe {
            args.push("--n-cpu-moe".into());
            args.push(ncmoe.to_string());
        }

        if let Some(cache_mib) = self.moe_cache_mib {
            if cache_mib > 0 {
                args.push("--moe-cache-mib".into());
                args.push(cache_mib.to_string());
            }
        }

        args.push("--load-mode".into());
        args.push(self.load_mode.as_flag_value().into());

        args.push("-fa".into());
        args.push(self.flash_attn.as_flag_value().into());

        if self.cache_type_k != KvCacheType::F16 {
            args.push("--cache-type-k".into());
            args.push(self.cache_type_k.as_flag_value().into());
        }
        if self.cache_type_v != KvCacheType::F16 {
            args.push("--cache-type-v".into());
            args.push(self.cache_type_v.as_flag_value().into());
        }

        if self.spec_ngram_mod {
            args.push("--spec-type".into());
            args.push("ngram-mod".into());
        }

        args.push("-b".into());
        args.push(self.batch_size.to_string());

        args.push("-ub".into());
        args.push(self.ubatch_size.to_string());

        args
    }

    /// Build environment variables required by this configuration.
    pub fn env_vars(&self) -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        if let Some(v) = self.op_offload_min_batch {
            env.insert("GGML_OP_OFFLOAD_MIN_BATCH".into(), v.to_string());
        }
        env
    }

    /// Build a ready-to-paste `llama-server` command line string.
    pub fn format_command(&self, server_path: &Path, model_path: &Path) -> String {
        let mut parts = Vec::new();
        let env = self.env_vars();

        if cfg!(windows) {
            for (k, v) in &env {
                parts.push(format!("$env:{k}=\"{v}\";"));
            }
        } else {
            for (k, v) in &env {
                parts.push(format!("{k}={v}"));
            }
        }

        parts.push(quote_arg(&server_path.display().to_string()));
        parts.push("-m".into());
        parts.push(quote_arg(&model_path.display().to_string()));
        for flag in self.to_server_flags() {
            parts.push(quote_arg(&flag));
        }

        parts.join(" ")
    }

    /// Short human-readable summary of the key tuned knobs for result tables.
    pub fn short_summary(&self) -> String {
        let mut items = Vec::new();
        if let Some(n) = self.n_cpu_moe {
            items.push(format!("ncmoe={n}"));
        }
        if let Some(c) = self.moe_cache_mib {
            items.push(format!("mcache={c}"));
        }
        if let Some(ngl) = self.n_gpu_layers {
            items.push(format!("ngl={ngl}"));
        }
        items.push(format!("b={}/{}", self.batch_size, self.ubatch_size));
        items.push(format!("fa={}", self.flash_attn.as_flag_value()));
        if self.cache_type_k == self.cache_type_v {
            items.push(format!("kv={}", self.cache_type_k.as_flag_value()));
        } else {
            items.push(format!(
                "kv={}/{}",
                self.cache_type_k.as_flag_value(),
                self.cache_type_v.as_flag_value()
            ));
        }
        items.push(format!("lm={}", self.load_mode.as_flag_value()));
        if self.spec_ngram_mod {
            items.push("spec=ngram".into());
        }
        if let Some(mb) = self.op_offload_min_batch {
            items.push(format!("minb={mb}"));
        }
        items.join(" ")
    }
}

pub fn quote_arg(s: &str) -> String {
    if s.is_empty() || s.chars().any(|c| c.is_whitespace() || c == '"') {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn builds_moe_server_flags_and_env() {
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
            spec_ngram_mod: true,
            load_mode: LoadMode::None,
            op_offload_min_batch: Some(64),
        };

        let flags = cfg.to_server_flags();
        assert_eq!(
            flags,
            vec![
                "-c",
                "16384",
                "--n-cpu-moe",
                "34",
                "--moe-cache-mib",
                "2048",
                "--load-mode",
                "none",
                "-fa",
                "on",
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
                "--spec-type",
                "ngram-mod",
                "-b",
                "4096",
                "-ub",
                "2048",
            ]
        );

        let env = cfg.env_vars();
        assert_eq!(
            env.get("GGML_OP_OFFLOAD_MIN_BATCH").map(String::as_str),
            Some("64")
        );
    }

    #[test]
    fn omits_default_kv_cache_and_zero_moe_cache() {
        let cfg = CandidateConfig {
            ctx_size: 8192,
            n_cpu_moe: Some(30),
            moe_cache_mib: Some(0),
            n_gpu_layers: None,
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: FlashAttn::Off,
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            spec_ngram_mod: false,
            load_mode: LoadMode::Mmap,
            op_offload_min_batch: None,
        };

        let flags = cfg.to_server_flags();
        assert!(!flags.contains(&"--moe-cache-mib".to_string()));
        assert!(!flags.contains(&"--cache-type-k".to_string()));
        assert!(!flags.contains(&"--spec-type".to_string()));
        assert!(cfg.env_vars().is_empty());
    }

    #[test]
    fn quotes_paths_with_spaces_in_command() {
        let cfg = CandidateConfig {
            ctx_size: 8192,
            n_cpu_moe: None,
            moe_cache_mib: None,
            n_gpu_layers: Some(99),
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            spec_ngram_mod: false,
            load_mode: LoadMode::None,
            op_offload_min_batch: None,
        };

        let cmd = cfg.format_command(
            &PathBuf::from("/opt/my llama/llama-server"),
            &PathBuf::from("/models/test model.gguf"),
        );
        assert!(cmd.contains("\"/opt/my llama/llama-server\""));
        assert!(cmd.contains("-m \"/models/test model.gguf\""));
        assert!(cmd.contains("-ngl 99"));
    }
}
