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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SpecType {
    #[default]
    None,
    NgramMod,
    DraftMtp,
    DraftMtpNgramMod,
}

impl SpecType {
    pub fn as_flag_value(self) -> Option<&'static str> {
        match self {
            SpecType::None => None,
            SpecType::NgramMod => Some("ngram-mod"),
            SpecType::DraftMtp => Some("draft-mtp"),
            SpecType::DraftMtpNgramMod => Some("draft-mtp,ngram-mod"),
        }
    }

    pub fn short_label(self) -> Option<&'static str> {
        match self {
            SpecType::None => None,
            SpecType::NgramMod => Some("spec=ngram"),
            SpecType::DraftMtp => Some("spec=mtp"),
            SpecType::DraftMtpNgramMod => Some("spec=mtp+ngram"),
        }
    }

    pub fn parse_flag_value(v: &str) -> Self {
        let lower = v.to_ascii_lowercase();
        let has_mtp = lower.contains("draft-mtp");
        let has_ngram = lower.contains("ngram-mod");
        match (has_mtp, has_ngram) {
            (true, true) => SpecType::DraftMtpNgramMod,
            (true, false) => SpecType::DraftMtp,
            (false, true) => SpecType::NgramMod,
            (false, false) => SpecType::None,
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
    /// Speculative decoding (`--spec-type ngram-mod|draft-mtp|draft-mtp,ngram-mod`).
    #[serde(default)]
    pub spec_type: SpecType,
    /// Model load mode (`--load-mode none|mmap`).
    pub load_mode: LoadMode,
    /// `GGML_OP_OFFLOAD_MIN_BATCH` env var (relevant when MoE experts are in RAM).
    pub op_offload_min_batch: Option<u32>,
}

impl CandidateConfig {
    /// Parse a llama-server argument string (such as `--n-cpu-moe 34 --moe-cache-mib 2048 ...`
    /// or a full command line) into a `CandidateConfig`.
    pub fn from_seed_args(
        args_str: &str,
        default_ctx_size: u32,
        is_moe: bool,
    ) -> Result<Self, String> {
        let tokens = split_shell_words(args_str);
        if tokens.is_empty() {
            return Err("seed command is empty".into());
        }

        let mut cfg = CandidateConfig {
            ctx_size: default_ctx_size,
            n_cpu_moe: if is_moe { Some(0) } else { None },
            moe_cache_mib: if is_moe { Some(0) } else { None },
            n_gpu_layers: if is_moe { None } else { Some(999) },
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::F16,
            cache_type_v: KvCacheType::F16,
            spec_type: SpecType::None,
            load_mode: LoadMode::None,
            op_offload_min_batch: None,
        };

        let mut i = 0;
        while i < tokens.len() {
            let tok = &tokens[i];
            if let Some(val) = tok.strip_prefix("GGML_OP_OFFLOAD_MIN_BATCH=") {
                cfg.op_offload_min_batch = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid GGML_OP_OFFLOAD_MIN_BATCH: {val}"))?,
                );
                i += 1;
                continue;
            }
            if let Some(val) = tok.strip_prefix("$env:GGML_OP_OFFLOAD_MIN_BATCH=") {
                let cleaned = val
                    .trim_end_matches(';')
                    .trim_matches('"')
                    .trim_matches('\'');
                cfg.op_offload_min_batch = Some(
                    cleaned
                        .parse::<u32>()
                        .map_err(|_| format!("invalid GGML_OP_OFFLOAD_MIN_BATCH: {cleaned}"))?,
                );
                i += 1;
                continue;
            }

            let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
                *idx += 1;
                tokens
                    .get(*idx)
                    .cloned()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };

            match tok.as_str() {
                "-c" | "--ctx-size" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.ctx_size = v.parse().map_err(|_| format!("invalid {tok}: {v}"))?;
                }
                "-ncmoe" | "--n-cpu-moe" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.n_cpu_moe = Some(v.parse().map_err(|_| format!("invalid {tok}: {v}"))?);
                }
                "--moe-cache-mib" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.moe_cache_mib = Some(v.parse().map_err(|_| format!("invalid {tok}: {v}"))?);
                }
                "-ngl" | "--gpu-layers" | "--n-gpu-layers" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.n_gpu_layers = Some(v.parse().map_err(|_| format!("invalid {tok}: {v}"))?);
                }
                "-b" | "--batch-size" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid {tok}: {v}"))?;
                }
                "-ub" | "--ubatch-size" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.ubatch_size = v.parse().map_err(|_| format!("invalid {tok}: {v}"))?;
                }
                "-fa" | "--flash-attn" => {
                    if let Some(peek) = tokens.get(i + 1) {
                        match peek.to_ascii_lowercase().as_str() {
                            "on" | "1" | "true" | "auto" => {
                                cfg.flash_attn = FlashAttn::On;
                                i += 1;
                            }
                            "off" | "0" | "false" => {
                                cfg.flash_attn = FlashAttn::Off;
                                i += 1;
                            }
                            _ => {
                                cfg.flash_attn = FlashAttn::On;
                            }
                        }
                    } else {
                        cfg.flash_attn = FlashAttn::On;
                    }
                }
                "-ctk" | "--cache-type-k" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.cache_type_k = parse_kv_type(&v)?;
                }
                "-ctv" | "--cache-type-v" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.cache_type_v = parse_kv_type(&v)?;
                }
                "--spec-type" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.spec_type = SpecType::parse_flag_value(&v);
                }
                "-lm" | "--load-mode" => {
                    let v = next_val(&mut i, tok)?;
                    cfg.load_mode = match v.to_ascii_lowercase().as_str() {
                        "none" => LoadMode::None,
                        "mmap" | "auto" => LoadMode::Mmap,
                        other => return Err(format!("unsupported --load-mode: {other}")),
                    };
                }
                // Skip model/host/port flags if user pasted a full llama-server command
                "-m" | "--model" | "--host" | "--port" | "-np" | "--parallel" => {
                    let _ = next_val(&mut i, tok)?;
                }
                _ => {}
            }
            i += 1;
        }

        if cfg.ubatch_size > cfg.batch_size {
            cfg.batch_size = cfg.ubatch_size;
        }
        Ok(cfg)
    }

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

        if let Some(spec_flag) = self.spec_type.as_flag_value() {
            args.push("--spec-type".into());
            args.push(spec_flag.into());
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
        if let Some(lbl) = self.spec_type.short_label() {
            items.push(lbl.into());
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

fn parse_kv_type(v: &str) -> Result<KvCacheType, String> {
    match v.to_ascii_lowercase().as_str() {
        "f16" => Ok(KvCacheType::F16),
        "q8_0" => Ok(KvCacheType::Q8_0),
        other => Err(format!("unsupported KV cache type for tuning: {other}")),
    }
}

fn split_shell_words(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;

    for ch in input.chars() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            c if c.is_whitespace() && !in_single && !in_double => {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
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
            spec_type: SpecType::NgramMod,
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
            spec_type: SpecType::None,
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
            spec_type: SpecType::None,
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

    #[test]
    fn parses_seed_command_into_candidate_config() {
        let seed = "--n-cpu-moe 34 --moe-cache-mib 2048 --load-mode none -fa on --spec-type ngram-mod -ub 2048 -b 4096";
        let cfg = CandidateConfig::from_seed_args(seed, 16384, true).expect("parse seed");
        assert_eq!(cfg.ctx_size, 16384);
        assert_eq!(cfg.n_cpu_moe, Some(34));
        assert_eq!(cfg.moe_cache_mib, Some(2048));
        assert_eq!(cfg.load_mode, LoadMode::None);
        assert_eq!(cfg.flash_attn, FlashAttn::On);
        assert_eq!(cfg.spec_type, SpecType::NgramMod);
        assert_eq!(cfg.ubatch_size, 2048);
        assert_eq!(cfg.batch_size, 4096);

        let mtp_seed = "--n-cpu-moe 46 --moe-cache-mib 2048 --load-mode mmap -fa on --spec-type draft-mtp,ngram-mod -b 2048 -ub 512";
        let mtp_cfg = CandidateConfig::from_seed_args(mtp_seed, 32768, true).expect("parse mtp");
        assert_eq!(mtp_cfg.spec_type, SpecType::DraftMtpNgramMod);
        let flags = mtp_cfg.to_server_flags();
        let idx = flags.iter().position(|f| f == "--spec-type").expect("flag");
        assert_eq!(flags[idx + 1], "draft-mtp,ngram-mod");
    }
}
