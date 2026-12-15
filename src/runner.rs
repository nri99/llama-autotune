use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use crate::config::CandidateConfig;
use crate::hardware::{
    check_mid_trial_memory_guard, detect_memory_pressure, expected_pinned_host_mib,
    query_gpu_memory_usage, query_llama_devices, query_system_memory_snapshot, MemoryPressure,
    HARD_MIN_FREE_RAM_MIB, MAX_COMMIT_CHARGE_PCT,
};
use crate::scoring::Metrics;
use crate::search::{FailureKind, MeasurementFailure, Measurer};

/// RAII guard that stops the mid-trial watchdog thread when dropped.
struct WatchdogGuard {
    stop: Arc<AtomicBool>,
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

/// Kill ONLY the specific child PID that this runner spawned.
fn kill_child_pid(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// RAII guard that guarantees the spawned `llama-server` process is killed when dropped.
struct ServerGuard {
    child: Child,
}

impl ServerGuard {
    fn new(child: Child) -> Self {
        crate::sweep::set_active_child_pid(Some(child.id()));
        Self { child }
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        crate::sweep::set_active_child_pid(None);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
pub struct ServerRunnerOptions {
    pub server_path: PathBuf,
    pub model_path: PathBuf,
    pub port: u16,
    pub total_vram_mib: u64,
    pub vram_margin_mib: u64,
    /// Estimated per-layer MoE expert weight size in MiB (0.0 for dense models).
    pub per_layer_expert_mib: f64,
    pub startup_timeout: Duration,
    pub request_timeout: Duration,
    /// Target cached context size in tokens for the agent append test (default: 8192).
    pub agent_context_tokens: u32,
    /// Tokens to generate per measurement request (default: 64).
    pub gen_tokens: u32,
}

pub struct LlamaServerRunner {
    opts: ServerRunnerOptions,
}

impl LlamaServerRunner {
    pub fn new(opts: ServerRunnerOptions) -> Self {
        Self { opts }
    }

    /// Measure an arbitrary list of llama-server CLI flags and env vars (used by `bench` and `tune`).
    pub fn measure_flags(
        &self,
        flags: &[String],
        env_vars: &BTreeMap<String, String>,
        ctx_size: u32,
    ) -> Result<Metrics, MeasurementFailure> {
        self.measure_flags_internal(flags, env_vars, ctx_size, false, 0.0)
    }

    /// Short screening measurement (1024-token prompt, 32 gen tokens, no 8K append) with early
    /// abort if gen tok/s falls below `early_abort_min_gen_tps` (80% of current best).
    pub fn measure_screen_flags(
        &self,
        flags: &[String],
        env_vars: &BTreeMap<String, String>,
        ctx_size: u32,
        early_abort_min_gen_tps: f64,
    ) -> Result<Metrics, MeasurementFailure> {
        self.measure_flags_internal(flags, env_vars, ctx_size, true, early_abort_min_gen_tps)
    }

    fn measure_flags_internal(
        &self,
        flags: &[String],
        env_vars: &BTreeMap<String, String>,
        ctx_size: u32,
        screen_mode: bool,
        early_abort_min_gen_tps: f64,
    ) -> Result<Metrics, MeasurementFailure> {
        let started = Instant::now();
        let before_gpu_mem = query_gpu_memory_usage();

        let mut cmd = Command::new(&self.opts.server_path);
        cmd.arg("-m")
            .arg(&self.opts.model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(self.opts.port.to_string())
            .arg("-np")
            .arg("1")
            .arg("--no-warmup");

        for flag in flags {
            cmd.arg(flag);
        }
        for (k, v) in env_vars {
            cmd.env(k, v);
        }

        cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| MeasurementFailure {
            kind: FailureKind::ProcessCrashed,
            message: format!("failed to spawn llama-server: {e}"),
            elapsed_secs: started.elapsed().as_secs_f64(),
        })?;

        let stderr_lines = Arc::new(Mutex::new(Vec::<String>::new()));
        if let Some(stderr) = child.stderr.take() {
            let lines_clone = Arc::clone(&stderr_lines);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut guard) = lines_clone.lock() {
                        if guard.len() >= 200 {
                            guard.remove(0);
                        }
                        guard.push(line);
                    }
                }
            });
        }

        let child_pid = child.id();
        let mut guard = ServerGuard::new(child);

        // Spawn live mid-trial safety watchdog: aborts immediately if free RAM < 3 GiB,
        // commit charge > 90%, or the trial hangs >5 min past expected duration.
        let watchdog_stop = Arc::new(AtomicBool::new(false));
        let watchdog_abort: Arc<Mutex<Option<MeasurementFailure>>> = Arc::new(Mutex::new(None));
        let hang_limit = if screen_mode {
            Duration::from_secs(360)
        } else {
            (self.opts.startup_timeout + self.opts.request_timeout + Duration::from_secs(300))
                .min(Duration::from_secs(900))
        };
        {
            let stop_flag = Arc::clone(&watchdog_stop);
            let abort_slot = Arc::clone(&watchdog_abort);
            thread::spawn(move || {
                while !stop_flag.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_secs(2));
                    if stop_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    if let Some(snap) = query_system_memory_snapshot() {
                        if let Some(reason) = check_mid_trial_memory_guard(
                            snap,
                            HARD_MIN_FREE_RAM_MIB,
                            MAX_COMMIT_CHARGE_PCT,
                        ) {
                            if let Ok(mut slot) = abort_slot.lock() {
                                if slot.is_none() {
                                    *slot = Some(MeasurementFailure {
                                        kind: FailureKind::InsufficientRam,
                                        message: reason,
                                        elapsed_secs: started.elapsed().as_secs_f64(),
                                    });
                                }
                            }
                            kill_child_pid(child_pid);
                            break;
                        }
                    }
                    if started.elapsed() >= hang_limit {
                        if let Ok(mut slot) = abort_slot.lock() {
                            if slot.is_none() {
                                *slot = Some(MeasurementFailure {
                                    kind: FailureKind::Timeout,
                                    message: format!(
                                        "mid-trial hang watchdog aborted trial after {}s",
                                        started.elapsed().as_secs()
                                    ),
                                    elapsed_secs: started.elapsed().as_secs_f64(),
                                });
                            }
                        }
                        kill_child_pid(child_pid);
                        break;
                    }
                }
            });
        }
        let _watchdog_guard = WatchdogGuard {
            stop: watchdog_stop,
        };

        let check_watchdog = || -> Result<(), MeasurementFailure> {
            if let Ok(guard_abort) = watchdog_abort.lock() {
                if let Some(fail) = guard_abort.clone() {
                    return Err(fail);
                }
            }
            Ok(())
        };

        // 1. Wait for /health to become ready
        let base_url = format!("http://127.0.0.1:{}", self.opts.port);
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout_read(self.opts.request_timeout)
            .timeout_write(Duration::from_secs(30))
            .build();

        let health_deadline = Instant::now() + self.opts.startup_timeout;
        loop {
            check_watchdog()?;
            if crate::sweep::is_cancelled() {
                return Err(MeasurementFailure {
                    kind: FailureKind::Cancelled,
                    message: "cancelled by user (Ctrl+C)".into(),
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }
            if let Ok(Some(status)) = guard.try_wait() {
                let tail = collect_stderr_tail(&stderr_lines);
                let kind = classify_failure(&tail);
                return Err(MeasurementFailure {
                    kind,
                    message: format!(
                        "llama-server exited during startup (status {status}): {}",
                        summarize_stderr(&tail)
                    ),
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }

            if Instant::now() >= health_deadline {
                return Err(MeasurementFailure {
                    kind: FailureKind::Timeout,
                    message: format!(
                        "timed out waiting for llama-server /health after {}s",
                        self.opts.startup_timeout.as_secs()
                    ),
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }

            let health_url = format!("{base_url}/health");
            match agent
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .call()
            {
                Ok(resp) if resp.status() == 200 => break,
                _ => thread::sleep(Duration::from_millis(250)),
            }
        }

        // 2. Check live VRAM safety margin and WDDM shared-memory spill right after loading
        let n_cpu_moe = extract_flag_u32(flags, &["--n-cpu-moe", "-ncmoe"]);
        let expected_pinned = expected_pinned_host_mib(n_cpu_moe, self.opts.per_layer_expert_mib);

        let after_load_gpu_mem = query_gpu_memory_usage();
        if let (Some(before), Some(after)) = (before_gpu_mem, after_load_gpu_mem) {
            if let Some(pressure) = detect_memory_pressure(
                before,
                after,
                self.opts.total_vram_mib,
                self.opts.vram_margin_mib,
                expected_pinned,
            ) {
                return Err(pressure_to_failure(pressure, started));
            }
        }

        let free_vram_mib_loaded = match (after_load_gpu_mem, self.opts.total_vram_mib) {
            (Some(after), total) if total > 0 => Some(total.saturating_sub(after.dedicated_mib)),
            _ => query_llama_devices(&self.opts.server_path)
                .and_then(|devs| devs.into_iter().next())
                .filter(|g| g.total_vram_mib > 0)
                .map(|g| g.free_vram_mib),
        };

        if after_load_gpu_mem.is_none() {
            if let Some(free_mib) = free_vram_mib_loaded {
                if self.opts.vram_margin_mib > 0 && free_mib < self.opts.vram_margin_mib {
                    return Err(MeasurementFailure {
                        kind: FailureKind::VramMarginExceeded,
                        message: format!(
                            "only {free_mib} MiB free VRAM remaining (margin requires {} MiB)",
                            self.opts.vram_margin_mib
                        ),
                        elapsed_secs: started.elapsed().as_secs_f64(),
                    });
                }
            }
        }

        // 3. Build deterministic prompts sized to fit ctx_size safely
        let target_cached_tokens = if screen_mode {
            1024u32.min(ctx_size.saturating_mul(3) / 4).max(256)
        } else {
            self.opts
                .agent_context_tokens
                .min(ctx_size.saturating_mul(3) / 4)
                .max(512)
        };
        let req_gen_tokens = if screen_mode {
            self.opts.gen_tokens.clamp(16, 32)
        } else {
            self.opts.gen_tokens
        };
        let cold_prompt = build_deterministic_prompt(target_cached_tokens);
        let followup_prompt = build_agent_followup_prompt();

        // Request 1: Cold prompt + generation
        let chat_url = format!("{base_url}/v1/chat/completions");
        let req1_body = json!({
            "model": "autotune",
            "messages": [
                {"role": "system", "content": "You are a concise software engineering assistant."},
                {"role": "user", "content": cold_prompt}
            ],
            "max_tokens": req_gen_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": true
        });

        let resp1: ChatResponse =
            match send_chat(&agent, &chat_url, req1_body, &stderr_lines, started) {
                Ok(r) => r,
                Err(e) => {
                    check_watchdog()?;
                    return Err(e);
                }
            };
        check_watchdog()?;

        // Check for lazy compute/KV-buffer VRAM spill after the first ~8K prefill
        if let (Some(before), Some(after_req1)) = (before_gpu_mem, query_gpu_memory_usage()) {
            if let Some(pressure) = detect_memory_pressure(
                before,
                after_req1,
                self.opts.total_vram_mib,
                self.opts.vram_margin_mib,
                expected_pinned,
            ) {
                return Err(pressure_to_failure(pressure, started));
            }
        }

        let timings1 = resp1.timings.ok_or_else(|| MeasurementFailure {
            kind: FailureKind::HttpError,
            message: "llama-server response missing timings object".into(),
            elapsed_secs: started.elapsed().as_secs_f64(),
        })?;

        let cold_pp_tps = timings1.prompt_per_second.unwrap_or_else(|| {
            if timings1.prompt_ms > 0.0 {
                (timings1.prompt_n as f64) / (timings1.prompt_ms / 1000.0)
            } else {
                0.0
            }
        });
        let gen1_tps = timings1.predicted_per_second.unwrap_or_else(|| {
            if timings1.predicted_ms > 0.0 {
                (timings1.predicted_n as f64) / (timings1.predicted_ms / 1000.0)
            } else {
                0.0
            }
        });

        if screen_mode {
            if early_abort_min_gen_tps > 0.0 && gen1_tps < early_abort_min_gen_tps {
                return Err(MeasurementFailure {
                    kind: FailureKind::EarlyAbort,
                    message: format!(
                        "early abort: screen gen {gen1_tps:.1} tok/s < 80% threshold ({early_abort_min_gen_tps:.1} tok/s)"
                    ),
                    elapsed_secs: started.elapsed().as_secs_f64(),
                });
            }
            return Ok(Metrics {
                cold_pp_tps,
                gen_tps: gen1_tps,
                agent_append_ms: None,
                agent_append_tokens: None,
                agent_cached_tokens: None,
                free_vram_mib_loaded,
                elapsed_secs: started.elapsed().as_secs_f64(),
            });
        }

        let assistant_reply = resp1
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .unwrap_or_else(|| "Acknowledged. Ready for the next instruction.".into());

        // Request 2: Append ~64-token turn to the cached ~8K context
        let req2_body = json!({
            "model": "autotune",
            "messages": [
                {"role": "system", "content": "You are a concise software engineering assistant."},
                {"role": "user", "content": cold_prompt},
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": followup_prompt}
            ],
            "max_tokens": self.opts.gen_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": true
        });

        let req2_start = Instant::now();
        let resp2: ChatResponse = send_chat(&agent, &chat_url, req2_body, &stderr_lines, started)?;
        let req2_wall_ms = req2_start.elapsed().as_secs_f64() * 1000.0;

        let (agent_append_ms, agent_append_tokens, agent_cached_tokens, gen2_tps) =
            if let Some(t2) = resp2.timings {
                let g2 = t2.predicted_per_second.unwrap_or_else(|| {
                    if t2.predicted_ms > 0.0 {
                        (t2.predicted_n as f64) / (t2.predicted_ms / 1000.0)
                    } else {
                        gen1_tps
                    }
                });
                (
                    Some(t2.prompt_ms.max(1.0)),
                    Some(t2.prompt_n),
                    t2.cache_n,
                    g2,
                )
            } else {
                (Some(req2_wall_ms), Some(64), None, gen1_tps)
            };

        let gen_tps = if gen2_tps > 0.0 && gen1_tps > 0.0 {
            (gen1_tps + gen2_tps) / 2.0
        } else {
            gen1_tps.max(gen2_tps)
        };

        Ok(Metrics {
            cold_pp_tps,
            gen_tps,
            agent_append_ms,
            agent_append_tokens,
            agent_cached_tokens,
            free_vram_mib_loaded,
            elapsed_secs: started.elapsed().as_secs_f64(),
        })
    }
}

impl Measurer for LlamaServerRunner {
    fn measure(&mut self, config: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
        let flags = config.to_server_flags();
        let env = config.env_vars();
        self.measure_flags(&flags, &env, config.ctx_size)
    }

    fn measure_screen(
        &mut self,
        config: &CandidateConfig,
        best_gen_tps: f64,
    ) -> Result<Metrics, MeasurementFailure> {
        let flags = config.to_server_flags();
        let env = config.env_vars();
        self.measure_screen_flags(&flags, &env, config.ctx_size, best_gen_tps * 0.80)
    }
}

/// Optional runner for `llama-bench` when the user passes a `llama-bench` binary instead of `llama-server`.
pub struct LlamaBenchRunner {
    pub bench_path: PathBuf,
    pub model_path: PathBuf,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
}

impl Measurer for LlamaBenchRunner {
    fn measure(&mut self, config: &CandidateConfig) -> Result<Metrics, MeasurementFailure> {
        let started = Instant::now();
        let mut cmd = Command::new(&self.bench_path);
        cmd.arg("-m")
            .arg(&self.model_path)
            .arg("-o")
            .arg("json")
            .arg("-r")
            .arg("1")
            .arg("-p")
            .arg(self.prompt_tokens.to_string())
            .arg("-n")
            .arg(self.gen_tokens.to_string())
            .arg("-b")
            .arg(config.batch_size.to_string())
            .arg("-ub")
            .arg(config.ubatch_size.to_string())
            .arg("-fa")
            .arg(match config.flash_attn {
                crate::config::FlashAttn::On => "1",
                crate::config::FlashAttn::Off => "0",
            })
            .arg("-ctk")
            .arg(config.cache_type_k.as_flag_value())
            .arg("-ctv")
            .arg(config.cache_type_v.as_flag_value());

        if let Some(ngl) = config.n_gpu_layers {
            cmd.arg("-ngl").arg(ngl.to_string());
        }
        if let Some(ncmoe) = config.n_cpu_moe {
            cmd.arg("-ncmoe").arg(ncmoe.to_string());
        }
        for (k, v) in config.env_vars() {
            cmd.env(k, v);
        }

        let output = cmd.output().map_err(|e| MeasurementFailure {
            kind: FailureKind::ProcessCrashed,
            message: format!("failed to run llama-bench: {e}"),
            elapsed_secs: started.elapsed().as_secs_f64(),
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            let lines: Vec<String> = stderr.lines().map(ToOwned::to_owned).collect();
            return Err(MeasurementFailure {
                kind: classify_failure(&lines),
                message: format!(
                    "llama-bench failed ({}): {}",
                    output.status,
                    summarize_stderr(&lines)
                ),
                elapsed_secs: started.elapsed().as_secs_f64(),
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let rows: Vec<BenchRow> =
            serde_json::from_str(&stdout).map_err(|e| MeasurementFailure {
                kind: FailureKind::HttpError,
                message: format!("failed to parse llama-bench JSON: {e}"),
                elapsed_secs: started.elapsed().as_secs_f64(),
            })?;

        let mut cold_pp_tps = 0.0;
        let mut gen_tps = 0.0;
        for row in rows {
            if row.n_prompt > 0 && row.n_gen == 0 {
                cold_pp_tps = row.avg_ts;
            } else if row.n_gen > 0 && row.n_prompt == 0 {
                gen_tps = row.avg_ts;
            }
        }

        if cold_pp_tps <= 0.0 || gen_tps <= 0.0 {
            return Err(MeasurementFailure {
                kind: FailureKind::HttpError,
                message: "llama-bench did not return both prompt and generation speeds".into(),
                elapsed_secs: started.elapsed().as_secs_f64(),
            });
        }

        Ok(Metrics {
            cold_pp_tps,
            gen_tps,
            agent_append_ms: None,
            agent_append_tokens: None,
            agent_cached_tokens: None,
            free_vram_mib_loaded: None,
            elapsed_secs: started.elapsed().as_secs_f64(),
        })
    }
}

/// Detect whether a binary path looks like `llama-bench` rather than `llama-server`.
pub fn is_llama_bench_binary(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().contains("llama-bench"))
        .unwrap_or(false)
}

#[derive(Debug, Deserialize)]
struct BenchRow {
    n_prompt: u32,
    n_gen: u32,
    avg_ts: f64,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
    timings: Option<ChatTimings>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatTimings {
    #[serde(default)]
    cache_n: Option<u32>,
    #[serde(default)]
    prompt_n: u32,
    #[serde(default)]
    prompt_ms: f64,
    #[serde(default)]
    prompt_per_second: Option<f64>,
    #[serde(default)]
    predicted_n: u32,
    #[serde(default)]
    predicted_ms: f64,
    #[serde(default)]
    predicted_per_second: Option<f64>,
}

fn send_chat(
    agent: &ureq::Agent,
    url: &str,
    body: serde_json::Value,
    stderr_lines: &Arc<Mutex<Vec<String>>>,
    started: Instant,
) -> Result<ChatResponse, MeasurementFailure> {
    match agent.post(url).send_json(body) {
        Ok(resp) => resp
            .into_json::<ChatResponse>()
            .map_err(|e| MeasurementFailure {
                kind: FailureKind::HttpError,
                message: format!("invalid JSON from llama-server: {e}"),
                elapsed_secs: started.elapsed().as_secs_f64(),
            }),
        Err(e) => {
            let tail = collect_stderr_tail(stderr_lines);
            let mut kind = classify_failure(&tail);
            if kind == FailureKind::ProcessCrashed {
                kind = FailureKind::HttpError;
            }
            Err(MeasurementFailure {
                kind,
                message: format!(
                    "HTTP request failed: {e}; stderr: {}",
                    summarize_stderr(&tail)
                ),
                elapsed_secs: started.elapsed().as_secs_f64(),
            })
        }
    }
}

fn extract_flag_u32(flags: &[String], names: &[&str]) -> Option<u32> {
    for (idx, tok) in flags.iter().enumerate() {
        if names.iter().any(|n| tok == n) {
            if let Some(val) = flags.get(idx + 1) {
                if let Ok(parsed) = val.parse::<u32>() {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

fn pressure_to_failure(pressure: MemoryPressure, started: Instant) -> MeasurementFailure {
    match pressure {
        MemoryPressure::VramSpill {
            shared_delta_mib,
            dedicated_mib,
        } => MeasurementFailure {
            kind: FailureKind::VramSpill,
            message: format!(
                "detected silent VRAM spill (+{shared_delta_mib} MiB shared GPU memory, {dedicated_mib} MiB dedicated)"
            ),
            elapsed_secs: started.elapsed().as_secs_f64(),
        },
        MemoryPressure::VramMarginExceeded {
            free_dedicated_mib,
            required_margin_mib,
        } => MeasurementFailure {
            kind: FailureKind::VramMarginExceeded,
            message: format!(
                "only {free_dedicated_mib} MiB dedicated VRAM free (margin requires {required_margin_mib} MiB)"
            ),
            elapsed_secs: started.elapsed().as_secs_f64(),
        },
    }
}

fn collect_stderr_tail(lines: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    lines.lock().map(|g| g.clone()).unwrap_or_default()
}

fn classify_failure(stderr_lines: &[String]) -> FailureKind {
    let joined = stderr_lines.join("\n").to_ascii_lowercase();
    if joined.contains("out of memory")
        || joined.contains("outofdevicememory")
        || joined.contains("erroroutofdevicememory")
        || joined.contains("failed to allocate")
        || joined.contains("cudaerrormemoryallocation")
        || joined.contains("vk::outofdevicememoryerror")
        || joined.contains("insufficient memory")
    {
        FailureKind::OutOfMemory
    } else {
        FailureKind::ProcessCrashed
    }
}

fn summarize_stderr(lines: &[String]) -> String {
    for line in lines.iter().rev() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("error")
            || lower.contains("failed")
            || lower.contains("out of memory")
            || lower.contains("invalid")
        {
            return line.trim().to_string();
        }
    }
    lines
        .last()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "no stderr output".into())
}

/// Generate a deterministic, varied engineering prompt of approximately `target_tokens` tokens.
/// Uses ~4 chars/token heuristic with varied numbered sections so ngram speculative decoding
/// behaves realistically.
fn build_deterministic_prompt(target_tokens: u32) -> String {
    let target_chars = (target_tokens as usize).saturating_mul(4);
    let mut out = String::with_capacity(target_chars + 256);
    out.push_str("Review the following repository design log and wait for instructions.\n\n");

    let templates = [
        "Module {i}: The scheduler dispatches batch {b} across worker queue {q} using lock-free ring buffers, bounded backpressure, and monotonic timestamps for latency histograms.\n",
        "Check {i}: Memory allocator reserves aligned arenas of {b} KiB per shard, flushing dirty pages when watermark {q}% is exceeded while keeping hot metadata resident.\n",
        "Note {i}: Parser validates UTF-8 header frames, skips oversized binary arrays safely, and records schema version {q} with checksum seed {b} for deterministic replay.\n",
        "Trace {i}: RPC transport retries idempotent health probes every {q}0 ms, enforces strict request deadlines, and tears down child processes cleanly on cancellation.\n",
    ];

    let mut i = 1usize;
    while out.len() < target_chars {
        let tpl = templates[i % templates.len()];
        let line = tpl
            .replace("{i}", &i.to_string())
            .replace("{b}", &((i * 17 + 31) % 4096).to_string())
            .replace("{q}", &((i * 7 + 3) % 97).to_string());
        out.push_str(&line);
        i += 1;
    }

    out.push_str("\nSummarize the overarching reliability theme in two short sentences.");
    out
}

/// Deterministic ~64-token follow-up turn for measuring cached agent append latency.
fn build_agent_followup_prompt() -> String {
    "Now inspect Module 12 and Trace 16 from the log above. List three concrete edge cases \
     that could cause tail-latency spikes during concurrent request cancellation, and propose \
     one minimal Rust unit test that reproduces the most critical race condition cleanly."
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_vulkan_and_cuda_oom() {
        let vk = vec!["ggml_vulkan: vk::OutOfDeviceMemoryError".to_string()];
        assert_eq!(classify_failure(&vk), FailureKind::OutOfMemory);

        let generic = vec!["failed to allocate Vulkan0 buffer".to_string()];
        assert_eq!(classify_failure(&generic), FailureKind::OutOfMemory);

        let other = vec!["error: unknown argument --bad-flag".to_string()];
        assert_eq!(classify_failure(&other), FailureKind::ProcessCrashed);
    }

    #[test]
    fn detects_llama_bench_binary_name() {
        assert!(is_llama_bench_binary(Path::new("/usr/bin/llama-bench")));
        assert!(is_llama_bench_binary(Path::new(r"C:\bin\llama-bench.exe")));
        assert!(!is_llama_bench_binary(Path::new(
            r"C:\bin\llama-server.exe"
        )));
    }
}
