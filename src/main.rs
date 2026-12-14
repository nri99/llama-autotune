use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};

use llama_autotune::apply::apply_to_ruvo_settings;
use llama_autotune::config::{CandidateConfig, LoadMode};
use llama_autotune::gguf::inspect_gguf;
use llama_autotune::hardware::{
    check_ram_sufficiency, detect_hardware, estimate_required_ram_mib, must_use_mmap,
    preflight_check_files, query_available_ram_mib, DEFAULT_MIN_FREE_RAM_MIB,
};
use llama_autotune::output::{
    format_profiles_table, format_trials_table, BenchJsonReport, TuneJsonReport, WinnerJson,
};
use llama_autotune::profile::{
    build_profile_id, default_profile_dir, list_profiles, load_profile, save_profile, SavedProfile,
};
use llama_autotune::runner::{
    is_llama_bench_binary, LlamaBenchRunner, LlamaServerRunner, ServerRunnerOptions,
};
use llama_autotune::scoring::{compute_score, ScoreMode};
use llama_autotune::search::{
    estimate_per_layer_expert_mib, run_search, usable_vram_mib, SearchOptions,
};
use llama_autotune::sweep::{
    append_nightly_log, can_fit_before_deadline, check_competing_processes, check_idle_and_gpu,
    check_system_busy, current_local_clock, discover_models, format_nightly_summary_line,
    format_sweep_table, install_ctrlc_handler, is_cancelled, parse_hhmm, seconds_until_deadline,
    select_largest_model, total_multipart_gguf_bytes, GoalBookkeeping, SweepEntryReport,
    SweepEntryStatus, SweepGoal, SweepJsonReport, SweepState,
};

/// Exit code returned when a run is cleanly skipped because pre-flight / runtime conditions
/// (RAM, busy-file, competing process, user active, GPU busy, or deadline) were not met.
const EXIT_SKIPPED: u8 = 3;

#[derive(Parser, Debug)]
#[command(
    name = "llama-autotune",
    version,
    about = "Find the fastest llama.cpp settings for a GGUF model on your machine"
)]
struct Cli {
    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,

    /// Override the directory where tuned profiles are stored
    #[arg(long, global = true)]
    profile_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Search for the fastest llama.cpp settings within a time budget
    Tune {
        /// Path to llama-server (or llama-bench) executable
        #[arg(long, alias = "llama-server", alias = "binary")]
        server: PathBuf,

        /// Path to the GGUF model file
        #[arg(short, long)]
        model: PathBuf,

        /// Time budget in seconds (e.g. 600 for 10 minutes)
        #[arg(long, default_value_t = 600)]
        budget_secs: u64,

        /// Target context size (-c)
        #[arg(short = 'c', long, default_value_t = 16384)]
        ctx_size: u32,

        /// Scoring profile: agent (default), chat, or bulk
        #[arg(long, value_enum, default_value_t = ScoreMode::Agent)]
        score: ScoreMode,

        /// Minimum free VRAM safety margin in MiB (default: 1024 MiB = 1 GiB)
        #[arg(long, default_value_t = 1024)]
        vram_margin_mib: u64,

        /// Minimum free physical RAM safety margin in MiB (default: 4096 MiB = 4 GiB)
        #[arg(long, default_value_t = DEFAULT_MIN_FREE_RAM_MIB)]
        min_free_ram_mib: u64,

        /// Localhost port to bind llama-server during benchmarking
        #[arg(long, default_value_t = 18111)]
        port: u16,

        /// Target cached context size (tokens) for the agent append test
        #[arg(long, default_value_t = 8192)]
        agent_context: u32,

        /// Tokens to generate per measurement request
        #[arg(long, default_value_t = 64)]
        gen_tokens: u32,

        /// Seed with existing llama-server flags (measured first; search hill-climbs around it)
        #[arg(long, allow_hyphen_values = true)]
        seed_command: Option<String>,

        /// Seed from a previously saved profile JSON file
        #[arg(long)]
        seed_profile: Option<PathBuf>,

        /// Number of repeat measurements per finalist for median & noise-spread verification
        #[arg(long, default_value_t = 3)]
        finalist_repeats: usize,

        /// Do not save the winning profile to disk
        #[arg(long)]
        no_save: bool,
    },

    /// Show saved profiles
    Show {
        /// Optional substring filter matching profile ID, model name, or GPU name
        filter: Option<String>,
    },

    /// Measure one specific llama-server configuration
    Bench {
        /// Path to llama-server executable
        #[arg(long, alias = "llama-server", alias = "binary")]
        server: PathBuf,

        /// Path to the GGUF model file
        #[arg(short, long)]
        model: PathBuf,

        /// Context size hint (used to size the cached agent prompt; also pass -c in extra args if needed)
        #[arg(short = 'c', long, default_value_t = 16384)]
        ctx_size: u32,

        /// Scoring profile: agent (default), chat, or bulk
        #[arg(long, value_enum, default_value_t = ScoreMode::Agent)]
        score: ScoreMode,

        /// Minimum free VRAM safety margin in MiB (0 to disable check)
        #[arg(long, default_value_t = 1024)]
        vram_margin_mib: u64,

        /// Minimum free physical RAM safety margin in MiB (default: 4096 MiB = 4 GiB)
        #[arg(long, default_value_t = DEFAULT_MIN_FREE_RAM_MIB)]
        min_free_ram_mib: u64,

        /// Localhost port to bind llama-server
        #[arg(long, default_value_t = 18111)]
        port: u16,

        /// Target cached context size (tokens) for the agent append test
        #[arg(long, default_value_t = 8192)]
        agent_context: u32,

        /// Tokens to generate per measurement request
        #[arg(long, default_value_t = 64)]
        gen_tokens: u32,

        /// Optional GGML_OP_OFFLOAD_MIN_BATCH env var value
        #[arg(long)]
        op_offload_min_batch: Option<u32>,

        /// Extra flags forwarded directly to llama-server (pass after `--`)
        #[arg(last = true)]
        extra_args: Vec<String>,
    },

    /// On-demand batch tune across one or more GGUF models/directories and context sizes
    Sweep {
        /// Path to llama-server (or llama-bench) executable
        #[arg(long, alias = "llama-server", alias = "binary")]
        server: PathBuf,

        /// One or more GGUF files or directories containing GGUF models
        #[arg(long, required = true, num_args = 1..)]
        models: Vec<PathBuf>,

        /// Context sizes to sweep (comma-separated, e.g. 16384,32768)
        #[arg(long = "ctx", value_delimiter = ',', default_values_t = vec![16384u32, 32768u32])]
        ctx_sizes: Vec<u32>,

        /// Time budget per (model x ctx) run in seconds
        #[arg(long, default_value_t = 900)]
        budget_per_run_secs: u64,

        /// Number of repeat measurements per finalist for median verification (default: 5)
        #[arg(long, default_value_t = 5)]
        repeats: usize,

        /// Scoring profile: agent (default), chat, or bulk
        #[arg(long, value_enum, default_value_t = ScoreMode::Agent)]
        score: ScoreMode,

        /// Minimum free VRAM safety margin in MiB (default: 1024)
        #[arg(long, default_value_t = 1024)]
        vram_margin_mib: u64,

        /// Minimum free physical RAM safety margin in MiB (default: 4096 MiB = 4 GiB)
        #[arg(long, default_value_t = DEFAULT_MIN_FREE_RAM_MIB)]
        min_free_ram_mib: u64,

        /// Localhost port to bind llama-server during benchmarking
        #[arg(long, default_value_t = 18111)]
        port: u16,

        /// Target cached context size (tokens) for the agent append test
        #[arg(long, default_value_t = 8192)]
        agent_context: u32,

        /// Tokens to generate per measurement request
        #[arg(long, default_value_t = 64)]
        gen_tokens: u32,

        /// Optional JSON status file; skips a run if its top-level "phase" is "testing"
        #[arg(long)]
        busy_file: Option<PathBuf>,

        /// Re-measure saved winners and keep them only if they still win (ignores resume skips)
        #[arg(long)]
        recheck: bool,

        /// Ignore any prior sweep resume state and start from the beginning
        #[arg(long)]
        no_resume: bool,

        /// Local wall-clock deadline (HH:MM, 24h) — never start a trial that can't finish before it
        #[arg(long)]
        deadline: Option<String>,

        /// Require user to be idle N minutes (Windows) and external GPU <= 20% before each trial
        #[arg(long)]
        require_idle_mins: Option<u64>,

        /// Goal spec, e.g. 'largest:15' (prioritize largest model until median gen >= 15 tok/s, then weekly recheck)
        #[arg(long)]
        goal: Option<String>,
    },

    /// Explicitly apply saved MoE tuning profiles into a Ruvo settings.json file (creates .bak first)
    Apply {
        /// Path to Ruvo's data/settings.json file
        #[arg(long)]
        ruvo_settings: PathBuf,

        /// Target context size whose saved profiles should be applied (default: 32768)
        #[arg(long = "ctx", default_value_t = 32768)]
        ctx_size: u32,
    },
}

fn main() -> ExitCode {
    install_ctrlc_handler();
    let cli = Cli::parse();
    let profile_dir = cli.profile_dir.unwrap_or_else(default_profile_dir);

    match cli.command {
        Commands::Tune {
            server,
            model,
            budget_secs,
            ctx_size,
            score,
            vram_margin_mib,
            min_free_ram_mib,
            port,
            agent_context,
            gen_tokens,
            seed_command,
            seed_profile,
            finalist_repeats,
            no_save,
        } => {
            if let Err(reason) = preflight_check_files(&server, &model) {
                eprintln!("Pre-flight failed: {reason}");
                return ExitCode::FAILURE;
            }
            if let Some(reason) = check_competing_processes() {
                eprintln!("Skipped: {reason}");
                return ExitCode::from(EXIT_SKIPPED);
            }
            let mut gguf = match inspect_gguf(&model) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("Error inspecting GGUF {}: {e}", model.display());
                    return ExitCode::FAILURE;
                }
            };
            let hw = detect_hardware(&server);
            let total_model_bytes = total_multipart_gguf_bytes(&model);
            gguf.file_size_bytes = total_model_bytes;
            let usable_vram = usable_vram_mib(&hw, vram_margin_mib);

            let seed = if let Some(ref prof_path) = seed_profile {
                match load_profile(prof_path) {
                    Ok(mut p) => {
                        p.winner.ctx_size = ctx_size;
                        Some(p.winner)
                    }
                    Err(e) => {
                        eprintln!("Error loading seed profile {}: {e}", prof_path.display());
                        return ExitCode::FAILURE;
                    }
                }
            } else if let Some(ref seed_cmd) = seed_command {
                match CandidateConfig::from_seed_args(seed_cmd, ctx_size, gguf.is_moe) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        eprintln!("Error parsing --seed-command: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                None
            };
            let effective_ctx_size = seed.as_ref().map(|s| s.ctx_size).unwrap_or(ctx_size);

            if let Some(avail_ram) = query_available_ram_mib() {
                let preflight_mode = if must_use_mmap(
                    total_model_bytes,
                    gguf.block_count,
                    seed.as_ref().and_then(|s| s.n_cpu_moe),
                    usable_vram,
                    effective_ctx_size,
                    hw.total_ram_mib,
                    avail_ram,
                    min_free_ram_mib,
                ) {
                    LoadMode::Mmap
                } else {
                    seed.as_ref().map(|s| s.load_mode).unwrap_or(LoadMode::None)
                };
                let req_ram = estimate_required_ram_mib(
                    total_model_bytes,
                    gguf.block_count,
                    seed.as_ref().and_then(|s| s.n_cpu_moe),
                    usable_vram,
                    effective_ctx_size,
                    hw.total_ram_mib,
                    preflight_mode,
                    min_free_ram_mib,
                );
                if let Err(reason) = check_ram_sufficiency(avail_ram, req_ram, min_free_ram_mib) {
                    eprintln!("Skipped: {reason}");
                    return ExitCode::from(EXIT_SKIPPED);
                }
            }

            if !cli.json {
                println!(
                    "Model: {} (arch={}, layers={}, size={} MiB, {})",
                    gguf.name.as_deref().unwrap_or_else(|| model
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")),
                    gguf.architecture,
                    gguf.block_count,
                    gguf.file_size_mib(),
                    if gguf.is_moe {
                        format!("MoE {}x{}", gguf.expert_count, gguf.expert_used_count)
                    } else {
                        "dense".to_string()
                    }
                );
                if let Some(gpu) = hw.primary_gpu() {
                    println!(
                        "Hardware: {} ({}: {} MiB total, {} MiB free) | RAM: {} MiB | CPU: {} cores",
                        gpu.name,
                        gpu.id,
                        gpu.total_vram_mib,
                        gpu.free_vram_mib,
                        hw.total_ram_mib,
                        hw.cpu_physical_cores
                    );
                } else {
                    println!(
                        "Hardware: CPU-only | RAM: {} MiB | CPU: {} cores",
                        hw.total_ram_mib, hw.cpu_physical_cores
                    );
                }
                println!(
                    "Tuning: score={}, budget={}s, ctx={}, vram_margin={} MiB\n",
                    score.as_str(),
                    budget_secs,
                    ctx_size,
                    vram_margin_mib
                );
            }

            let search_opts = SearchOptions {
                ctx_size: effective_ctx_size,
                score_mode: score,
                budget: Duration::from_secs(budget_secs),
                vram_margin_mib,
                verbose: !cli.json,
                seed,
                finalist_repeats,
                deadline: None,
                require_idle_mins: None,
                busy_file: None,
                check_competing_procs: true,
                min_free_ram_mib,
                total_model_bytes,
                check_live_ram: true,
                fake_available_ram_mib: None,
            };

            let per_layer_expert_mib = if gguf.is_moe {
                estimate_per_layer_expert_mib(&gguf)
            } else {
                0.0
            };

            let outcome = if is_llama_bench_binary(&server) {
                let mut runner = LlamaBenchRunner {
                    bench_path: server.clone(),
                    model_path: model.clone(),
                    prompt_tokens: 512,
                    gen_tokens,
                };
                run_search(&mut runner, &gguf, &hw, &search_opts)
            } else {
                let total_vram_mib = hw.primary_gpu().map(|g| g.total_vram_mib).unwrap_or(0);
                let mut runner = LlamaServerRunner::new(ServerRunnerOptions {
                    server_path: server.clone(),
                    model_path: model.clone(),
                    port,
                    total_vram_mib,
                    vram_margin_mib,
                    per_layer_expert_mib,
                    startup_timeout: Duration::from_secs(120),
                    request_timeout: Duration::from_secs(180),
                    agent_context_tokens: agent_context,
                    gen_tokens,
                });
                run_search(&mut runner, &gguf, &hw, &search_opts)
            };

            let model_filename = model
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf");
            let mut saved_profile_path = None;
            let mut winner_json = None;

            if let Some(win) = outcome.winner() {
                if let (Some(metrics), Some(win_score)) = (&win.metrics, win.score) {
                    let command = win.config.format_command(&server, &model);
                    let server_flags = win.config.to_server_flags();
                    let env_vars = win.config.env_vars();

                    if !no_save {
                        let profile_id = build_profile_id(
                            &gguf,
                            model_filename,
                            &hw.primary_gpu_name(),
                            win.config.ctx_size,
                        );
                        let model_file_stem = model
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(ToOwned::to_owned);
                        let profile = SavedProfile {
                            profile_id,
                            model_name: gguf
                                .name
                                .clone()
                                .unwrap_or_else(|| model_filename.to_string()),
                            model_file_stem,
                            model_file_hash: gguf.file_hash.clone(),
                            model_architecture: gguf.architecture.clone(),
                            is_moe: gguf.is_moe,
                            gpu_name: hw.primary_gpu_name(),
                            ctx_size: win.config.ctx_size,
                            score_mode: score,
                            score: win_score,
                            winner: win.config.clone(),
                            server_flags: server_flags.clone(),
                            env_vars: env_vars.clone(),
                            command: command.clone(),
                            metrics: metrics.clone(),
                            hardware: hw.clone(),
                        };
                        match save_profile(&profile_dir, &profile) {
                            Ok(path) => saved_profile_path = Some(path),
                            Err(e) => eprintln!("Warning: failed to save profile: {e}"),
                        }
                    }

                    winner_json = Some(WinnerJson {
                        trial_index: win.trial_index,
                        score: win_score,
                        config: win.config.clone(),
                        server_flags,
                        env_vars,
                        command,
                        metrics: metrics.clone(),
                    });
                }
            }

            if cli.json {
                let report = TuneJsonReport {
                    model: gguf,
                    hardware: hw,
                    score_mode: score,
                    elapsed_secs: outcome.elapsed_secs,
                    budget_exhausted: outcome.budget_exhausted,
                    trials: outcome.trials,
                    verification: outcome.verification,
                    winner: winner_json,
                    saved_profile_path,
                };
                match serde_json::to_string_pretty(&report) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("Failed to serialize JSON report: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!("\n{}", format_trials_table(&outcome));
                if let Some(v) = &outcome.verification {
                    println!(
                        "Verification ({}x median): {}",
                        v.seed_scores.len(),
                        v.verdict
                    );
                    println!(
                        "  Seed scores:       {:?} -> median {:.2} (spread {:.2})",
                        v.seed_scores
                            .iter()
                            .map(|x| (x * 100.0).round() / 100.0)
                            .collect::<Vec<_>>(),
                        v.seed_median,
                        v.seed_spread
                    );
                    if let (Some(idx), Some(c_med), Some(c_spr)) = (
                        v.challenger_trial_index,
                        v.challenger_median,
                        v.challenger_spread,
                    ) {
                        println!(
                            "  Challenger #{idx}:     {:?} -> median {:.2} (spread {:.2})",
                            v.challenger_scores
                                .iter()
                                .map(|x| (x * 100.0).round() / 100.0)
                                .collect::<Vec<_>>(),
                            c_med,
                            c_spr
                        );
                    }
                    println!();
                }
                if let Some(w) = &winner_json {
                    println!("Winner (trial #{}, score {:.2}):", w.trial_index, w.score);
                    println!("  {}\n", w.command);
                    if let Some(p) = &saved_profile_path {
                        println!("Saved profile: {}", p.display());
                    }
                } else {
                    eprintln!("No candidate succeeded within the time budget.");
                    return ExitCode::FAILURE;
                }
            }

            ExitCode::SUCCESS
        }

        Commands::Show { filter } => {
            let profiles = match list_profiles(&profile_dir) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error reading profiles from {}: {e}", profile_dir.display());
                    return ExitCode::FAILURE;
                }
            };
            let filtered: Vec<(PathBuf, SavedProfile)> = match filter {
                Some(ref q) => {
                    let ql = q.to_ascii_lowercase();
                    profiles
                        .into_iter()
                        .filter(|(_, p)| {
                            p.profile_id.to_ascii_lowercase().contains(&ql)
                                || p.model_name.to_ascii_lowercase().contains(&ql)
                                || p.gpu_name.to_ascii_lowercase().contains(&ql)
                        })
                        .collect()
                }
                None => profiles,
            };

            if cli.json {
                let items: Vec<&SavedProfile> = filtered.iter().map(|(_, p)| p).collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".into())
                );
            } else {
                print!("{}", format_profiles_table(&filtered));
                if filtered.len() == 1 {
                    let (path, p) = &filtered[0];
                    println!("\nCommand:\n  {}", p.command);
                    println!("File: {}", path.display());
                }
            }
            ExitCode::SUCCESS
        }

        Commands::Bench {
            server,
            model,
            ctx_size,
            score,
            vram_margin_mib,
            min_free_ram_mib,
            port,
            agent_context,
            gen_tokens,
            op_offload_min_batch,
            mut extra_args,
        } => {
            if let Err(reason) = preflight_check_files(&server, &model) {
                eprintln!("Pre-flight failed: {reason}");
                return ExitCode::FAILURE;
            }
            if let Some(reason) = check_competing_processes() {
                eprintln!("Skipped: {reason}");
                return ExitCode::from(EXIT_SKIPPED);
            }
            let mut gguf = match inspect_gguf(&model) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("Error inspecting GGUF {}: {e}", model.display());
                    return ExitCode::FAILURE;
                }
            };
            let hw = detect_hardware(&server);
            let total_model_bytes = total_multipart_gguf_bytes(&model);
            gguf.file_size_bytes = total_model_bytes;
            let usable_vram = usable_vram_mib(&hw, vram_margin_mib);

            // Ensure `-c` is forwarded to llama-server; if the user already passed `-c` in
            // extra_args, honor that value as the effective context size.
            let mut effective_ctx_size = ctx_size;
            if let Some(pos) = extra_args
                .iter()
                .position(|a| a == "-c" || a == "--ctx-size")
            {
                if let Some(val) = extra_args.get(pos + 1).and_then(|v| v.parse::<u32>().ok()) {
                    effective_ctx_size = val;
                }
            } else {
                extra_args.push("-c".into());
                extra_args.push(ctx_size.to_string());
            }

            if let Some(avail_ram) = query_available_ram_mib() {
                let ncmoe = extra_args
                    .iter()
                    .position(|a| a == "--n-cpu-moe" || a == "-ncmoe")
                    .and_then(|pos| extra_args.get(pos + 1))
                    .and_then(|v| v.parse::<u32>().ok());
                let bench_load_mode = extra_args
                    .iter()
                    .position(|a| a == "--load-mode" || a == "-lm")
                    .and_then(|pos| extra_args.get(pos + 1))
                    .map(|v| {
                        if v.eq_ignore_ascii_case("none") {
                            LoadMode::None
                        } else {
                            LoadMode::Mmap
                        }
                    })
                    .unwrap_or(LoadMode::Mmap);
                let req_ram = estimate_required_ram_mib(
                    total_model_bytes,
                    gguf.block_count,
                    ncmoe,
                    usable_vram,
                    effective_ctx_size,
                    hw.total_ram_mib,
                    bench_load_mode,
                    min_free_ram_mib,
                );
                if let Err(reason) = check_ram_sufficiency(avail_ram, req_ram, min_free_ram_mib) {
                    eprintln!("Skipped: {reason}");
                    return ExitCode::from(EXIT_SKIPPED);
                }
            }

            let mut env_vars = BTreeMap::new();
            if let Some(mb) = op_offload_min_batch {
                env_vars.insert("GGML_OP_OFFLOAD_MIN_BATCH".into(), mb.to_string());
            }

            let total_vram_mib = hw.primary_gpu().map(|g| g.total_vram_mib).unwrap_or(0);
            let per_layer_expert_mib = if gguf.is_moe {
                estimate_per_layer_expert_mib(&gguf)
            } else {
                0.0
            };
            let runner = LlamaServerRunner::new(ServerRunnerOptions {
                server_path: server,
                model_path: model,
                port,
                total_vram_mib,
                vram_margin_mib,
                per_layer_expert_mib,
                startup_timeout: Duration::from_secs(120),
                request_timeout: Duration::from_secs(180),
                agent_context_tokens: agent_context,
                gen_tokens,
            });

            match runner.measure_flags(&extra_args, &env_vars, effective_ctx_size) {
                Ok(metrics) => {
                    let score_val = compute_score(&metrics, score);
                    if cli.json {
                        let report = BenchJsonReport {
                            model: gguf,
                            hardware: hw,
                            ctx_size: effective_ctx_size,
                            score_mode: score,
                            score: score_val,
                            flags: extra_args,
                            env_vars,
                            metrics,
                        };
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
                        );
                    } else {
                        let app = metrics
                            .agent_append_ms
                            .map(|ms| format!("{ms:.1} ms"))
                            .unwrap_or_else(|| "n/a".into());
                        println!("Cold PP:      {:.1} tok/s", metrics.cold_pp_tps);
                        println!("Generation:   {:.1} tok/s", metrics.gen_tps);
                        println!("Agent append: {app}");
                        if let Some(vram) = metrics.free_vram_mib_loaded {
                            println!("Free VRAM:    {vram} MiB (loaded)");
                        }
                        println!("Score ({}):  {:.2}", score.as_str(), score_val);
                    }
                    ExitCode::SUCCESS
                }
                Err(fail) => {
                    eprintln!("Benchmark failed ({:?}): {}", fail.kind, fail.message);
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Sweep {
            server,
            models,
            ctx_sizes,
            budget_per_run_secs,
            repeats,
            score,
            vram_margin_mib,
            min_free_ram_mib,
            port,
            agent_context,
            gen_tokens,
            busy_file,
            recheck,
            no_resume,
            deadline,
            require_idle_mins,
            goal,
        } => {
            let clock = current_local_clock();
            let nightly_log_file = format!("nightly-{}.log", clock.date_ymd);

            if !server.is_file() {
                eprintln!(
                    "Pre-flight failed: llama-server binary not found: {}",
                    server.display()
                );
                return ExitCode::FAILURE;
            }
            match std::process::Command::new(&server)
                .arg("--version")
                .output()
            {
                Ok(out) if out.status.success() => {}
                Ok(out) => {
                    eprintln!(
                        "Pre-flight failed: {} --version exited with status {}",
                        server.display(),
                        out.status
                    );
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!(
                        "Pre-flight failed: could not execute {} --version: {e}",
                        server.display()
                    );
                    return ExitCode::FAILURE;
                }
            }

            let deadline_instant = match deadline {
                Some(ref hhmm) => match parse_hhmm(hhmm) {
                    Ok((th, tm)) => {
                        let secs =
                            seconds_until_deadline(clock.hour, clock.minute, clock.second, th, tm);
                        Some(Instant::now() + Duration::from_secs(secs))
                    }
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };

            let parsed_goal = match goal {
                Some(ref g) => match SweepGoal::parse(g) {
                    Ok(sg) => Some(sg),
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };

            let discovered = match discover_models(&models) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Error discovering models: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if discovered.is_empty() {
                eprintln!("No GGUF models found in the provided --models paths.");
                return ExitCode::FAILURE;
            }

            let mut inspected: Vec<(PathBuf, llama_autotune::gguf::GgufInfo, u64)> = Vec::new();
            for p in discovered {
                match inspect_gguf(&p) {
                    Ok(mut info) => {
                        let total_bytes = total_multipart_gguf_bytes(&p);
                        info.file_size_bytes = total_bytes;
                        inspected.push((p, info, total_bytes));
                    }
                    Err(e) => {
                        eprintln!("Skipping unreadable GGUF {}: {e}", p.display());
                    }
                }
            }
            if inspected.is_empty() {
                eprintln!("No readable GGUF models found.");
                return ExitCode::FAILURE;
            }

            let goal_model_path: Option<PathBuf> = if parsed_goal.is_some() {
                if let Some(largest_idx) = select_largest_model(&inspected) {
                    let largest = inspected.remove(largest_idx);
                    let path_clone = largest.0.clone();
                    inspected.insert(0, largest);
                    Some(path_clone)
                } else {
                    None
                }
            } else {
                None
            };

            let hw = detect_hardware(&server);
            let total_vram_mib = hw.primary_gpu().map(|g| g.total_vram_mib).unwrap_or(0);
            let usable_vram = usable_vram_mib(&hw, vram_margin_mib);
            let mut state = if no_resume {
                SweepState::default()
            } else {
                SweepState::load(&profile_dir)
            };

            let total_jobs = inspected.len() * ctx_sizes.len();
            let mut completed_jobs = 0usize;
            let mut ran_jobs = 0usize;
            let mut skipped_conditions = 0usize;
            let mut entries = Vec::new();
            let mut interrupted = false;

            if !cli.json {
                println!(
                    "Sweep ({}): {} model(s) x {} ctx {:?} = {} run(s) | budget={}s/run | repeats={} | margin={} MiB\n",
                    clock.date_ymd,
                    inspected.len(),
                    ctx_sizes.len(),
                    ctx_sizes,
                    total_jobs,
                    budget_per_run_secs,
                    repeats,
                    vram_margin_mib
                );
            }
            let _ = append_nightly_log(
                &profile_dir,
                &nightly_log_file,
                &format!(
                    "=== Sweep start {} {:02}:{:02}:{:02} | {} model(s) x {:?} ===",
                    clock.date_ymd,
                    clock.hour,
                    clock.minute,
                    clock.second,
                    inspected.len(),
                    ctx_sizes
                ),
            );

            'outer: for (model_path, gguf, total_model_bytes) in &inspected {
                let model_filename = model_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf");
                let model_file_stem = model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned);
                let display_name = gguf
                    .name
                    .clone()
                    .unwrap_or_else(|| model_filename.to_string());
                let is_goal_model = goal_model_path.as_ref() == Some(model_path);

                for &ctx_size in &ctx_sizes {
                    if is_cancelled() {
                        interrupted = true;
                        break 'outer;
                    }

                    if let Some(dl) = deadline_instant {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if !can_fit_before_deadline(rem, 90) {
                            interrupted = true;
                            skipped_conditions += 1;
                            let msg = "stopped cleanly at --deadline".to_string();
                            if !cli.json {
                                eprintln!("[sweep] {msg}");
                            }
                            let _ = append_nightly_log(&profile_dir, &nightly_log_file, &msg);
                            break 'outer;
                        }
                    }

                    if let Some(reason) = check_idle_and_gpu(require_idle_mins) {
                        interrupted = true;
                        skipped_conditions += 1;
                        let msg = format!("stopping for the night: {reason}");
                        if !cli.json {
                            eprintln!("[sweep] {msg}");
                        }
                        let _ = append_nightly_log(&profile_dir, &nightly_log_file, &msg);
                        break 'outer;
                    }

                    let profile_id =
                        build_profile_id(gguf, model_filename, &hw.primary_gpu_name(), ctx_size);
                    let existing_profile_path = profile_dir.join(format!("{profile_id}.json"));
                    let existing_profile = load_profile(&existing_profile_path).ok();

                    let mut force_goal_run = false;
                    if is_goal_model {
                        if let Some(sg) = parsed_goal {
                            let need_reset = state
                                .goal
                                .as_ref()
                                .map(|g| g.model_key != profile_id)
                                .unwrap_or(true);
                            if need_reset {
                                state.goal = Some(GoalBookkeeping {
                                    model_key: profile_id.clone(),
                                    model_name: display_name.clone(),
                                    ctx_size,
                                    target_gen_tps: sg.target_gen_tps,
                                    goal_reached: false,
                                    best_gen_tps: existing_profile
                                        .as_ref()
                                        .map(|p| p.metrics.gen_tps)
                                        .unwrap_or(0.0),
                                    winning_command: existing_profile
                                        .as_ref()
                                        .map(|p| p.command.clone()),
                                    last_recheck_date: None,
                                    last_recheck_epoch_day: None,
                                });
                            }
                            let bk = state.goal.as_mut().unwrap();
                            bk.target_gen_tps = sg.target_gen_tps;
                            if bk.model_key == profile_id && !recheck {
                                if !bk.should_run_tonight(clock.epoch_day) {
                                    completed_jobs += 1;
                                    let note = format!(
                                        "goal reached ({:.1} >= {:.0} tok/s; weekly recheck not due)",
                                        bk.best_gen_tps, bk.target_gen_tps
                                    );
                                    if !cli.json {
                                        println!("[sweep] {display_name} @ c={ctx_size}: {note}");
                                    }
                                    entries.push(SweepEntryReport {
                                        model_path: model_path.clone(),
                                        model_name: display_name.clone(),
                                        ctx_size,
                                        status: SweepEntryStatus::ResumedSkip,
                                        score: existing_profile.as_ref().map(|p| p.score),
                                        cold_pp_tps: existing_profile
                                            .as_ref()
                                            .map(|p| p.metrics.cold_pp_tps),
                                        gen_tps: Some(bk.best_gen_tps),
                                        command: bk.winning_command.clone(),
                                        profile_path: existing_profile
                                            .as_ref()
                                            .map(|_| existing_profile_path.clone()),
                                        note,
                                    });
                                    continue;
                                } else {
                                    force_goal_run = true;
                                }
                            }
                        }
                    }

                    if !recheck && !force_goal_run && state.is_completed(&profile_id) {
                        completed_jobs += 1;
                        if !cli.json {
                            println!("[sweep] resuming: skipping already-completed {display_name} @ c={ctx_size}");
                        }
                        entries.push(SweepEntryReport {
                            model_path: model_path.clone(),
                            model_name: display_name.clone(),
                            ctx_size,
                            status: SweepEntryStatus::ResumedSkip,
                            score: existing_profile.as_ref().map(|p| p.score),
                            cold_pp_tps: existing_profile.as_ref().map(|p| p.metrics.cold_pp_tps),
                            gen_tps: existing_profile.as_ref().map(|p| p.metrics.gen_tps),
                            command: existing_profile.as_ref().map(|p| p.command.clone()),
                            profile_path: existing_profile
                                .as_ref()
                                .map(|_| existing_profile_path.clone()),
                            note: "completed in prior sweep".into(),
                        });
                        continue;
                    }

                    if let Some(reason) = check_system_busy(busy_file.as_deref()) {
                        skipped_conditions += 1;
                        if !cli.json {
                            eprintln!("[sweep] SKIPPING {display_name} @ c={ctx_size}: {reason}");
                        }
                        let _ = append_nightly_log(
                            &profile_dir,
                            &nightly_log_file,
                            &format!("SKIP {display_name} c={ctx_size}: {reason}"),
                        );
                        entries.push(SweepEntryReport {
                            model_path: model_path.clone(),
                            model_name: display_name.clone(),
                            ctx_size,
                            status: SweepEntryStatus::SkippedBusy,
                            score: existing_profile.as_ref().map(|p| p.score),
                            cold_pp_tps: existing_profile.as_ref().map(|p| p.metrics.cold_pp_tps),
                            gen_tps: existing_profile.as_ref().map(|p| p.metrics.gen_tps),
                            command: existing_profile.as_ref().map(|p| p.command.clone()),
                            profile_path: existing_profile
                                .as_ref()
                                .map(|_| existing_profile_path.clone()),
                            note: reason,
                        });
                        continue;
                    }

                    let seed = existing_profile.as_ref().map(|p| {
                        let mut cfg = p.winner.clone();
                        cfg.ctx_size = ctx_size;
                        cfg
                    });

                    // Pre-flight RAM check before loading this model (uses mmap working-set
                    // allowance automatically when model weights exceed available RAM)
                    if let Some(avail_ram) = query_available_ram_mib() {
                        let preflight_mode = if must_use_mmap(
                            *total_model_bytes,
                            gguf.block_count,
                            seed.as_ref().and_then(|s| s.n_cpu_moe),
                            usable_vram,
                            ctx_size,
                            hw.total_ram_mib,
                            avail_ram,
                            min_free_ram_mib,
                        ) {
                            LoadMode::Mmap
                        } else {
                            seed.as_ref().map(|s| s.load_mode).unwrap_or(LoadMode::None)
                        };
                        let req_ram = estimate_required_ram_mib(
                            *total_model_bytes,
                            gguf.block_count,
                            seed.as_ref().and_then(|s| s.n_cpu_moe),
                            usable_vram,
                            ctx_size,
                            hw.total_ram_mib,
                            preflight_mode,
                            min_free_ram_mib,
                        );
                        if let Err(reason) =
                            check_ram_sufficiency(avail_ram, req_ram, min_free_ram_mib)
                        {
                            skipped_conditions += 1;
                            if !cli.json {
                                eprintln!(
                                    "[sweep] SKIPPING {display_name} @ c={ctx_size}: {reason}"
                                );
                            }
                            let _ = append_nightly_log(
                                &profile_dir,
                                &nightly_log_file,
                                &format!("SKIP {display_name} c={ctx_size}: {reason}"),
                            );
                            entries.push(SweepEntryReport {
                                model_path: model_path.clone(),
                                model_name: display_name.clone(),
                                ctx_size,
                                status: SweepEntryStatus::SkippedBusy,
                                score: existing_profile.as_ref().map(|p| p.score),
                                cold_pp_tps: existing_profile
                                    .as_ref()
                                    .map(|p| p.metrics.cold_pp_tps),
                                gen_tps: existing_profile.as_ref().map(|p| p.metrics.gen_tps),
                                command: existing_profile.as_ref().map(|p| p.command.clone()),
                                profile_path: existing_profile
                                    .as_ref()
                                    .map(|_| existing_profile_path.clone()),
                                note: reason,
                            });
                            continue;
                        }
                    }

                    if !cli.json {
                        println!(
                            "[sweep] running {display_name} @ c={ctx_size} ({})",
                            if seed.is_some() {
                                if recheck {
                                    "recheck saved winner"
                                } else {
                                    "seeded from saved profile"
                                }
                            } else {
                                "fresh VRAM-math start"
                            }
                        );
                    }

                    let search_opts = SearchOptions {
                        ctx_size,
                        score_mode: score,
                        budget: Duration::from_secs(budget_per_run_secs),
                        vram_margin_mib,
                        verbose: !cli.json,
                        seed,
                        finalist_repeats: repeats,
                        deadline: deadline_instant,
                        require_idle_mins,
                        busy_file: busy_file.clone(),
                        check_competing_procs: true,
                        min_free_ram_mib,
                        total_model_bytes: *total_model_bytes,
                        check_live_ram: true,
                        fake_available_ram_mib: None,
                    };
                    let per_layer_expert_mib = if gguf.is_moe {
                        estimate_per_layer_expert_mib(gguf)
                    } else {
                        0.0
                    };

                    let outcome = if is_llama_bench_binary(&server) {
                        let mut runner = LlamaBenchRunner {
                            bench_path: server.clone(),
                            model_path: model_path.clone(),
                            prompt_tokens: 512,
                            gen_tokens,
                        };
                        run_search(&mut runner, gguf, &hw, &search_opts)
                    } else {
                        let mut runner = LlamaServerRunner::new(ServerRunnerOptions {
                            server_path: server.clone(),
                            model_path: model_path.clone(),
                            port,
                            total_vram_mib,
                            vram_margin_mib,
                            per_layer_expert_mib,
                            startup_timeout: Duration::from_secs(120),
                            request_timeout: Duration::from_secs(180),
                            agent_context_tokens: agent_context,
                            gen_tokens,
                        });
                        run_search(&mut runner, gguf, &hw, &search_opts)
                    };

                    if is_cancelled() {
                        interrupted = true;
                        entries.push(SweepEntryReport {
                            model_path: model_path.clone(),
                            model_name: display_name.clone(),
                            ctx_size,
                            status: SweepEntryStatus::Cancelled,
                            score: None,
                            cold_pp_tps: None,
                            gen_tps: None,
                            command: None,
                            profile_path: None,
                            note: "interrupted by Ctrl+C".into(),
                        });
                        break 'outer;
                    }

                    let early_stop_reason = outcome.stop_reason.clone();

                    if let Some(win) = outcome.winner() {
                        if let (Some(metrics), Some(win_score)) = (&win.metrics, win.score) {
                            let command = win.config.format_command(&server, model_path);
                            let profile = SavedProfile {
                                profile_id: profile_id.clone(),
                                model_name: display_name.clone(),
                                model_file_stem: model_file_stem.clone(),
                                model_file_hash: gguf.file_hash.clone(),
                                model_architecture: gguf.architecture.clone(),
                                is_moe: gguf.is_moe,
                                gpu_name: hw.primary_gpu_name(),
                                ctx_size: win.config.ctx_size,
                                score_mode: score,
                                score: win_score,
                                server_flags: win.config.to_server_flags(),
                                env_vars: win.config.env_vars(),
                                command: command.clone(),
                                winner: win.config.clone(),
                                metrics: metrics.clone(),
                                hardware: hw.clone(),
                            };
                            let saved_path = save_profile(&profile_dir, &profile).ok();

                            if is_goal_model {
                                if let Some(bk) = state.goal.as_mut() {
                                    if bk.model_key == profile_id {
                                        bk.record_outcome(
                                            metrics.gen_tps,
                                            Some(command.clone()),
                                            &clock.date_ymd,
                                            clock.epoch_day,
                                        );
                                    }
                                }
                            }

                            let (status, note) = match &outcome.verification {
                                Some(v) if v.seed_is_optimal => {
                                    (SweepEntryStatus::KeptSeed, v.verdict.clone())
                                }
                                Some(v) => (SweepEntryStatus::Tuned, v.verdict.clone()),
                                None => (SweepEntryStatus::Tuned, "tuned".into()),
                            };

                            state.mark_completed(profile_id);
                            let _ = state.save(&profile_dir);
                            completed_jobs += 1;
                            ran_jobs += 1;

                            let summary_line = format_nightly_summary_line(
                                &clock.date_ymd,
                                &display_name,
                                ctx_size,
                                Some(metrics.gen_tps),
                                if is_goal_model {
                                    parsed_goal.map(|g| g.target_gen_tps)
                                } else {
                                    None
                                },
                                &note,
                            );
                            let _ =
                                append_nightly_log(&profile_dir, &nightly_log_file, &summary_line);
                            let _ = append_nightly_log(
                                &profile_dir,
                                "nightly-summary.log",
                                &summary_line,
                            );

                            entries.push(SweepEntryReport {
                                model_path: model_path.clone(),
                                model_name: display_name.clone(),
                                ctx_size,
                                status,
                                score: Some(win_score),
                                cold_pp_tps: Some(metrics.cold_pp_tps),
                                gen_tps: Some(metrics.gen_tps),
                                command: Some(command),
                                profile_path: saved_path,
                                note,
                            });

                            if let Some(reason) = early_stop_reason {
                                interrupted = true;
                                let _ = append_nightly_log(
                                    &profile_dir,
                                    &nightly_log_file,
                                    &format!("STOPPED: {reason}"),
                                );
                                break 'outer;
                            }
                            continue;
                        }
                    }

                    entries.push(SweepEntryReport {
                        model_path: model_path.clone(),
                        model_name: display_name.clone(),
                        ctx_size,
                        status: SweepEntryStatus::Failed,
                        score: None,
                        cold_pp_tps: None,
                        gen_tps: None,
                        command: None,
                        profile_path: None,
                        note: early_stop_reason
                            .clone()
                            .unwrap_or_else(|| "no candidate succeeded".into()),
                    });

                    if early_stop_reason.is_some() {
                        interrupted = true;
                        break 'outer;
                    }
                }
            }

            if !interrupted && completed_jobs == total_jobs {
                state.completed.clear();
            }
            let _ = state.save(&profile_dir);

            if cli.json {
                let report = SweepJsonReport {
                    total_jobs,
                    completed_jobs,
                    interrupted,
                    entries,
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!("\n{}", format_sweep_table(&entries));
                if interrupted {
                    println!(
                        "Sweep interrupted ({completed_jobs}/{total_jobs} done). Re-run the same command to resume."
                    );
                }
            }

            if is_cancelled() {
                ExitCode::FAILURE
            } else if ran_jobs == 0 && skipped_conditions > 0 {
                ExitCode::from(EXIT_SKIPPED)
            } else if interrupted {
                // Ran at least one job, then stopped cleanly for deadline/idle/RAM
                ExitCode::SUCCESS
            } else {
                ExitCode::SUCCESS
            }
        }

        Commands::Apply {
            ruvo_settings,
            ctx_size,
        } => match apply_to_ruvo_settings(&ruvo_settings, &profile_dir, ctx_size) {
            Ok(report) => {
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
                    );
                } else {
                    println!("Backup written: {}", report.backup_path.display());
                    println!(
                        "Updated {} with {} MoE profile(s) for ctx={}:",
                        report.settings_path.display(),
                        report.applied.len(),
                        report.ctx_size
                    );
                    for entry in &report.applied {
                        println!(
                            "  {} -> cpuMoe={}, cacheMib={}",
                            entry.model_stem, entry.cpu_moe, entry.cache_mib
                        );
                    }
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!(
                    "Error applying profiles to {}: {e}",
                    ruvo_settings.display()
                );
                ExitCode::FAILURE
            }
        },
    }
}
