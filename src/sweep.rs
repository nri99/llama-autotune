use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};

use crate::gguf::GgufInfo;
use crate::hardware::{get_user_idle_secs, query_gpu_utilization_pct};

static CANCELLED: AtomicBool = AtomicBool::new(false);
static ACTIVE_CHILD_PID: Mutex<Option<u32>> = Mutex::new(None);
static IDLE_LINUX_NOTED: AtomicBool = AtomicBool::new(false);

/// Install a Ctrl+C handler that sets the cancellation flag and kills any active `llama-server`
/// child process immediately so sweeps stop cleanly and can resume on the next run.
pub fn install_ctrlc_handler() {
    let _ = ctrlc::set_handler(|| {
        CANCELLED.store(true, Ordering::SeqCst);
        eprintln!("\nCtrl+C received: stopping active llama-server and saving resume state...");
        kill_active_child();
    });
}

pub fn is_cancelled() -> bool {
    CANCELLED.load(Ordering::SeqCst)
}

pub fn reset_cancelled() {
    CANCELLED.store(false, Ordering::SeqCst);
}

pub fn set_active_child_pid(pid: Option<u32>) {
    if let Ok(mut guard) = ACTIVE_CHILD_PID.lock() {
        *guard = pid;
    }
}

fn kill_active_child() {
    let pid = ACTIVE_CHILD_PID.lock().ok().and_then(|mut g| g.take());
    if let Some(pid) = pid {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/F"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
        #[cfg(not(windows))]
        {
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

/// Discover GGUF model files from a list of files and/or directories (recursively).
///
/// For multi-part GGUF splits (`*-00001-of-00004.gguf`, `*-00002-of-00004.gguf`, ...),
/// ONLY the primary `-00001-of-` file is included; secondary parts are skipped.
pub fn discover_models(inputs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let mut found = BTreeSet::new();
    for input in inputs {
        if input.is_file() {
            maybe_add_gguf(input, &mut found);
        } else if input.is_dir() {
            walk_dir_for_ggufs(input, &mut found)?;
        }
    }
    Ok(found.into_iter().collect())
}

fn walk_dir_for_ggufs(dir: &Path, out: &mut BTreeSet<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            walk_dir_for_ggufs(&path, out)?;
        } else if path.is_file() {
            maybe_add_gguf(&path, out);
        }
    }
    Ok(())
}

fn maybe_add_gguf(path: &Path, out: &mut BTreeSet<PathBuf>) {
    let is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if !is_gguf {
        return;
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    if is_secondary_multipart_gguf(name) {
        return;
    }
    out.insert(path.to_path_buf());
}

/// Returns `true` if `filename` matches a GGUF multi-part split (`-<digits>-of-<digits>.gguf`)
/// whose part number is greater than 1 (e.g. `-00002-of-00004.gguf`).
/// Primary parts (`-00001-of-...`) and non-split files return `false`.
pub fn is_secondary_multipart_gguf(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".gguf") else {
        return false;
    };
    let Some(of_pos) = stem.rfind("-of-") else {
        return false;
    };
    let total_part = &stem[of_pos + 4..];
    if total_part.is_empty() || !total_part.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let before_of = &stem[..of_pos];
    let Some(dash_pos) = before_of.rfind('-') else {
        return false;
    };
    let part_str = &before_of[dash_pos + 1..];
    if part_str.is_empty() || !part_str.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    match part_str.parse::<u32>() {
        Ok(part_num) => part_num > 1,
        Err(_) => false,
    }
}

/// Check an optional JSON busy file: if top-level `"phase"` equals `"testing"` (case-insensitive),
/// returns `Some(reason)` so the sweep skips safely.
pub fn check_busy_file(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&text).ok()?;
    let phase = val.get("phase")?.as_str()?;
    if phase.eq_ignore_ascii_case("testing") {
        Some(format!(
            "busy file {} reports phase=\"testing\"",
            path.display()
        ))
    } else {
        None
    }
}

/// Check if any competing `llama-server` or `magnitude` process is currently running.
pub fn check_competing_processes() -> Option<String> {
    let mut sys = System::new();
    sys.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
    let my_pid = std::process::id();
    for (pid, proc_) in sys.processes() {
        if pid.as_u32() == my_pid {
            continue;
        }
        let name = proc_.name().to_string_lossy().to_ascii_lowercase();
        if name.contains("llama-server") || name.contains("magnitude") {
            return Some(format!(
                "competing process running: {} (pid {})",
                proc_.name().to_string_lossy(),
                pid.as_u32()
            ));
        }
    }
    None
}

/// Combined safety check before each sweep run.
pub fn check_system_busy(busy_file: Option<&Path>) -> Option<String> {
    if let Some(bf) = busy_file {
        if let Some(reason) = check_busy_file(bf) {
            return Some(reason);
        }
    }
    check_competing_processes()
}

/// GPU utilization threshold (%) above which another process is considered using the GPU.
pub const GPU_BUSY_THRESHOLD_PCT: f64 = 20.0;

/// Check user idle time (`--require-idle-mins`) and external GPU utilization (> 20%) before
/// starting a candidate measurement. Returns `Some(reason)` if we should stop for the night.
pub fn check_idle_and_gpu(require_idle_mins: Option<u64>) -> Option<String> {
    let min_mins = require_idle_mins?;
    let required_secs = min_mins.saturating_mul(60);

    match get_user_idle_secs() {
        Some(idle_secs) => {
            if idle_secs < required_secs {
                return Some(format!(
                    "user active (idle {idle_secs}s < required {required_secs}s / {min_mins}m)"
                ));
            }
        }
        None => {
            if !IDLE_LINUX_NOTED.swap(true, Ordering::SeqCst) {
                eprintln!(
                    "Note: --require-idle-mins user-idle check is not supported on this platform; skipping idle check."
                );
            }
        }
    }

    if let Some(util_pct) = query_gpu_utilization_pct() {
        if util_pct > GPU_BUSY_THRESHOLD_PCT {
            return Some(format!(
                "GPU busy with another process ({util_pct:.1}% > {GPU_BUSY_THRESHOLD_PCT:.0}%)"
            ));
        }
    }

    None
}

/// Parse a local `HH:MM` deadline string (24-hour clock, `00:00`..=`23:59`).
pub fn parse_hhmm(input: &str) -> Result<(u32, u32), String> {
    let (h_str, m_str) = input
        .trim()
        .split_once(':')
        .ok_or_else(|| format!("invalid --deadline '{input}', expected HH:MM"))?;
    let hh: u32 = h_str
        .parse()
        .map_err(|_| format!("invalid hour in --deadline '{input}'"))?;
    let mm: u32 = m_str
        .parse()
        .map_err(|_| format!("invalid minute in --deadline '{input}'"))?;
    if hh > 23 || mm > 59 {
        return Err(format!(
            "--deadline '{input}' out of range (expected 00:00..=23:59)"
        ));
    }
    Ok((hh, mm))
}

/// Pure fixed-clock calculation of seconds from `(now_hh, now_mm, now_ss)` until the next
/// occurrence of `(target_hh, target_mm)` (wrapping across midnight if target <= now).
pub fn seconds_until_deadline(
    now_hh: u32,
    now_mm: u32,
    now_ss: u32,
    target_hh: u32,
    target_mm: u32,
) -> u64 {
    let now_secs = (now_hh as u64) * 3600 + (now_mm as u64) * 60 + (now_ss as u64);
    let target_secs = (target_hh as u64) * 3600 + (target_mm as u64) * 60;
    if target_secs > now_secs {
        target_secs - now_secs
    } else {
        86_400 - now_secs + target_secs
    }
}

/// Returns `true` if `remaining` time before deadline can safely fit a measurement estimated to
/// take `estimated_trial_secs`.
pub fn can_fit_before_deadline(remaining: Duration, estimated_trial_secs: u64) -> bool {
    remaining >= Duration::from_secs(estimated_trial_secs)
}

#[derive(Debug, Clone)]
pub struct LocalClock {
    pub date_ymd: String,
    pub epoch_day: u64,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

/// Read current local wall-clock date and time.
pub fn current_local_clock() -> LocalClock {
    let epoch_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let epoch_day = epoch_secs / 86_400;

    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTimeWin {
            w_year: u16,
            w_month: u16,
            w_day_of_week: u16,
            w_day: u16,
            w_hour: u16,
            w_minute: u16,
            w_second: u16,
            w_milliseconds: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
        }
        let mut st = SystemTimeWin {
            w_year: 0,
            w_month: 0,
            w_day_of_week: 0,
            w_day: 0,
            w_hour: 0,
            w_minute: 0,
            w_second: 0,
            w_milliseconds: 0,
        };
        unsafe { GetLocalTime(&mut st) };
        LocalClock {
            date_ymd: format!("{:04}-{:02}-{:02}", st.w_year, st.w_month, st.w_day),
            epoch_day,
            hour: st.w_hour as u32,
            minute: st.w_minute as u32,
            second: st.w_second as u32,
        }
    }
    #[cfg(not(windows))]
    {
        // UTC fallback on non-Windows without adding chrono/time crates
        let rem = epoch_secs % 86_400;
        let hour = (rem / 3600) as u32;
        let minute = ((rem % 3600) / 60) as u32;
        let second = (rem % 60) as u32;
        let days = epoch_day as i64;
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
        LocalClock {
            date_ymd: format!("{year:04}-{m:02}-{d:02}"),
            epoch_day,
            hour,
            minute,
            second,
        }
    }
}

/// Goal specification such as `--goal largest:15`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepGoal {
    pub target_gen_tps: f64,
}

impl SweepGoal {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let (kind, val) = spec
            .trim()
            .split_once(':')
            .ok_or_else(|| format!("invalid --goal '{spec}', expected e.g. 'largest:15'"))?;
        if !kind.eq_ignore_ascii_case("largest") {
            return Err(format!(
                "unsupported --goal selector '{kind}' (supported: 'largest:<tok/s>')"
            ));
        }
        let target: f64 = val
            .parse()
            .map_err(|_| format!("invalid target tok/s in --goal '{spec}'"))?;
        if target <= 0.0 {
            return Err("--goal target tok/s must be positive".into());
        }
        Ok(Self {
            target_gen_tps: target,
        })
    }
}

/// Parse a GGUF `general.size_label` (e.g. `"35B-A3B"`, `"7.5B"`, `"500M"`, `"8x7B"`, `"512x56B"`)
/// into total parameter count.
pub fn parse_size_label_params(label: &str) -> Option<u64> {
    let trimmed = label.trim();
    let token = trimmed.split(['-', '_', ' ']).next()?;
    if token.len() < 2 {
        return None;
    }
    let (num_str, mult) = match token.chars().last()?.to_ascii_uppercase() {
        'B' => (&token[..token.len() - 1], 1_000_000_000.0_f64),
        'M' => (&token[..token.len() - 1], 1_000_000.0_f64),
        'K' => (&token[..token.len() - 1], 1_000.0_f64),
        _ => return None,
    };
    let val = if let Some((lhs, rhs)) = num_str.split_once(['x', 'X']) {
        let count: f64 = lhs.parse().ok()?;
        let per_part: f64 = rhs.parse().ok()?;
        if count <= 0.0 || per_part <= 0.0 {
            return None;
        }
        count * per_part
    } else {
        let v: f64 = num_str.parse().ok()?;
        if v <= 0.0 {
            return None;
        }
        v
    };
    let scaled = val * mult;
    if !scaled.is_finite() || scaled <= 0.0 {
        return None;
    }
    Some(scaled.min(u64::MAX as f64).round() as u64)
}

/// Sum the total byte size of a GGUF model, including all sibling shards if it is a multi-part
/// split (`*-00001-of-NNNNN.gguf`).
pub fn total_multipart_gguf_bytes(primary_path: &Path) -> u64 {
    let base_size = fs::metadata(primary_path).map(|m| m.len()).unwrap_or(0);
    let Some(fname) = primary_path.file_name().and_then(|s| s.to_str()) else {
        return base_size;
    };
    let lower = fname.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".gguf") else {
        return base_size;
    };
    let Some(of_pos) = stem.rfind("-of-") else {
        return base_size;
    };
    let before_of = &stem[..of_pos];
    let Some(dash_pos) = before_of.rfind('-') else {
        return base_size;
    };
    let prefix = &lower[..dash_pos + 1];
    let suffix = &lower[of_pos..]; // "-of-00004.gguf"

    let Some(parent) = primary_path.parent() else {
        return base_size;
    };
    let Ok(entries) = fs::read_dir(parent) else {
        return base_size;
    };

    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
            let nl = n.to_ascii_lowercase();
            if nl.starts_with(prefix) && nl.ends_with(suffix) {
                if let Ok(meta) = p.metadata() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total.max(base_size)
}

/// Select the index of the largest model from `(path, GgufInfo, total_multipart_bytes)`.
/// Prefers GGUF parameter count (`general.parameter_count` or parsed `general.size_label`),
/// breaking ties (or falling back when parameter count is absent) by total multi-part byte size.
pub fn select_largest_model(models: &[(PathBuf, GgufInfo, u64)]) -> Option<usize> {
    models
        .iter()
        .enumerate()
        .max_by_key(|(_, (_, info, total_bytes))| {
            let params = info
                .parameter_count
                .or_else(|| info.size_label.as_deref().and_then(parse_size_label_params))
                .unwrap_or(0);
            (params, *total_bytes)
        })
        .map(|(idx, _)| idx)
}

/// Weekly recheck interval (in days) after a `--goal` has been reached.
pub const GOAL_WEEKLY_RECHECK_DAYS: u64 = 7;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GoalBookkeeping {
    pub model_key: String,
    pub model_name: String,
    pub ctx_size: u32,
    pub target_gen_tps: f64,
    pub goal_reached: bool,
    pub best_gen_tps: f64,
    pub winning_command: Option<String>,
    pub last_recheck_date: Option<String>,
    pub last_recheck_epoch_day: Option<u64>,
}

impl GoalBookkeeping {
    /// Returns `true` if the goal model should be tuned/rechecked tonight.
    /// - If `goal_reached` is false: always returns `true`.
    /// - If `goal_reached` is true: returns `true` only if >= 7 days have passed since `last_recheck_epoch_day`.
    pub fn should_run_tonight(&self, today_epoch_day: u64) -> bool {
        if !self.goal_reached {
            return true;
        }
        match self.last_recheck_epoch_day {
            Some(last) => today_epoch_day.saturating_sub(last) >= GOAL_WEEKLY_RECHECK_DAYS,
            None => true,
        }
    }

    /// Update bookkeeping after a measurement/tune of the goal model.
    pub fn record_outcome(
        &mut self,
        median_gen_tps: f64,
        command: Option<String>,
        today_ymd: &str,
        today_epoch_day: u64,
    ) {
        if median_gen_tps > self.best_gen_tps {
            self.best_gen_tps = median_gen_tps;
        }
        if median_gen_tps >= self.target_gen_tps {
            self.goal_reached = true;
            if command.is_some() {
                self.winning_command = command;
            }
            self.last_recheck_date = Some(today_ymd.to_string());
            self.last_recheck_epoch_day = Some(today_epoch_day);
        }
    }
}

/// Format the one-line nightly summary entry.
pub fn format_nightly_summary_line(
    date_ymd: &str,
    model_name: &str,
    ctx_size: u32,
    best_gen_tps: Option<f64>,
    goal_target: Option<f64>,
    note: &str,
) -> String {
    let tps = best_gen_tps
        .map(|v| format!("{v:.1} tok/s"))
        .unwrap_or_else(|| "n/a".into());
    let goal_str = goal_target
        .map(|g| format!(" (goal {g:.0})"))
        .unwrap_or_default();
    format!("night {date_ymd}: {model_name} ctx {ctx_size}: best {tps}{goal_str} — {note}")
}

/// Append a line to `<profile_dir>/nightly-<YYYY-MM-DD>.log` (and optionally `nightly-summary.log`).
pub fn append_nightly_log(profile_dir: &Path, filename: &str, line: &str) -> io::Result<()> {
    fs::create_dir_all(profile_dir)?;
    let path = profile_dir.join(filename);
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")
}

/// Persistent resume state stored in `<profile_dir>/sweep-state.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SweepState {
    pub completed: BTreeSet<String>,
    #[serde(default)]
    pub goal: Option<GoalBookkeeping>,
    pub updated_epoch_secs: u64,
}

impl SweepState {
    pub fn state_path(profile_dir: &Path) -> PathBuf {
        profile_dir.join("sweep-state.json")
    }

    pub fn load(profile_dir: &Path) -> Self {
        let path = Self::state_path(profile_dir);
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&mut self, profile_dir: &Path) -> io::Result<PathBuf> {
        fs::create_dir_all(profile_dir)?;
        self.updated_epoch_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = Self::state_path(profile_dir);
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(&path, json)?;
        Ok(path)
    }

    pub fn clear(profile_dir: &Path) {
        let _ = fs::remove_file(Self::state_path(profile_dir));
    }

    pub fn is_completed(&self, key: &str) -> bool {
        self.completed.contains(key)
    }

    pub fn mark_completed(&mut self, key: String) {
        self.completed.insert(key);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SweepEntryStatus {
    Tuned,
    KeptSeed,
    ResumedSkip,
    SkippedBusy,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepEntryReport {
    pub model_path: PathBuf,
    pub model_name: String,
    pub ctx_size: u32,
    pub status: SweepEntryStatus,
    pub score: Option<f64>,
    pub cold_pp_tps: Option<f64>,
    pub gen_tps: Option<f64>,
    pub command: Option<String>,
    pub profile_path: Option<PathBuf>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepJsonReport {
    pub total_jobs: usize,
    pub completed_jobs: usize,
    pub interrupted: bool,
    pub entries: Vec<SweepEntryReport>,
}

pub fn format_sweep_table(entries: &[SweepEntryReport]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<30} {:>7} {:<13} {:>7} {:>8} {:>7} {:<30}\n",
        "Model", "Ctx", "Status", "Score", "PP t/s", "Gen t/s", "Note"
    ));
    out.push_str(&"-".repeat(108));
    out.push('\n');
    for e in entries {
        let status = match e.status {
            SweepEntryStatus::Tuned => "tuned",
            SweepEntryStatus::KeptSeed => "kept-seed",
            SweepEntryStatus::ResumedSkip => "resumed-skip",
            SweepEntryStatus::SkippedBusy => "skipped-busy",
            SweepEntryStatus::Cancelled => "cancelled",
            SweepEntryStatus::Failed => "failed",
        };
        let score = e
            .score
            .map(|s| format!("{s:.2}"))
            .unwrap_or_else(|| "-".into());
        let pp = e
            .cold_pp_tps
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".into());
        let gen = e
            .gen_tps
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".into());
        out.push_str(&format!(
            "{:<30} {:>7} {:<13} {:>7} {:>8} {:>7} {:<30}\n",
            truncate_str(&e.model_name, 30),
            e.ctx_size,
            status,
            score,
            pp,
            gen,
            truncate_str(&e.note, 30)
        ));
    }
    out
}

fn truncate_str(s: &str, max_len: usize) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_single_and_multipart_ggufs_keeping_only_part_one() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sub = tmp.path().join("nested");
        fs::create_dir_all(&sub).expect("mkdir");

        let single = tmp.path().join("model-a.gguf");
        let part1 = sub.join("BigMoE-Q4_K_M-00001-of-00004.gguf");
        let part2 = sub.join("BigMoE-Q4_K_M-00002-of-00004.gguf");
        let part3 = sub.join("BigMoE-Q4_K_M-00003-of-00004.GGUF");
        let readme = tmp.path().join("README.md");

        for f in [&single, &part1, &part2, &part3, &readme] {
            fs::write(f, b"dummy").expect("write");
        }

        assert!(!is_secondary_multipart_gguf("model-a.gguf"));
        assert!(!is_secondary_multipart_gguf(
            "BigMoE-Q4_K_M-00001-of-00004.gguf"
        ));
        assert!(is_secondary_multipart_gguf(
            "BigMoE-Q4_K_M-00002-of-00004.gguf"
        ));
        assert!(is_secondary_multipart_gguf(
            "BigMoE-Q4_K_M-00003-of-00004.GGUF"
        ));

        let discovered = discover_models(&[tmp.path().to_path_buf()]).expect("discover");
        assert_eq!(discovered, vec![single, part1]);
    }

    #[test]
    fn resume_state_persists_and_reloads_completed_jobs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut state = SweepState::load(tmp.path());
        assert!(state.completed.is_empty());

        state.mark_completed("model-a-12345678--gpu--c16384".into());
        state.save(tmp.path()).expect("save state");

        let reloaded = SweepState::load(tmp.path());
        assert!(reloaded.is_completed("model-a-12345678--gpu--c16384"));
        assert!(!reloaded.is_completed("model-a-12345678--gpu--c32768"));

        SweepState::clear(tmp.path());
        let cleared = SweepState::load(tmp.path());
        assert!(cleared.completed.is_empty());
    }

    #[test]
    fn busy_file_check_detects_testing_phase_only() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let testing = tmp.path().join("testing.json");
        let idle = tmp.path().join("idle.json");
        let missing = tmp.path().join("missing.json");

        fs::write(&testing, r#"{"phase": "testing", "pid": 1234}"#).expect("write");
        fs::write(&idle, r#"{"phase": "idle"}"#).expect("write");

        assert!(check_busy_file(&testing).is_some());
        assert!(check_busy_file(&idle).is_none());
        assert!(check_busy_file(&missing).is_none());
    }

    #[test]
    fn deadline_math_with_fixed_clock_handles_same_day_and_midnight_wrap() {
        assert_eq!(parse_hhmm("06:00").unwrap(), (6, 0));
        assert_eq!(parse_hhmm("23:45").unwrap(), (23, 45));
        assert!(parse_hhmm("25:00").is_err());

        // Same day: 02:00:00 -> 06:00:00 = 4 hours = 14400s
        assert_eq!(seconds_until_deadline(2, 0, 0, 6, 0), 14_400);
        // Same day with seconds: 05:58:30 -> 06:00:00 = 90s
        assert_eq!(seconds_until_deadline(5, 58, 30, 6, 0), 90);
        // Past midnight wrap: 23:30:00 -> 06:00:00 = 6.5 hours = 23400s
        assert_eq!(seconds_until_deadline(23, 30, 0, 6, 0), 23_400);

        assert!(can_fit_before_deadline(Duration::from_secs(120), 120));
        assert!(!can_fit_before_deadline(Duration::from_secs(119), 120));
    }

    #[test]
    fn selects_largest_model_by_params_and_multipart_size() {
        assert_eq!(parse_size_label_params("35B-A3B"), Some(35_000_000_000));
        assert_eq!(parse_size_label_params("7.5B"), Some(7_500_000_000));
        assert_eq!(parse_size_label_params("500M"), Some(500_000_000));
        assert_eq!(parse_size_label_params("8x7B"), Some(56_000_000_000));
        assert_eq!(parse_size_label_params("512x56B"), Some(28_672_000_000_000));
        assert_eq!(parse_size_label_params("A3B"), None);

        let tmp = tempfile::tempdir().expect("tempdir");
        let p1 = tmp.path().join("Big-70B-00001-of-00002.gguf");
        let p2 = tmp.path().join("Big-70B-00002-of-00002.gguf");
        fs::write(&p1, vec![0u8; 1000]).expect("w1");
        fs::write(&p2, vec![0u8; 1500]).expect("w2");
        assert_eq!(total_multipart_gguf_bytes(&p1), 2500);

        let small_info = GgufInfo {
            version: 3,
            tensor_count: 10,
            metadata_kv_count: 5,
            file_size_bytes: 4_000,
            file_hash: "aaaa".into(),
            architecture: "llama".into(),
            name: Some("Small-8B".into()),
            size_label: Some("8B".into()),
            parameter_count: None,
            file_type: None,
            block_count: 32,
            context_length: Some(8192),
            embedding_length: None,
            expert_count: 0,
            expert_used_count: 0,
            is_moe: false,
            nextn_predict_layers: 0,
        };
        let big_info = GgufInfo {
            name: Some("Big-70B".into()),
            size_label: Some("70B".into()),
            file_size_bytes: 1_000,
            ..small_info.clone()
        };

        let models = vec![
            (tmp.path().join("small.gguf"), small_info.clone(), 4_000u64),
            (p1.clone(), big_info.clone(), 2_500u64),
        ];
        assert_eq!(select_largest_model(&models), Some(1));

        // NxSize MoE label (e.g. "512x56B") beats "35B-A3B", and ties break by multi-part bytes
        let moe_35b = GgufInfo {
            name: Some("MoE-35B".into()),
            size_label: Some("35B-A3B".into()),
            ..small_info.clone()
        };
        let moe_huge_a = GgufInfo {
            name: Some("Huge-MoE".into()),
            size_label: Some("512x56B".into()),
            ..small_info.clone()
        };
        let moe_huge_b = moe_huge_a.clone();
        let moe_models = vec![
            (tmp.path().join("m35.gguf"), moe_35b, 13_600_000_000u64),
            (
                tmp.path().join("huge-p192.gguf"),
                moe_huge_a,
                45_300_000_000u64,
            ),
            (
                tmp.path().join("huge-full.gguf"),
                moe_huge_b,
                66_300_000_000u64,
            ),
        ];
        assert_eq!(select_largest_model(&moe_models), Some(2));
    }

    #[test]
    fn goal_bookkeeping_tracks_reached_and_weekly_recheck() {
        let goal = SweepGoal::parse("largest:15").expect("parse goal");
        assert!((goal.target_gen_tps - 15.0).abs() < 1e-9);

        let mut bk = GoalBookkeeping {
            model_key: "big-70b--gpu--c32768".into(),
            model_name: "Big-70B".into(),
            ctx_size: 32768,
            target_gen_tps: goal.target_gen_tps,
            goal_reached: false,
            best_gen_tps: 0.0,
            winning_command: None,
            last_recheck_date: None,
            last_recheck_epoch_day: None,
        };

        // Not reached yet (12.4 < 15.0) -> still runs next night
        bk.record_outcome(12.4, Some("cmd-a".into()), "2026-01-01", 100);
        assert!(!bk.goal_reached);
        assert!(bk.should_run_tonight(101));

        // Reached (16.2 >= 15.0) -> records winning_command and skips for 6 days
        bk.record_outcome(16.2, Some("cmd-win".into()), "2026-01-02", 101);
        assert!(bk.goal_reached);
        assert_eq!(bk.winning_command.as_deref(), Some("cmd-win"));
        assert!(!bk.should_run_tonight(102));
        assert!(!bk.should_run_tonight(107));
        // 7 days later (101 + 7 = 108) -> weekly recheck triggers!
        assert!(bk.should_run_tonight(108));
    }
}
