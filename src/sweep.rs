use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};

static CANCELLED: AtomicBool = AtomicBool::new(false);
static ACTIVE_CHILD_PID: Mutex<Option<u32>> = Mutex::new(None);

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

/// Persistent resume state stored in `<profile_dir>/sweep-state.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SweepState {
    pub completed: BTreeSet<String>,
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
}
