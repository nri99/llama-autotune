use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::System;

use crate::config::LoadMode;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuDevice {
    pub id: String,
    pub backend: String,
    pub name: String,
    pub total_vram_mib: u64,
    pub free_vram_mib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HardwareInfo {
    pub gpus: Vec<GpuDevice>,
    pub total_ram_mib: u64,
    pub available_ram_mib: u64,
    pub cpu_logical_cores: usize,
    pub cpu_physical_cores: usize,
}

impl HardwareInfo {
    pub fn primary_gpu(&self) -> Option<&GpuDevice> {
        self.gpus.first()
    }

    pub fn primary_gpu_name(&self) -> String {
        self.primary_gpu()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "CPU-only".to_string())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuMemoryUsage {
    pub dedicated_mib: u64,
    pub shared_mib: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    VramSpill {
        shared_delta_mib: u64,
        dedicated_mib: u64,
    },
    VramMarginExceeded {
        free_dedicated_mib: u64,
        required_margin_mib: u64,
    },
}

/// Query OS-level GPU dedicated and shared memory usage.
/// On Windows, reads `\GPU Adapter Memory(*)\Dedicated Usage` and `\Shared Usage` via `typeperf`.
/// Returns `None` on platforms where the counter is unavailable.
pub fn query_gpu_memory_usage() -> Option<GpuMemoryUsage> {
    #[cfg(windows)]
    {
        let output = Command::new("typeperf")
            .args([
                "-sc",
                "1",
                r"\GPU Adapter Memory(*)\Dedicated Usage",
                r"\GPU Adapter Memory(*)\Shared Usage",
            ])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_typeperf_gpu_memory(&stdout)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Parse CSV output from `typeperf -sc 1 "\GPU Adapter Memory(*)\Dedicated Usage" "\GPU Adapter Memory(*)\Shared Usage"`.
/// Picks the adapter with the highest dedicated usage (the active discrete GPU).
pub fn parse_typeperf_gpu_memory(csv: &str) -> Option<GpuMemoryUsage> {
    let mut header_cols: Option<Vec<String>> = None;
    let mut value_cols: Option<Vec<String>> = None;

    for raw_line in csv.lines() {
        let line = raw_line.trim();
        if !line.starts_with('"') {
            continue;
        }
        let cols: Vec<String> = line
            .split(',')
            .map(|c| c.trim().trim_matches('"').to_string())
            .collect();
        if header_cols.is_none() {
            if cols.first().map(|s| s.contains("PDH-CSV")).unwrap_or(false) {
                header_cols = Some(cols);
            }
        } else {
            value_cols = Some(cols);
            break;
        }
    }

    let headers = header_cols?;
    let values = value_cols?;
    if headers.len() != values.len() || headers.len() < 2 {
        return None;
    }

    // Group dedicated & shared usage by adapter instance name inside `gpu adapter memory(<id>)`.
    let mut adapters: std::collections::BTreeMap<String, (u64, u64)> =
        std::collections::BTreeMap::new();
    for (h, v) in headers.iter().skip(1).zip(values.iter().skip(1)) {
        let hl = h.to_ascii_lowercase();
        let bytes = v.parse::<f64>().ok().unwrap_or(0.0).max(0.0) as u64;
        let mib = bytes / (1024 * 1024);
        let key = extract_adapter_instance(&hl).unwrap_or_else(|| "default".to_string());
        let entry = adapters.entry(key).or_insert((0, 0));
        if hl.ends_with(r"\dedicated usage") {
            entry.0 = mib;
        } else if hl.ends_with(r"\shared usage") {
            entry.1 = mib;
        }
    }

    adapters
        .into_values()
        .max_by_key(|(ded, sh)| (*ded, *sh))
        .map(|(dedicated_mib, shared_mib)| GpuMemoryUsage {
            dedicated_mib,
            shared_mib,
        })
}

/// Live OS memory snapshot used by the mid-trial safety watchdog.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SystemMemorySnapshot {
    pub available_ram_mib: u64,
    /// Commit charge percentage (0..=100), from Windows `ullTotalPageFile`/`ullAvailPageFile`
    /// or Linux `/proc/meminfo` `Committed_AS`/`CommitLimit`.
    pub commit_charge_pct: f64,
}

/// Hard mid-trial abort floor for available physical RAM (3 GiB = 3072 MiB).
pub const HARD_MIN_FREE_RAM_MIB: u64 = 3072;

/// Hard mid-trial abort ceiling for OS commit charge (90%).
pub const MAX_COMMIT_CHARGE_PCT: f64 = 90.0;

/// Check whether live system memory has breached hard mid-trial safety limits
/// (free RAM < 3 GiB or commit charge > 90%). Returns `Some(reason)` if the trial must abort now.
pub fn check_mid_trial_memory_guard(
    snap: SystemMemorySnapshot,
    hard_min_free_ram_mib: u64,
    max_commit_pct: f64,
) -> Option<String> {
    if snap.available_ram_mib < hard_min_free_ram_mib {
        return Some(format!(
            "mid-trial abort: free RAM dropped to {} MiB (< {} MiB hard limit)",
            snap.available_ram_mib, hard_min_free_ram_mib
        ));
    }
    if snap.commit_charge_pct > max_commit_pct {
        return Some(format!(
            "mid-trial abort: commit charge reached {:.1}% (> {:.0}% hard limit)",
            snap.commit_charge_pct, max_commit_pct
        ));
    }
    None
}

/// Query live available physical RAM (MiB) and OS commit charge (%).
pub fn query_system_memory_snapshot() -> Option<SystemMemorySnapshot> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            let avail_mib = status.ull_avail_phys / (1024 * 1024);
            let commit_pct = if status.ull_total_page_file > 0 {
                let committed = status
                    .ull_total_page_file
                    .saturating_sub(status.ull_avail_page_file);
                (committed as f64 / status.ull_total_page_file as f64) * 100.0
            } else {
                0.0
            };
            return Some(SystemMemorySnapshot {
                available_ram_mib: avail_mib,
                commit_charge_pct: commit_pct,
            });
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(avail_mib) = parse_proc_meminfo_available_mib(&text) {
                let commit_pct = parse_proc_meminfo_commit_pct(&text).unwrap_or(0.0);
                return Some(SystemMemorySnapshot {
                    available_ram_mib: avail_mib,
                    commit_charge_pct: commit_pct,
                });
            }
        }
    }
    let mut sys = System::new();
    sys.refresh_memory();
    let avail_mib = sys.available_memory() / (1024 * 1024);
    let total_commit = sys.total_memory().saturating_add(sys.total_swap());
    let used_commit = sys.used_memory().saturating_add(sys.used_swap());
    let commit_pct = if total_commit > 0 {
        (used_commit as f64 / total_commit as f64) * 100.0
    } else {
        0.0
    };
    Some(SystemMemorySnapshot {
        available_ram_mib: avail_mib,
        commit_charge_pct: commit_pct,
    })
}

/// Parse commit charge percentage (`Committed_AS / CommitLimit * 100`) from Linux `/proc/meminfo`.
pub fn parse_proc_meminfo_commit_pct(meminfo: &str) -> Option<f64> {
    let mut limit_kb: Option<u64> = None;
    let mut committed_kb: Option<u64> = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("CommitLimit:") {
            limit_kb = rest.split_whitespace().next()?.parse().ok();
        } else if let Some(rest) = line.strip_prefix("Committed_AS:") {
            committed_kb = rest.split_whitespace().next()?.parse().ok();
        }
    }
    let lim = limit_kb?;
    let com = committed_kb?;
    if lim == 0 {
        return None;
    }
    Some((com as f64 / lim as f64) * 100.0)
}

/// Query currently available physical system RAM in MiB.
/// - Windows: `GlobalMemoryStatusEx` (`ullAvailPhys`).
/// - Linux: `/proc/meminfo` (`MemAvailable`).
/// - Fallback: `sysinfo::System::available_memory()`.
pub fn query_available_ram_mib() -> Option<u64> {
    query_system_memory_snapshot().map(|s| s.available_ram_mib)
}

/// Parse `MemAvailable:` (in kB) from Linux `/proc/meminfo` into MiB.
pub fn parse_proc_meminfo_available_mib(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Default minimum free physical RAM safety margin (4096 MiB = 4 GiB).
pub const DEFAULT_MIN_FREE_RAM_MIB: u64 = 4096;

/// Estimate the system RAM (MiB) required to safely load and run a model/candidate,
/// including `min_free_ram_mib` kept free for the OS and user applications.
///
/// - When `load_mode == LoadMode::None`, all CPU-resident model weights must fit in physical RAM.
/// - When `load_mode == LoadMode::Mmap`, weights page in from disk on demand, so only a working-set
///   allowance (`min(ram_weights_mib, 25% of total_ram_mib)`) + host KV/compute buffers +
///   `min_free_ram_mib` is required up front (with mid-run RAM re-checks as the ongoing guard).
#[allow(clippy::too_many_arguments)]
pub fn estimate_required_ram_mib(
    total_model_bytes: u64,
    n_layers: u32,
    n_cpu_moe: Option<u32>,
    usable_vram_mib: u64,
    ctx_size: u32,
    total_ram_mib: u64,
    load_mode: LoadMode,
    min_free_ram_mib: u64,
) -> u64 {
    let model_mib = total_model_bytes / (1024 * 1024);
    let ram_weights_mib = match n_cpu_moe {
        Some(ncmoe) if n_layers > 0 => {
            let frac_cpu = (ncmoe.min(n_layers) as f64) / (n_layers as f64);
            ((model_mib as f64) * 0.85 * frac_cpu).ceil() as u64
        }
        _ => model_mib.saturating_sub(usable_vram_mib),
    };
    // Host compute/staging/KV buffers: 512 MiB base + 16 MiB per 1K context
    let host_buffers_mib = 512 + ((ctx_size as u64) / 1024) * 16;

    let resident_weights_mib = match load_mode {
        LoadMode::None => ram_weights_mib,
        LoadMode::Mmap => {
            let working_set_cap = (total_ram_mib / 4).max(1024);
            ram_weights_mib.min(working_set_cap)
        }
    };

    resident_weights_mib
        .saturating_add(host_buffers_mib)
        .saturating_add(min_free_ram_mib)
}

/// Returns `true` if the model's CPU-resident weights do NOT fit in `available_ram_mib` under
/// `--load-mode none`, meaning `--load-mode mmap` MUST be used (never `none`).
#[allow(clippy::too_many_arguments)]
pub fn must_use_mmap(
    total_model_bytes: u64,
    n_layers: u32,
    n_cpu_moe: Option<u32>,
    usable_vram_mib: u64,
    ctx_size: u32,
    total_ram_mib: u64,
    available_ram_mib: u64,
    min_free_ram_mib: u64,
) -> bool {
    let req_none = estimate_required_ram_mib(
        total_model_bytes,
        n_layers,
        n_cpu_moe,
        usable_vram_mib,
        ctx_size,
        total_ram_mib,
        LoadMode::None,
        min_free_ram_mib,
    );
    req_none > available_ram_mib
}

/// Check whether `available_ram_mib` satisfies `required_ram_mib`.
/// Returns `Err(reason)` if system RAM is insufficient.
pub fn check_ram_sufficiency(
    available_ram_mib: u64,
    required_ram_mib: u64,
    min_free_ram_mib: u64,
) -> Result<(), String> {
    if available_ram_mib < required_ram_mib {
        Err(format!(
            "insufficient RAM: need ~{required_ram_mib} MiB (incl. {min_free_ram_mib} MiB safety margin), only {available_ram_mib} MiB available"
        ))
    } else {
        Ok(())
    }
}

/// Verify that the model file is readable and that `llama-server` exists and runs `--version`.
pub fn preflight_check_files(server_path: &Path, model_path: &Path) -> Result<(), String> {
    if !model_path.is_file() {
        return Err(format!(
            "model file does not exist or is not a regular file: {}",
            model_path.display()
        ));
    }
    let mut f = std::fs::File::open(model_path)
        .map_err(|e| format!("model file not readable ({}): {e}", model_path.display()))?;
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut f, &mut magic).map_err(|e| {
        format!(
            "model file unreadable/truncated ({}): {e}",
            model_path.display()
        )
    })?;

    if !server_path.is_file() {
        return Err(format!(
            "llama-server binary not found: {}",
            server_path.display()
        ));
    }
    let out = Command::new(server_path)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to execute {} --version: {e}", server_path.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} --version exited with status {}",
            server_path.display(),
            out.status
        ));
    }
    Ok(())
}

/// Query aggregate GPU utilization percentage on Windows via `\GPU Engine(*)\Utilization Percentage`.
/// Returns `None` on non-Windows or if the counter is unavailable.
pub fn query_gpu_utilization_pct() -> Option<f64> {
    #[cfg(windows)]
    {
        let output = Command::new("typeperf")
            .args(["-sc", "1", r"\GPU Engine(*)\Utilization Percentage"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_typeperf_gpu_utilization(&stdout)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Parse CSV output from `typeperf -sc 1 "\GPU Engine(*)\Utilization Percentage"`.
/// Returns the maximum utilization across engine types (e.g. 3D, Compute, Copy) clamped to 0..=100.
pub fn parse_typeperf_gpu_utilization(csv: &str) -> Option<f64> {
    let mut header_cols: Option<Vec<String>> = None;
    let mut value_cols: Option<Vec<String>> = None;

    for raw_line in csv.lines() {
        let line = raw_line.trim();
        if !line.starts_with('"') {
            continue;
        }
        let cols: Vec<String> = line
            .split(',')
            .map(|c| c.trim().trim_matches('"').to_string())
            .collect();
        if header_cols.is_none() {
            if cols.first().map(|s| s.contains("PDH-CSV")).unwrap_or(false) {
                header_cols = Some(cols);
            }
        } else {
            value_cols = Some(cols);
            break;
        }
    }

    let headers = header_cols?;
    let values = value_cols?;
    if headers.len() != values.len() || headers.len() < 2 {
        return None;
    }

    let mut by_engtype: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for (h, v) in headers.iter().skip(1).zip(values.iter().skip(1)) {
        let val = v.parse::<f64>().ok().unwrap_or(0.0).max(0.0);
        let hl = h.to_ascii_lowercase();
        let eng = hl
            .find("engtype_")
            .map(|p| {
                hl[p + 8..]
                    .split([')', '\\', '_'])
                    .next()
                    .unwrap_or("other")
                    .to_string()
            })
            .unwrap_or_else(|| "other".to_string());
        *by_engtype.entry(eng).or_insert(0.0) += val;
    }

    by_engtype
        .into_values()
        .reduce(f64::max)
        .map(|v| v.min(100.0))
}

/// Return how many seconds the interactive user has been idle.
/// On Windows, uses `GetLastInputInfo` + `GetTickCount`. Returns `None` on non-Windows.
pub fn get_user_idle_secs() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct LastInputInfo {
            cb_size: u32,
            dw_time: u32,
        }
        #[link(name = "user32")]
        extern "system" {
            fn GetLastInputInfo(plii: *mut LastInputInfo) -> i32;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetTickCount() -> u32;
        }
        let mut lii = LastInputInfo {
            cb_size: std::mem::size_of::<LastInputInfo>() as u32,
            dw_time: 0,
        };
        let ok = unsafe { GetLastInputInfo(&mut lii) };
        if ok == 0 {
            return None;
        }
        let now = unsafe { GetTickCount() };
        let elapsed_ms = now.wrapping_sub(lii.dw_time) as u64;
        Some(elapsed_ms / 1000)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn extract_adapter_instance(header_lower: &str) -> Option<String> {
    let start = header_lower.find('(')?;
    let end = header_lower[start + 1..].find(')')?;
    Some(header_lower[start + 1..start + 1 + end].to_string())
}

/// Dedicated VRAM headroom (MiB) at or below which WDDM/Vulkan is considered truly saturated
/// and actively spilling GPU-resident allocations into shared system memory.
pub const VRAM_SATURATION_HEADROOM_MIB: u64 = 300;

/// Unexpected shared GPU memory growth (MiB) beyond expected pinned CPU-expert host buffers
/// that indicates silent WDDM spilling when dedicated VRAM is also under margin pressure.
pub const UNEXPECTED_SHARED_SPILL_MIB: u64 = 512;

/// Estimate expected `Vulkan_Host` pinned shared memory (MiB) for CPU-resident MoE experts,
/// plus a 512 MiB allowance for normal Vulkan staging/command buffers.
pub fn expected_pinned_host_mib(n_cpu_moe: Option<u32>, per_layer_expert_mib: f64) -> u64 {
    let expert_host = match n_cpu_moe {
        Some(n) if n > 0 && per_layer_expert_mib > 0.0 => {
            ((n as f64) * per_layer_expert_mib).ceil() as u64
        }
        _ => 0,
    };
    expert_host + 512
}

/// Detect silent WDDM/Vulkan VRAM spill into shared system memory or dedicated VRAM margin violations.
///
/// On Windows Vulkan with MoE CPU offloading (`--n-cpu-moe`), llama.cpp intentionally maps
/// CPU-resident experts into `Vulkan_Host`, which Windows counts under `Shared Usage` (+9-11 GiB)
/// even when dedicated VRAM has ample headroom. To avoid false positives:
/// - `VramSpill` requires EITHER dedicated VRAM saturation (`free_dedicated <= 300 MiB`) with
///   shared memory growth, OR unexpected shared memory growth (`>= 512 MiB` above
///   `expected_pinned_host_mib`) while dedicated VRAM is within the margin.
/// - `VramMarginExceeded` triggers when dedicated VRAM falls below `vram_margin_mib` without
///   triggering a spill.
pub fn detect_memory_pressure(
    before: GpuMemoryUsage,
    after: GpuMemoryUsage,
    total_vram_mib: u64,
    vram_margin_mib: u64,
    expected_pinned_host_mib: u64,
) -> Option<MemoryPressure> {
    if total_vram_mib == 0 {
        return None;
    }

    let shared_delta_mib = after.shared_mib.saturating_sub(before.shared_mib);
    let unexpected_shared_mib = shared_delta_mib.saturating_sub(expected_pinned_host_mib);
    let free_dedicated_mib = total_vram_mib.saturating_sub(after.dedicated_mib);

    // 1. Dedicated VRAM is truly saturated (within ~300 MiB of card total) and shared memory grew.
    if free_dedicated_mib <= VRAM_SATURATION_HEADROOM_MIB
        && (unexpected_shared_mib >= 256 || shared_delta_mib >= 384)
    {
        return Some(MemoryPressure::VramSpill {
            shared_delta_mib,
            dedicated_mib: after.dedicated_mib,
        });
    }

    // 2. Shared memory grew well beyond what pinned CPU-resident experts explain while dedicated
    //    VRAM is tight (within the safety margin).
    if unexpected_shared_mib >= UNEXPECTED_SHARED_SPILL_MIB
        && free_dedicated_mib <= vram_margin_mib.max(VRAM_SATURATION_HEADROOM_MIB)
    {
        return Some(MemoryPressure::VramSpill {
            shared_delta_mib,
            dedicated_mib: after.dedicated_mib,
        });
    }

    // 3. Dedicated VRAM broke the user-configured safety margin (not a spill).
    if vram_margin_mib > 0 && free_dedicated_mib < vram_margin_mib {
        return Some(MemoryPressure::VramMarginExceeded {
            free_dedicated_mib,
            required_margin_mib: vram_margin_mib,
        });
    }

    None
}

/// Detect system RAM, CPU cores, and GPUs via `<llama_binary> --list-devices`.
pub fn detect_hardware(llama_binary: &Path) -> HardwareInfo {
    let mut sys = System::new();
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());

    let total_ram_mib = sys.total_memory() / (1024 * 1024);
    let available_ram_mib = sys.available_memory() / (1024 * 1024);
    let cpu_logical_cores = sys.cpus().len().max(1);
    let cpu_physical_cores = sys.physical_core_count().unwrap_or(cpu_logical_cores);

    let gpus = query_llama_devices(llama_binary).unwrap_or_default();

    HardwareInfo {
        gpus,
        total_ram_mib,
        available_ram_mib,
        cpu_logical_cores,
        cpu_physical_cores,
    }
}

/// Query `<llama_binary> --list-devices` and parse the reported GPU devices.
pub fn query_llama_devices(llama_binary: &Path) -> Option<Vec<GpuDevice>> {
    let output = Command::new(llama_binary)
        .arg("--list-devices")
        .output()
        .ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(parse_list_devices_output(&combined))
}

/// Parse lines from `llama-server --list-devices` or `llama-bench --list-devices`.
/// Example:
///   Vulkan0: AMD Radeon RX 6650 XT (8176 MiB, 7378 MiB free)
///   CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23800 MiB free)
pub fn parse_list_devices_output(text: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("Available devices") {
            continue;
        }
        let Some((id_part, rest)) = line.split_once(':') else {
            continue;
        };
        let id = id_part.trim();
        if id.is_empty() || id.contains(' ') {
            continue;
        }
        // Only treat known GPU/accelerator backend prefixes as devices.
        let backend = extract_backend(id);
        if backend.is_empty() {
            continue;
        }

        let rest = rest.trim();
        let (name, total_vram_mib, free_vram_mib) = if let Some(paren_start) = rest.rfind('(') {
            let name = rest[..paren_start].trim().to_string();
            let inside = rest[paren_start + 1..].trim_end_matches(')').trim();
            let (total, free) = parse_vram_parens(inside);
            (name, total, free)
        } else {
            (rest.to_string(), 0, 0)
        };

        if !name.is_empty() {
            devices.push(GpuDevice {
                id: id.to_string(),
                backend,
                name,
                total_vram_mib,
                free_vram_mib,
            });
        }
    }
    devices
}

fn extract_backend(id: &str) -> String {
    let alpha: String = id.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    match alpha.as_str() {
        "Vulkan" | "CUDA" | "ROCm" | "HIP" | "Metal" | "SYCL" | "OpenCL" | "RPC" | "MUSA"
        | "CANN" => alpha,
        _ => String::new(),
    }
}

fn parse_vram_parens(inside: &str) -> (u64, u64) {
    // Expected: "8176 MiB, 7378 MiB free" or "8176 MiB"
    let mut parts = inside.split(',');
    let total = parts.next().and_then(parse_mib_number).unwrap_or(0);
    let free = parts.next().and_then(parse_mib_number).unwrap_or(total);
    (total, free)
}

fn parse_mib_number(s: &str) -> Option<u64> {
    s.split_whitespace().find_map(|tok| tok.parse::<u64>().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vulkan_and_cuda_devices() {
        let sample = "\
Available devices:
  Vulkan0: AMD Radeon RX 6650 XT (8176 MiB, 7378 MiB free)
  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23800 MiB free)
";
        let devs = parse_list_devices_output(sample);
        assert_eq!(devs.len(), 2);

        assert_eq!(devs[0].id, "Vulkan0");
        assert_eq!(devs[0].backend, "Vulkan");
        assert_eq!(devs[0].name, "AMD Radeon RX 6650 XT");
        assert_eq!(devs[0].total_vram_mib, 8176);
        assert_eq!(devs[0].free_vram_mib, 7378);

        assert_eq!(devs[1].id, "CUDA0");
        assert_eq!(devs[1].backend, "CUDA");
        assert_eq!(devs[1].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(devs[1].total_vram_mib, 24564);
        assert_eq!(devs[1].free_vram_mib, 23800);
    }

    #[test]
    fn ignores_non_device_log_lines() {
        let sample = "\
ggml_vulkan: Found 1 Vulkan devices:
Available devices:
  Metal0: Apple M3 Max (36864 MiB)
";
        let devs = parse_list_devices_output(sample);
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].id, "Metal0");
        assert_eq!(devs[0].total_vram_mib, 36864);
        assert_eq!(devs[0].free_vram_mib, 36864);
    }

    #[test]
    fn parses_typeperf_gpu_memory_csv() {
        let csv = r#"
"(PDH-CSV 4.0)","\\HOST\GPU Adapter Memory(luid_0x00000000_0x00012163_phys_0)\Dedicated Usage","\\HOST\GPU Adapter Memory(luid_0x00000000_0x0001568B_phys_0)\Dedicated Usage","\\HOST\GPU Adapter Memory(luid_0x00000000_0x00012163_phys_0)\Shared Usage","\\HOST\GPU Adapter Memory(luid_0x00000000_0x0001568B_phys_0)\Shared Usage"
"12/14/2026 14:21:54.630","1073741824.000000","0.000000","268435456.000000","8192.000000"
"#;
        // 1073741824 bytes = 1024 MiB dedicated, 268435456 bytes = 256 MiB shared
        let usage = parse_typeperf_gpu_memory(csv).expect("should parse typeperf CSV");
        assert_eq!(usage.dedicated_mib, 1024);
        assert_eq!(usage.shared_mib, 256);
    }

    #[test]
    fn parses_typeperf_gpu_utilization_csv() {
        let csv = r#"
"(PDH-CSV 4.0)","\\HOST\GPU Engine(pid_100_luid_0x0_phys_0_eng_0_engtype_3D)\Utilization Percentage","\\HOST\GPU Engine(pid_200_luid_0x0_phys_0_eng_0_engtype_3D)\Utilization Percentage","\\HOST\GPU Engine(pid_100_luid_0x0_phys_0_eng_1_engtype_Copy)\Utilization Percentage"
"12/14/2026 14:21:54.630","12.500000","15.000000","4.000000"
"#;
        // 3D total = 12.5 + 15.0 = 27.5%, Copy total = 4.0% -> max = 27.5%
        let util = parse_typeperf_gpu_utilization(csv).expect("parse util");
        assert!((util - 27.5).abs() < 1e-6);
    }

    #[test]
    fn parses_linux_proc_meminfo_available_mib() {
        let sample = "\
MemTotal:       32876544 kB
MemFree:         2048000 kB
MemAvailable:   16777216 kB
Buffers:          512000 kB
";
        // 16777216 kB / 1024 = 16384 MiB
        assert_eq!(parse_proc_meminfo_available_mib(sample), Some(16384));
        assert_eq!(parse_proc_meminfo_available_mib("MemTotal: 100 kB\n"), None);
    }

    #[test]
    fn estimates_required_ram_and_checks_sufficiency() {
        let total_ram_32g = 32_768u64; // 32 GiB

        // Case 1: 35B MoE (13043 MiB, 40 layers, ncmoe=36, ctx=32768, margin=4096) with LoadMode::None
        // ram_weights = ceil(13043 * 0.85 * 36 / 40) = ceil(9977.895) = 9978 MiB
        // host_buffers = 512 + 32 * 16 = 1024 MiB
        // total required (none) = 9978 + 1024 + 4096 = 15098 MiB
        let req_moe_none = estimate_required_ram_mib(
            13043 * 1024 * 1024,
            40,
            Some(36),
            6778,
            32768,
            total_ram_32g,
            LoadMode::None,
            4096,
        );
        assert_eq!(req_moe_none, 15098);
        assert!(check_ram_sufficiency(16000, req_moe_none, 4096).is_ok());
        assert!(check_ram_sufficiency(14000, req_moe_none, 4096).is_err());

        // Case 2: 62 GB goal model (63488 MiB, 3-part GGUF) on 32 GB RAM + 8 GB VRAM (~6778 MiB usable)
        // at ctx=32768, margin=4096:
        // - LoadMode::None: ram_weights = 63488 - 6778 = 56710 MiB, host = 1024, margin = 4096
        //   -> 61830 MiB > 22000 MiB available -> must_use_mmap == true!
        let bytes_62gb = 62 * 1024 * 1024 * 1024u64; // 63488 MiB
        let req_62g_none = estimate_required_ram_mib(
            bytes_62gb,
            60,
            None,
            6778,
            32768,
            total_ram_32g,
            LoadMode::None,
            4096,
        );
        assert_eq!(req_62g_none, 61830);
        assert!(must_use_mmap(
            bytes_62gb,
            60,
            None,
            6778,
            32768,
            total_ram_32g,
            22_000,
            4096
        ));

        // - LoadMode::Mmap: working_set = min(56710, 32768 / 4) = 8192 MiB
        //   host_buffers = 1024 MiB, margin = 4096 MiB -> total = 13312 MiB!
        //   Fits cleanly in 22000 MiB available RAM, skipped if only 10000 MiB available!
        let req_62g_mmap = estimate_required_ram_mib(
            bytes_62gb,
            60,
            None,
            6778,
            32768,
            total_ram_32g,
            LoadMode::Mmap,
            4096,
        );
        assert_eq!(req_62g_mmap, 13312);
        assert!(check_ram_sufficiency(22_000, req_62g_mmap, 4096).is_ok());
        assert!(check_ram_sufficiency(10_000, req_62g_mmap, 4096).is_err());

        // Case 3: Small 4B model (3000 MiB) fits in 6778 MiB VRAM -> ram_weights = 0
        // host_buffers (16K) = 512 + 16 * 16 = 768 MiB -> total required = 4864 MiB
        let req_small = estimate_required_ram_mib(
            3000 * 1024 * 1024,
            24,
            None,
            6778,
            16384,
            total_ram_32g,
            LoadMode::None,
            4096,
        );
        assert_eq!(req_small, 4864);
        assert!(!must_use_mmap(
            3000 * 1024 * 1024,
            24,
            None,
            6778,
            16384,
            total_ram_32g,
            22_000,
            4096
        ));
    }

    #[test]
    fn preflight_rejects_missing_model_or_server() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_model = tmp.path().join("nope.gguf");
        let missing_server = tmp.path().join("nope-server");
        assert!(preflight_check_files(&missing_server, &missing_model).is_err());

        let model = tmp.path().join("ok.gguf");
        std::fs::write(&model, b"GGUF\x03\x00\x00\x00").expect("write");
        assert!(preflight_check_files(&missing_server, &model).is_err());
    }

    #[test]
    fn detects_wddm_shared_memory_spill_and_margin_violation() {
        let before = GpuMemoryUsage {
            dedicated_mib: 800,
            shared_mib: 120,
        };
        // 35 CPU-resident MoE layers at 277.16375 MiB/layer:
        // expected_pinned = ceil(35 * 277.16375) + 512 = 9701 + 512 = 10213 MiB
        let expected_pinned_35 = expected_pinned_host_mib(Some(35), 277.16375);
        assert_eq!(expected_pinned_35, 10213);

        // Case 1 (Pass 4 32K false-positive regression test):
        // ncmoe=35 mcache=2048 -> 7189 MiB dedicated (987 MiB free > 300), +10000 MiB shared
        // (all explained by pinned host experts: unexpected_shared = 0).
        // With margin 600: NOT a spill and NOT margin exceeded!
        let moe_35_32k = GpuMemoryUsage {
            dedicated_mib: 7189,
            shared_mib: 10120,
        };
        assert_eq!(
            detect_memory_pressure(before, moe_35_32k, 8176, 600, expected_pinned_35),
            None
        );
        // Same load with margin 1024: dedicated free (987) < 1024 -> VramMarginExceeded, NOT VramSpill!
        assert_eq!(
            detect_memory_pressure(before, moe_35_32k, 8176, 1024, expected_pinned_35),
            Some(MemoryPressure::VramMarginExceeded {
                free_dedicated_mib: 987,
                required_margin_mib: 1024,
            })
        );

        // Case 2 (True saturation spill):
        // Dedicated hits 7920 MiB (256 MiB free <= 300) and shared jumps +10500 MiB -> VramSpill
        let saturated_spill = GpuMemoryUsage {
            dedicated_mib: 7920,
            shared_mib: 10620,
        };
        assert_eq!(
            detect_memory_pressure(before, saturated_spill, 8176, 600, expected_pinned_35),
            Some(MemoryPressure::VramSpill {
                shared_delta_mib: 10500,
                dedicated_mib: 7920,
            })
        );

        // Case 3 (Unexpected shared spill beyond pinned host experts while tight on margin):
        // Dense model (expected_pinned = 512), dedicated 7600 (576 free <= 600), shared +1200
        // (unexpected = 688 >= 512) -> VramSpill
        let dense_expected = expected_pinned_host_mib(None, 0.0);
        assert_eq!(dense_expected, 512);
        let dense_spill = GpuMemoryUsage {
            dedicated_mib: 7600,
            shared_mib: 1320,
        };
        assert_eq!(
            detect_memory_pressure(before, dense_spill, 8176, 600, dense_expected),
            Some(MemoryPressure::VramSpill {
                shared_delta_mib: 1200,
                dedicated_mib: 7600,
            })
        );
    }

    #[test]
    fn mid_trial_memory_guard_aborts_below_3gb_or_above_90pct_commit() {
        let safe = SystemMemorySnapshot {
            available_ram_mib: 5000,
            commit_charge_pct: 72.5,
        };
        assert!(
            check_mid_trial_memory_guard(safe, HARD_MIN_FREE_RAM_MIB, MAX_COMMIT_CHARGE_PCT)
                .is_none()
        );

        let low_ram = SystemMemorySnapshot {
            available_ram_mib: 2900,
            commit_charge_pct: 70.0,
        };
        let reason_ram =
            check_mid_trial_memory_guard(low_ram, HARD_MIN_FREE_RAM_MIB, MAX_COMMIT_CHARGE_PCT)
                .expect("should abort < 3072 MiB");
        assert!(reason_ram.contains("2900 MiB"));

        let high_commit = SystemMemorySnapshot {
            available_ram_mib: 6000,
            commit_charge_pct: 91.2,
        };
        let reason_commit =
            check_mid_trial_memory_guard(high_commit, HARD_MIN_FREE_RAM_MIB, MAX_COMMIT_CHARGE_PCT)
                .expect("should abort > 90% commit");
        assert!(reason_commit.contains("91.2%"));

        // Linux /proc/meminfo commit charge: 36000000 / 40000000 = 90.0%
        let sample = "CommitLimit:    40000000 kB\nCommitted_AS:   36000000 kB\n";
        let pct = parse_proc_meminfo_commit_pct(sample).expect("parse commit pct");
        assert!((pct - 90.0).abs() < 1e-6);
    }
}
