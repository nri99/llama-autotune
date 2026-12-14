use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use sysinfo::System;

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
}
