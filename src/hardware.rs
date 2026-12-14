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
}
