use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024; // 16 MiB sanity guard

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub file_size_bytes: u64,
    pub file_hash: String,
    pub architecture: String,
    pub name: Option<String>,
    #[serde(default)]
    pub size_label: Option<String>,
    #[serde(default)]
    pub parameter_count: Option<u64>,
    pub file_type: Option<u32>,
    pub block_count: u32,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub is_moe: bool,
    /// Number of MTP / next-N prediction layers (`*.nextn_predict_layers` or `*.mtp_layers`), if any.
    #[serde(default)]
    pub nextn_predict_layers: u32,
}

impl GgufInfo {
    pub fn file_size_mib(&self) -> u64 {
        self.file_size_bytes / (1024 * 1024)
    }

    /// Returns `true` if the GGUF metadata advertises embedded MTP / next-N prediction layers.
    pub fn has_mtp_head(&self) -> bool {
        self.nextn_predict_layers > 0
    }
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    InvalidValueType(u32),
    StringTooLarge(u64),
    InvalidUtf8(std::string::FromUtf8Error),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "I/O error reading GGUF: {e}"),
            GgufError::InvalidMagic(m) => write!(f, "invalid GGUF magic: {m:?}"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            GgufError::InvalidValueType(t) => write!(f, "unknown GGUF metadata value type: {t}"),
            GgufError::StringTooLarge(n) => write!(f, "GGUF string length too large: {n}"),
            GgufError::InvalidUtf8(e) => write!(f, "invalid UTF-8 in GGUF metadata: {e}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e)
    }
}

#[derive(Debug, Clone)]
enum MetaValue {
    U64(u64),
    String(String),
    Skipped,
}

impl MetaValue {
    fn as_u32(&self) -> Option<u32> {
        match self {
            MetaValue::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Inspect a GGUF file on disk, reading only its metadata header (and a fast partial hash).
pub fn inspect_gguf(path: &Path) -> Result<GgufInfo, GgufError> {
    let file = File::open(path)?;
    let file_size_bytes = file.metadata()?.len();
    let file_hash = compute_fast_file_hash(path, file_size_bytes)?;
    let mut reader = BufReader::new(file);
    parse_gguf_header(&mut reader, file_size_bytes, file_hash)
}

/// Parse a GGUF v2/v3 header from any `Read + Seek` stream.
pub fn parse_gguf_header<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
    file_hash: String,
) -> Result<GgufInfo, GgufError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic(magic));
    }

    let version = read_u32(reader)?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = read_u64(reader)?;
    let metadata_kv_count = read_u64(reader)?;

    let mut kv: HashMap<String, MetaValue> = HashMap::new();

    for _ in 0..metadata_kv_count {
        let key = read_gguf_string(reader)?;
        let vtype = read_u32(reader)?;
        let keep = should_keep_key(&key);
        let val = read_or_skip_value(reader, vtype, keep)?;
        if keep && !matches!(val, MetaValue::Skipped) {
            kv.insert(key, val);
        }
    }

    let architecture = kv
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("unknown")
        .to_string();

    let name = kv
        .get("general.name")
        .and_then(MetaValue::as_str)
        .map(ToOwned::to_owned);

    let size_label = kv
        .get("general.size_label")
        .and_then(MetaValue::as_str)
        .map(ToOwned::to_owned);

    let parameter_count = kv.get("general.parameter_count").and_then(|v| match v {
        MetaValue::U64(n) => Some(*n),
        _ => None,
    });

    let file_type = kv.get("general.file_type").and_then(MetaValue::as_u32);

    let get_arch_u32 = |suffix: &str| -> Option<u32> {
        let key = format!("{architecture}.{suffix}");
        kv.get(&key).and_then(MetaValue::as_u32)
    };

    let block_count = get_arch_u32("block_count").unwrap_or(0);
    let context_length = get_arch_u32("context_length");
    let embedding_length = get_arch_u32("embedding_length");
    let expert_count = get_arch_u32("expert_count").unwrap_or(0);
    let expert_used_count = get_arch_u32("expert_used_count").unwrap_or(0);
    let is_moe = expert_count > 0;
    let nextn_predict_layers = get_arch_u32("nextn_predict_layers")
        .or_else(|| get_arch_u32("mtp_layers"))
        .or_else(|| {
            kv.iter()
                .find(|(k, _)| k.ends_with(".nextn_predict_layers") || k.ends_with(".mtp_layers"))
                .and_then(|(_, v)| v.as_u32())
        })
        .unwrap_or(0);

    Ok(GgufInfo {
        version,
        tensor_count,
        metadata_kv_count,
        file_size_bytes,
        file_hash,
        architecture,
        name,
        size_label,
        parameter_count,
        file_type,
        block_count,
        context_length,
        embedding_length,
        expert_count,
        expert_used_count,
        is_moe,
        nextn_predict_layers,
    })
}

fn should_keep_key(key: &str) -> bool {
    matches!(
        key,
        "general.architecture"
            | "general.name"
            | "general.size_label"
            | "general.parameter_count"
            | "general.file_type"
    ) || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".nextn_predict_layers")
        || key.ends_with(".mtp_layers")
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(GgufError::StringTooLarge(len));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(GgufError::InvalidUtf8)
}

fn skip_bytes<R: Seek>(r: &mut R, n: u64) -> Result<(), GgufError> {
    r.seek(SeekFrom::Current(n as i64))?;
    Ok(())
}

fn fixed_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1), // UINT8, INT8, BOOL
        2 | 3 => Some(2),     // UINT16, INT16
        4..=6 => Some(4),     // UINT32, INT32, FLOAT32
        10..=12 => Some(8),   // UINT64, INT64, FLOAT64
        _ => None,
    }
}

fn read_or_skip_value<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
    keep: bool,
) -> Result<MetaValue, GgufError> {
    match vtype {
        0 => {
            let v = read_u8(r)?;
            Ok(if keep {
                MetaValue::U64(v as u64)
            } else {
                MetaValue::Skipped
            })
        }
        1 | 7 => {
            skip_bytes(r, 1)?;
            Ok(MetaValue::Skipped)
        }
        2 => {
            let v = read_u16(r)?;
            Ok(if keep {
                MetaValue::U64(v as u64)
            } else {
                MetaValue::Skipped
            })
        }
        3 => {
            skip_bytes(r, 2)?;
            Ok(MetaValue::Skipped)
        }
        4 => {
            let v = read_u32(r)?;
            Ok(if keep {
                MetaValue::U64(v as u64)
            } else {
                MetaValue::Skipped
            })
        }
        5 => {
            let v = read_u32(r)? as i32;
            Ok(if keep && v >= 0 {
                MetaValue::U64(v as u64)
            } else {
                MetaValue::Skipped
            })
        }
        6 => {
            skip_bytes(r, 4)?;
            Ok(MetaValue::Skipped)
        }
        8 => {
            if keep {
                Ok(MetaValue::String(read_gguf_string(r)?))
            } else {
                let len = read_u64(r)?;
                skip_bytes(r, len)?;
                Ok(MetaValue::Skipped)
            }
        }
        9 => {
            // ARRAY: elem_type (u32), count (u64), then elements
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(elem_size) = fixed_scalar_size(elem_type) {
                skip_bytes(r, elem_size.saturating_mul(count))?;
            } else {
                for _ in 0..count {
                    read_or_skip_value(r, elem_type, false)?;
                }
            }
            Ok(MetaValue::Skipped)
        }
        10 => {
            let v = read_u64(r)?;
            Ok(if keep {
                MetaValue::U64(v)
            } else {
                MetaValue::Skipped
            })
        }
        11 => {
            let v = read_u64(r)? as i64;
            Ok(if keep && v >= 0 {
                MetaValue::U64(v as u64)
            } else {
                MetaValue::Skipped
            })
        }
        12 => {
            skip_bytes(r, 8)?;
            Ok(MetaValue::Skipped)
        }
        other => Err(GgufError::InvalidValueType(other)),
    }
}

/// Fast deterministic 64-bit FNV-1a fingerprint over file size + first 1 MiB + last 64 KiB.
/// Avoids reading multi-gigabyte model files in full while uniquely identifying the file.
pub fn compute_fast_file_hash(path: &Path, file_size: u64) -> Result<String, GgufError> {
    let mut file = File::open(path)?;
    let mut hash: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;

    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(prime);
        }
    };

    feed(&file_size.to_le_bytes());

    let head_len = file_size.min(1024 * 1024) as usize;
    let mut buf = vec![0u8; head_len];
    file.read_exact(&mut buf)?;
    feed(&buf);

    if file_size > 1024 * 1024 {
        let tail_len = (file_size - 1024 * 1024).min(64 * 1024) as usize;
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;
        feed(&tail);
    }

    Ok(format!("{hash:016x}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING elements
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            push_str(buf, item);
        }
    }

    fn build_synthetic_gguf(moe: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&120u64.to_le_bytes()); // tensor_count

        let kv_count: u64 = if moe { 8 } else { 6 };
        buf.extend_from_slice(&kv_count.to_le_bytes());

        if moe {
            push_kv_str(&mut buf, "general.architecture", "qwen3moe");
            push_kv_str(&mut buf, "general.name", "Synthetic-MoE-35B");
            push_kv_u32(&mut buf, "general.file_type", 12);
            push_kv_str_array(
                &mut buf,
                "tokenizer.ggml.tokens",
                &["<bos>", "hello", "world"],
            );
            push_kv_u32(&mut buf, "qwen3moe.block_count", 40);
            push_kv_u32(&mut buf, "qwen3moe.context_length", 32768);
            push_kv_u32(&mut buf, "qwen3moe.expert_count", 128);
            push_kv_u32(&mut buf, "qwen3moe.expert_used_count", 8);
        } else {
            push_kv_str(&mut buf, "general.architecture", "llama");
            push_kv_str(&mut buf, "general.name", "Synthetic-Dense-8B");
            push_kv_u32(&mut buf, "llama.block_count", 32);
            push_kv_u32(&mut buf, "llama.context_length", 8192);
            push_kv_u32(&mut buf, "llama.embedding_length", 4096);
            push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &["a", "b"]);
        }
        buf
    }

    #[test]
    fn parses_synthetic_moe_gguf() {
        let data = build_synthetic_gguf(true);
        let mut cursor = Cursor::new(data);
        let info = parse_gguf_header(&mut cursor, 16 * 1024 * 1024 * 1024, "deadbeef".into())
            .expect("should parse MoE GGUF");

        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 120);
        assert_eq!(info.architecture, "qwen3moe");
        assert_eq!(info.name.as_deref(), Some("Synthetic-MoE-35B"));
        assert_eq!(info.file_type, Some(12));
        assert_eq!(info.block_count, 40);
        assert_eq!(info.context_length, Some(32768));
        assert_eq!(info.expert_count, 128);
        assert_eq!(info.expert_used_count, 8);
        assert!(info.is_moe);
        assert_eq!(info.file_size_mib(), 16384);
    }

    #[test]
    fn parses_synthetic_dense_gguf() {
        let data = build_synthetic_gguf(false);
        let mut cursor = Cursor::new(data);
        let info = parse_gguf_header(&mut cursor, 4 * 1024 * 1024 * 1024, "cafebabe".into())
            .expect("should parse dense GGUF");

        assert_eq!(info.architecture, "llama");
        assert_eq!(info.block_count, 32);
        assert_eq!(info.context_length, Some(8192));
        assert_eq!(info.embedding_length, Some(4096));
        assert_eq!(info.expert_count, 0);
        assert!(!info.is_moe);
    }

    #[test]
    fn rejects_invalid_magic() {
        let mut cursor = Cursor::new(b"NOPE\x03\x00\x00\x00".to_vec());
        let err = parse_gguf_header(&mut cursor, 8, "0".into()).unwrap_err();
        assert!(matches!(
            err,
            GgufError::InvalidMagic([b'N', b'O', b'P', b'E'])
        ));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&1u32.to_le_bytes());
        let mut cursor = Cursor::new(buf);
        let err = parse_gguf_header(&mut cursor, 8, "0".into()).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedVersion(1)));
    }

    #[test]
    fn inspects_synthetic_gguf_file_on_disk() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("tiny.gguf");
        std::fs::write(&path, build_synthetic_gguf(true)).expect("write");

        let info = inspect_gguf(&path).expect("inspect");
        assert!(info.is_moe);
        assert_eq!(info.block_count, 40);
        assert_eq!(info.file_hash.len(), 16);
    }
}
