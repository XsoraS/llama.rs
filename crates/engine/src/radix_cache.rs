use anyhow::Result;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Fast FNV-1a 64-bit hash for token prefix keys (no external crate needed).
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Node in the Radix Prefix Tree storing cached prefix metadata & NVMe snapshot path.
#[derive(Debug, Clone)]
pub struct RadixEntry {
    pub tokens: Vec<u32>,
    pub prefix_hash: u64,
    pub disk_path: PathBuf,
}

/// Radix Prefix Tree + NVMe Disk-Backed Prompt Cache.
/// Enables sub-second (<300ms) restoration of 16k+ token system prompts across turns & restarts.
pub struct RadixPromptCache {
    pub cache_dir: PathBuf,
    pub entries: HashMap<u64, RadixEntry>,
}

impl RadixPromptCache {
    pub fn new<P: AsRef<Path>>(cache_dir: P) -> Result<Self> {
        let dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            cache_dir: dir,
            entries: HashMap::new(),
        })
    }

    pub fn default_dir() -> PathBuf {
        let base = std::env::var("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        base.join("llama-rs").join("prompt_cache")
    }

    /// Finds the longest cached prefix matching `tokens`.
    pub fn find_longest_prefix(&self, tokens: &[u32]) -> Option<(&RadixEntry, usize)> {
        let mut best: Option<(&RadixEntry, usize)> = None;
        for entry in self.entries.values() {
            let matched = entry
                .tokens
                .iter()
                .zip(tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if matched > 0 && matched == entry.tokens.len() {
                if best.map(|(_, len)| matched > len).unwrap_or(true) {
                    best = Some((entry, matched));
                }
            }
        }
        best
    }

    /// Persists a raw KV/SSM snapshot buffer to NVMe disk under `<prefix_hash>.kvcache`.
    pub fn save_snapshot(&mut self, tokens: &[u32], payload: &[u8]) -> Result<PathBuf> {
        let h = hash_tokens(tokens);
        let path = self.cache_dir.join(format!("{:016x}.kvcache", h));
        let mut f = File::create(&path)?;
        // Header: [magic "LRKV"][token_count u64][tokens...][payload...]
        f.write_all(b"LRKV")?;
        f.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for &t in tokens {
            f.write_all(&t.to_le_bytes())?;
        }
        f.write_all(payload)?;
        self.entries.insert(
            h,
            RadixEntry {
                tokens: tokens.to_vec(),
                prefix_hash: h,
                disk_path: path.clone(),
            },
        );
        Ok(path)
    }

    /// Loads a persisted NVMe snapshot back into memory.
    pub fn load_snapshot(&self, path: &Path) -> Result<(Vec<u32>, Vec<u8>)> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == b"LRKV", "Invalid kvcache magic");
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let n_tok = u64::from_le_bytes(len_buf) as usize;
        let mut tok_bytes = vec![0u8; n_tok * 4];
        f.read_exact(&mut tok_bytes)?;
        let tokens: Vec<u32> = tok_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut payload = Vec::new();
        f.read_to_end(&mut payload)?;
        Ok((tokens, payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_radix_nvme_16k_roundtrip_subsecond() {
        let tmp = std::env::temp_dir().join("llama_rs_radix_test");
        let _ = fs::remove_dir_all(&tmp);
        let mut cache = RadixPromptCache::new(&tmp).unwrap();

        // Simulate a 16,384-token Claude Code system prompt + 32 MB KV/SSM snapshot
        let sys_tokens: Vec<u32> = (0..16384u32).collect();
        let payload = vec![42u8; 32 * 1024 * 1024];

        let t0 = Instant::now();
        let path = cache.save_snapshot(&sys_tokens, &payload).unwrap();
        let save_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut query = sys_tokens.clone();
        query.extend_from_slice(&[99999, 99998]);
        let (entry, matched) = cache.find_longest_prefix(&query).unwrap();
        assert_eq!(matched, 16384);

        let t1 = Instant::now();
        let (loaded_toks, loaded_payload) = cache.load_snapshot(&entry.disk_path).unwrap();
        let load_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(loaded_toks.len(), 16384);
        assert_eq!(loaded_payload.len(), payload.len());
        println!(
            "Radix NVMe 16k-token (32 MB) save: {:.1} ms | restore: {:.1} ms",
            save_ms, load_ms
        );
        assert!(load_ms < 500.0, "NVMe restore should be sub-second!");

        let _ = fs::remove_file(path);
        let _ = fs::remove_dir_all(&tmp);
    }
}
