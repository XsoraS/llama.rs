use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct OllamaLocalModel {
    pub name: String,
    pub blob_path: PathBuf,
    pub size_bytes: u64,
}

/// Scans `%USERPROFILE%\.ollama\models\manifests` and resolves GGUF blob paths
/// directly from `%USERPROFILE%\.ollama\models\blobs` with ZERO disk duplication.
pub fn discover_ollama_models() -> Vec<OllamaLocalModel> {
    let home = match std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        Ok(h) => PathBuf::from(h),
        Err(_) => return Vec::new(),
    };
    let root = home.join(".ollama").join("models");
    let manifests_dir = root.join("manifests");
    let blobs_dir = root.join("blobs");
    if !manifests_dir.exists() {
        return Vec::new();
    }

    let mut found = Vec::new();
    walk_manifests(&manifests_dir, &manifests_dir, &blobs_dir, &mut found);
    found
}

fn walk_manifests(base: &Path, dir: &Path, blobs_dir: &Path, out: &mut Vec<OllamaLocalModel>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_manifests(base, &path, blobs_dir, out);
        } else if path.is_file() {
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(layers) = val.get("layers").and_then(|l| l.as_array()) {
                        for layer in layers {
                            let mt = layer
                                .get("mediaType")
                                .and_then(|m| m.as_str())
                                .unwrap_or("");
                            if mt.contains("ollama.image.model") {
                                if let Some(digest) = layer.get("digest").and_then(|d| d.as_str()) {
                                    let blob_name = digest.replace(':', "-");
                                    let blob_path = blobs_dir.join(blob_name);
                                    let size_bytes = layer
                                        .get("size")
                                        .and_then(|s| s.as_u64())
                                        .unwrap_or(0);
                                    if blob_path.exists() {
                                        let rel = path.strip_prefix(base).unwrap_or(&path);
                                        let parts: Vec<String> = rel
                                            .components()
                                            .map(|c| c.as_os_str().to_string_lossy().into_owned())
                                            .collect();
                                        let name = if parts.len() >= 2 {
                                            format!(
                                                "{}:{}",
                                                parts[parts.len() - 2],
                                                parts[parts.len() - 1]
                                            )
                                        } else {
                                            parts.join("/")
                                        };
                                        out.push(OllamaLocalModel {
                                            name,
                                            blob_path,
                                            size_bytes,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
