use crate::AppState;
use axum::{extract::State, response::Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagChunk {
    pub doc_id: String,
    pub chunk_index: usize,
    pub text: String,
    #[serde(skip)]
    tf: HashMap<String, usize>,
    #[serde(skip)]
    len: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RagHit {
    pub doc_id: String,
    pub chunk_index: usize,
    pub score: f64,
    pub text: String,
}

/// Zero-dependency pure-Rust BM25 index for local `@file` and drag-and-drop RAG.
pub struct LocalRagIndex {
    chunks: RwLock<Vec<RagChunk>>,
}

impl LocalRagIndex {
    pub fn new() -> Self {
        Self {
            chunks: RwLock::new(Vec::new()),
        }
    }

    /// Splits a document into overlapping ~120-word chunks and indexes them.
    pub fn index_document(&self, doc_id: &str, content: &str) -> usize {
        let new_chunks = chunk_text(doc_id, content, 120, 20);
        let count = new_chunks.len();
        if let Ok(mut guard) = self.chunks.write() {
            guard.retain(|c| c.doc_id != doc_id);
            guard.extend(new_chunks);
        }
        count
    }

    /// Returns top-k most relevant chunks using Okapi BM25 (k1 = 1.5, b = 0.75).
    pub fn query(&self, query_text: &str, top_k: usize) -> Vec<RagHit> {
        let Ok(guard) = self.chunks.read() else {
            return Vec::new();
        };
        let n = guard.len();
        if n == 0 {
            return Vec::new();
        }

        let q_terms: Vec<String> = tokenize(query_text);
        if q_terms.is_empty() {
            return Vec::new();
        }

        let avg_dl = guard.iter().map(|c| c.len).sum::<usize>() as f64 / (n as f64);
        let k1 = 1.5_f64;
        let b = 0.75_f64;

        // Document frequency for each unique query term
        let unique_q: HashSet<&str> = q_terms.iter().map(|s| s.as_str()).collect();
        let mut df: HashMap<&str, usize> = HashMap::with_capacity(unique_q.len());
        for &term in &unique_q {
            let count = guard.iter().filter(|c| c.tf.contains_key(term)).count();
            df.insert(term, count);
        }

        let mut scored: Vec<RagHit> = guard
            .iter()
            .filter_map(|c| {
                let mut score = 0.0_f64;
                let dl = c.len as f64;
                for &term in &unique_q {
                    let tf = *c.tf.get(term).unwrap_or(&0) as f64;
                    if tf == 0.0 {
                        continue;
                    }
                    let df_t = *df.get(term).unwrap_or(&0) as f64;
                    let idf = (((n as f64) - df_t + 0.5) / (df_t + 0.5) + 1.0).ln();
                    let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl.max(1.0)));
                    score += idf * ((tf * (k1 + 1.0)) / denom);
                }
                if score > 0.0 {
                    Some(RagHit {
                        doc_id: c.doc_id.clone(),
                        chunk_index: c.chunk_index,
                        score,
                        text: c.text.clone(),
                    })
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k.max(1));
        scored
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.chunks.write() {
            guard.clear();
        }
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_lowercase())
        .collect()
}

fn chunk_text(doc_id: &str, content: &str, words_per_chunk: usize, overlap: usize) -> Vec<RagChunk> {
    let words: Vec<&str> = content.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let step = words_per_chunk.saturating_sub(overlap).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut idx = 0usize;

    while start < words.len() {
        let end = (start + words_per_chunk).min(words.len());
        let text = words[start..end].join(" ");
        let tokens = tokenize(&text);
        let len = tokens.len();
        let mut tf = HashMap::with_capacity(len);
        for t in tokens {
            *tf.entry(t).or_insert(0) += 1;
        }
        chunks.push(RagChunk {
            doc_id: doc_id.to_string(),
            chunk_index: idx,
            text,
            tf,
            len,
        });
        if end == words.len() {
            break;
        }
        start += step;
        idx += 1;
    }
    chunks
}

// --- Axum HTTP Handlers ---

pub async fn index_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let doc_id = body
        .get("doc_id")
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("untitled");

    let content = if let Some(text) = body.get("content").and_then(|v| v.as_str()) {
        text.to_string()
    } else if let Some(path) = body.get("path").and_then(|v| v.as_str()) {
        match crate::security::sandboxed_path(path) {
            Ok(safe_p) => std::fs::read_to_string(safe_p).unwrap_or_default(),
            Err(msg) => return Json(json!({ "ok": false, "chunks": 0, "error": msg })),
        }
    } else {
        String::new()
    };

    if content.is_empty() {
        return Json(json!({ "ok": false, "chunks": 0, "error": "Empty content or unreadable path" }));
    }
    let chunks = state.rag.index_document(doc_id, &content);
    Json(json!({ "ok": true, "doc_id": doc_id, "chunks": chunks }))
}

pub async fn query_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let q = body.get("query").and_then(|v| v.as_str()).unwrap_or("");
    let top_k = body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
    let hits = state.rag.query(q, top_k);
    Json(json!({ "hits": hits }))
}

pub async fn clear_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    state.rag.clear();
    Json(json!({ "ok": true }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bm25_rag_ranks_relevant_chunk_first() {
        let rag = LocalRagIndex::new();
        rag.index_document("notes.md", "CUDA 12.6 NVRTC kernel compiles Q4_K GEMV for RTX 5070.");
        rag.index_document("recipe.md", "Boil water and add pasta for ten minutes with olive oil.");
        let hits = rag.query("RTX 5070 CUDA kernel", 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "notes.md");
    }
}
