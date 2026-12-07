use anyhow::{Context, Result};
use gguf::GgufFile;
use std::collections::HashMap;

pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub bos_id: u32,
    pub eos_id: u32,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .context("Missing tokenizer.ggml.tokens")?;

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(2);

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        Ok(Self {
            vocab,
            token_to_id,
            bos_id,
            eos_id,
        })
    }

    /// Greedy longest-match BPE/vocab encoding suitable for fast local tokenization.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // GPT-2 style space marker 'Ġ'
        let normalized = text.replace(' ', "\u{0120}").replace('\n', "\u{010A}");
        let chars: Vec<char> = normalized.chars().collect();
        let mut ids = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let max_len = (chars.len() - i).min(32);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let candidate: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.token_to_id.get(&candidate) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                // Fallback to single byte/char unknown
                i += 1;
            }
        }
        ids
    }

    pub fn decode_token(&self, id: u32) -> String {
        self.vocab
            .get(id as usize)
            .map(|s| s.replace('\u{0120}', " ").replace('\u{010A}', "\n"))
            .unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&id| self.decode_token(id)).collect()
    }
}
