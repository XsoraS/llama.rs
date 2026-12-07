use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

/// Maps conversation sessions or system+tools prefix hashes to stable `llama-server` KV slots
/// (`id_slot`), maximizing prompt-cache reuse and minimizing TTFT.
pub struct SlotAffinity {
    num_slots: usize,
    inner: Mutex<SlotTable>,
}

struct SlotTable {
    key_to_slot: HashMap<u64, (usize, u64)>,
    slot_last_used: Vec<u64>,
    tick: u64,
}

impl SlotAffinity {
    pub fn new(num_slots: usize) -> Self {
        let slots = num_slots.max(1);
        Self {
            num_slots: slots,
            inner: Mutex::new(SlotTable {
                key_to_slot: HashMap::with_capacity(slots * 4),
                slot_last_used: vec![0; slots],
                tick: 0,
            }),
        }
    }

    /// Assigns or retrieves a sticky `id_slot` for the given prefix/session hash.
    pub fn assign(&self, prefix_hash: u64) -> usize {
        if self.num_slots <= 1 {
            return 0;
        }
        let Ok(mut table) = self.inner.lock() else {
            return 0;
        };
        table.tick = table.tick.wrapping_add(1);
        let now = table.tick;

        if let Some((slot, last)) = table.key_to_slot.get_mut(&prefix_hash) {
            let s = *slot;
            *last = now;
            if s < table.slot_last_used.len() {
                table.slot_last_used[s] = now;
            }
            return s;
        }

        // Evict least-recently-used slot
        let mut best_slot = 0usize;
        let mut oldest = u64::MAX;
        for (idx, &ts) in table.slot_last_used.iter().enumerate() {
            if ts < oldest {
                oldest = ts;
                best_slot = idx;
            }
        }
        table.slot_last_used[best_slot] = now;
        table.key_to_slot.retain(|_, (s, _)| *s != best_slot);
        table.key_to_slot.insert(prefix_hash, (best_slot, now));
        best_slot
    }

    /// Computes a stable FNV-1a 64-bit hash from an OpenAI/Ollama request body using:
    /// - explicit `session_id` / `user` if present
    /// - otherwise system message(s) + tool definitions (the reusable KV prefix).
    pub fn hash_openai_or_ollama(body: &Value) -> u64 {
        let mut h = FnvHasher::new();
        if let Some(sid) = body
            .get("session_id")
            .or_else(|| body.get("user"))
            .and_then(|v| v.as_str())
        {
            h.write_str("sid:");
            h.write_str(sid);
            return h.finish();
        }

        if let Some(tools) = body.get("tools") {
            h.write_str("tools:");
            h.write_str(&tools.to_string());
        }
        if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
            let mut found_system = false;
            for m in msgs {
                if m.get("role").and_then(|r| r.as_str()) == Some("system") {
                    found_system = true;
                    h.write_str("sys:");
                    if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
                        h.write_str(c);
                    } else if let Some(v) = m.get("content") {
                        h.write_str(&v.to_string());
                    }
                }
            }
            // Fallback to first message prefix if no system prompt
            if !found_system {
                if let Some(first) = msgs.first() {
                    h.write_str("m0:");
                    if let Some(c) = first.get("content").and_then(|v| v.as_str()) {
                        let prefix: String = c.chars().take(128).collect();
                        h.write_str(&prefix);
                    }
                }
            }
        }
        h.finish()
    }

    /// Computes a stable prefix hash for Anthropic `/v1/messages` requests,
    /// explicitly honoring `cache_control` blocks in `system`, `tools`, and `messages`.
    pub fn hash_anthropic(body: &Value) -> (u64, bool) {
        let mut h = FnvHasher::new();
        let mut has_cache_control = false;

        if let Some(sys) = body.get("system") {
            if let Some(s) = sys.as_str() {
                h.write_str("asys:");
                h.write_str(s);
            } else if let Some(arr) = sys.as_array() {
                for block in arr {
                    if block.get("cache_control").is_some() {
                        has_cache_control = true;
                    }
                    if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                        h.write_str("asysb:");
                        h.write_str(t);
                    }
                }
            }
        }

        if let Some(tools) = body.get("tools").and_then(|v| v.as_array()) {
            for t in tools {
                if t.get("cache_control").is_some() {
                    has_cache_control = true;
                }
                if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                    h.write_str("atool:");
                    h.write_str(name);
                }
            }
        }

        if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
            for m in msgs {
                if let Some(blocks) = m.get("content").and_then(|v| v.as_array()) {
                    for b in blocks {
                        if b.get("cache_control").is_some() {
                            has_cache_control = true;
                            if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                h.write_str("acache:");
                                let prefix: String = t.chars().take(256).collect();
                                h.write_str(&prefix);
                            }
                        }
                    }
                }
            }
        }

        (h.finish(), has_cache_control)
    }
}

struct FnvHasher(u64);

impl FnvHasher {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn write_str(&mut self, s: &str) {
        for b in s.as_bytes() {
            self.0 ^= *b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_sticky_slot_and_lru_eviction() {
        let aff = SlotAffinity::new(2);
        let s1 = aff.assign(100);
        let s2 = aff.assign(200);
        assert_ne!(s1, s2);
        // Same hash returns same slot
        assert_eq!(aff.assign(100), s1);
        // Third hash evicts LRU (200)
        let s3 = aff.assign(300);
        assert_eq!(s3, s2);
    }

    #[test]
    fn test_anthropic_cache_control_detection() {
        let req = json!({
            "system": [
                { "type": "text", "text": "You are Claude.", "cache_control": { "type": "ephemeral" } }
            ],
            "messages": [{ "role": "user", "content": "hello" }]
        });
        let (h1, has_cc) = SlotAffinity::hash_anthropic(&req);
        assert!(has_cc);
        let req2 = json!({
            "system": [
                { "type": "text", "text": "You are Claude.", "cache_control": { "type": "ephemeral" } }
            ],
            "messages": [{ "role": "user", "content": "different follow-up" }]
        });
        let (h2, _) = SlotAffinity::hash_anthropic(&req2);
        assert_eq!(h1, h2);
    }
}
