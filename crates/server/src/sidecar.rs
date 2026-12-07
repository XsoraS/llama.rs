use crate::AppState;
use axum::{extract::State, response::Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Priority-aware async task runner for the 0.8B CPU Sidecar (0 MB VRAM).
/// Limits concurrent sidecar requests to the 2 CPU slots so pre-flight routing
/// and live headlines stay fast (~200-400ms) without CPU thrashing.
pub struct SidecarEngine {
    pub enabled: bool,
    pub url: Option<String>,
    slots: Arc<Semaphore>,
}

impl SidecarEngine {
    pub fn new(enabled: bool, url: Option<String>) -> Self {
        Self {
            enabled: enabled && url.is_some(),
            url,
            slots: Arc::new(Semaphore::new(2)),
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled && self.url.is_some()
    }

    async fn complete(
        &self,
        http: &reqwest::Client,
        system: &str,
        user: &str,
        max_tokens: u32,
        timeout_ms: u64,
    ) -> Option<String> {
        let url = self.url.as_ref()?;
        if !self.enabled {
            return None;
        }
        let _permit = self.slots.acquire().await.ok()?;
        let payload = json!({
            "model": "draft",
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ],
            "chat_template_kwargs": { "enable_thinking": false },
            "stream": false,
            "temperature": 0.1,
            "max_tokens": max_tokens
        });
        let endpoint = format!("{}/v1/chat/completions", url);
        let resp = http
            .post(&endpoint)
            .timeout(std::time::Duration::from_millis(timeout_ms))
            .json(&payload)
            .send()
            .await
            .ok()?;
        let v: Value = resp.json().await.ok()?;
        let raw = v
            .pointer("/choices/0/message/content")
            .and_then(|c| c.as_str())
            .unwrap_or("");
        Some(strip_think_tags(raw))
    }

    /// 1. Auto Chat Title (3-5 words)
    pub async fn generate_chat_title(
        &self,
        http: &reqwest::Client,
        user_msg: &str,
        assistant_msg: &str,
        lang: &str,
    ) -> String {
        let sys = if lang == "tr" {
            "Sadece 3-5 kelimelik kısa ve net bir Türkçe sohbet başlığı yaz. Tırnak, nokta veya açıklama ekleme."
        } else {
            "Output ONLY a concise 3-5 word chat title. No quotes, no period, no extra text."
        };
        let snippet = format!(
            "User: {}\nAssistant: {}",
            truncate_chars(user_msg, 240),
            truncate_chars(assistant_msg, 240)
        );
        self.complete(http, sys, &snippet, 24, 2500)
            .await
            .map(|s| clean_single_line(&s))
            .unwrap_or_default()
    }

    /// 2. Search Query Rewriter (turns conversational follow-ups into clean 2-4 word search queries)
    pub async fn rewrite_search_query(
        &self,
        http: &reqwest::Client,
        query: &str,
        recent_context: &[String],
    ) -> String {
        if !self.is_active() || query.split_whitespace().count() <= 3 && recent_context.is_empty() {
            return query.to_string();
        }
        let sys = "Rewrite the user's request into a clean 2-4 word web search query (keywords only, no question words, no quotes, no explanation).";
        let mut ctx_buf = String::new();
        for m in recent_context.iter().rev().take(2).rev() {
            ctx_buf.push_str("Context: ");
            ctx_buf.push_str(&truncate_chars(m, 160));
            ctx_buf.push('\n');
        }
        ctx_buf.push_str("Query: ");
        ctx_buf.push_str(&truncate_chars(query, 200));

        match self.complete(http, sys, &ctx_buf, 20, 1800).await {
            Some(rewritten) => {
                let cleaned = clean_single_line(&rewritten);
                if cleaned.is_empty() || cleaned.len() > 80 {
                    query.to_string()
                } else {
                    cleaned
                }
            }
            None => query.to_string(),
        }
    }

    /// 3. Pre-Flight Intent & Tool Router (~200-400ms classification)
    pub async fn route_intent(&self, http: &reqwest::Client, user_msg: &str) -> RouteDecision {
        // Fast deterministic pre-checks before calling 0.8B
        let lower = user_msg.to_lowercase();
        if !self.is_active() {
            return RouteDecision::none();
        }
        let sys = "Classify if the user message needs a tool BEFORE answering. Reply ONLY with one line:\n\
                   NONE\n\
                   TOOL:web_search|<2-4 word query>\n\
                   TOOL:calc|<math expression>\n\
                   TOOL:system_info|all\n\
                   Use web_search for current events, people, prices, news; calc for big arithmetic; system_info for CPU/GPU/RAM/OS questions. Otherwise NONE.";
        let Some(raw) = self
            .complete(http, sys, &truncate_chars(user_msg, 300), 32, 1500)
            .await
        else {
            return RouteDecision::none();
        };
        parse_route_decision(&raw, &lower)
    }

    /// 4. Broken JSON / Tool-Call Repairer
    pub async fn repair_json(&self, http: &reqwest::Client, broken: &str, schema_hint: &str) -> String {
        if serde_json::from_str::<Value>(broken).is_ok() {
            return broken.to_string();
        }
        if !self.is_active() {
            return heuristic_repair_json(broken);
        }
        let sys = "Fix the broken JSON so it is 100% valid JSON matching the schema. Output ONLY the valid JSON, nothing else.";
        let prompt = format!("Schema: {}\nBroken JSON:\n{}", schema_hint, truncate_chars(broken, 800));
        match self.complete(http, sys, &prompt, 192, 3000).await {
            Some(fixed) => {
                let trimmed = extract_json_object(&fixed);
                if serde_json::from_str::<Value>(&trimmed).is_ok() {
                    trimmed
                } else {
                    heuristic_repair_json(broken)
                }
            }
            None => heuristic_repair_json(broken),
        }
    }

    /// 5. Background Rolling Context Compression (compresses oldest 6-8 messages into ~300 tokens)
    pub async fn compress_context(
        &self,
        http: &reqwest::Client,
        messages: &[Value],
    ) -> Option<String> {
        if !self.is_active() || messages.is_empty() {
            return None;
        }
        let sys = "Summarize the conversation history below into a dense, factual memory block (~200-300 tokens). Preserve all technical decisions, file paths, code identifiers, numbers, and user preferences. Output ONLY the summary.";
        let mut transcript = String::with_capacity(2048);
        for m in messages.iter().take(8) {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            transcript.push_str(role);
            transcript.push_str(": ");
            transcript.push_str(&truncate_chars(content, 400));
            transcript.push('\n');
        }
        self.complete(http, sys, &transcript, 320, 6000).await
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RouteDecision {
    pub tool: Option<String>,
    pub arg: String,
    pub task_type: String,
}

impl RouteDecision {
    pub fn none() -> Self {
        Self {
            tool: None,
            arg: String::new(),
            task_type: "general".to_string(),
        }
    }
}

fn parse_route_decision(raw: &str, lower_msg: &str) -> RouteDecision {
    let line = clean_single_line(raw);
    if let Some(rest) = line.strip_prefix("TOOL:") {
        if let Some((tool, arg)) = rest.split_once('|') {
            let t = tool.trim().to_lowercase();
            if matches!(t.as_str(), "web_search" | "calc" | "system_info") {
                return RouteDecision {
                    tool: Some(t),
                    arg: arg.trim().to_string(),
                    task_type: "tool".to_string(),
                };
            }
        }
    }
    let task_type = if lower_msg.contains("code")
        || lower_msg.contains("rust")
        || lower_msg.contains("python")
        || lower_msg.contains("kod")
        || lower_msg.contains("algoritma")
        || lower_msg.contains("hesapla")
    {
        "code_math"
    } else {
        "general"
    };
    RouteDecision {
        tool: None,
        arg: String::new(),
        task_type: task_type.to_string(),
    }
}

fn strip_think_tags(raw: &str) -> String {
    if let Some(idx) = raw.rfind("</think>") {
        raw[idx + 8..].trim().to_string()
    } else {
        raw.trim().to_string()
    }
}

fn clean_single_line(s: &str) -> String {
    s.lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim()
        .trim_matches(|c| c == '"' || c == '\'' || c == '.' || c == '*' || c == '-')
        .trim()
        .to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

fn extract_json_object(s: &str) -> String {
    if let (Some(start), Some(end)) = (s.find('{'), s.rfind('}')) {
        if start <= end {
            return s[start..=end].to_string();
        }
    }
    s.trim().to_string()
}

/// Zero-latency fallback JSON bracket balancer when sidecar is unavailable.
pub fn heuristic_repair_json(broken: &str) -> String {
    let mut s = broken.trim().to_string();
    let open_braces = s.matches('{').count();
    let close_braces = s.matches('}').count();
    for _ in close_braces..open_braces {
        s.push('}');
    }
    let open_brackets = s.matches('[').count();
    let close_brackets = s.matches(']').count();
    for _ in close_brackets..open_brackets {
        s.push(']');
    }
    s
}

// --- Axum HTTP Handlers ---

pub async fn title_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let user_msg = body.get("user").and_then(|v| v.as_str()).unwrap_or("");
    let assistant_msg = body.get("assistant").and_then(|v| v.as_str()).unwrap_or("");
    let lang = body.get("lang").and_then(|v| v.as_str()).unwrap_or("en");
    let title = state
        .sidecar
        .generate_chat_title(&state.http, user_msg, assistant_msg, lang)
        .await;
    Json(json!({ "title": title }))
}

pub async fn rewrite_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let query = body.get("query").and_then(|v| v.as_str()).unwrap_or("");
    let ctx: Vec<String> = body
        .get("context")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let rewritten = state
        .sidecar
        .rewrite_search_query(&state.http, query, &ctx)
        .await;
    Json(json!({ "query": rewritten }))
}

pub async fn route_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let message = body.get("message").and_then(|v| v.as_str()).unwrap_or("");
    let decision = state.sidecar.route_intent(&state.http, message).await;
    Json(json!(decision))
}

pub async fn repair_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let broken = body.get("json").and_then(|v| v.as_str()).unwrap_or("");
    let schema = body.get("schema").and_then(|v| v.as_str()).unwrap_or("{}");
    let repaired = state.sidecar.repair_json(&state.http, broken, schema).await;
    let valid = serde_json::from_str::<Value>(&repaired).is_ok();
    Json(json!({ "repaired": repaired, "valid": valid }))
}

pub async fn compress_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let messages = body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let summary = state
        .sidecar
        .compress_context(&state.http, &messages)
        .await
        .unwrap_or_default();
    Json(json!({ "summary": summary }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_route_decision_tool() {
        let d = parse_route_decision("TOOL:web_search|RTX 5070 specs", "rtx 5070 specs");
        assert_eq!(d.tool.as_deref(), Some("web_search"));
        assert_eq!(d.arg, "RTX 5070 specs");
    }

    #[test]
    fn test_parse_route_decision_none_code() {
        let d = parse_route_decision("NONE", "write rust fibonacci code");
        assert!(d.tool.is_none());
        assert_eq!(d.task_type, "code_math");
    }

    #[test]
    fn test_heuristic_repair_json_closes_braces() {
        let fixed = heuristic_repair_json("{\"tool\": \"calc\", \"arg\": \"2+2\"");
        assert!(serde_json::from_str::<Value>(&fixed).is_ok());
    }
}
