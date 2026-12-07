use crate::AppState;
use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Json, Response},
};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::sync::Arc;

#[derive(Deserialize)]
struct SseChunk<'a> {
    #[serde(borrow, default)]
    choices: Vec<SseChoice<'a>>,
}

#[derive(Deserialize)]
struct SseChoice<'a> {
    #[serde(borrow)]
    delta: Option<SseDelta<'a>>,
}

#[derive(Deserialize)]
struct SseDelta<'a> {
    #[serde(borrow)]
    content: Option<Cow<'a, str>>,
    #[serde(borrow)]
    reasoning_content: Option<Cow<'a, str>>,
    tool_calls: Option<Value>,
}

#[derive(Serialize)]
struct OllamaNdjsonChunk<'a> {
    model: &'a str,
    message: OllamaNdjsonMsg<'a>,
    done: bool,
}

#[derive(Serialize)]
struct OllamaNdjsonMsg<'a> {
    role: &'static str,
    content: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    thinking: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Value>,
}

fn translate_sse_bytes(text: &str, model_name: &str, out: &mut String) {
    for line in text.lines() {
        let l = line.trim();
        let Some(data) = l.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            let done_chunk = OllamaNdjsonChunk {
                model: model_name,
                message: OllamaNdjsonMsg {
                    role: "assistant",
                    content: "",
                    thinking: "",
                    tool_calls: None,
                },
                done: true,
            };
            if let Ok(s) = serde_json::to_string(&done_chunk) {
                out.push_str(&s);
                out.push('\n');
            }
            continue;
        }
        if let Ok(chunk) = serde_json::from_str::<SseChunk>(data) {
            if let Some(delta) = chunk.choices.into_iter().next().and_then(|c| c.delta) {
                let content = delta.content.as_deref().unwrap_or("");
                let reasoning = delta.reasoning_content.as_deref().unwrap_or("");
                let has_tools = delta.tool_calls.is_some();
                if !content.is_empty() || !reasoning.is_empty() || has_tools {
                    let ndjson = OllamaNdjsonChunk {
                        model: model_name,
                        message: OllamaNdjsonMsg {
                            role: "assistant",
                            content,
                            thinking: reasoning,
                            tool_calls: delta.tool_calls,
                        },
                        done: false,
                    };
                    if let Ok(s) = serde_json::to_string(&ndjson) {
                        out.push_str(&s);
                        out.push('\n');
                    }
                }
            }
        }
    }
}

pub async fn ollama_tags(State(state): State<Arc<AppState>>) -> Response {
    if state.backend_kind == "llama-cpp" {
        let mut seen = std::collections::HashSet::new();
        let mut models = Vec::new();
        seen.insert(state.model_name.clone());
        models.push(json!({
            "name": state.model_name,
            "model": state.model_name,
            "details": { "family": "gguf", "format": "gguf", "backend": "llama-server" }
        }));

        // Scan %LOCALAPPDATA%\rslama\models\*.gguf
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let dir = std::path::PathBuf::from(local_app).join("rslama").join("models");
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                            if seen.insert(stem.to_string()) {
                                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                                models.push(json!({
                                    "name": stem,
                                    "model": stem,
                                    "size": size,
                                    "details": { "format": "gguf", "source": "rslama-models" }
                                }));
                            }
                        }
                    }
                }
            }
        }

        // Also include zero-copy discovered Ollama local models
        for m in &state.ollama_models {
            if seen.insert(m.name.clone()) {
                models.push(json!({
                    "name": m.name,
                    "model": m.name,
                    "size": m.size_bytes,
                    "details": { "format": "gguf", "source": "ollama-zero-copy" }
                }));
            }
        }

        return (StatusCode::OK, Json(json!({ "models": models }))).into_response();
    }
    let url = format!("{}/api/tags", state.backend_url);
    match state.http.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from_stream(resp.bytes_stream()))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        _ => {
            let mut models = vec![json!({
                "name": state.model_name,
                "model": state.model_name,
                "details": { "family": "qwen35", "format": "gguf" }
            })];
            for m in &state.ollama_models {
                models.push(json!({
                    "name": m.name,
                    "model": m.name,
                    "size": m.size_bytes,
                    "details": { "format": "gguf", "source": "ollama-zero-copy" }
                }));
            }
            (StatusCode::OK, Json(json!({ "models": models }))).into_response()
        }
    }
}

pub async fn ollama_ps(State(state): State<Arc<AppState>>) -> Response {
    if state.backend_kind == "llama-cpp" {
        return (
            StatusCode::OK,
            Json(json!({
                "models": [{
                    "name": state.model_name,
                    "size_vram": 11_000_000_000u64,
                    "backend": "llama-server (CUDA + Speculative)"
                }]
            })),
        )
            .into_response();
    }
    let url = format!("{}/api/ps", state.backend_url);
    match state.http.get(&url).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from_stream(resp.bytes_stream()))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Backend error: {}", e) })),
        )
            .into_response(),
    }
}

pub async fn ollama_chat(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let cache_key = if crate::cache::ResponseCache::is_cacheable(&body) {
        let k = crate::cache::ResponseCache::hash_key(&body);
        if let Some(hit) = state.resp_cache.get(k) {
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .header("x-rslama-cache", "HIT")
                .body(Body::from(hit.to_string()))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        }
        Some(k)
    } else {
        None
    };

    if state.backend_kind == "llama-cpp" {
        return llama_cpp_chat(state, body, cache_key).await;
    }

    let url = format!("{}/api/chat", state.backend_url);
    match state.http.post(&url).json(&body).send().await {
        Ok(resp) if resp.status().is_success() => {
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            if let Some(k) = cache_key {
                if let Ok(val) = resp.json::<Value>().await {
                    state.resp_cache.insert(k, val.clone());
                    return Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .header("x-rslama-cache", "MISS")
                        .body(Body::from(val.to_string()))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/x-ndjson")
                .to_string();
            Response::builder()
                .status(status)
                .header("content-type", ct)
                .body(Body::from_stream(resp.bytes_stream()))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Ok(_err_resp) => {
            let model = body
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(&state.model_name);
            let mut prompt = String::new();
            if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
                for m in msgs {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                    let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                    prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
                }
            }
            prompt.push_str("<|im_start|>assistant\n");

            let gen_url = format!("{}/api/generate", state.backend_url);
            let gen_body = json!({
                "model": model,
                "prompt": prompt,
                "raw": true,
                "stream": true,
                "options": { "stop": ["<|im_end|>", "<|im_start|>"] }
            });
            match state.http.post(&gen_url).json(&gen_body).send().await {
                Ok(r) => {
                    let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::OK);
                    Response::builder()
                        .status(status)
                        .header("content-type", "application/x-ndjson")
                        .body(Body::from_stream(r.bytes_stream()))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                }
                Err(e) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": format!("Fallback error: {}", e) })),
                )
                    .into_response(),
            }
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Backend error: {}", e) })),
        )
            .into_response(),
    }
}

#[derive(Debug, Clone, Copy)]
struct SamplerProfile {
    temperature: f64,
    repeat_penalty: f64,
    dry_multiplier: f64,
}

impl SamplerProfile {
    fn from_request(body: &Value) -> Self {
        let has_tools = body.get("tools").is_some()
            || body.get("grammar").is_some()
            || body.get("response_format").is_some();
        let task = body
            .get("task_profile")
            .and_then(|v| v.as_str())
            .unwrap_or(if has_tools { "tool" } else { "general" });

        let mut prof = match task {
            "tool" => Self {
                temperature: 0.1,
                repeat_penalty: 1.0,
                dry_multiplier: 0.0,
            },
            "code_math" => Self {
                temperature: 0.2,
                repeat_penalty: 1.03,
                dry_multiplier: 0.3,
            },
            _ => Self {
                temperature: 0.7,
                repeat_penalty: 1.12,
                dry_multiplier: 0.8,
            },
        };
        if let Some(t) = body
            .get("options")
            .and_then(|o| o.get("temperature"))
            .and_then(|t| t.as_f64())
        {
            prof.temperature = t;
        }
        prof
    }
}

fn resolve_think_budget(body: &Value) -> Option<usize> {
    if let Some(n) = body.get("think_budget").and_then(|v| v.as_u64()) {
        return if n > 0 { Some(n as usize) } else { None };
    }
    match body.get("think_level").and_then(|v| v.as_str()) {
        Some("low") => Some(256),
        Some("medium") => Some(1024),
        Some("high") => Some(2048),
        Some("max") => Some(4096),
        _ => None,
    }
}

async fn llama_cpp_chat(
    state: Arc<AppState>,
    body: Value,
    cache_key: Option<u64>,
) -> Response {
    let stream_req = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let prof = SamplerProfile::from_request(&body);
    let max_tokens = body
        .get("options")
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64());
    let think_budget = resolve_think_budget(&body);

    let mut msgs = body.get("messages").cloned().unwrap_or_else(|| json!([]));
    let think_off = body.get("think").and_then(|v| v.as_bool()) == Some(false);
    if think_off {
        if let Some(arr) = msgs.as_array_mut() {
            arr.push(json!({ "role": "assistant", "content": "<think>\n\n</think>\n\n" }));
        }
    }

    let prefix_hash = crate::slot_affinity::SlotAffinity::hash_openai_or_ollama(&body);
    let slot_id = state.slot_affinity.assign(prefix_hash);

    let mut oai = json!({
        "model": state.model_name,
        "messages": msgs,
        "stream": stream_req,
        "cache_prompt": true,
        "id_slot": slot_id,
        "temperature": prof.temperature,
        "max_tokens": max_tokens.unwrap_or(4096),
        "top_p": 0.9,
        "min_p": 0.05,
        "repeat_penalty": prof.repeat_penalty,
        "repeat_last_n": 256,
        "dry_multiplier": prof.dry_multiplier,
        "dry_base": 1.75,
        "dry_allowed_length": 3,
        "dry_sequence_breakers": ["\n", ":", "\"", "*", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    });
    if think_off {
        oai["chat_template_kwargs"] = json!({ "enable_thinking": false });
    } else {
        oai["chat_template_kwargs"] = json!({ "enable_thinking": true });
    }
    // Lazy GBNF grammar / JSON Schema tool calling passthrough
    for key in ["grammar", "grammar_triggers", "response_format", "tools", "tool_choice"] {
        if let Some(val) = body.get(key) {
            oai[key] = val.clone();
        }
    }

    let url = format!("{}/v1/chat/completions", state.backend_url);
    let resp = match state.http.post(&url).json(&oai).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": format!("llama-server error: {}", e) })),
            )
                .into_response();
        }
    };

    if !stream_req {
        let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        let content = val
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let prompt_n = val.pointer("/timings/prompt_n").and_then(|v| v.as_u64()).unwrap_or(0);
        let prompt_ms = val.pointer("/timings/prompt_ms").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let pred_n = val.pointer("/timings/predicted_n").and_then(|v| v.as_u64()).unwrap_or(0);
        let pred_ms = val.pointer("/timings/predicted_ms").and_then(|v| v.as_f64()).unwrap_or(1.0);

        let out = json!({
            "model": state.model_name,
            "message": { "role": "assistant", "content": content },
            "done": true,
            "prompt_eval_count": prompt_n,
            "prompt_eval_duration": (prompt_ms * 1_000_000.0) as u64,
            "eval_count": pred_n,
            "eval_duration": (pred_ms * 1_000_000.0) as u64
        });
        if let Some(k) = cache_key {
            state.resp_cache.insert(k, out.clone());
        }
        return (StatusCode::OK, Json(out)).into_response();
    }

    // Hard Thinking Budget enforcement: if budget is set and thinking is active,
    // monitor reasoning tokens and cut off + inject </think> + continue seamlessly.
    if let Some(budget) = think_budget {
        if !think_off {
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(64);
            let model_name = state.model_name.clone();
            let http = state.http.clone();
            let cont_url = url.clone();
            let mut cont_oai = oai.clone();

            tokio::spawn(async move {
                let mut stream = resp.bytes_stream();
                let mut reasoning_tokens = 0usize;
                let mut reasoning_acc = String::new();
                let mut hit_budget = false;
                let mut saw_content = false;

                while let Some(chunk_res) = stream.next().await {
                    let Ok(bytes) = chunk_res else { break };
                    let text = String::from_utf8_lossy(&bytes);
                    let mut out_lines = String::with_capacity(256);

                    for line in text.lines() {
                        let l = line.trim();
                        let Some(data) = l.strip_prefix("data: ") else { continue };
                        if data == "[DONE]" {
                            translate_sse_bytes("data: [DONE]\n", &model_name, &mut out_lines);
                            continue;
                        }
                        if let Ok(chunk) = serde_json::from_str::<SseChunk>(data) {
                            if let Some(delta) = chunk.choices.into_iter().next().and_then(|c| c.delta) {
                                let content = delta.content.as_deref().unwrap_or("");
                                let reasoning = delta.reasoning_content.as_deref().unwrap_or("");
                                if !content.is_empty() {
                                    saw_content = true;
                                }
                                if !reasoning.is_empty() && !saw_content {
                                    reasoning_tokens += 1;
                                    reasoning_acc.push_str(reasoning);
                                }
                                if !content.is_empty() || !reasoning.is_empty() || delta.tool_calls.is_some() {
                                    let ndjson = OllamaNdjsonChunk {
                                        model: &model_name,
                                        message: OllamaNdjsonMsg {
                                            role: "assistant",
                                            content,
                                            thinking: reasoning,
                                            tool_calls: delta.tool_calls,
                                        },
                                        done: false,
                                    };
                                    if let Ok(s) = serde_json::to_string(&ndjson) {
                                        out_lines.push_str(&s);
                                        out_lines.push('\n');
                                    }
                                }
                            }
                        }
                        if !saw_content && reasoning_tokens >= budget {
                            hit_budget = true;
                            break;
                        }
                    }

                    if !out_lines.is_empty() {
                        let _ = tx.send(Ok(axum::body::Bytes::from(out_lines))).await;
                    }
                    if hit_budget {
                        break;
                    }
                }

                // If budget was exceeded inside <think>, close </think> and force final answer
                if hit_budget {
                    if let Some(arr) = cont_oai.get_mut("messages").and_then(|m| m.as_array_mut()) {
                        arr.push(json!({
                            "role": "assistant",
                            "content": format!("<think>\n{}\n</think>\n\n", reasoning_acc)
                        }));
                    }
                    cont_oai["chat_template_kwargs"] = json!({ "enable_thinking": false });
                    if let Ok(cont_resp) = http.post(&cont_url).json(&cont_oai).send().await {
                        let mut cstream = cont_resp.bytes_stream();
                        while let Some(c_res) = cstream.next().await {
                            if let Ok(bytes) = c_res {
                                let mut out_lines = String::with_capacity(256);
                                translate_sse_bytes(&String::from_utf8_lossy(&bytes), &model_name, &mut out_lines);
                                if !out_lines.is_empty() {
                                    let _ = tx.send(Ok(axum::body::Bytes::from(out_lines))).await;
                                }
                            }
                        }
                    }
                }
            });

            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/x-ndjson")
                .body(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx)))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        }
    }

    let model_name = state.model_name.clone();
    let byte_stream = resp.bytes_stream().map(move |chunk_res| {
        let mut out_lines = String::with_capacity(256);
        if let Ok(bytes) = chunk_res {
            let text = String::from_utf8_lossy(&bytes);
            translate_sse_bytes(&text, &model_name, &mut out_lines);
        }
        Ok::<_, std::io::Error>(axum::body::Bytes::from(out_lines))
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(byte_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_copy_sse_to_ndjson_translation() {
        let sse = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\",\"content\":\"\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
                   data: [DONE]\n";
        let mut out = String::with_capacity(256);
        translate_sse_bytes(sse, "next3", &mut out);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("\"thinking\":\"plan\""));
        assert!(lines[1].contains("\"content\":\"Hello\""));
        assert!(lines[2].contains("\"done\":true"));
    }
}
