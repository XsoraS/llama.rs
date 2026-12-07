use crate::AppState;
use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Json, Response},
};
use serde_json::{json, Value};
use std::sync::Arc;

pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut data = vec![json!({
        "id": state.model_name,
        "object": "model",
        "owned_by": "llama.rs"
    })];
    for m in &state.ollama_models {
        data.push(json!({
            "id": m.name,
            "object": "model",
            "owned_by": "ollama-zero-copy"
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(mut body): Json<Value>,
) -> Response {
    let prefix_hash = crate::slot_affinity::SlotAffinity::hash_openai_or_ollama(&body);
    let slot_id = state.slot_affinity.assign(prefix_hash);
    if let Some(obj) = body.as_object_mut() {
        if obj.get("model").is_none() {
            obj.insert("model".to_string(), Value::String(state.model_name.clone()));
        }
        obj.entry("cache_prompt".to_string())
            .or_insert(Value::Bool(true));
        obj.entry("id_slot".to_string())
            .or_insert(Value::Number(serde_json::Number::from(slot_id)));
    }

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

    let url = format!("{}/v1/chat/completions", state.backend_url);
    match state.http.post(&url).json(&body).send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            if let Some(k) = cache_key {
                if status.is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        state.resp_cache.insert(k, val.clone());
                        return Response::builder()
                            .status(status)
                            .header("content-type", "application/json")
                            .header("x-rslama-cache", "MISS")
                            .body(Body::from(val.to_string()))
                            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                    }
                }
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            Response::builder()
                .status(status)
                .header("content-type", ct)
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
