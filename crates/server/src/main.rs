mod api_ollama;
mod api_openai;
mod cache;
mod ollama_store;
mod rag;
mod security;
mod sidecar;
mod skills;
mod slot_affinity;
mod tools;
mod vram_guard;

use anyhow::Result;
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use clap::{Parser, Subcommand};
use engine::model_qwen35::Qwen35Engine;
use serde::Serialize;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::Mutex;

#[derive(Parser)]
#[command(name = "llama-rs", about = "Rust + CUDA GGUF inference engine & universal gateway (https://github.com/XsoraS/llama.rs)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Benchmark CUDA vs CPU throughput on a real GGUF model
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
    },
    /// Start universal API server (Anthropic + OpenAI + Ollama) with managed high-speed CUDA backend
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        /// Backend engine: "llama-cpp" (default, fastest) or "ollama"
        #[arg(long, default_value = "llama-cpp")]
        backend: String,
        #[arg(long, default_value = "http://127.0.0.1:11436")]
        backend_url: String,
        /// Optional draft GGUF for speculative decoding
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long, default_value_t = 38)]
        gpu_layers: usize,
        #[arg(long, default_value_t = 16)]
        draft_max: usize,
        /// FlashAttention mode: on, off, auto (default: on when ctx >= 8192)
        #[arg(long)]
        flash_attn: Option<String>,
        /// KV cache K quantization type: f16, q8_0, q4_0 (default: q8_0 when ctx >= 8192)
        #[arg(long)]
        cache_type_k: Option<String>,
        /// KV cache V quantization type: f16, q8_0, q4_0 (default: q8_0 when ctx >= 8192)
        #[arg(long)]
        cache_type_v: Option<String>,
        /// KV cache compression preset: auto, balanced (q8_0), turboquant (q4_0 + FA), f16
        #[arg(long, default_value = "auto")]
        kv_profile: String,
        /// Minimum prefix length to reuse KV cache via --cache-reuse (0 disables)
        #[arg(long, default_value_t = 256)]
        cache_reuse: usize,
        /// Enable 0 MB VRAM n-gram / prompt-lookup speculative decoding (--lookup-cache-dynamic)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        lookup_cache_dynamic: bool,
        /// Number of parallel KV slots (default: 1)
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        /// Disable Windows WDDM Auto-Fit VRAM Guard
        #[arg(long, default_value_t = false)]
        no_vram_guard: bool,
        /// Enable 0.8B CPU Sidecar multi-purpose async engine (0 MB VRAM)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        sidecar: bool,
        /// Claude Code / Cursor single-command bridge preset (Anthropic /v1/messages + KV cache_control)
        #[arg(long, default_value_t = false)]
        claude: bool,
        /// Optional API key to protect /v1/* and /api/* endpoints (or set LLAMA_RS_API_KEY env)
        #[arg(long)]
        api_key: Option<String>,
        /// Allow unsafe local shell/code execution tools (run_shell, code_interpreter). Disabled by default.
        #[arg(long, default_value_t = false)]
        allow_unsafe_tools: bool,
    },
}

pub struct EngineConfig {
    pub model_path: PathBuf,
    pub draft_model: Option<PathBuf>,
    pub ctx_size: usize,
    pub gpu_layers: usize,
    pub kv_profile: String,
    pub draft_max: usize,
    pub parallel: usize,
    pub cache_reuse: usize,
    pub lookup_cache_dynamic: bool,
    pub no_vram_guard: bool,
    pub applied_gpu_layers: usize,
    pub applied_kv_k: String,
    pub applied_kv_v: String,
    pub child: Option<tokio::process::Child>,
}

pub struct AppState {
    pub engine: Option<Mutex<Qwen35Engine>>,
    pub model_name: String,
    pub backend_kind: String,
    pub backend_url: String,
    pub draft_url: Option<String>,
    pub ctx_size: usize,
    pub http: reqwest::Client,
    pub resp_cache: cache::ResponseCache,
    pub slot_affinity: slot_affinity::SlotAffinity,
    pub sidecar: sidecar::SidecarEngine,
    pub rag: rag::LocalRagIndex,
    pub security: Arc<security::SecurityState>,
    pub engine_cfg: Mutex<EngineConfig>,
    pub ollama_models: Vec<ollama_store::OllamaLocalModel>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    model: String,
}

const UI_HTML: &str = include_str!("ui.html");
const LOGO_PNG: &[u8] = include_bytes!("rslama_logo.png");

async fn index_ui() -> Html<&'static str> {
    Html(UI_HTML)
}

async fn logo_png() -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "image/png")
        .header("cache-control", "public, max-age=86400")
        .body(Body::from(LOGO_PNG))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn chat_ui(Path(chat_id): Path<String>) -> Response {
    if !security::is_valid_chat_id(&chat_id) {
        return (StatusCode::BAD_REQUEST, "Invalid chat ID").into_response();
    }
    Html(UI_HTML).into_response()
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        engine: "llama.rs & rslama (https://github.com/XsoraS/llama.rs | https://github.com/XsoraS/rslama)",
        model: state.model_name.clone(),
    })
}

async fn telemetry_handler(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (vram_used_gb, vram_total_gb) = match vram_guard::probe_vram_mb() {
        Some(p) => (
            (p.total_mb.saturating_sub(p.free_mb)) as f64 / 1024.0,
            p.total_mb as f64 / 1024.0,
        ),
        None => (0.0, 0.0),
    };

    let mut kv_cache_pct = 0.0_f64;
    if state.backend_kind == "llama-cpp" {
        let slots_url = format!("{}/slots", state.backend_url);
        if let Ok(resp) = state
            .http
            .get(&slots_url)
            .timeout(std::time::Duration::from_millis(400))
            .send()
            .await
        {
            if let Ok(Value::Array(slots)) = resp.json::<Value>().await {
                if let Some(s0) = slots.first() {
                    let n_ctx = s0
                        .get("n_ctx")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(state.ctx_size.max(1) as f64);
                    let n_past = s0
                        .get("next_token")
                        .and_then(|nt| nt.get("n_past"))
                        .or_else(|| s0.get("n_past"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    if n_ctx > 0.0 {
                        kv_cache_pct = ((n_past / n_ctx) * 100.0).clamp(0.0, 100.0);
                    }
                }
            }
        }
    }

    Json(serde_json::json!({
        "vram_used_gb": (vram_used_gb * 10.0).round() / 10.0,
        "vram_total_gb": (vram_total_gb * 10.0).round() / 10.0,
        "kv_cache_pct": (kv_cache_pct * 10.0).round() / 10.0,
        "ctx_size": state.ctx_size
    }))
}

fn resolve_kv_profile(
    kv_profile: &str,
    flash_attn: Option<String>,
    cache_type_k: Option<String>,
    cache_type_v: Option<String>,
) -> (Option<String>, Option<String>, Option<String>) {
    match kv_profile.to_lowercase().as_str() {
        "turboquant" | "turbo" => (
            flash_attn.or_else(|| Some("on".to_string())),
            cache_type_k.or_else(|| Some("q8_0".to_string())),
            cache_type_v.or_else(|| Some("q4_0".to_string())),
        ),
        "ultra" => (
            flash_attn.or_else(|| Some("on".to_string())),
            cache_type_k.or_else(|| Some("q4_0".to_string())),
            cache_type_v.or_else(|| Some("q4_0".to_string())),
        ),
        "balanced" => (
            flash_attn.or_else(|| Some("on".to_string())),
            cache_type_k.or_else(|| Some("q8_0".to_string())),
            cache_type_v.or_else(|| Some("q8_0".to_string())),
        ),
        "f16" => (
            flash_attn.or_else(|| Some("on".to_string())),
            cache_type_k.or_else(|| Some("f16".to_string())),
            cache_type_v.or_else(|| Some("f16".to_string())),
        ),
        _ => (flash_attn, cache_type_k, cache_type_v),
    }
}

async fn get_engine_config(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state.engine_cfg.lock().await;
    Json(serde_json::json!({
        "ctx_size": cfg.ctx_size,
        "gpu_layers": cfg.gpu_layers,
        "applied_gpu_layers": cfg.applied_gpu_layers,
        "kv_profile": cfg.kv_profile,
        "applied_kv_k": cfg.applied_kv_k,
        "applied_kv_v": cfg.applied_kv_v,
        "draft_max": cfg.draft_max,
        "no_vram_guard": cfg.no_vram_guard,
        "has_draft_model": cfg.draft_model.is_some()
    }))
}

async fn update_engine_config(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let mut cfg = state.engine_cfg.lock().await;
    if let Some(v) = body.get("ctx_size").and_then(|x| x.as_u64()) {
        cfg.ctx_size = (v as usize).clamp(2048, 65536);
    }
    if let Some(v) = body.get("gpu_layers").and_then(|x| x.as_u64()) {
        cfg.gpu_layers = (v as usize).min(200);
    }
    if let Some(v) = body.get("kv_profile").and_then(|x| x.as_str()) {
        if matches!(v, "auto" | "turboquant" | "ultra" | "balanced" | "f16") {
            cfg.kv_profile = v.to_string();
        }
    }
    if let Some(v) = body.get("draft_max").and_then(|x| x.as_u64()) {
        cfg.draft_max = (v as usize).min(64);
    }
    if let Some(v) = body.get("no_vram_guard").and_then(|x| x.as_bool()) {
        cfg.no_vram_guard = v;
    }

    // Stop previous managed llama-server child before restarting
    if let Some(ref mut child) = cfg.child {
        let _ = child.kill().await;
    }
    cfg.child = None;
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;

    let (prof_fa, prof_ctk, prof_ctv) = resolve_kv_profile(&cfg.kv_profile, None, None, None);
    let plan = vram_guard::compute_vram_plan(
        &cfg.model_path,
        cfg.ctx_size,
        cfg.gpu_layers,
        cfg.parallel,
        prof_fa.as_deref(),
        prof_ctk.as_deref(),
        prof_ctv.as_deref(),
        cfg.no_vram_guard,
    );
    let child = spawn_llama_cpp_backend(
        &cfg.model_path,
        &state.backend_url,
        &plan,
        cfg.parallel,
        cfg.cache_reuse,
        cfg.lookup_cache_dynamic,
        cfg.draft_model.as_ref(),
        cfg.draft_max,
    )
    .await;
    cfg.child = child;
    cfg.applied_gpu_layers = plan.gpu_layers;
    cfg.applied_kv_k = plan.cache_type_k.clone();
    cfg.applied_kv_v = plan.cache_type_v.clone();

    Json(serde_json::json!({
        "ok": true,
        "ctx_size": cfg.ctx_size,
        "gpu_layers": cfg.gpu_layers,
        "applied_gpu_layers": cfg.applied_gpu_layers,
        "kv_profile": cfg.kv_profile,
        "applied_kv_k": cfg.applied_kv_k,
        "applied_kv_v": cfg.applied_kv_v,
        "draft_max": cfg.draft_max,
        "no_vram_guard": cfg.no_vram_guard,
        "warning": plan.warning
    }))
}

/// Uses the lightweight 0.8B draft sidecar model to generate a 2-5 word live headline
/// describing what the main model is currently thinking about (like ChatGPT o1/o3).
async fn think_title_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let thought = body.get("thought").and_then(|v| v.as_str()).unwrap_or("").trim();
    let lang = body.get("lang").and_then(|v| v.as_str()).unwrap_or("en");
    if thought.is_empty() {
        return Json(serde_json::json!({ "title": "" }));
    }
    let Some(ref draft_url) = state.draft_url else {
        return Json(serde_json::json!({ "title": "" }));
    };

    // Take the tail of the reasoning trace so the headline reflects the CURRENT step
    let snippet: String = if thought.chars().count() > 450 {
        thought.chars().rev().take(450).collect::<String>().chars().rev().collect()
    } else {
        thought.to_string()
    };

    let sys = if lang == "tr" {
        "Sadece 2-5 kelimelik kısa bir Türkçe başlık yaz. Modelin şu an tam olarak neyi düşündüğünü özetle (örnek: 'Kullanıcı niyetini analiz ediyor', 'Kitap bölümlerini planlıyor', 'Kod hatasını inceliyor'). Tırnak, nokta veya açıklama yazma."
    } else {
        "Output ONLY a 2-5 word present-participle headline summarizing what the reasoning snippet is currently doing (e.g. 'Analyzing user intent', 'Designing book outline', 'Checking edge cases'). No quotes, no period, no extra text."
    };

    let payload = serde_json::json!({
        "model": "draft",
        "messages": [
            { "role": "system", "content": sys },
            { "role": "user", "content": snippet }
        ],
        "chat_template_kwargs": { "enable_thinking": false },
        "stream": false,
        "temperature": 0.1,
        "max_tokens": 24
    });

    let url = format!("{}/v1/chat/completions", draft_url);
    match state
        .http
        .post(&url)
        .timeout(std::time::Duration::from_millis(2500))
        .json(&payload)
        .send()
        .await
    {
        Ok(resp) => {
            if let Ok(v) = resp.json::<Value>().await {
                let raw = v
                    .pointer("/choices/0/message/content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("");
                // Strip any <think>...</think> block if present
                let cleaned = if let Some(idx) = raw.rfind("</think>") {
                    &raw[idx + 8..]
                } else {
                    raw
                };
                let title = cleaned
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("")
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'' || c == '.' || c == '*' || c == '-')
                    .trim()
                    .to_string();
                return Json(serde_json::json!({ "title": title }));
            }
        }
        Err(_) => {}
    }
    Json(serde_json::json!({ "title": "" }))
}

/// Proxies Anthropic `/v1/messages` (including SSE streaming & tool calls) to the managed
/// single-slot CUDA backend with zero overhead.
async fn messages_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    // Map custom model aliases to the loaded model name & bind cache_control to sticky KV slot
    let (prefix_hash, _has_cc) = slot_affinity::SlotAffinity::hash_anthropic(&body);
    let slot_id = state.slot_affinity.assign(prefix_hash);
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".to_string(), Value::String(state.model_name.clone()));
        obj.entry("cache_prompt".to_string())
            .or_insert(Value::Bool(true));
        obj.entry("id_slot".to_string())
            .or_insert(Value::Number(serde_json::Number::from(slot_id)));
    }

    let url = format!("{}/v1/messages", state.backend_url);
    let mut req = state.http.post(&url).json(&body);
    if let Some(v) = headers.get("anthropic-version") {
        req = req.header("anthropic-version", v);
    }

    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let content_type = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let stream = resp.bytes_stream();
            Response::builder()
                .status(status)
                .header("content-type", content_type)
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": format!("Backend error: {}", e) })),
        )
            .into_response(),
    }
}

async fn spawn_llama_cpp_backend(
    model_path: &PathBuf,
    backend_url: &str,
    plan: &vram_guard::VramPlan,
    parallel: usize,
    cache_reuse: usize,
    lookup_cache_dynamic: bool,
    draft_model: Option<&PathBuf>,
    draft_max: usize,
) -> Option<tokio::process::Child> {
    let local_app = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
    let server_exe = PathBuf::from(&local_app)
        .join("rslama")
        .join("bin")
        .join("llama-server.exe");
    let slot_dir = PathBuf::from(&local_app).join("rslama").join("slot_cache");
    let _ = std::fs::create_dir_all(&slot_dir);

    let host_port = backend_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let (host, port) = host_port.split_once(':').unwrap_or(("127.0.0.1", "11436"));

    let mut cmd = Command::new(&server_exe);
    cmd.args([
        "--model",
        model_path.to_str().unwrap_or(""),
        "--host",
        host,
        "--port",
        port,
        "--flash-attn",
        &plan.flash_attn,
        "--cache-type-k",
        &plan.cache_type_k,
        "--cache-type-v",
        &plan.cache_type_v,
        "--n-gpu-layers",
        &plan.gpu_layers.to_string(),
        "--threads",
        "14",
        "--ctx-size",
        &plan.ctx_size.to_string(),
        "--parallel",
        &parallel.max(1).to_string(),
        "--slot-save-path",
        slot_dir.to_str().unwrap_or("."),
    ]);

    if cache_reuse > 0 {
        cmd.args(["--cache-reuse", &cache_reuse.to_string()]);
    }
    if lookup_cache_dynamic {
        let lookup_path = slot_dir.join("lookup_dynamic.bin");
        cmd.args([
            "--lookup-cache-dynamic",
            lookup_path.to_str().unwrap_or("lookup_dynamic.bin"),
        ]);
    }

    if let Some(dm) = draft_model {
        if draft_max > 0 && dm.exists() {
            cmd.args([
                "--model-draft",
                dm.to_str().unwrap_or(""),
                "--spec-draft-n-max",
                &draft_max.to_string(),
                "--n-gpu-layers-draft",
                "99",
            ]);
            println!(
                "  Speculative Decoding ENABLED: draft={} (draft-max={})",
                dm.display(),
                draft_max
            );
        }
    }

    let child = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok();

    // Wait for llama-server /health to become ready (up to 30s for 16GB model load)
    let client = reqwest::Client::new();
    for _ in 0..60 {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        if let Ok(r) = client.get(format!("{}/health", backend_url)).send().await {
            if r.status().is_success() {
                break;
            }
        }
    }
    child
}

async fn spawn_draft_sidecar(draft_model: &PathBuf, draft_url: &str) -> bool {
    if !draft_model.exists() {
        return false;
    }
    let local_app = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
    let server_exe = PathBuf::from(&local_app)
        .join("rslama")
        .join("bin")
        .join("llama-server.exe");
    let host_port = draft_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let (host, port) = host_port.split_once(':').unwrap_or(("127.0.0.1", "11437"));

    let _ = Command::new(&server_exe)
        .args([
            "--model",
            draft_model.to_str().unwrap_or(""),
            "--host",
            host,
            "--port",
            port,
            "--flash-attn",
            "on",
            "--n-gpu-layers",
            "0",
            "--ctx-size",
            "1024",
            "--parallel",
            "2",
            "--threads",
            "6",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    let client = reqwest::Client::new();
    for _ in 0..20 {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        if let Ok(r) = client.get(format!("{}/health", draft_url)).send().await {
            if r.status().is_success() {
                println!(
                    "  Thought Summarizer Sidecar READY: {} on {}",
                    draft_model.display(),
                    draft_url
                );
                return true;
            }
        }
    }
    false
}

async fn spawn_managed_cuda_backend(backend_url: &str) {
    let host = backend_url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let _ = Command::new("ollama")
        .arg("serve")
        .env("OLLAMA_HOST", host)
        .env("OLLAMA_NUM_PARALLEL", "1")
        .env("OLLAMA_FLASH_ATTENTION", "1")
        .env("OLLAMA_KV_CACHE_TYPE", "q4_0")
        .env("OLLAMA_MAX_LOADED_MODELS", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    // Brief wait for backend socket to bind
    tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    match cli.command {
        Commands::Bench { model, ctx } => {
            println!("Loading {} (ctx={})...", model.display(), ctx);
            let engine = Qwen35Engine::load(&model, ctx)?;
            let res = engine.benchmark_layer0_ffn()?;
            println!("=== llama.rs CUDA GPU Benchmark (Layer 0 FFN: Q4_K + Q6_K) ===");
            println!("  Single-slot Q8_0 KV Cache (32k ctx): {} MB", res.kv_cache_mb);
            println!("  CPU FFN (rayon)                    : {:.2} ms", res.cpu_ffn_ms);
            println!("  GPU FFN (CUDA 12.6 NVRTC)          : {:.2} ms", res.gpu_ffn_ms);
            println!("  GPU Speedup over CPU               : {:.1}x", res.speedup);
        }
        Commands::Serve {
            model,
            ctx,
            bind,
            backend,
            backend_url,
            draft_model,
            gpu_layers,
            draft_max,
            flash_attn,
            cache_type_k,
            cache_type_v,
            kv_profile,
            cache_reuse,
            lookup_cache_dynamic,
            parallel,
            no_vram_guard,
            sidecar,
            claude,
            api_key,
            allow_unsafe_tools,
        } => {
            let model_name = model
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("next3-pro")
                .to_string();
            let ollama_models = ollama_store::discover_ollama_models();

            let effective_url = if backend == "ollama" && backend_url == "http://127.0.0.1:11436" {
                "http://127.0.0.1:11435".to_string()
            } else {
                backend_url.clone()
            };

            let (prof_fa, prof_ctk, prof_ctv) =
                resolve_kv_profile(&kv_profile, flash_attn.clone(), cache_type_k.clone(), cache_type_v.clone());

            let vram_plan = vram_guard::compute_vram_plan(
                &model,
                ctx,
                gpu_layers,
                parallel,
                prof_fa.as_deref(),
                prof_ctk.as_deref(),
                prof_ctv.as_deref(),
                no_vram_guard,
            );
            if let Some(ref warn) = vram_plan.warning {
                println!("  [!] {}", warn);
            }

            let mut active_draft_url: Option<String> = None;
            let mut active_draft_model: Option<PathBuf> = None;
            let mut backend_child: Option<tokio::process::Child> = None;
            if backend == "llama-cpp" {
                let default_draft = PathBuf::from(
                    std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string()),
                )
                .join("rslama")
                .join("models")
                .join("qwen35-0.8b-draft.gguf");
                let dm = draft_model.or_else(|| {
                    if default_draft.exists() {
                        Some(default_draft)
                    } else {
                        None
                    }
                });
                active_draft_model = dm.clone();
                backend_child = spawn_llama_cpp_backend(
                    &model,
                    &effective_url,
                    &vram_plan,
                    parallel,
                    cache_reuse,
                    lookup_cache_dynamic,
                    dm.as_ref(),
                    draft_max,
                )
                .await;
                if sidecar {
                    if let Some(ref draft_path) = dm {
                        let d_url = "http://127.0.0.1:11437";
                        if spawn_draft_sidecar(draft_path, d_url).await {
                            active_draft_url = Some(d_url.to_string());
                        }
                    }
                }
            } else {
                spawn_managed_cuda_backend(&effective_url).await;
            }

            println!(
                "llama.rs v3 ({}) listening on http://{} (https://github.com/XsoraS/llama.rs)",
                backend, bind
            );
            println!(
                "  Model: {} | Backend: {} | ctx={} | gpu_layers={} | fa={} | kv={}/{} | cache_reuse={} | lookup={}",
                model_name,
                effective_url,
                vram_plan.ctx_size,
                vram_plan.gpu_layers,
                vram_plan.flash_attn,
                vram_plan.cache_type_k,
                vram_plan.cache_type_v,
                cache_reuse,
                lookup_cache_dynamic
            );
            println!("  Endpoints: Web UI (/) | Anthropic (/v1/messages) | OpenAI (/v1/chat/completions) | Ollama (/api/chat, /api/tags, /api/ps)");
            if claude {
                println!("  Claude Code / Cursor Bridge ENABLED (Anthropic /v1/messages + cache_control KV slots):");
                println!("    PowerShell: $env:ANTHROPIC_BASE_URL=\"http://{}\"; $env:ANTHROPIC_API_KEY=\"local-llama-rs\"; claude", bind);
                println!("    Bash/Zsh  : ANTHROPIC_BASE_URL=http://{} ANTHROPIC_API_KEY=local-llama-rs claude", bind);
            }

            let http = reqwest::Client::builder()
                .tcp_nodelay(true)
                .pool_max_idle_per_host(8)
                .pool_idle_timeout(std::time::Duration::from_secs(90))
                .build()?;

            let effective_api_key = api_key.or_else(|| std::env::var("LLAMA_RS_API_KEY").ok());
            let security_state = Arc::new(security::SecurityState::new(
                &bind,
                effective_api_key,
                allow_unsafe_tools,
            ));
            let sidecar_engine = sidecar::SidecarEngine::new(sidecar, active_draft_url.clone());
            let state = Arc::new(AppState {
                engine: None,
                model_name,
                backend_kind: backend,
                backend_url: effective_url,
                draft_url: active_draft_url,
                ctx_size: vram_plan.ctx_size,
                http,
                resp_cache: cache::ResponseCache::new(256),
                slot_affinity: slot_affinity::SlotAffinity::new(parallel),
                sidecar: sidecar_engine,
                rag: rag::LocalRagIndex::new(),
                security: security_state.clone(),
                engine_cfg: Mutex::new(EngineConfig {
                    model_path: model.clone(),
                    draft_model: active_draft_model,
                    ctx_size: vram_plan.ctx_size,
                    gpu_layers,
                    kv_profile,
                    draft_max,
                    parallel,
                    cache_reuse,
                    lookup_cache_dynamic,
                    no_vram_guard,
                    applied_gpu_layers: vram_plan.gpu_layers,
                    applied_kv_k: vram_plan.cache_type_k.clone(),
                    applied_kv_v: vram_plan.cache_type_v.clone(),
                    child: backend_child,
                }),
                ollama_models,
            });
            let app = Router::new()
                .route("/", get(index_ui))
                .route("/logo.png", get(logo_png))
                .route("/favicon.ico", get(logo_png))
                .route("/chat/{id}", get(chat_ui))
                .route("/health", get(health))
                .route("/api/telemetry", get(telemetry_handler))
                .route("/api/engine/config", get(get_engine_config).post(update_engine_config))
                .route("/api/think-title", post(think_title_handler))
                .route("/api/sidecar/title", post(sidecar::title_handler))
                .route("/api/sidecar/rewrite", post(sidecar::rewrite_handler))
                .route("/api/sidecar/route", post(sidecar::route_handler))
                .route("/api/sidecar/repair", post(sidecar::repair_handler))
                .route("/api/sidecar/compress", post(sidecar::compress_handler))
                .route("/api/rag/index", post(rag::index_handler))
                .route("/api/rag/query", post(rag::query_handler))
                .route("/api/rag/clear", post(rag::clear_handler))
                .route("/v1/messages", post(messages_handler))
                .route("/v1/models", get(api_openai::list_models))
                .route("/v1/chat/completions", post(api_openai::chat_completions))
                .route("/api/tags", get(api_ollama::ollama_tags))
                .route("/api/ps", get(api_ollama::ollama_ps))
                .route("/api/chat", post(api_ollama::ollama_chat))
                .route("/api/tool", post(tools::run_tool))
                .route("/api/search", get(tools::search_handler))
                .route("/api/skills", get(skills::list_skills))
                .route("/api/skills/install", post(skills::install_skill))
                .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
                .layer(middleware::from_fn_with_state(
                    security_state,
                    security::security_middleware,
                ))
                .with_state(state);
            let listener = tokio::net::TcpListener::bind(&bind).await?;
            axum::serve(listener, app).await?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod audit_regression_tests {
    use super::UI_HTML;

    #[test]
    fn system_prompt_enforces_technical_rigor() {
        assert!(UI_HTML.contains("Accuracy over fluency"));
        assert!(UI_HTML.contains("Time Complexity and Space Complexity"));
        assert!(UI_HTML.contains("Big-O, Big-Theta, and Big-Omega"));
        assert!(UI_HTML.contains("recursion limits (~1000 frames)"));
        assert!(UI_HTML.contains("arbitrary-precision integer"));
        assert!(UI_HTML.contains("using ONLY verified facts from the tool result"));
    }

    #[test]
    fn ui_scroll_container_has_no_smooth_scroll_lock() {
        assert!(UI_HTML.contains(".chat-scroll { flex: 1; min-height: 0; overflow-y: auto; overscroll-behavior: contain;"));
        assert!(!UI_HTML.contains("scroll-behavior: smooth"));
        assert!(UI_HTML.contains("const smartScroll = () =>"));
    }

    #[test]
    fn ui_defaults_and_markdown_invariants() {
        assert!(UI_HTML.contains("id: 'web_search'") && UI_HTML.contains("Wikipedia + DuckDuckGo live search', on: true"));
        assert!(UI_HTML.contains("localStorage.getItem('llamars_mem') === '1'"));
        assert!(UI_HTML.contains("md-table-wrap"));
        assert!(UI_HTML.contains("if (fenceCount % 2 === 1) clean += '\\n```';"));
    }
}
