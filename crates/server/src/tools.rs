use crate::AppState;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
    pub engine: String,
}

#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    pub q: String,
}

fn strip_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

/// Built-in SearXNG-style parallel meta-search engine (0 Docker, 0 Python).
/// Uses external `SEARXNG_URL` if configured; otherwise queries Wikipedia TR/EN,
/// DuckDuckGo Instant Answer, and Hacker News Algolia in parallel via `tokio::join!`.
pub async fn meta_search(q: &str) -> Vec<SearchResult> {
    let client = reqwest::Client::builder()
        .user_agent("llama-rs/1.1 (built-in-searxng)")
        .timeout(std::time::Duration::from_secs(6))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    // 0. Optional external SearXNG instance via SEARXNG_URL
    if let Ok(searx_url) = std::env::var("SEARXNG_URL") {
        let base = searx_url.trim_end_matches('/');
        if !base.is_empty() {
            if let Ok(r) = client
                .get(format!("{}/search", base))
                .query(&[("q", q), ("format", "json")])
                .send()
                .await
            {
                if let Ok(v) = r.json::<serde_json::Value>().await {
                    if let Some(arr) = v.get("results").and_then(|x| x.as_array()) {
                        let ext: Vec<SearchResult> = arr
                            .iter()
                            .take(6)
                            .map(|item| SearchResult {
                                title: item.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                url: item.get("url").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                content: item.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                engine: item.get("engine").and_then(|x| x.as_str()).unwrap_or("searxng").to_string(),
                            })
                            .filter(|r| !r.title.is_empty())
                            .collect();
                        if !ext.is_empty() {
                            return ext;
                        }
                    }
                }
            }
        }
    }

    // 1. Built-in parallel meta-search (Wikipedia TR, Wikipedia EN, DuckDuckGo, HN Algolia)
    let f_wiki_tr = async {
        let mut out = Vec::new();
        if let Ok(r) = client
            .get("https://tr.wikipedia.org/w/api.php")
            .query(&[
                ("action", "query"),
                ("list", "search"),
                ("srsearch", q),
                ("srlimit", "3"),
                ("format", "json"),
                ("utf8", "1"),
            ])
            .send()
            .await
        {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(arr) = v.pointer("/query/search").and_then(|x| x.as_array()) {
                    for item in arr {
                        let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("");
                        let snip = strip_html(item.get("snippet").and_then(|x| x.as_str()).unwrap_or(""));
                        if !title.is_empty() {
                            out.push(SearchResult {
                                title: title.to_string(),
                                url: format!("https://tr.wikipedia.org/wiki/{}", title.replace(' ', "_")),
                                content: snip,
                                engine: "wikipedia-tr".to_string(),
                            });
                        }
                    }
                }
            }
        }
        out
    };

    let f_wiki_en = async {
        let mut out = Vec::new();
        if let Ok(r) = client
            .get("https://en.wikipedia.org/w/api.php")
            .query(&[
                ("action", "query"),
                ("list", "search"),
                ("srsearch", q),
                ("srlimit", "3"),
                ("format", "json"),
                ("utf8", "1"),
            ])
            .send()
            .await
        {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(arr) = v.pointer("/query/search").and_then(|x| x.as_array()) {
                    for item in arr {
                        let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("");
                        let snip = strip_html(item.get("snippet").and_then(|x| x.as_str()).unwrap_or(""));
                        if !title.is_empty() {
                            out.push(SearchResult {
                                title: title.to_string(),
                                url: format!("https://en.wikipedia.org/wiki/{}", title.replace(' ', "_")),
                                content: snip,
                                engine: "wikipedia-en".to_string(),
                            });
                        }
                    }
                }
            }
        }
        out
    };

    let f_ddg = async {
        let mut out = Vec::new();
        if let Ok(r) = client
            .get("https://api.duckduckgo.com/")
            .query(&[("q", q), ("format", "json"), ("no_html", "1"), ("skip_disambig", "1")])
            .send()
            .await
        {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(abs) = v.get("AbstractText").and_then(|x| x.as_str()) {
                    if !abs.is_empty() {
                        let url = v.get("AbstractURL").and_then(|x| x.as_str()).unwrap_or("");
                        let heading = v.get("Heading").and_then(|x| x.as_str()).unwrap_or(q);
                        out.push(SearchResult {
                            title: heading.to_string(),
                            url: url.to_string(),
                            content: abs.to_string(),
                            engine: "duckduckgo".to_string(),
                        });
                    }
                }
            }
        }
        out
    };

    let f_hn = async {
        let mut out = Vec::new();
        if let Ok(r) = client
            .get("https://hn.algolia.com/api/v1/search")
            .query(&[("query", q), ("hitsPerPage", "3")])
            .send()
            .await
        {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(hits) = v.get("hits").and_then(|x| x.as_array()) {
                    for h in hits {
                        let title = h.get("title").and_then(|x| x.as_str()).unwrap_or("");
                        let url = h.get("url").and_then(|x| x.as_str()).unwrap_or("");
                        if !title.is_empty() {
                            out.push(SearchResult {
                                title: title.to_string(),
                                url: url.to_string(),
                                content: format!("Hacker News discussion: {}", title),
                                engine: "hackernews".to_string(),
                            });
                        }
                    }
                }
            }
        }
        out
    };

    let (r_tr, r_en, r_ddg, r_hn) = tokio::join!(f_wiki_tr, f_wiki_en, f_ddg, f_hn);
    let mut seen = HashSet::new();
    let mut combined = Vec::new();
    for item in r_ddg.into_iter().chain(r_tr).chain(r_en).chain(r_hn) {
        let key = item.title.to_lowercase();
        if seen.insert(key) {
            combined.push(item);
        }
    }
    combined
}

/// SearXNG-compatible JSON meta-search endpoint: `GET /api/search?q=...`
pub async fn search_handler(Query(params): Query<SearchQuery>) -> Json<serde_json::Value> {
    let q = params.q.trim();
    if q.is_empty() {
        return Json(json!({ "query": "", "engine": "llama-rs-searxng", "results": [] }));
    }
    let results = meta_search(q).await;
    Json(json!({
        "query": q,
        "engine": "llama-rs-searxng",
        "number_of_results": results.len(),
        "results": results
    }))
}

#[derive(Debug, Deserialize)]
pub struct ToolRequest {
    pub tool: String,
    #[serde(default)]
    pub arg: String,
    #[serde(default)]
    pub context: Vec<String>,
}

pub async fn run_tool(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ToolRequest>,
) -> impl IntoResponse {
    let output = match req.tool.as_str() {
        "get_time" => {
            let out = Command::new("powershell")
                .args(["-NoProfile", "-Command", "Get-Date -Format 'yyyy-MM-dd HH:mm:ss (dddd)'"])
                .output()
                .await;
            match out {
                Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
                Err(e) => format!("Error: {}", e),
            }
        }
        "system_info" => {
            let out = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    "$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); $gpu = (nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>$null); Write-Output \"CPU: $cpu`nRAM: $ram GB`nGPU: $gpu\"",
                ])
                .output()
                .await;
            match out {
                Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
                Err(e) => format!("Error: {}", e),
            }
        }
        "list_dir" => {
            let dir = if req.arg.trim().is_empty() { "." } else { req.arg.trim() };
            match crate::security::sandboxed_path(dir) {
                Ok(safe_dir) => match fs::read_dir(&safe_dir) {
                    Ok(entries) => {
                        let names: Vec<String> = entries
                            .flatten()
                            .take(40)
                            .map(|e| {
                                let is_dir = e.path().is_dir();
                                format!("{}{}", e.file_name().to_string_lossy(), if is_dir { "/" } else { "" })
                            })
                            .collect();
                        names.join("\n")
                    }
                    Err(e) => format!("Error reading '{}': {}", dir, e),
                },
                Err(msg) => msg,
            }
        }
        "read_file" => {
            let p = req.arg.trim();
            match crate::security::sandboxed_path(p) {
                Ok(safe_p) => match fs::read_to_string(&safe_p) {
                    Ok(s) => s.chars().take(6000).collect(),
                    Err(e) => format!("Error reading '{}': {}", p, e),
                },
                Err(msg) => msg,
            }
        }
        "write_file" => {
            // Format: path\ncontent  OR  path|||content
            let raw = req.arg.trim();
            let split = raw.split_once("|||").or_else(|| raw.split_once('\n'));
            match split {
                Some((path_str, content)) => {
                    let p = path_str.trim();
                    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
                    let target = cwd.join(p);
                    if p.contains("..") || std::path::Path::new(p).is_absolute() {
                        "Access denied: write_file only allows relative paths inside workspace".to_string()
                    } else {
                        if let Some(parent) = target.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        match fs::write(&target, content) {
                            Ok(_) => format!("Wrote {} bytes to {}", content.len(), p),
                            Err(e) => format!("Write error: {}", e),
                        }
                    }
                }
                None => "Usage: [[TOOL:write_file|relative/path.txt|||file content]]".to_string(),
            }
        }
        "git_status" => {
            let out = Command::new("git").args(["status", "-s"]).output().await;
            match out {
                Ok(o) => {
                    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    if s.is_empty() { "Working tree clean.".to_string() } else { s }
                }
                Err(e) => format!("Error: {}", e),
            }
        }
        "git_diff" => {
            let out = Command::new("git").args(["diff", "--stat"]).output().await;
            match out {
                Ok(o) => String::from_utf8_lossy(&o.stdout).chars().take(4000).collect(),
                Err(e) => format!("Error: {}", e),
            }
        }
        "calc" => {
            match crate::security::safe_eval_arithmetic(req.arg.trim()) {
                Ok(val) => {
                    if val.fract() == 0.0 && val.abs() < 1e15 {
                        format!("{}", val as i64)
                    } else {
                        format!("{}", val)
                    }
                }
                Err(e) => format!("Calculation error: {}", e),
            }
        }
        "web_search" => {
            let rewritten_q = state
                .sidecar
                .rewrite_search_query(&state.http, req.arg.trim(), &req.context)
                .await;
            let raw_q = rewritten_q.trim();
            // Strip common question words so Wikipedia Search hits the exact entity
            let cleaned_q: String = raw_q
                .split_whitespace()
                .filter(|w| {
                    let lw = w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()).to_string();
                    !matches!(lw.as_str(), "kimdir" | "nedir" | "nerede" | "nasıl" | "who" | "what" | "is" | "are")
                })
                .collect::<Vec<_>>()
                .join(" ");
            let q = if cleaned_q.is_empty() { raw_q } else { cleaned_q.as_str() };
            let hits = meta_search(q).await;
            if hits.is_empty() {
                format!("No search results found for '{}'.", q)
            } else {
                hits.iter()
                    .take(8)
                    .map(|h| format!("[{}] {}: {} ({})", h.engine, h.title, h.content, h.url))
                    .collect::<Vec<_>>()
                    .join("\n")
                    .chars()
                    .take(3200)
                    .collect()
            }
        }
        "code_interpreter" => {
            if !state.security.allow_unsafe_tools {
                "Blocked by security policy: start llama-rs with --allow-unsafe-tools to enable code_interpreter.".to_string()
            } else {
                let code = req.arg.trim();
                let py = Command::new("python").args(["-c", code]).output().await;
                match py {
                    Ok(o) => {
                        let out = format!(
                            "{}{}",
                            String::from_utf8_lossy(&o.stdout),
                            String::from_utf8_lossy(&o.stderr)
                        );
                        out.chars().take(4000).collect()
                    }
                    Err(e) => format!("Python execution error: {}", e),
                }
            }
        }
        "memory_save" => {
            let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
            let dir = std::path::PathBuf::from(base).join("rslama");
            let _ = fs::create_dir_all(&dir);
            let mem_path = dir.join("memory.json");
            let mut items: Vec<String> = fs::read_to_string(&mem_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            if !req.arg.trim().is_empty() {
                items.push(req.arg.trim().to_string());
                let _ = fs::write(&mem_path, serde_json::to_string_pretty(&items).unwrap_or_default());
            }
            format!("Saved memory ({} total items).", items.len())
        }
        "memory_read" => {
            let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
            let mem_path = std::path::PathBuf::from(base).join("rslama").join("memory.json");
            let items: Vec<String> = fs::read_to_string(&mem_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            if items.is_empty() {
                "No saved memories yet.".to_string()
            } else {
                items.iter().map(|s| format!("- {}", s)).collect::<Vec<_>>().join("\n")
            }
        }
        "web_fetch" => {
            match crate::security::validate_public_url(req.arg.trim()) {
                Ok(valid_url) => {
                    let client = reqwest::Client::builder()
                        .user_agent("llama-rs/1.1 (safe-fetch)")
                        .redirect(reqwest::redirect::Policy::none())
                        .timeout(std::time::Duration::from_secs(8))
                        .build()
                        .unwrap_or_else(|_| reqwest::Client::new());
                    match client.get(valid_url).send().await {
                        Ok(r) => {
                            let status = r.status();
                            match r.text().await {
                                Ok(html) => {
                                    let cleaned: String = strip_html(&html)
                                        .split_whitespace()
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    format!("[HTTP {}]\n{}", status.as_u16(), cleaned.chars().take(3500).collect::<String>())
                                }
                                Err(e) => format!("Read error: {}", e),
                            }
                        }
                        Err(e) => format!("Fetch error: {}", e),
                    }
                }
                Err(msg) => format!("Blocked by SSRF guard: {}", msg),
            }
        }
        "run_shell" => {
            if !state.security.allow_unsafe_tools {
                "Blocked by security policy: start llama-rs with --allow-unsafe-tools to enable run_shell.".to_string()
            } else {
                let cmd = req.arg.trim();
                let out = Command::new("powershell")
                    .args(["-NoProfile", "-Command", cmd])
                    .output()
                    .await;
                match out {
                    Ok(o) => {
                        let stdout = String::from_utf8_lossy(&o.stdout);
                        let stderr = String::from_utf8_lossy(&o.stderr);
                        format!("{}{}", stdout, stderr).chars().take(4000).collect()
                    }
                    Err(e) => format!("Error: {}", e),
                }
            }
        }
        other => format!("Unknown tool: {}", other),
    };

    (StatusCode::OK, Json(json!({ "tool": req.tool, "output": output })))
}
