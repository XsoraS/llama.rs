mod ollama_store;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use futures::StreamExt;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Instant;
use tokio::process::Command;

#[derive(Parser)]
#[command(name = "rslama", about = "rslama — Ultra-fast Rust Ollama clone & universal LLM CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List all runnable & local GGUF models
    List,
    /// Show currently loaded models and VRAM usage
    Ps {
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
    /// Unload a model from VRAM immediately
    Stop {
        model: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
    /// Remove a model from the local backend
    Rm {
        model: String,
    },
    /// Show model details (architecture, parameters, context length)
    Show {
        model: String,
    },
    /// Benchmark real TTFT, prefill tok/s, and decode tok/s on local CUDA GPU
    Bench {
        model: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
    /// Compare two models side-by-side on the same prompt
    Compare {
        model1: String,
        model2: String,
        prompt: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
    /// Download a GGUF model from Hugging Face and auto-register it
    Pull {
        /// Model spec like hf.co/Lamapi/next-8b-Q5_K_M-GGUF:q5_k_m
        spec: String,
    },
    /// Interactive terminal chat with /clear, /thinking, /set, /model, /save
    Run {
        model: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
    /// Start the rslama universal server (Anthropic + OpenAI + Ollama APIs)
    Serve {
        #[arg(long, default_value = "next-8b-q5_k_m")]
        model: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
    },
    /// Launch the rslama Web App (starts server if needed and opens browser)
    #[command(alias = "ui")]
    App {
        #[arg(long, default_value = "Next-3-Pro-Q2_K")]
        model: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        host: String,
    },
}

fn fast_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(4)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

async fn ensure_server_running(host: &str, model: &str) {
    let client = fast_http_client();
    if client.get(format!("{}/health", host)).send().await.is_ok() {
        return;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let server_exe = dir.join("llama-rs.exe");
            if server_exe.exists() {
                let bind = host.trim_start_matches("http://").trim_start_matches("https://");
                let _ = Command::new(server_exe)
                    .args(["serve", "--model", model, "--bind", bind])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn();
                for _ in 0..15 {
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    if client.get(format!("{}/health", host)).send().await.is_ok() {
                        break;
                    }
                }
            }
        }
    }
}

fn rslama_models_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("rslama").join("models")
}

async fn cmd_list() {
    println!("{:<56} {:>10}  {}", "NAME", "SIZE", "STATUS");
    println!("{}", "-".repeat(86));

    let client = fast_http_client();
    let mut seen = std::collections::HashSet::new();
    if let Ok(resp) = client.get("http://127.0.0.1:11435/api/tags").send().await {
        if let Ok(val) = resp.json::<Value>().await {
            if let Some(models) = val.get("models").and_then(|m| m.as_array()) {
                for m in models {
                    let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                    let gb = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0) as f64 / 1e9;
                    println!("{:<56} {:>7.2} GB  ready (rslama run)", name, gb);
                    seen.insert(name.to_string());
                }
            }
        }
    }

    if seen.is_empty() {
        for m in ollama_store::discover_ollama_models() {
            let gb = (m.size_bytes as f64) / 1e9;
            println!("{:<56} {:>7.2} GB  ready (ollama-zero-copy)", m.name, gb);
        }
    }

    let mut dirs = vec![rslama_models_dir()];
    if let Ok(home) = std::env::var("USERPROFILE") {
        dirs.push(PathBuf::from(home).join("Downloads"));
    }
    for dir in dirs {
        if let Ok(entries) = fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    let name = p.file_name().unwrap().to_string_lossy();
                    if name.to_lowercase().starts_with("mmproj") {
                        continue;
                    }
                    let gb = e.metadata().map(|m| m.len()).unwrap_or(0) as f64 / 1e9;
                    println!("{:<56} {:>7.2} GB  gguf-file", name, gb);
                }
            }
        }
    }
}

async fn cmd_ps(host: &str) -> Result<()> {
    let client = fast_http_client();
    let url = format!("{}/api/ps", host);
    let resp: Value = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("Could not connect to rslama server at {}", host))?
        .json()
        .await?;

    println!("{:<36} {:>12}  {}", "MODEL", "VRAM", "PROCESSOR");
    println!("{}", "-".repeat(66));
    if let Some(models) = resp.get("models").and_then(|m| m.as_array()) {
        if models.is_empty() {
            println!("(no models currently loaded in VRAM)");
        }
        for m in models {
            let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let vram = m.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(0) as f64 / 1e9;
            println!("{:<36} {:>9.2} GB  CUDA GPU", name, vram);
        }
    }
    Ok(())
}

async fn cmd_stop(model: &str, host: &str) -> Result<()> {
    let client = fast_http_client();
    let url = format!("{}/api/chat", host);
    let _ = client
        .post(&url)
        .json(&json!({ "model": model, "messages": [], "keep_alive": 0 }))
        .send()
        .await?;
    println!("Unloaded '{}' from VRAM.", model);
    Ok(())
}

async fn cmd_rm(model: &str) -> Result<()> {
    let status = Command::new("ollama")
        .args(["rm", model])
        .env("OLLAMA_HOST", "127.0.0.1:11435")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .await?;
    if !status.success() {
        bail!("Could not remove model '{}'", model);
    }
    Ok(())
}

async fn cmd_show(model: &str) -> Result<()> {
    let status = Command::new("ollama")
        .args(["show", model])
        .env("OLLAMA_HOST", "127.0.0.1:11435")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .await?;
    if !status.success() {
        bail!("Could not inspect model '{}'", model);
    }
    Ok(())
}

async fn cmd_bench(model: &str, host: &str) -> Result<()> {
    ensure_server_running(host, model).await;
    let client = fast_http_client();
    let url = format!("{}/api/chat", host);
    println!("Benchmarking '{}' on {} ...", model, host);

    let prompt = "Write a concise Rust function that computes the Fibonacci sequence iteratively and explain its time complexity in 2 sentences.";
    let t0 = Instant::now();
    let resp = client
        .post(&url)
        .json(&json!({
            "model": model,
            "messages": [{ "role": "user", "content": prompt }],
            "stream": false,
            "think": false,
            "keep_alive": "30m",
            "options": { "temperature": 0.0, "num_predict": 128 }
        }))
        .send()
        .await?;

    if !resp.status().is_success() {
        bail!("Benchmark failed: HTTP {} {}", resp.status(), resp.text().await.unwrap_or_default());
    }
    let val: Value = resp.json().await?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let prompt_eval_count = val.get("prompt_eval_count").and_then(|v| v.as_u64()).unwrap_or(0);
    let prompt_eval_ns = val.get("prompt_eval_duration").and_then(|v| v.as_u64()).unwrap_or(1);
    let eval_count = val.get("eval_count").and_then(|v| v.as_u64()).unwrap_or(0);
    let eval_ns = val.get("eval_duration").and_then(|v| v.as_u64()).unwrap_or(1);

    let prefill_tps = (prompt_eval_count as f64) / ((prompt_eval_ns as f64) / 1e9);
    let decode_tps = (eval_count as f64) / ((eval_ns as f64) / 1e9);

    println!("=== rslama Live Benchmark ({}) ===", model);
    println!("  Total wall time : {:.1} ms", wall_ms);
    println!("  Prefill         : {} tokens @ {:.1} tok/s", prompt_eval_count, prefill_tps);
    println!("  Decode          : {} tokens @ {:.1} tok/s", eval_count, decode_tps);
    Ok(())
}

async fn cmd_compare(m1: &str, m2: &str, prompt: &str, host: &str) -> Result<()> {
    ensure_server_running(host, m1).await;
    let client = fast_http_client();
    let url = format!("{}/api/chat", host);

    println!("=== rslama Side-by-Side Compare (Live Streaming) ===");
    println!("Prompt: {}\n", prompt);
    let mut rows: Vec<(String, f64, f64, f64, usize)> = Vec::new();
    for m in [m1, m2] {
        println!("\x1B[36m[{}]\x1B[0m", m);
        let t0 = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let resp = client
            .post(&url)
            .json(&json!({
                "model": m,
                "messages": [{ "role": "user", "content": prompt }],
                "stream": true,
                "think": false,
                "options": { "temperature": 0.0, "num_predict": 128 }
            }))
            .send()
            .await?;

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut eval_c: u64 = 0;
        let mut eval_ns: u64 = 1;
        let mut tokens_seen: usize = 0;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let line_str = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                if line_str.is_empty() {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(&line_str) {
                    if let Some(tok) = val
                        .get("message")
                        .and_then(|x| x.get("content"))
                        .and_then(|c| c.as_str())
                    {
                        if !tok.is_empty() {
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            tokens_seen += 1;
                            print!("{}", tok.replace("</think>", "").replace("<think>", ""));
                            let _ = io::stdout().flush();
                        }
                    }
                    if let Some(c) = val.get("eval_count").and_then(|v| v.as_u64()) {
                        eval_c = c;
                    }
                    if let Some(ns) = val.get("eval_duration").and_then(|v| v.as_u64()) {
                        eval_ns = ns.max(1);
                    }
                }
            }
        }
        let wall_s = t0.elapsed().as_secs_f64().max(0.001);
        let tps = if eval_c > 0 && eval_ns > 1 {
            (eval_c as f64) / ((eval_ns as f64) / 1e9)
        } else {
            (tokens_seen as f64) / wall_s
        };
        let vram_gb = match client.get(format!("{}/api/telemetry", host)).send().await {
            Ok(r) => r
                .json::<Value>()
                .await
                .ok()
                .and_then(|v| v.get("vram_used_gb").and_then(|x| x.as_f64()))
                .unwrap_or(0.0),
            Err(_) => 0.0,
        };
        let ttft = ttft_ms.unwrap_or(wall_s * 1000.0);
        println!(
            "\n\x1B[90m  -> TTFT={:.0}ms | decode={:.1} tok/s | VRAM={:.1} GB\x1B[0m\n",
            ttft, tps, vram_gb
        );
        rows.push((m.to_string(), ttft, tps, vram_gb, tokens_seen));
    }

    println!("┌────────────────────────────┬───────────┬───────────┬───────────┬────────┐");
    println!("│ Model                      │ TTFT (ms) │   tok/s   │ VRAM (GB) │ Tokens │");
    println!("├────────────────────────────┼───────────┼───────────┼───────────┼────────┤");
    for (name, ttft, tps, vram, toks) in rows {
        let short = if name.len() > 26 { &name[..26] } else { &name };
        println!(
            "│ {:<26} │ {:>9.0} │ {:>9.1} │ {:>9.1} │ {:>6} │",
            short, ttft, tps, vram, toks
        );
    }
    println!("└────────────────────────────┴───────────┴───────────┴───────────┴────────┘");
    Ok(())
}

async fn cmd_pull(spec: &str) -> Result<()> {
    let clean = spec
        .trim_start_matches("hf.co/")
        .trim_start_matches("https://huggingface.co/");
    let (repo, quant) = clean
        .split_once(':')
        .context("Use format: hf.co/<user>/<repo>:<QUANT> (e.g. hf.co/Lamapi/next-8b-Q5_K_M-GGUF:q5_k_m)")?;

    let client = fast_http_client();
    let api_url = format!("https://huggingface.co/api/models/{}/tree/main", repo);
    println!("Searching {} for *{}*.gguf ...", repo, quant);
    let files: Vec<Value> = client.get(&api_url).send().await?.json().await?;
    let target = files
        .iter()
        .filter_map(|f| f.get("path").and_then(|p| p.as_str()))
        .find(|p| p.ends_with(".gguf") && p.to_lowercase().contains(&quant.to_lowercase()))
        .with_context(|| format!("No GGUF matching '{}' found in {}", quant, repo))?;

    let dl_url = format!("https://huggingface.co/{}/resolve/main/{}", repo, target);
    let dir = rslama_models_dir();
    fs::create_dir_all(&dir)?;
    let out_path = dir.join(target);
    println!("Downloading {} -> {}", dl_url, out_path.display());

    let resp = client.get(&dl_url).send().await?;
    if !resp.status().is_success() {
        bail!("Download failed with HTTP {}", resp.status());
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = File::create(&out_path)?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let t_dl = Instant::now();
    let bar_w: usize = 28;

    while let Some(chunk) = stream.next().await {
        let data = chunk?;
        file.write_all(&data)?;
        downloaded += data.len() as u64;
        if total > 0 {
            let pct = (downloaded as f64 / total as f64).min(1.0);
            let filled = (pct * bar_w as f64).round() as usize;
            let bar = format!(
                "{}{}",
                "█".repeat(filled.min(bar_w)),
                "░".repeat(bar_w.saturating_sub(filled))
            );
            let elapsed = t_dl.elapsed().as_secs_f64().max(0.01);
            let speed_mb = (downloaded as f64 / 1e6) / elapsed;
            let rem_s = if speed_mb > 0.01 {
                ((total.saturating_sub(downloaded)) as f64 / 1e6) / speed_mb
            } else {
                0.0
            };
            print!(
                "\r  \x1B[36m[{}]\x1B[0m {:5.1}% | {:.2}/{:.2} GB | {:.1} MB/s | ETA {:.0}s   ",
                bar,
                pct * 100.0,
                downloaded as f64 / 1e9,
                total as f64 / 1e9,
                speed_mb,
                rem_s
            );
            let _ = io::stdout().flush();
        }
    }
    println!("\nSaved to {}", out_path.display());

    let model_alias = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model")
        .to_lowercase();
    let mf_path = dir.join(format!("Modelfile.{}", model_alias));
    let mf_content = format!(
        "FROM {}\nPARAMETER num_ctx 32768\nPARAMETER stop \"<|im_end|>\"\nPARAMETER stop \"<|im_start|>\"\nTEMPLATE \"\"\"{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}\n{{{{ .Content }}}}<|im_end|>\n{{{{ end }}}}<|im_start|>assistant\n\"\"\"\n",
        out_path.display()
    );
    fs::write(&mf_path, mf_content)?;
    println!("Registering '{}' into rslama backend...", model_alias);
    let status = Command::new("ollama")
        .args(["create", &model_alias, "-f", mf_path.to_str().unwrap()])
        .env("OLLAMA_HOST", "127.0.0.1:11435")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .await?;
    if status.success() {
        println!("Ready! Run: rslama run {}", model_alias);
    }
    Ok(())
}

async fn cmd_run(model: &str, host: &str) -> Result<()> {
    let mut resolved_model = if model.eq_ignore_ascii_case("Next-3-Pro-Q4_K_M.gguf") {
        "next3-pro".to_string()
    } else {
        model.to_string()
    };
    ensure_server_running(host, &resolved_model).await;
    let client = fast_http_client();
    let mut messages: Vec<Value> = Vec::new();
    let mut temperature: f64 = 0.7;
    let mut num_ctx: usize = 32768;
    let mut system_prompt: Option<String> = None;
    let mut show_stats = true;
    let mut fast_prune = true;
    let mut thinking_enabled = true;
    let max_history_turns: usize = 12;

    println!("\x1B[36mrslama\x1B[0m interactive chat (https://github.com/XsoraS/rslama) | model=\x1B[33m{}\x1B[0m | host={}", resolved_model, host);
    println!("Commands: /goal, /plan, /compact, /search, /clear, /thinking on|off, /model <name>, /save <file>, /help, /bye\n");

    let stdin = io::stdin();
    loop {
        print!("\x1B[32m>>> \x1B[0m");
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "exit" || input == "/bye" {
            break;
        }
        if input == "/clear" {
            messages.clear();
            print!("\x1B[2J\x1B[1;1H");
            let _ = io::stdout().flush();
            println!("Chat cleared (model={}).\n", resolved_model);
            continue;
        }
        if input == "/help" {
            println!("  /ultracode <task>     - Principal engineer mode (Max thinking + production-grade code)");
            println!("  /goal <task>          - Deep autonomous goal mode (forces thinking + thoroughness)");
            println!("  /plan <task>          - Step-by-step architecture & implementation plan mode");
            println!("  /compact              - Compress older messages via 0.8B CPU sidecar");
            println!("  /search <query>       - Run built-in SearXNG meta-search");
            println!("  /clear                - Clear chat history & screen");
            println!("  /thinking on|off      - Toggle <think> reasoning mode (current: {})", thinking_enabled);
            println!("  /model <name>         - Hot-switch active model");
            println!("  /add <file>           - Attach a local file into context");
            println!("  /git                  - Attach current `git status` + `git diff`");
            println!("  /save <path.md>       - Save conversation to Markdown file");
            println!("  /set temp <0.0-2.0>   - Set sampling temperature (current: {})", temperature);
            println!("  /set ctx <tokens>     - Set context window (current: {})", num_ctx);
            println!("  /set system <prompt>  - Set system prompt");
            println!("  /set fast on|off      - Adaptive sliding-window prompt pruning (current: {})", fast_prune);
            println!("  /set stats on|off     - Show TTFT & tok/s stats (current: {})", show_stats);
            println!("  /bye or exit          - Quit\n");
            continue;
        }
        if input == "/compact" {
            if messages.len() < 4 {
                println!("Nothing to compact yet.\n");
                continue;
            }
            println!("\x1B[90mCompacting context via 0.8B CPU sidecar...\x1B[0m");
            let keep_tail = messages.split_off(messages.len().saturating_sub(2));
            if let Ok(r) = client
                .post(format!("{}/api/sidecar/compress", host))
                .json(&json!({ "messages": messages }))
                .send()
                .await
            {
                if let Ok(v) = r.json::<Value>().await {
                    if let Some(sum) = v.get("summary").and_then(|s| s.as_str()) {
                        if !sum.is_empty() {
                            messages.clear();
                            messages.push(json!({ "role": "assistant", "content": format!("[Compacted Memory]\n{}", sum) }));
                            messages.extend(keep_tail);
                            println!("\x1B[32mContext compacted!\x1B[0m\n");
                            continue;
                        }
                    }
                }
            }
            messages.extend(keep_tail);
            println!("\x1B[33mSidecar unavailable or empty summary.\x1B[0m\n");
            continue;
        }
        if let Some(q) = input.strip_prefix("/search ") {
            let q = q.trim();
            if !q.is_empty() {
                if let Ok(r) = client
                    .get(format!("{}/api/search", host))
                    .query(&[("q", q)])
                    .send()
                    .await
                {
                    if let Ok(v) = r.json::<Value>().await {
                        if let Some(arr) = v.get("results").and_then(|x| x.as_array()) {
                            for h in arr.iter().take(6) {
                                let title = h.get("title").and_then(|x| x.as_str()).unwrap_or("");
                                let eng = h.get("engine").and_then(|x| x.as_str()).unwrap_or("");
                                let content = h.get("content").and_then(|x| x.as_str()).unwrap_or("");
                                println!("\x1B[36m[{}]\x1B[0m \x1B[1m{}\x1B[0m — {}", eng, title, content);
                            }
                            println!();
                            continue;
                        }
                    }
                }
                println!("Search failed.\n");
            }
            continue;
        }
        let effective_input: String = if let Some(uc) = input.strip_prefix("/ultracode ") {
            thinking_enabled = true;
            temperature = 0.2;
            format!(
                "[ULTRACODE MODE — Principal Systems Engineer: Think exhaustively before writing code, verify all edge cases, types, memory safety, and complexity bounds. Output complete, production-ready, zero-placeholder code.]\n\n{}",
                uc.trim()
            )
        } else if input.to_lowercase().contains("ultracode") || input.to_lowercase().contains("ultrathink") {
            thinking_enabled = true;
            temperature = 0.2;
            format!(
                "[ULTRACODE MODE — Principal Systems Engineer: Think exhaustively before writing code, verify all edge cases, types, memory safety, and complexity bounds. Output complete, production-ready, zero-placeholder code.]\n\n{}",
                input
            )
        } else if let Some(goal) = input.strip_prefix("/goal ") {
            thinking_enabled = true;
            format!(
                "[GOAL MODE — Be extra thorough, plan carefully, verify every detail, and do not stop until the goal is completely achieved]\n\n{}",
                goal.trim()
            )
        } else if let Some(plan) = input.strip_prefix("/plan ") {
            thinking_enabled = true;
            format!(
                "[PLAN MODE — Provide a clear, structured step-by-step architecture & implementation plan before any code]\n\n{}",
                plan.trim()
            )
        } else {
            input.to_string()
        };
        let input = effective_input.as_str();
        if let Some(new_model) = input.strip_prefix("/model ") {
            let m = new_model.trim();
            if !m.is_empty() {
                resolved_model = m.to_string();
                println!("Switched active model to '{}'.\n", resolved_model);
            }
            continue;
        }
        if let Some(file_path) = input.strip_prefix("/add ") {
            let p = file_path.trim();
            match fs::read_to_string(p) {
                Ok(content) => {
                    let msg = format!("Attached file `{}`:\n```\n{}\n```", p, content);
                    messages.push(json!({ "role": "user", "content": msg }));
                    println!("Attached '{}' ({} bytes) to context.\n", p, content.len());
                }
                Err(e) => eprintln!("Failed to read '{}': {}\n", p, e),
            }
            continue;
        }
        if input == "/git" {
            let out = Command::new("git").args(["diff"]).output().await;
            match out {
                Ok(o) => {
                    let diff = String::from_utf8_lossy(&o.stdout).to_string();
                    if diff.trim().is_empty() {
                        println!("No unstaged git diff found.\n");
                    } else {
                        let clipped: String = diff.chars().take(12000).collect();
                        messages.push(json!({
                            "role": "user",
                            "content": format!("Current git diff:\n```diff\n{}\n```", clipped)
                        }));
                        println!("Attached git diff ({} chars) to context.\n", clipped.len());
                    }
                }
                Err(e) => eprintln!("git error: {}\n", e),
            }
            continue;
        }
        if let Some(save_path) = input.strip_prefix("/save ") {
            let p = save_path.trim();
            if !p.is_empty() {
                let mut md = format!("# rslama chat ({})\n\n", resolved_model);
                for m in &messages {
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("?");
                    let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                    md.push_str(&format!("### {}\n{}\n\n", role, content));
                }
                fs::write(p, md)?;
                println!("Saved chat to {}\n", p);
            }
            continue;
        }
        if let Some(arg) = input
            .strip_prefix("/thinking ")
            .or_else(|| input.strip_prefix("/think "))
        {
            let v = arg.trim().to_lowercase();
            thinking_enabled = v == "on" || v == "true" || v == "1";
            println!("Thinking mode = {}\n", if thinking_enabled { "ON" } else { "OFF" });
            continue;
        }
        if let Some(rest) = input.strip_prefix("/set ") {
            let mut parts = rest.splitn(2, ' ');
            let key = parts.next().unwrap_or("");
            let val = parts.next().unwrap_or("").trim();
            match key {
                "temp" => {
                    if let Ok(t) = val.parse::<f64>() {
                        temperature = t;
                        println!("Set temperature = {}\n", temperature);
                    }
                }
                "ctx" => {
                    if let Ok(c) = val.parse::<usize>() {
                        num_ctx = c;
                        println!("Set num_ctx = {}\n", num_ctx);
                    }
                }
                "system" => {
                    system_prompt = if val.is_empty() { None } else { Some(val.to_string()) };
                    println!("Updated system prompt.\n");
                }
                "fast" => {
                    fast_prune = val == "on" || val == "true" || val == "1";
                    println!("Set adaptive prompt pruning (fast) = {}\n", fast_prune);
                }
                "stats" => {
                    show_stats = val == "on" || val == "true" || val == "1";
                    println!("Set stats = {}\n", show_stats);
                }
                _ => println!("Unknown /set key '{}'. Type /help.\n", key),
            }
            continue;
        }

        messages.push(json!({ "role": "user", "content": input }));

        let mut req_messages: Vec<Value> = Vec::new();
        if let Some(ref sys) = system_prompt {
            req_messages.push(json!({ "role": "system", "content": sys }));
        }
        if fast_prune && messages.len() > max_history_turns {
            req_messages.extend_from_slice(&messages[messages.len() - max_history_turns..]);
        } else {
            req_messages.extend_from_slice(&messages);
        }

        let t_start = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let mut out_chunks: usize = 0;
        let url = format!("{}/api/chat", host);
        let mut assistant_reply = String::new();

        // Stage 1: Universal Thinking Phase (works on ANY model, even non-thinking models!)
        let mut thought_text = String::new();
        if thinking_enabled {
            let t_think = Instant::now();
            print!("\x1B[90m--- thinking ---\n");
            let _ = io::stdout().flush();
            let mut think_msgs = vec![json!({
                "role": "system",
                "content": "INTERNAL SCRATCHPAD ONLY. Rules:\n1. NEVER address or greet the user.\n2. Write ONLY 2-5 ultra-concise bullet points in the user's language.\n3. For simple greetings/chat, write 1 short bullet.\n4. For technical/coding/math tasks, verify: Goal, Time vs Space Complexity (Big-O/Theta/Omega & assumptions), Edge Cases (n<=0, recursion limits, overflow), and Runnable Plan. Never fabricate uncertain facts.\n5. Stop immediately when the plan is clear."
            })];
            think_msgs.extend_from_slice(&req_messages);

            if let Ok(t_resp) = client
                .post(&url)
                .json(&json!({
                    "model": resolved_model,
                    "messages": think_msgs,
                    "stream": true,
                    "think": false,
                    "keep_alive": "30m",
                    "options": {
                        "temperature": 0.3,
                        "num_ctx": num_ctx,
                        "num_predict": 180,
                        "stop": ["</think>", "<|im_end|>"]
                    }
                }))
                .send()
                .await
            {
                let mut t_stream = t_resp.bytes_stream();
                let mut t_buf = String::new();
                while let Some(chunk) = t_stream.next().await {
                    if let Ok(bytes) = chunk {
                        t_buf.push_str(&String::from_utf8_lossy(&bytes));
                        while let Some(pos) = t_buf.find('\n') {
                            let ls = t_buf[..pos].trim().to_string();
                            t_buf.drain(..=pos);
                            if let Ok(val) = serde_json::from_str::<Value>(&ls) {
                                if let Some(tok) = val
                                    .get("message")
                                    .and_then(|m| m.get("content"))
                                    .and_then(|c| c.as_str())
                                    .or_else(|| val.get("response").and_then(|c| c.as_str()))
                                {
                                    if !tok.is_empty() {
                                        if ttft_ms.is_none() {
                                            ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                                        }
                                        out_chunks += 1;
                                        print!("\x1B[90m{}\x1B[0m", tok);
                                        let _ = io::stdout().flush();
                                        thought_text.push_str(tok);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            print!(
                "\x1B[90m\n--- /thinking ({:.1}s) ---\x1B[0m\n\n",
                t_think.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();

            if !thought_text.is_empty() {
                req_messages.push(json!({
                    "role": "assistant",
                    "content": format!("[Internal Analysis]\n{}", thought_text)
                }));
                req_messages.push(json!({
                    "role": "user",
                    "content": "Now synthesize your internal analysis above into a clear, accurate, well-structured final response in the user's language."
                }));
            }
        }

        // Stage 2: Final Answer Stream
        let resp = client
            .post(&url)
            .json(&json!({
                "model": resolved_model,
                "messages": req_messages,
                "stream": true,
                "think": false,
                "keep_alive": "30m",
                "options": {
                    "temperature": temperature,
                    "num_ctx": num_ctx
                }
            }))
            .send()
            .await
            .with_context(|| format!("Failed to reach rslama server at {}", host))?;

        if !resp.status().is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            eprintln!("\x1B[31mError:\x1B[0m {}", err_text);
            messages.pop();
            continue;
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut in_thinking = false;
        let mut inline_think = false;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let line_str = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                if line_str.is_empty() {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(&line_str) {
                    if let Some(think_tok) = val
                        .get("message")
                        .and_then(|m| m.get("thinking"))
                        .and_then(|c| c.as_str())
                    {
                        if !think_tok.is_empty() {
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                            }
                            if !in_thinking {
                                in_thinking = true;
                                print!("\x1B[90m--- thinking ---\n");
                            }
                            out_chunks += 1;
                            print!("\x1B[90m{}\x1B[0m", think_tok);
                            let _ = io::stdout().flush();
                        }
                    }
                    if let Some(tok) = val
                        .get("message")
                        .and_then(|m| m.get("content"))
                        .and_then(|c| c.as_str())
                        .or_else(|| val.get("response").and_then(|c| c.as_str()))
                    {
                        if !tok.is_empty() {
                            if in_thinking {
                                in_thinking = false;
                                print!("\x1B[90m\n--- /thinking ---\x1B[0m\n\n");
                            }
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                            }
                            out_chunks += 1;
                            // Handle inline <think>...</think> tags with dim gray ANSI color
                            if tok.contains("<think>") {
                                inline_think = true;
                                print!("\x1B[90m{}", tok);
                            } else if tok.contains("</think>") {
                                inline_think = false;
                                print!("{}\x1B[0m", tok);
                            } else if inline_think {
                                print!("\x1B[90m{}\x1B[0m", tok);
                            } else {
                                print!("{}", tok.replace("</think>", "").replace("<think>", ""));
                            }
                            let _ = io::stdout().flush();
                            assistant_reply.push_str(tok);
                        }
                    }
                }
            }
        }
        if in_thinking || inline_think {
            print!("\x1B[0m\n");
        }
        if !buf.trim().is_empty() {
            if let Ok(val) = serde_json::from_str::<Value>(buf.trim()) {
                if let Some(tok) = val
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    out_chunks += 1;
                    print!("{}", tok.replace("</think>", "").replace("<think>", ""));
                    let _ = io::stdout().flush();
                    assistant_reply.push_str(tok);
                }
            }
        }
        let total_s = t_start.elapsed().as_secs_f64().max(1e-6);
        if show_stats {
            println!(
                "\n\n\x1B[90m[rslama | TTFT: {:.0} ms | ~{:.1} tok/s | fast_prune={} | think={}]\x1B[0m",
                ttft_ms.unwrap_or(total_s * 1000.0),
                (out_chunks as f64) / total_s,
                fast_prune,
                thinking_enabled
            );
        }
        println!();
        messages.push(json!({ "role": "assistant", "content": assistant_reply }));
    }
    Ok(())
}

async fn cmd_serve(model: &str, bind: &str) -> Result<()> {
    let exe = std::env::current_exe()?
        .parent()
        .unwrap()
        .join("llama-rs.exe");
    let status = Command::new(exe)
        .args(["serve", "--model", model, "--bind", bind])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .await?;
    if !status.success() {
        bail!("rslama serve exited with {}", status);
    }
    Ok(())
}

async fn cmd_app(model: &str, host: &str) -> Result<()> {
    ensure_server_running(host, model).await;
    println!(
        "Launching native Rust rslama Desktop App at {} (https://github.com/XsoraS/rslama) ...",
        host
    );
    let url = host.to_string();
    use tao::{
        dpi::LogicalSize,
        event::{Event, WindowEvent},
        event_loop::{ControlFlow, EventLoop},
        window::WindowBuilder,
    };
    use wry::WebViewBuilder;

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("rslama")
        .with_inner_size(LogicalSize::new(1280.0, 820.0))
        .build(&event_loop)
        .map_err(|e| anyhow::anyhow!("Failed to create native window: {}", e))?;

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .build(&window)
        .map_err(|e| anyhow::anyhow!("Failed to initialize WebView2: {}", e))?;

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::List => cmd_list().await,
        Commands::Ps { host } => cmd_ps(&host).await?,
        Commands::Stop { model, host } => cmd_stop(&model, &host).await?,
        Commands::Rm { model } => cmd_rm(&model).await?,
        Commands::Show { model } => cmd_show(&model).await?,
        Commands::Bench { model, host } => cmd_bench(&model, &host).await?,
        Commands::Compare { model1, model2, prompt, host } => {
            cmd_compare(&model1, &model2, &prompt, &host).await?
        }
        Commands::Pull { spec } => cmd_pull(&spec).await?,
        Commands::Run { model, host } => cmd_run(&model, &host).await?,
        Commands::Serve { model, bind } => cmd_serve(&model, &bind).await?,
        Commands::App { model, host } => cmd_app(&model, &host).await?,
    }
    Ok(())
}
