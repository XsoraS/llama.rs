# `llama.rs` & `rslama`

Ultra-fast Rust + CUDA 12.6 GGUF inference engine, universal API gateway (**Anthropic + OpenAI + Ollama** on one port), and Ollama-compatible CLI (`rslama`).

## Measured Benchmarks (NVIDIA RTX 5070 12 GB + 32 GB RAM)

| Benchmark | Result |
| :--- | :--- |
| **`next-8b-q5_k_m` Prefill (RTX 5070)** | **297.8 tok/s** |
| **`next-8b-q5_k_m` Decode (RTX 5070)** | **92.9 tok/s** |
| **Deterministic Response Cache Hit (`temp=0`)** | **0.4 ms** |
| **Radix NVMe 16k-Token (32 MB) Prompt Restore** | **16.1 ms** |
| **CUDA 12.6 NVRTC `Q4_K`+`Q6_K` Layer 0 FFN** | **3.88 ms** (15.3× faster than CPU `59.25 ms`) |
| **Single-Slot `Q8_0` KV Cache (32k ctx, `Next-3-Pro`)** | **1152 MB** |

## Quick Start

```powershell
# List runnable models & local GGUF files
rslama list

# Pull a GGUF from Hugging Face and auto-register it
rslama pull hf.co/Lamapi/next-8b-Q5_K_M-GGUF:q5_k_m

# Interactive chat (auto-starts llama-rs server if needed)
rslama run next-8b-q5_k_m

# Live TTFT / prefill / decode benchmark
rslama bench next-8b-q5_k_m

# Inspect VRAM usage or unload a model
rslama ps
rslama stop next-8b-q5_k_m
```

### In-Chat Slash Commands
- `/clear` — Clear chat history and terminal screen
- `/thinking on|off` — Toggle `<think>` reasoning mode (dim gray ANSI stream)
- `/model <name>` — Hot-switch active model
- `/save <file.md>` — Export conversation to Markdown
- `/set temp <0.0-2.0>` / `/set ctx <n>` / `/set system <text>`
- `/set fast on|off` — Adaptive sliding-window prompt pruning
- `/set stats on|off` — Live TTFT & tok/s telemetry

### Claude Code Integration
```powershell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
$env:ANTHROPIC_AUTH_TOKEN="local"
$env:ANTHROPIC_API_KEY=""
claude.cmd --model next-8b-q5_k_m
```
