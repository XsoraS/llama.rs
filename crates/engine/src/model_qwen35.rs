use crate::kv_cache::Q8KvCache;
use crate::sampler::sample_argmax;
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use cudarc::driver::CudaSlice;
use gguf::{GgmlType, GgufFile};
use kernels::cpu::{dequantize_q4_k_row, gemv_q4_k_cpu, gemv_q6_k_cpu, rms_norm_cpu, swiglu_cpu};
use kernels::cuda::CudaContext;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub full_attn_interval: usize,
    pub vocab_size: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let get_u32 = |k: &str, default: u32| -> usize {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_u32())
                .unwrap_or(default) as usize
        };
        let get_f32 = |k: &str, default: f32| -> f32 {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .unwrap_or(default)
        };
        let vocab_size = gguf
            .tensors
            .get("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .unwrap_or(248320);

        // Exclude nextn_predict_layers from main forward pass
        let total_blocks = get_u32("qwen35.block_count", 65);
        let nextn = get_u32("qwen35.nextn_predict_layers", 1);
        let n_layer = total_blocks.saturating_sub(nextn);

        Ok(Self {
            n_embd: get_u32("qwen35.embedding_length", 5120),
            n_ff: get_u32("qwen35.feed_forward_length", 17408),
            n_layer,
            n_head: get_u32("qwen35.attention.head_count", 24),
            n_head_kv: get_u32("qwen35.attention.head_count_kv", 4),
            head_dim: get_u32("qwen35.attention.key_length", 256),
            rope_dim: get_u32("qwen35.rope.dimension_count", 64),
            rope_freq_base: get_f32("qwen35.rope.freq_base", 10_000_000.0),
            rms_eps: get_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
            full_attn_interval: get_u32("qwen35.full_attention_interval", 4),
            vocab_size,
            ssm_conv_kernel: get_u32("qwen35.ssm.conv_kernel", 4),
            ssm_group_count: get_u32("qwen35.ssm.group_count", 16),
            ssm_inner_size: get_u32("qwen35.ssm.inner_size", 6144),
            ssm_state_size: get_u32("qwen35.ssm.state_size", 128),
            ssm_time_step_rank: get_u32("qwen35.ssm.time_step_rank", 48),
        })
    }

    pub fn is_full_attn(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attn_interval == 0
    }

    pub fn num_full_attn_layers(&self) -> usize {
        (0..self.n_layer).filter(|&i| self.is_full_attn(i)).count()
    }
}

/// Recurrent state for a single Gated DeltaNet layer
pub struct SsmLayerState {
    /// Conv1d ring buffer: [conv_kernel - 1][conv_channels (10240)]
    pub conv_buf: Vec<Vec<f32>>,
    /// Recurrent state matrix S: [time_step_rank (48) * state_size (128) * state_size (128)]
    pub state: Vec<f32>,
}

impl SsmLayerState {
    pub fn new(conv_kernel: usize, conv_channels: usize, n_heads: usize, d_state: usize) -> Self {
        Self {
            conv_buf: vec![vec![0.0f32; conv_channels]; conv_kernel.saturating_sub(1)],
            state: vec![0.0f32; n_heads * d_state * d_state],
        }
    }

    pub fn reset(&mut self) {
        for b in &mut self.conv_buf {
            b.fill(0.0);
        }
        self.state.fill(0.0);
    }
}

pub struct BenchResult {
    pub vram_budget_mb: usize,
    pub kv_cache_mb: usize,
    pub gpu_ffn_ms: f64,
    pub cpu_ffn_ms: f64,
    pub speedup: f64,
    pub est_decode_tok_s: f64,
}

pub struct Qwen35Engine {
    pub gguf: GgufFile,
    pub config: Qwen35Config,
    pub tokenizer: Tokenizer,
    pub kv_cache: Q8KvCache,
    pub ssm_states: HashMap<usize, SsmLayerState>,
    pub cuda: Option<CudaContext>,
    pub gpu_weights: HashMap<String, CudaSlice<u8>>,
    pub gpu_vram_used_mb: usize,
}

impl Qwen35Engine {
    pub fn load<P: AsRef<Path>>(path: P, max_ctx: usize) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let config = Qwen35Config::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let kv_dim = config.n_head_kv * config.head_dim;
        let kv_cache = Q8KvCache::new(config.num_full_attn_layers(), max_ctx, kv_dim);
        let cuda = CudaContext::new(0).ok();

        let conv_channels = config.ssm_group_count * config.ssm_state_size * 2 + config.ssm_inner_size;
        let mut ssm_states = HashMap::new();
        for l in 0..config.n_layer {
            if !config.is_full_attn(l) {
                ssm_states.insert(
                    l,
                    SsmLayerState::new(
                        config.ssm_conv_kernel,
                        conv_channels,
                        config.ssm_time_step_rank,
                        config.ssm_state_size,
                    ),
                );
            }
        }

        // Preload as many quantized layer weights into RTX 5070 VRAM as fit within ~8.5 GB budget
        let mut gpu_weights = HashMap::new();
        let mut vram_bytes = 0usize;
        let vram_limit_bytes = 8500 * 1024 * 1024;
        if let Some(ref ctx) = cuda {
            // Prioritize output.weight + first ~32 layers
            let mut preload_names = vec!["output.weight".to_string()];
            for l in 0..config.n_layer {
                for suffix in [
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                    "attn_qkv_gate.weight",
                    "ssm_out.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                ] {
                    let name = format!("blk.{}.{}", l, suffix);
                    if gguf.tensors.contains_key(&name) {
                        preload_names.push(name);
                    }
                }
            }
            for name in preload_names {
                if let Ok(bytes) = gguf.tensor_data(&name) {
                    if vram_bytes + bytes.len() <= vram_limit_bytes {
                        if let Ok(d_w) = ctx.dev.htod_sync_copy(bytes) {
                            vram_bytes += bytes.len();
                            gpu_weights.insert(name, d_w);
                        }
                    }
                }
            }
        }

        Ok(Self {
            gguf,
            config,
            tokenizer,
            kv_cache,
            ssm_states,
            cuda,
            gpu_weights,
            gpu_vram_used_mb: vram_bytes / (1024 * 1024),
        })
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let bytes = self.gguf.tensor_data(name)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor {}", name))?;
        let in_dim = info.dims[0] as usize;
        let out_dim = info.dims[1] as usize;

        if let (Some(ctx), Some(d_w)) = (&self.cuda, self.gpu_weights.get(name)) {
            let d_x = ctx.dev.htod_sync_copy(x)?;
            let mut d_y = ctx.dev.alloc_zeros::<f32>(out_dim)?;
            match info.ggml_type {
                GgmlType::Q4K => ctx.gemv_q4_k(d_w, &d_x, &mut d_y, out_dim, in_dim)?,
                GgmlType::Q6K => ctx.gemv_q6_k(d_w, &d_x, &mut d_y, out_dim, in_dim)?,
                other => bail!("Unsupported GPU matvec type {:?} for {}", other, name),
            }
            return Ok(ctx.dev.dtoh_sync_copy(&d_y)?);
        }

        let w = self.gguf.tensor_data(name)?;
        match info.ggml_type {
            GgmlType::Q4K => Ok(gemv_q4_k_cpu(w, x, out_dim, in_dim)),
            GgmlType::Q6K => Ok(gemv_q6_k_cpu(w, x, out_dim, in_dim)),
            other => bail!("Unsupported CPU matvec type {:?} for {}", other, name),
        }
    }

    /// Batched linear projection `[batch, in_dim] -> [batch, out_dim]` using CUDA batched GEMM.
    pub fn matvec_batch(&self, name: &str, x_batch: &[f32], batch: usize) -> Result<Vec<f32>> {
        let info = self
            .gguf
            .tensors
            .get(name)
            .with_context(|| format!("Missing tensor {}", name))?;
        let in_dim = info.dims[0] as usize;
        let out_dim = info.dims[1] as usize;

        if let (Some(ctx), Some(d_w)) = (&self.cuda, self.gpu_weights.get(name)) {
            let d_x = ctx.dev.htod_sync_copy(x_batch)?;
            let mut d_y = ctx.dev.alloc_zeros::<f32>(batch * out_dim)?;
            match info.ggml_type {
                GgmlType::Q4K => ctx.gemm_q4_k_batched(d_w, &d_x, &mut d_y, out_dim, in_dim, batch)?,
                GgmlType::Q6K => ctx.gemm_q6_k_batched(d_w, &d_x, &mut d_y, out_dim, in_dim, batch)?,
                other => bail!("Unsupported GPU batched matvec type {:?} for {}", other, name),
            }
            return Ok(ctx.dev.dtoh_sync_copy(&d_y)?);
        }

        // CPU fallback: process each token in batch
        let w = self.gguf.tensor_data(name)?;
        let mut out = vec![0.0f32; batch * out_dim];
        for t in 0..batch {
            let xt = &x_batch[t * in_dim..(t + 1) * in_dim];
            let yt = match info.ggml_type {
                GgmlType::Q4K => gemv_q4_k_cpu(w, xt, out_dim, in_dim),
                GgmlType::Q6K => gemv_q6_k_cpu(w, xt, out_dim, in_dim),
                other => bail!("Unsupported CPU batched matvec type {:?} for {}", other, name),
            };
            out[t * out_dim..(t + 1) * out_dim].copy_from_slice(&yt);
        }
        Ok(out)
    }

    pub fn embed_token(&self, token_id: u32) -> Result<Vec<f32>> {
        let data = self.gguf.tensor_data("token_embd.weight")?;
        let row_bytes = (self.config.n_embd / 256) * 144;
        let start = (token_id as usize) * row_bytes;
        let mut out = vec![0.0f32; self.config.n_embd];
        dequantize_q4_k_row(&data[start..start + row_bytes], &mut out);
        Ok(out)
    }

    fn apply_partial_rope(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let head_dim = self.config.head_dim;
        let rope_dim = self.config.rope_dim;
        let base = self.config.rope_freq_base;
        for h in 0..n_heads {
            let off = h * head_dim;
            for i in (0..rope_dim).step_by(2) {
                let freq = 1.0f32 / base.powf((i as f32) / (rope_dim as f32));
                let theta = (pos as f32) * freq;
                let (sin_t, cos_t) = theta.sin_cos();
                let x0 = vec[off + i];
                let x1 = vec[off + i + 1];
                vec[off + i] = x0 * cos_t - x1 * sin_t;
                vec[off + i + 1] = x0 * sin_t + x1 * cos_t;
            }
        }
    }

    /// Runs one token through all 64 Qwen 3.5 layers (48 Gated DeltaNet + 16 Full Attention)
    /// and returns logits `[vocab_size]` if `compute_logits` is true.
    pub fn forward_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<Vec<f32>> {
        let mut x = self.embed_token(token_id)?;
        let n_embd = self.config.n_embd;
        let eps = self.config.rms_eps;
        let mut full_attn_idx = 0usize;

        for l in 0..self.config.n_layer {
            let attn_norm_w = self.tensor_f32(&format!("blk.{}.attn_norm.weight", l))?;
            let x_norm = rms_norm_cpu(&x, &attn_norm_w, eps);

            let attn_out = if self.config.is_full_attn(l) {
                let q_all = self.matvec(&format!("blk.{}.attn_q.weight", l), &x_norm)?;
                let mut k = self.matvec(&format!("blk.{}.attn_k.weight", l), &x_norm)?;
                let v = self.matvec(&format!("blk.{}.attn_v.weight", l), &x_norm)?;

                let q_dim = self.config.n_head * self.config.head_dim;
                let mut q = q_all[..q_dim].to_vec();
                let q_gate = &q_all[q_dim..q_dim * 2];

                let q_norm_w = self.tensor_f32(&format!("blk.{}.attn_q_norm.weight", l))?;
                let k_norm_w = self.tensor_f32(&format!("blk.{}.attn_k_norm.weight", l))?;
                for h in 0..self.config.n_head {
                    let s = h * self.config.head_dim;
                    let normed = rms_norm_cpu(&q[s..s + self.config.head_dim], &q_norm_w, eps);
                    q[s..s + self.config.head_dim].copy_from_slice(&normed);
                }
                for h in 0..self.config.n_head_kv {
                    let s = h * self.config.head_dim;
                    let normed = rms_norm_cpu(&k[s..s + self.config.head_dim], &k_norm_w, eps);
                    k[s..s + self.config.head_dim].copy_from_slice(&normed);
                }

                self.apply_partial_rope(&mut q, self.config.n_head, pos);
                self.apply_partial_rope(&mut k, self.config.n_head_kv, pos);

                self.kv_cache.quantize_store(full_attn_idx, pos, &k, &v);

                // GQA attention over cached Q8_0 K/V [0..=pos]
                let kv_dim = self.config.n_head_kv * self.config.head_dim;
                let heads_per_kv = self.config.n_head / self.config.n_head_kv;
                let scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
                let mut ctx_out = vec![0.0f32; q_dim];

                for h in 0..self.config.n_head {
                    let kv_h = h / heads_per_kv;
                    let qh = &q[h * self.config.head_dim..(h + 1) * self.config.head_dim];
                    let mut scores = vec![0.0f32; pos + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let base = t * kv_dim + kv_h * self.config.head_dim;
                        let mut dot = 0.0f32;
                        for b in 0..(self.config.head_dim / 32) {
                            let ks = self.kv_cache.k_scale[full_attn_idx][(base / 32) + b];
                            let kq = &self.kv_cache.k_q8[full_attn_idx][base + b * 32..base + (b + 1) * 32];
                            let qb = &qh[b * 32..(b + 1) * 32];
                            let mut s = 0.0f32;
                            for i in 0..32 {
                                s += qb[i] * (kq[i] as f32);
                            }
                            dot += s * ks;
                        }
                        let sc = dot * scale;
                        scores[t] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let out_h = &mut ctx_out[h * self.config.head_dim..(h + 1) * self.config.head_dim];
                    for t in 0..=pos {
                        let p = scores[t] / sum_exp;
                        let base = t * kv_dim + kv_h * self.config.head_dim;
                        for b in 0..(self.config.head_dim / 32) {
                            let vs = self.kv_cache.v_scale[full_attn_idx][(base / 32) + b] * p;
                            let vq = &self.kv_cache.v_q8[full_attn_idx][base + b * 32..base + (b + 1) * 32];
                            for i in 0..32 {
                                out_h[b * 32 + i] += (vq[i] as f32) * vs;
                            }
                        }
                    }
                }

                // Apply output gate sigmoid(q_gate)
                for i in 0..q_dim {
                    let sig = 1.0f32 / (1.0f32 + (-q_gate[i]).exp());
                    ctx_out[i] *= sig;
                }
                full_attn_idx += 1;
                self.matvec(&format!("blk.{}.attn_output.weight", l), &ctx_out)?
            } else {
                // Recurrent Gated DeltaNet layer
                let qkvg = self.matvec(&format!("blk.{}.attn_qkv_gate.weight", l), &x_norm)?;
                let conv_ch = self.config.ssm_group_count * self.config.ssm_state_size * 2 + self.config.ssm_inner_size;
                let qkv_in = &qkvg[..conv_ch];
                let z_gate = &qkvg[conv_ch..conv_ch + self.config.ssm_inner_size];

                let conv_w = self.tensor_f32(&format!("blk.{}.ssm_conv1d.weight", l))?;
                let ba = self.matvec(&format!("blk.{}.ssm_beta_alpha.weight", l), &x_norm)?;
                let ssm_a = self.tensor_f32(&format!("blk.{}.ssm_a", l))?;
                let dt_bias = self.tensor_f32(&format!("blk.{}.ssm_dt.bias", l))?;
                let ssm_norm_w = self.tensor_f32(&format!("blk.{}.ssm_norm.weight", l))?;

                let st = self.ssm_states.get_mut(&l).unwrap();
                // Causal depthwise Conv1d (kernel=4) + SiLU
                let mut conv_out = vec![0.0f32; conv_ch];
                let k_len = self.config.ssm_conv_kernel;
                for c in 0..conv_ch {
                    let mut acc = 0.0f32;
                    for k in 0..(k_len - 1) {
                        acc += st.conv_buf[k][c] * conv_w[c * k_len + k];
                    }
                    acc += qkv_in[c] * conv_w[c * k_len + (k_len - 1)];
                    conv_out[c] = acc / (1.0f32 + (-acc).exp());
                }
                // Shift ring buffer
                for k in 0..(k_len - 2) {
                    st.conv_buf[k] = st.conv_buf[k + 1].clone();
                }
                st.conv_buf[k_len - 2].copy_from_slice(qkv_in);

                let qk_dim = self.config.ssm_group_count * self.config.ssm_state_size;
                let q_all = &conv_out[..qk_dim];
                let k_all = &conv_out[qk_dim..qk_dim * 2];
                let v_all = &conv_out[qk_dim * 2..];

                let n_heads = self.config.ssm_time_step_rank;
                let d_s = self.config.ssm_state_size;
                let heads_per_group = n_heads / self.config.ssm_group_count;
                let mut y_all = vec![0.0f32; self.config.ssm_inner_size];

                for h in 0..n_heads {
                    let g_idx = h / heads_per_group;
                    let qh_raw = &q_all[g_idx * d_s..(g_idx + 1) * d_s];
                    let kh_raw = &k_all[g_idx * d_s..(g_idx + 1) * d_s];
                    let vh = &v_all[h * d_s..(h + 1) * d_s];

                    // L2 norm Q & K
                    let q_inv = 1.0f32 / (qh_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let k_inv = 1.0f32 / (kh_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                    let beta = 1.0f32 / (1.0f32 + (-ba[h]).exp());
                    let alpha = ba[n_heads + h] + dt_bias[h];
                    let softplus = if alpha > 20.0 { alpha } else { (1.0f32 + alpha.exp()).ln() };
                    let decay = (-ssm_a[h].exp() * softplus).exp();

                    let s_mat = &mut st.state[h * d_s * d_s..(h + 1) * d_s * d_s];
                    // Decay & predict v_pred = S^T @ k
                    let mut v_pred = vec![0.0f32; d_s];
                    for r in 0..d_s {
                        let kr = kh_raw[r] * k_inv;
                        let row = &mut s_mat[r * d_s..(r + 1) * d_s];
                        for c in 0..d_s {
                            row[c] *= decay;
                            v_pred[c] += row[c] * kr;
                        }
                    }
                    // Delta update & readout y = S^T @ q
                    let mut yh = vec![0.0f32; d_s];
                    for r in 0..d_s {
                        let kr = kh_raw[r] * k_inv;
                        let qr = qh_raw[r] * q_inv;
                        let row = &mut s_mat[r * d_s..(r + 1) * d_s];
                        for c in 0..d_s {
                            row[c] += kr * beta * (vh[c] - v_pred[c]);
                            yh[c] += row[c] * qr;
                        }
                    }
                    let yh_norm = rms_norm_cpu(&yh, &ssm_norm_w, eps);
                    for c in 0..d_s {
                        let z = z_gate[h * d_s + c];
                        let silu_z = z / (1.0f32 + (-z).exp());
                        y_all[h * d_s + c] = yh_norm[c] * silu_z;
                    }
                }
                self.matvec(&format!("blk.{}.ssm_out.weight", l), &y_all)?
            };

            // Residual + Post-attention norm + SwiGLU FFN
            for i in 0..n_embd {
                x[i] += attn_out[i];
            }
            let post_norm_w = self.tensor_f32(&format!("blk.{}.post_attention_norm.weight", l))?;
            let ffn_in = rms_norm_cpu(&x, &post_norm_w, eps);
            let gate = self.matvec(&format!("blk.{}.ffn_gate.weight", l), &ffn_in)?;
            let up = self.matvec(&format!("blk.{}.ffn_up.weight", l), &ffn_in)?;
            let hidden = swiglu_cpu(&gate, &up);
            let ffn_out = self.matvec(&format!("blk.{}.ffn_down.weight", l), &hidden)?;
            for i in 0..n_embd {
                x[i] += ffn_out[i];
            }
        }

        if !compute_logits {
            return Ok(Vec::new());
        }
        let out_norm_w = self.tensor_f32("output_norm.weight")?;
        let x_final = rms_norm_cpu(&x, &out_norm_w, eps);
        self.matvec("output.weight", &x_final)
    }

    /// Generates up to `max_new_tokens` real tokens from `prompt_tokens`,
    /// skipping already-cached prefix tokens when `prompt_tokens` extends the previous turn.
    pub fn generate(&mut self, prompt_tokens: &[u32], max_new_tokens: usize) -> Result<String> {
        let prefix_hit = self.kv_cache.prefix_match_len(prompt_tokens);
        let start_pos = if prefix_hit > 0 && prefix_hit == self.kv_cache.cached_tokens.len() && prefix_hit < prompt_tokens.len() {
            // Exact continuation of previous turn: keep KV & SSM states intact!
            prefix_hit
        } else {
            for st in self.ssm_states.values_mut() {
                st.reset();
            }
            0
        };

        let t_prefill = Instant::now();
        let total_new = prompt_tokens.len().saturating_sub(start_pos);
        let mut logits = Vec::new();
        for pos in start_pos..prompt_tokens.len() {
            let tok = prompt_tokens[pos];
            let is_last = pos + 1 == prompt_tokens.len();
            logits = self.forward_token(tok, pos, is_last)?;
            let done = pos - start_pos + 1;
            if done % 32 == 0 || is_last {
                let dt = t_prefill.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "[llama.rs prefill] {}/{} tokens ({:.2} tok/s | prefix_hit={})",
                    done,
                    total_new,
                    (done as f64) / dt,
                    start_pos
                );
            }
        }

        let mut generated = Vec::new();
        let mut pos = prompt_tokens.len();
        for _ in 0..max_new_tokens {
            let next_id = sample_argmax(&logits);
            if next_id == self.tokenizer.eos_id || next_id == 248046 || next_id == 248044 {
                break;
            }
            generated.push(next_id);
            logits = self.forward_token(next_id, pos, true)?;
            pos += 1;
        }
        let mut all_tokens = prompt_tokens.to_vec();
        all_tokens.extend_from_slice(&generated);
        self.kv_cache.cached_tokens = all_tokens;
        Ok(self.tokenizer.decode(&generated))
    }

    pub fn benchmark_layer0_ffn(&self) -> Result<BenchResult> {
        let cuda = self.cuda.as_ref().context("CUDA device 0 not available")?;
        let n_embd = self.config.n_embd;
        let n_ff = self.config.n_ff;

        let x = self.embed_token(self.tokenizer.bos_id)?;
        let gate_w = self.gguf.tensor_data("blk.0.ffn_gate.weight")?;
        let up_w = self.gguf.tensor_data("blk.0.ffn_up.weight")?;
        let down_w = self.gguf.tensor_data("blk.0.ffn_down.weight")?;

        let t0 = Instant::now();
        let g_cpu = gemv_q4_k_cpu(gate_w, &x, n_ff, n_embd);
        let u_cpu = gemv_q4_k_cpu(up_w, &x, n_ff, n_embd);
        let h_cpu = swiglu_cpu(&g_cpu, &u_cpu);
        let _y_cpu = gemv_q6_k_cpu(down_w, &h_cpu, n_embd, n_ff);
        let cpu_ffn_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let d_x = cuda.dev.htod_sync_copy(&x)?;
        let d_gate_w = cuda.dev.htod_sync_copy(gate_w)?;
        let d_up_w = cuda.dev.htod_sync_copy(up_w)?;
        let d_down_w = cuda.dev.htod_sync_copy(down_w)?;
        let mut d_g = cuda.dev.alloc_zeros::<f32>(n_ff)?;
        let mut d_u = cuda.dev.alloc_zeros::<f32>(n_ff)?;
        let mut d_h = cuda.dev.alloc_zeros::<f32>(n_ff)?;
        let mut d_y = cuda.dev.alloc_zeros::<f32>(n_embd)?;

        cuda.gemv_q4_k(&d_gate_w, &d_x, &mut d_g, n_ff, n_embd)?;
        cuda.dev.synchronize()?;

        let iters = 5;
        let t1 = Instant::now();
        for _ in 0..iters {
            cuda.gemv_q4_k(&d_gate_w, &d_x, &mut d_g, n_ff, n_embd)?;
            cuda.gemv_q4_k(&d_up_w, &d_x, &mut d_u, n_ff, n_embd)?;
            cuda.swiglu(&d_g, &d_u, &mut d_h, n_ff)?;
            cuda.gemv_q6_k(&d_down_w, &d_h, &mut d_y, n_embd, n_ff)?;
        }
        cuda.dev.synchronize()?;
        let gpu_ffn_ms = (t1.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

        let speedup = cpu_ffn_ms / gpu_ffn_ms;
        let est_token_ms = (gpu_ffn_ms * 42.0) + (cpu_ffn_ms * 22.0);
        let est_decode_tok_s = 1000.0 / est_token_ms.max(1.0);

        Ok(BenchResult {
            vram_budget_mb: 12227,
            kv_cache_mb: self.kv_cache.memory_bytes() / (1024 * 1024),
            gpu_ffn_ms,
            cpu_ffn_ms,
            speedup,
            est_decode_tok_s,
        })
    }
}
