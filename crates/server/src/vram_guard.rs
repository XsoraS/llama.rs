use gguf::{GgufFile, MetadataValue};
use std::path::Path;
use std::process::Command;

/// Windows WDDM reserves ~1.0-1.2 GB for DWM, browser, and CUDA runtime overhead.
#[cfg(target_os = "windows")]
pub const WDDM_SAFETY_MARGIN_MB: u64 = 1200;
#[cfg(not(target_os = "windows"))]
pub const WDDM_SAFETY_MARGIN_MB: u64 = 512;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VramProbe {
    pub free_mb: u64,
    pub total_mb: u64,
}

#[derive(Debug, Clone)]
pub struct ModelFootprint {
    pub file_size_mb: u64,
    pub block_count: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VramPlan {
    pub gpu_layers: usize,
    pub ctx_size: usize,
    pub flash_attn: String,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub warning: Option<String>,
    pub probe: Option<VramProbe>,
    pub footprint: Option<ModelFootprint>,
}

/// Queries free and total GPU VRAM (in MiB) via `nvidia-smi`.
pub fn probe_vram_mb() -> Option<VramProbe> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_line = text.lines().next()?.trim();
    let mut parts = first_line.split(',');
    let free_mb = parts.next()?.trim().parse::<u64>().ok()?;
    let total_mb = parts.next()?.trim().parse::<u64>().ok()?;
    Some(VramProbe { free_mb, total_mb })
}

/// Reads GGUF file size and layer/KV dimensions from the GGUF header (fast mmap, no tensor load).
pub fn inspect_gguf_footprint(path: &Path) -> Option<ModelFootprint> {
    let file_size_bytes = std::fs::metadata(path).ok()?.len();
    let file_size_mb = file_size_bytes / (1024 * 1024);

    let mut block_count = 32usize;
    let mut kv_heads = 8usize;
    let mut head_dim = 128usize;

    if let Ok(gguf) = GgufFile::open(path) {
        for (k, v) in &gguf.metadata {
            if k.ends_with(".block_count") {
                if let Some(n) = meta_as_usize(v) {
                    block_count = n;
                }
            } else if k.ends_with(".attention.head_count_kv") {
                if let Some(n) = meta_as_usize(v) {
                    kv_heads = n;
                }
            } else if k.ends_with(".attention.key_length") {
                if let Some(n) = meta_as_usize(v) {
                    head_dim = n;
                }
            }
        }
    }

    Some(ModelFootprint {
        file_size_mb,
        block_count,
        kv_heads,
        head_dim,
    })
}

fn meta_as_usize(v: &MetadataValue) -> Option<usize> {
    match v {
        MetadataValue::U32(n) => Some(*n as usize),
        MetadataValue::I32(n) if *n > 0 => Some(*n as usize),
        MetadataValue::U64(n) => Some(*n as usize),
        MetadataValue::I64(n) if *n > 0 => Some(*n as usize),
        _ => None,
    }
}

/// Estimates KV cache VRAM in MiB for a given context size, parallel slots, and cache quant type.
pub fn estimate_kv_cache_mb(
    fp: &ModelFootprint,
    ctx_size: usize,
    parallel: usize,
    cache_type_k: &str,
    cache_type_v: &str,
) -> u64 {
    let bytes_per_elem = |ct: &str| -> f64 {
        match ct {
            "f16" | "bf16" => 2.0,
            "q8_0" => 1.0625,
            "q4_0" | "q4_1" => 0.5625,
            _ => 1.0625,
        }
    };
    let k_b = bytes_per_elem(cache_type_k);
    let v_b = bytes_per_elem(cache_type_v);
    let total_bytes = (fp.block_count as f64)
        * (ctx_size as f64)
        * (parallel.max(1) as f64)
        * (fp.kv_heads as f64)
        * (fp.head_dim as f64)
        * (k_b + v_b);
    (total_bytes / (1024.0 * 1024.0)).ceil() as u64
}

/// Computes the optimal launch parameters for `llama-server` with Windows WDDM VRAM Guard.
pub fn compute_vram_plan(
    model_path: &Path,
    requested_ctx: usize,
    requested_gpu_layers: usize,
    parallel: usize,
    user_flash_attn: Option<&str>,
    user_ctk: Option<&str>,
    user_ctv: Option<&str>,
    disable_guard: bool,
) -> VramPlan {
    // Default FlashAttention & KV cache policy:
    // If ctx >= 8192, default to `-fa on -ctk q8_0 -ctv q8_0` (overridable via CLI flags).
    let flash_attn = user_flash_attn
        .map(|s| s.to_string())
        .unwrap_or_else(|| if requested_ctx >= 8192 { "on".into() } else { "auto".into() });
    let mut cache_type_k = user_ctk
        .map(|s| s.to_string())
        .unwrap_or_else(|| if requested_ctx >= 8192 { "q8_0".into() } else { "f16".into() });
    let mut cache_type_v = user_ctv
        .map(|s| s.to_string())
        .unwrap_or_else(|| if requested_ctx >= 8192 { "q8_0".into() } else { "f16".into() });

    let probe = if disable_guard { None } else { probe_vram_mb() };
    let footprint = if disable_guard {
        None
    } else {
        inspect_gguf_footprint(model_path)
    };

    plan_from_metrics(
        requested_ctx,
        requested_gpu_layers,
        parallel,
        flash_attn,
        &mut cache_type_k,
        &mut cache_type_v,
        user_ctk.is_some(),
        user_ctv.is_some(),
        probe,
        footprint,
    )
}

fn plan_from_metrics(
    requested_ctx: usize,
    requested_gpu_layers: usize,
    parallel: usize,
    flash_attn: String,
    cache_type_k: &mut String,
    cache_type_v: &mut String,
    ctk_locked: bool,
    ctv_locked: bool,
    probe: Option<VramProbe>,
    footprint: Option<ModelFootprint>,
) -> VramPlan {
    let mut gpu_layers = requested_gpu_layers;
    let mut warning = None;

    if let (Some(ref p), Some(ref fp)) = (&probe, &footprint) {
        let usable_mb = p.free_mb.saturating_sub(WDDM_SAFETY_MARGIN_MB);
        let runtime_overhead_mb = 350u64;
        let kv_mb = estimate_kv_cache_mb(fp, requested_ctx, parallel, cache_type_k, cache_type_v);
        let needed_full_mb = fp.file_size_mb + kv_mb + runtime_overhead_mb;

        if needed_full_mb > usable_mb {
            // Step 1: Try asymmetric KV cache (K=q8_0, V=q4_0) first — best quality/VRAM ratio
            if !ctk_locked && !ctv_locked && (cache_type_k != "q4_0" || cache_type_v != "q4_0") {
                let kv_asym_mb = estimate_kv_cache_mb(fp, requested_ctx, parallel, "q8_0", "q4_0");
                let kv_q4_mb = estimate_kv_cache_mb(fp, requested_ctx, parallel, "q4_0", "q4_0");
                if fp.file_size_mb + kv_asym_mb + runtime_overhead_mb <= usable_mb {
                    *cache_type_k = "q8_0".to_string();
                    *cache_type_v = "q4_0".to_string();
                    warning = Some(format!(
                        "VRAM Guard: {} MB free ({} MB usable). Auto-switched to Asymmetric KV (K=q8_0, V=q4_0) to preserve quality with 100% GPU offload.",
                        p.free_mb, usable_mb
                    ));
                } else if fp.file_size_mb + kv_q4_mb + runtime_overhead_mb <= usable_mb {
                    *cache_type_k = "q4_0".to_string();
                    *cache_type_v = "q4_0".to_string();
                    warning = Some(format!(
                        "VRAM Guard: {} MB free ({} MB usable after {} MB WDDM margin). Auto-compressed KV cache to q4_0 to keep 100% GPU offload.",
                        p.free_mb, usable_mb, WDDM_SAFETY_MARGIN_MB
                    ));
                } else {
                    *cache_type_k = "q4_0".to_string();
                    *cache_type_v = "q4_0".to_string();
                    let budget_for_weights = usable_mb.saturating_sub(kv_q4_mb + runtime_overhead_mb);
                    let ratio = (budget_for_weights as f64 / fp.file_size_mb.max(1) as f64).clamp(0.0, 1.0);
                    let safe_layers = ((fp.block_count as f64) * ratio).floor() as usize;
                    if requested_gpu_layers > safe_layers {
                        gpu_layers = safe_layers;
                    }
                    warning = Some(format!(
                        "VRAM Guard: WDDM spill risk ({} MB model + {} MB KV > {} MB usable). Clamped --n-gpu-layers to {} and KV cache to q4_0.",
                        fp.file_size_mb, kv_q4_mb, usable_mb, gpu_layers
                    ));
                }
            } else {
                let budget_for_weights = usable_mb.saturating_sub(kv_mb + runtime_overhead_mb);
                let ratio = (budget_for_weights as f64 / fp.file_size_mb.max(1) as f64).clamp(0.0, 1.0);
                let safe_layers = ((fp.block_count as f64) * ratio).floor() as usize;
                if requested_gpu_layers > safe_layers {
                    gpu_layers = safe_layers;
                }
                warning = Some(format!(
                    "VRAM Guard: WDDM spill risk ({} MB needed > {} MB usable). Clamped --n-gpu-layers to {}.",
                    needed_full_mb, usable_mb, gpu_layers
                ));
            }
        }
    }

    VramPlan {
        gpu_layers,
        ctx_size: requested_ctx,
        flash_attn,
        cache_type_k: cache_type_k.clone(),
        cache_type_v: cache_type_v.clone(),
        warning,
        probe,
        footprint,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vram_guard_auto_compresses_kv_to_q4() {
        let probe = Some(VramProbe { free_mb: 11800, total_mb: 12288 });
        let fp = Some(ModelFootprint {
            file_size_mb: 9800,
            block_count: 40,
            kv_heads: 8,
            head_dim: 128,
        });
        let mut ctk = "q8_0".to_string();
        let mut ctv = "q8_0".to_string();
        let plan = plan_from_metrics(
            16384,
            99,
            1,
            "on".to_string(),
            &mut ctk,
            &mut ctv,
            false,
            false,
            probe,
            fp,
        );
        assert_eq!(plan.cache_type_k, "q4_0");
        assert_eq!(plan.cache_type_v, "q4_0");
        assert!(plan.warning.is_some());
    }

    #[test]
    fn test_vram_guard_clamps_layers_on_spill() {
        let probe = Some(VramProbe { free_mb: 8000, total_mb: 8192 });
        let fp = Some(ModelFootprint {
            file_size_mb: 10000,
            block_count: 40,
            kv_heads: 8,
            head_dim: 128,
        });
        let mut ctk = "q8_0".to_string();
        let mut ctv = "q8_0".to_string();
        let plan = plan_from_metrics(
            16384,
            99,
            1,
            "on".to_string(),
            &mut ctk,
            &mut ctv,
            false,
            false,
            probe,
            fp,
        );
        assert!(plan.gpu_layers < 40);
        assert!(plan.warning.is_some());
    }
}
