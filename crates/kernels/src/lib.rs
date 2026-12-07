pub mod cpu;
pub mod cuda;

#[cfg(test)]
mod tests {
    use super::cpu::*;
    use super::cuda::CudaContext;

    #[test]
    fn test_cuda_vs_cpu_rms_norm_and_swiglu() {
        let ctx = CudaContext::new(0).expect("Failed to init CUDA device 0");
        let n = 5120usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + ((i as f32) * 0.007).cos() * 0.2).collect();

        // RMSNorm
        let cpu_rms = rms_norm_cpu(&x, &w, 1e-6);
        let d_x = ctx.dev.htod_sync_copy(&x).unwrap();
        let d_w = ctx.dev.htod_sync_copy(&w).unwrap();
        let mut d_out = ctx.dev.alloc_zeros::<f32>(n).unwrap();
        ctx.rms_norm(&d_x, &d_w, &mut d_out, n, 1e-6).unwrap();
        let gpu_rms = ctx.dev.dtoh_sync_copy(&d_out).unwrap();

        let max_err_rms = cpu_rms
            .iter()
            .zip(gpu_rms.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("RMSNorm max error: {:.2e}", max_err_rms);
        assert!(max_err_rms < 1e-3);

        // SwiGLU
        let cpu_swi = swiglu_cpu(&x, &w);
        ctx.swiglu(&d_x, &d_w, &mut d_out, n).unwrap();
        let gpu_swi = ctx.dev.dtoh_sync_copy(&d_out).unwrap();
        let max_err_swi = cpu_swi
            .iter()
            .zip(gpu_swi.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("SwiGLU max error: {:.2e}", max_err_swi);
        assert!(max_err_swi < 1e-3);
    }

    #[test]
    fn test_cuda_vs_cpu_q4_k_gemv_real_tensor() {
        let Some(home) = std::env::home_dir() else {
            return;
        };
        let path = home.join("Downloads").join("Next-3-Pro-Q4_K_M.gguf");
        if !path.exists() {
            return;
        }
        let gguf = gguf::GgufFile::open(path).unwrap();
        let t_name = "blk.0.ssm_beta_alpha.weight"; // [5120, 96] Q4K
        let info = &gguf.tensors[t_name];
        let in_dim = info.dims[0] as usize;
        let out_dim = info.dims[1] as usize;
        let w_bytes = gguf.tensor_data(t_name).unwrap();

        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.005).sin() * 0.1).collect();
        let cpu_y = gemv_q4_k_cpu(w_bytes, &x, out_dim, in_dim);

        let ctx = CudaContext::new(0).unwrap();
        let d_w = ctx.dev.htod_sync_copy(w_bytes).unwrap();
        let d_x = ctx.dev.htod_sync_copy(&x).unwrap();
        let mut d_y = ctx.dev.alloc_zeros::<f32>(out_dim).unwrap();
        ctx.gemv_q4_k(&d_w, &d_x, &mut d_y, out_dim, in_dim).unwrap();
        let gpu_y = ctx.dev.dtoh_sync_copy(&d_y).unwrap();

        let max_err = cpu_y
            .iter()
            .zip(gpu_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Q4_K GEMV (real Next-3-Pro tensor {}x{}) max error: {:.2e}", out_dim, in_dim, max_err);
        assert!(max_err < 1e-3);
    }
}
