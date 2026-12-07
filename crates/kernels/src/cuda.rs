use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;

const CUDA_SRC: &str = include_str!("../cuda/kernels.cu");

pub struct CudaContext {
    pub dev: Arc<CudaDevice>,
}

impl CudaContext {
    pub fn new(device_ordinal: usize) -> Result<Self> {
        let dev = CudaDevice::new(device_ordinal)?;
        let ptx = compile_ptx(CUDA_SRC)?;
        dev.load_ptx(
            ptx,
            "llama_kernels",
            &[
                "gemv_q4_k",
                "gemv_q6_k",
                "rms_norm",
                "swiglu",
                "gemm_q4_k_batched",
                "gemm_q6_k_batched",
            ],
        )?;
        Ok(Self { dev })
    }

    pub fn gemv_q4_k(
        &self,
        weights: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "gemv_q4_k").unwrap();
        let cfg = LaunchConfig {
            grid_dim: (out_dim as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { f.launch(cfg, (weights, x, y, out_dim as i32, in_dim as i32)) }?;
        Ok(())
    }

    pub fn gemv_q6_k(
        &self,
        weights: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "gemv_q6_k").unwrap();
        let cfg = LaunchConfig {
            grid_dim: (out_dim as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { f.launch(cfg, (weights, x, y, out_dim as i32, in_dim as i32)) }?;
        Ok(())
    }

    pub fn rms_norm(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "rms_norm").unwrap();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { f.launch(cfg, (x, weight, out, n as i32, eps)) }?;
        Ok(())
    }

    pub fn swiglu(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "swiglu").unwrap();
        let blocks = (n as u32 + 255) / 256;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { f.launch(cfg, (gate, up, out, n as i32)) }?;
        Ok(())
    }

    pub fn gemm_q4_k_batched(
        &self,
        weights: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
        batch_size: usize,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "gemm_q4_k_batched").unwrap();
        let cfg = LaunchConfig {
            grid_dim: (out_dim as u32, batch_size as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            f.launch(
                cfg,
                (weights, x, y, out_dim as i32, in_dim as i32, batch_size as i32),
            )
        }?;
        Ok(())
    }

    pub fn gemm_q6_k_batched(
        &self,
        weights: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out_dim: usize,
        in_dim: usize,
        batch_size: usize,
    ) -> Result<()> {
        let f = self.dev.get_func("llama_kernels", "gemm_q6_k_batched").unwrap();
        let cfg = LaunchConfig {
            grid_dim: (out_dim as u32, batch_size as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            f.launch(
                cfg,
                (weights, x, y, out_dim as i32, in_dim as i32, batch_size as i32),
            )
        }?;
        Ok(())
    }
}
