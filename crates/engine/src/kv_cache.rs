/// Single-slot Q8_0 quantized KV Cache with Prefix Caching for Claude Code.
pub struct Q8KvCache {
    pub num_attn_layers: usize,
    pub max_seq_len: usize,
    pub kv_dim: usize,
    /// Quantized K/V per attention layer: [layer][pos * kv_dim]
    pub k_q8: Vec<Vec<i8>>,
    pub k_scale: Vec<Vec<f32>>,
    pub v_q8: Vec<Vec<i8>>,
    pub v_scale: Vec<Vec<f32>>,
    /// Cached token prefix for instant prefix-cache hits across Claude Code turns
    pub cached_tokens: Vec<u32>,
}

impl Q8KvCache {
    pub fn new(num_attn_layers: usize, max_seq_len: usize, kv_dim: usize) -> Self {
        let total = max_seq_len * kv_dim;
        let blocks = total / 32;
        Self {
            num_attn_layers,
            max_seq_len,
            kv_dim,
            k_q8: vec![vec![0i8; total]; num_attn_layers],
            k_scale: vec![vec![0.0f32; blocks]; num_attn_layers],
            v_q8: vec![vec![0i8; total]; num_attn_layers],
            v_scale: vec![vec![0.0f32; blocks]; num_attn_layers],
            cached_tokens: Vec::new(),
        }
    }

    /// Returns number of prefix tokens that match the existing KV cache.
    pub fn prefix_match_len(&self, tokens: &[u32]) -> usize {
        self.cached_tokens
            .iter()
            .zip(tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }

    pub fn quantize_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        if pos >= self.max_seq_len {
            return;
        }
        let base = pos * self.kv_dim;
        let blk_base = base / 32;
        for b in 0..(self.kv_dim / 32) {
            let k_slice = &k[b * 32..(b + 1) * 32];
            let v_slice = &v[b * 32..(b + 1) * 32];
            let k_max = k_slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let v_max = v_slice.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let ks = if k_max > 0.0 { k_max / 127.0 } else { 1.0 };
            let vs = if v_max > 0.0 { v_max / 127.0 } else { 1.0 };
            self.k_scale[layer][blk_base + b] = ks;
            self.v_scale[layer][blk_base + b] = vs;
            for i in 0..32 {
                self.k_q8[layer][base + b * 32 + i] = (k_slice[i] / ks).round().clamp(-127.0, 127.0) as i8;
                self.v_q8[layer][base + b * 32 + i] = (v_slice[i] / vs).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let q8_bytes = self.num_attn_layers * self.max_seq_len * self.kv_dim * 2;
        let scale_bytes = self.num_attn_layers * (self.max_seq_len * self.kv_dim / 32) * 8;
        q8_bytes + scale_bytes
    }
}
