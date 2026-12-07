// Header-free NVRTC-compatible CUDA kernels for llama.rs (Q4_K, Q6_K, RMSNorm, SwiGLU)

__device__ __forceinline__ float half_bits_to_float(unsigned short h) {
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return __uint_as_float(f);
}

__device__ __forceinline__ unsigned short read_u16_le(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char& d, unsigned char& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

extern "C" __global__ void gemv_q4_k(
    const unsigned char* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_dim,
    int in_dim
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;

    int tid = threadIdx.x;
    int num_blocks = in_dim / 256;
    const unsigned char* row_ptr = weights + (size_t)row * (size_t)num_blocks * 144;

    float sum = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const unsigned char* blk = row_ptr + (size_t)b * 144;
        float d = half_bits_to_float(read_u16_le(blk + 0));
        float dmin = half_bits_to_float(read_u16_le(blk + 2));
        const unsigned char* scales = blk + 4;
        const unsigned char* q = blk + 16;
        const float* xb = x + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;

            for (int l = 0; l < 32; ++l) {
                unsigned char qv = q[l];
                float w1 = d1 * (float)(qv & 0xF) - min1;
                float w2 = d2 * (float)(qv >> 4) - min2;
                sum += w1 * xb[j + l] + w2 * xb[j + 32 + l];
            }
            q += 32;
            is += 2;
        }
    }

    __shared__ float shared[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) shared[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (tid < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (tid == 0) y[row] = sum;
    }
}

extern "C" __global__ void gemv_q6_k(
    const unsigned char* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_dim,
    int in_dim
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;

    int tid = threadIdx.x;
    int num_blocks = in_dim / 256;
    const unsigned char* row_ptr = weights + (size_t)row * (size_t)num_blocks * 210;

    float sum = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const unsigned char* blk = row_ptr + (size_t)b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        float d = half_bits_to_float(read_u16_le(blk + 208));
        const float* xb = x + b * 256;

        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                signed char q1 = (signed char)((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                signed char q2 = (signed char)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                signed char q3 = (signed char)((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                signed char q4 = (signed char)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;

                sum += (d * (float)sc[is + 0] * (float)q1) * xb[n + l + 0];
                sum += (d * (float)sc[is + 2] * (float)q2) * xb[n + l + 32];
                sum += (d * (float)sc[is + 4] * (float)q3) * xb[n + l + 64];
                sum += (d * (float)sc[is + 6] * (float)q4) * xb[n + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    __shared__ float shared[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) shared[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (tid < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (tid == 0) y[row] = sum;
    }
}

extern "C" __global__ void rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int n,
    float eps
) {
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }

    __shared__ float shared[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) shared[wid] = ss;
    __syncthreads();

    __shared__ float inv_rms;
    if (wid == 0) {
        ss = (tid < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (tid == 0) inv_rms = rsqrtf(ss / (float)n + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * scale * weight[i];
    }
}

extern "C" __global__ void swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

// Batched Q4_K GEMM for fast prompt prefill: grid=(out_dim, batch_size, 1)
extern "C" __global__ void gemm_q4_k_batched(
    const unsigned char* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int batch_size
) {
    int row = blockIdx.x;
    int tok = blockIdx.y;
    if (row >= out_dim || tok >= batch_size) return;

    int tid = threadIdx.x;
    int num_blocks = in_dim / 256;
    const unsigned char* row_ptr = weights + (size_t)row * (size_t)num_blocks * 144;
    const float* x_tok = x + (size_t)tok * (size_t)in_dim;

    float sum = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const unsigned char* blk = row_ptr + (size_t)b * 144;
        float d = half_bits_to_float(read_u16_le(blk + 0));
        float dmin = half_bits_to_float(read_u16_le(blk + 2));
        const unsigned char* scales = blk + 4;
        const unsigned char* q = blk + 16;
        const float* xb = x_tok + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;

            for (int l = 0; l < 32; ++l) {
                unsigned char qv = q[l];
                float w1 = d1 * (float)(qv & 0xF) - min1;
                float w2 = d2 * (float)(qv >> 4) - min2;
                sum += w1 * xb[j + l] + w2 * xb[j + 32 + l];
            }
            q += 32;
            is += 2;
        }
    }

    __shared__ float shared[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) shared[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (tid < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (tid == 0) y[(size_t)tok * (size_t)out_dim + row] = sum;
    }
}

// Batched Q6_K GEMM for fast prompt prefill: grid=(out_dim, batch_size, 1)
extern "C" __global__ void gemm_q6_k_batched(
    const unsigned char* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_dim,
    int in_dim,
    int batch_size
) {
    int row = blockIdx.x;
    int tok = blockIdx.y;
    if (row >= out_dim || tok >= batch_size) return;

    int tid = threadIdx.x;
    int num_blocks = in_dim / 256;
    const unsigned char* row_ptr = weights + (size_t)row * (size_t)num_blocks * 210;
    const float* x_tok = x + (size_t)tok * (size_t)in_dim;

    float sum = 0.0f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const unsigned char* blk = row_ptr + (size_t)b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        float d = half_bits_to_float(read_u16_le(blk + 208));
        const float* xb = x_tok + b * 256;

        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                signed char q1 = (signed char)((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                signed char q2 = (signed char)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                signed char q3 = (signed char)((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                signed char q4 = (signed char)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;

                sum += (d * (float)sc[is + 0] * (float)q1) * xb[n + l + 0];
                sum += (d * (float)sc[is + 2] * (float)q2) * xb[n + l + 32];
                sum += (d * (float)sc[is + 4] * (float)q3) * xb[n + l + 64];
                sum += (d * (float)sc[is + 6] * (float)q4) * xb[n + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    __shared__ float shared[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) shared[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        sum = (tid < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (tid == 0) y[(size_t)tok * (size_t)out_dim + row] = sum;
    }
}
