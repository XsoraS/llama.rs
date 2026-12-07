use half::f16;
use rayon::prelude::*;

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_q4_k_row(row_bytes: &[u8], out: &mut [f32]) {
    let num_blocks = out.len() / 256;
    for b in 0..num_blocks {
        let blk = &row_bytes[b * 144..(b + 1) * 144];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let ob = &mut out[b * 256..(b + 1) * 256];

        let mut is = 0;
        let mut q_off = 0;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            for l in 0..32 {
                let qv = qs[q_off + l];
                ob[j + l] = d1 * ((qv & 0xF) as f32) - min1;
                ob[j + 32 + l] = d2 * ((qv >> 4) as f32) - min2;
            }
            q_off += 32;
            is += 2;
        }
    }
}

pub fn gemv_q4_k_cpu(weights: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let num_blocks = in_dim / 256;
    let row_bytes = num_blocks * 144;
    (0..out_dim)
        .into_par_iter()
        .map(|row| {
            let r = &weights[row * row_bytes..(row + 1) * row_bytes];
            let mut sum = 0.0f32;
            for b in 0..num_blocks {
                let blk = &r[b * 144..(b + 1) * 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let xb = &x[b * 256..(b + 1) * 256];

                let mut is = 0;
                let mut q_off = 0;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    for l in 0..32 {
                        let qv = qs[q_off + l];
                        let w1 = d1 * ((qv & 0xF) as f32) - min1;
                        let w2 = d2 * ((qv >> 4) as f32) - min2;
                        sum += w1 * xb[j + l] + w2 * xb[j + 32 + l];
                    }
                    q_off += 32;
                    is += 2;
                }
            }
            sum
        })
        .collect()
}

pub fn gemv_q6_k_cpu(weights: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let num_blocks = in_dim / 256;
    let row_bytes = num_blocks * 210;
    (0..out_dim)
        .into_par_iter()
        .map(|row| {
            let r = &weights[row * row_bytes..(row + 1) * row_bytes];
            let mut sum = 0.0f32;
            for b in 0..num_blocks {
                let blk = &r[b * 210..(b + 1) * 210];
                let mut ql = &blk[0..128];
                let mut qh = &blk[128..192];
                let mut sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                let xb = &x[b * 256..(b + 1) * 256];

                for n in (0..256).step_by(128) {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;

                        sum += (d * (sc[is] as i8 as f32) * (q1 as f32)) * xb[n + l];
                        sum += (d * (sc[is + 2] as i8 as f32) * (q2 as f32)) * xb[n + l + 32];
                        sum += (d * (sc[is + 4] as i8 as f32) * (q3 as f32)) * xb[n + l + 64];
                        sum += (d * (sc[is + 6] as i8 as f32) * (q4 as f32)) * xb[n + l + 96];
                    }
                    ql = &ql[64..];
                    qh = &qh[32..];
                    sc = &sc[8..];
                }
            }
            sum
        })
        .collect()
}

pub fn rms_norm_cpu(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv_rms = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(v, w)| v * inv_rms * w)
        .collect()
}

pub fn swiglu_cpu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0f32 + (-g).exp())) * u)
        .collect()
}
