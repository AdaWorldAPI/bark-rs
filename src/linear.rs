//! Matrix times activations, in the three precisions.

use ndarray::hpc::codec8::TiesEven;
use ndarray::hpc::codec9::Codec9Runtime;
use ndarray::hpc::models::layers::matmul_vec;
use ndarray::hpc::quantized::{quantize_f32_to_u8, quantize_per_channel_i8};
#[cfg(target_arch = "x86_64")]
use ndarray::simd::{int8_gemm_packed_strided, PackedI8B};
use ndarray::simd::{I32x16, I8x64, U8x64};

use crate::checkpoint::Tensors;
use crate::math::{product, rows, rows_mut};
use crate::Error;

/// How the large matrices are stored and multiplied.
///
/// Attention, softmax and the decoder that makes the sound are 32-bit in every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 32-bit weights and activations.
    F32,
    /// 8-bit weights, activations as unsigned bytes with a zero point. The fastest.
    Int8,
    /// 8-bit weights, activations as Codec9: 0 to 255 and a sign bit.
    Codec9,
}

/// 8-bit weights: one scale per row, rows of a multiple of 64.
struct Bytes {
    rows: Vec<i8>,
    scale: Vec<f32>,
    /// The same weights packed for products over many steps at once.
    #[cfg(target_arch = "x86_64")]
    bands: Vec<PackedI8B>,
}

enum Weights {
    F32(Vec<f32>),
    Int8 {
        bytes: Bytes,
        /// Sum of each row, for the zero point.
        sums: Vec<i32>,
    },
    Codec9(Bytes),
}

pub(crate) struct Linear {
    inputs: usize,
    outputs: usize,
    weights: Weights,
    bias: Vec<f32>,
}

impl Linear {
    /// Takes `name.weight` and, if there is one, `name.bias` out of the model.
    pub fn new(
        t: &mut Tensors, name: &str, inputs: usize, outputs: usize, precision: Precision,
    ) -> Result<Self, Error> {
        let w = t.exact(&format!("{name}.weight"), &[outputs, inputs])?;
        let bias = match t.take(&format!("{name}.bias")) {
            Ok(b) if b.data.len() == outputs => b.data,
            Ok(_) => return Err(Error::Tensor(format!("{name}.bias"))),
            Err(_) => vec![0.0; outputs],
        };
        let weights = if precision == Precision::F32 {
            Weights::F32(w)
        } else {
            if !inputs.is_multiple_of(64) || !outputs.is_multiple_of(16) {
                return Err(Error::Tensor(format!("{name}.weight")));
            }
            let (rows, p) = quantize_per_channel_i8(&w, outputs, inputs);
            let bytes = Bytes {
                scale: p.scales,
                #[cfg(target_arch = "x86_64")]
                bands: bands(&rows, inputs),
                rows,
            };
            if precision == Precision::Codec9 {
                Weights::Codec9(bytes)
            } else {
                let sums = bytes
                    .rows
                    .chunks_exact(inputs)
                    .map(|r| r.iter().map(|&w| i32::from(w)).sum())
                    .collect();
                Weights::Int8 { bytes, sums }
            }
        };
        Ok(Linear {
            inputs,
            outputs,
            weights,
            bias,
        })
    }

    /// `y = x W' + b` for `steps` rows.
    pub fn run(&self, x: &[f32], y: &mut [f32], steps: usize) {
        let (i, o) = (self.inputs, self.outputs);
        let (x, y) = (&x[..steps * i], &mut y[..steps * o]);
        match &self.weights {
            Weights::F32(w) if steps == 1 => return matmul_vec(x, w, &self.bias, y, i, o),
            Weights::F32(w) => product(rows(x, i), rows(w, i).t(), rows_mut(y, o)),
            Weights::Int8 { bytes, sums } => int8(bytes, sums, x, y, i, o),
            Weights::Codec9(bytes) => codec9(bytes, x, y, i, o),
        }
        for row in y.chunks_exact_mut(o) {
            row.iter_mut().zip(&self.bias).for_each(|(y, b)| *y += b);
        }
    }
}

/// From this many steps on, whole tiles are multiplied at once.
#[cfg(target_arch = "x86_64")]
const TILE: usize = 16;

#[cfg(target_arch = "x86_64")]
fn bands(rows: &[i8], inputs: usize) -> Vec<PackedI8B> {
    rows.chunks_exact(16 * inputs)
        .map(|band| {
            let mut turned = vec![0; 16 * inputs];
            for (o, row) in band.chunks_exact(inputs).enumerate() {
                for (i, &w) in row.iter().enumerate() {
                    turned[i * 16 + o] = w;
                }
            }
            PackedI8B::pack(&turned, inputs)
        })
        .collect()
}

fn int8(w: &Bytes, sums: &[i32], x: &[f32], y: &mut [f32], i: usize, o: usize) {
    let steps = x.len() / i;
    #[cfg(target_arch = "x86_64")]
    if steps >= TILE {
        let tiled = steps.next_multiple_of(TILE);
        let mut bytes = vec![0; tiled * i];
        let mut params = Vec::with_capacity(steps);
        for (x, b) in x.chunks_exact(i).zip(bytes.chunks_exact_mut(i)) {
            let (q, p) = quantize_f32_to_u8(x);
            b.copy_from_slice(&q);
            params.push(p);
        }
        let mut sum = vec![0; tiled * o];
        int8_gemm_packed_strided(&bytes, i, &w.bands, &mut sum, tiled);
        for ((y, sum), p) in y.chunks_exact_mut(o).zip(sum.chunks_exact(o)).zip(&params) {
            for (k, y) in y.iter_mut().enumerate() {
                *y = (sum[k] - p.zero_point * sums[k]) as f32 * p.scale * w.scale[k];
            }
        }
        return;
    }
    debug_assert_eq!(y.len(), steps * o);
    for (x, y) in x.chunks_exact(i).zip(y.chunks_exact_mut(o)) {
        let (bytes, p) = quantize_f32_to_u8(x);
        for (k, (y, row)) in y.iter_mut().zip(w.rows.chunks_exact(i)).enumerate() {
            let mut sum = I32x16::splat(0);
            for (b, w) in bytes.chunks_exact(64).zip(row.chunks_exact(64)) {
                sum = sum.dot4_u8_i8_add(U8x64::from_slice(b), I8x64::from_slice(w));
            }
            *y = (sum.reduce_sum() - p.zero_point * sums[k]) as f32 * p.scale * w.scale[k];
        }
    }
}

/// Writes one step as magnitudes and signs; returns the scale.
fn encode(x: &[f32], magnitude: &mut [u8], positive: &mut [u64]) -> f32 {
    let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) / 255.0;
    Codec9Runtime::<TiesEven>::new(scale)
        .expect("the scale is positive and finite")
        .encode_touched_batch(x, magnitude, positive)
        .expect("the buffers fit");
    scale
}

/// The positive part times the weights, minus the negative part times the weights.
fn codec9(w: &Bytes, x: &[f32], y: &mut [f32], i: usize, o: usize) {
    let (mut mag, mut pos) = (vec![0u8; i], vec![0u64; i / 64]);
    #[cfg(target_arch = "x86_64")]
    if x.len() / i >= TILE {
        let tiled = (x.len() / i).next_multiple_of(TILE);
        let (mut up, mut down) = (vec![0u8; tiled * i], vec![0u8; tiled * i]);
        let mut scales = Vec::with_capacity(tiled);
        for ((x, up), down) in x
            .chunks_exact(i)
            .zip(up.chunks_exact_mut(i))
            .zip(down.chunks_exact_mut(i))
        {
            scales.push(encode(x, &mut mag, &mut pos));
            let halves = up.chunks_exact_mut(64).zip(down.chunks_exact_mut(64));
            for ((&p, m), (up, down)) in pos.iter().zip(mag.chunks_exact(64)).zip(halves) {
                let (m, none) = (U8x64::from_slice(m), U8x64::splat(0));
                U8x64::mask_blend(p, none, m).copy_to_slice(up);
                U8x64::mask_blend(p, m, none).copy_to_slice(down);
            }
        }
        let (mut plus, mut minus) = (vec![0i32; tiled * o], vec![0i32; tiled * o]);
        int8_gemm_packed_strided(&up, i, &w.bands, &mut plus, tiled);
        int8_gemm_packed_strided(&down, i, &w.bands, &mut minus, tiled);
        let sums = plus.chunks_exact(o).zip(minus.chunks_exact(o));
        for ((y, (plus, minus)), s) in y.chunks_exact_mut(o).zip(sums).zip(&scales) {
            for (k, y) in y.iter_mut().enumerate() {
                *y = (plus[k] - minus[k]) as f32 * s * w.scale[k];
            }
        }
        return;
    }
    for (x, y) in x.chunks_exact(i).zip(y.chunks_exact_mut(o)) {
        let s = encode(x, &mut mag, &mut pos);
        // Four rows at a time keep the multiplier busy while each row's sum is pending.
        for (f, y) in y.chunks_mut(4).enumerate() {
            let mut sums = [(I32x16::splat(0), I32x16::splat(0)); 4];
            for (b, (m, &p)) in mag.chunks_exact(64).zip(&pos).enumerate() {
                let m = U8x64::from_slice(m);
                for (r, (plus, minus)) in sums[..y.len()].iter_mut().enumerate() {
                    let row = I8x64::from_slice(&w.rows[(f * 4 + r) * i + b * 64..][..64]);
                    *plus = plus.dot4_u8_i8_add_masked(m, p, row);
                    *minus = minus.dot4_u8_i8_add_masked(m, !p, row);
                }
            }
            for (r, (y, (plus, minus))) in y.iter_mut().zip(sums).enumerate() {
                *y = (plus - minus).reduce_sum() as f32 * s * w.scale[f * 4 + r];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Tensor;
    use crate::tests::noise;

    #[test]
    fn precisions_agree_for_one_and_for_many_steps() {
        let (i, o) = (128, 48);
        let model = |p| {
            let mut t = Tensors::default();
            let data = noise(1, i * o);
            t.0.insert(
                "l.weight".into(),
                Tensor {
                    shape: vec![o, i],
                    data,
                },
            );
            let data = noise(2, o);
            t.0.insert("l.bias".into(), Tensor { shape: vec![o], data });
            Linear::new(&mut t, "l", i, o, p).unwrap()
        };
        let x = noise(3, 20 * i);
        let mut exact = vec![0.0; 20 * o];
        model(Precision::F32).run(&x, &mut exact, 20);
        // the definition, for one element
        let by_hand: f32 = noise(1, i * o)[5 * i..6 * i]
            .iter()
            .zip(&x[7 * i..])
            .map(|(a, b)| a * b)
            .sum();
        assert!((exact[7 * o + 5] - by_hand - noise(2, o)[5]).abs() < 1e-4);
        for p in [Precision::F32, Precision::Int8, Precision::Codec9] {
            let m = model(p);
            let (mut many, mut one) = (vec![0.0; 20 * o], vec![0.0; 20 * o]);
            m.run(&x, &mut many, 20);
            for (x, y) in x.chunks_exact(i).zip(one.chunks_exact_mut(o)) {
                m.run(x, y, 1);
            }
            let off = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            };
            assert!(off(&many, &one) < 1e-4, "{p:?}: many steps differ from one");
            let limit = if p == Precision::F32 { 1e-4 } else { 0.1 };
            let off = off(&many, &exact);
            assert!(off < limit, "{p:?}: off by {off}");
            assert!(p == Precision::F32 || off > 1e-4, "{p:?} is not rounded at all");
        }
    }
}
