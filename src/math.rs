//! What ndarray does not offer in this form yet.

use ndarray::simd::{simd_exp_f32, F32x16};
use ndarray::{ArrayView2, ArrayViewMut2};

/// Softmax, sixteen exponentials at a time.
pub(crate) fn softmax(x: &mut [f32]) {
    let top = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let (mut sum, t) = (F32x16::splat(0.0), F32x16::splat(top));
    let mut chunks = x.chunks_exact_mut(16);
    for c in &mut chunks {
        let e = simd_exp_f32(F32x16::from_slice(c) - t);
        sum += e;
        e.copy_to_slice(c);
    }
    let mut sum = sum.reduce_sum();
    for v in chunks.into_remainder() {
        *v = (*v - top).exp();
        sum += *v;
    }
    let k = 1.0 / sum;
    x.iter_mut().for_each(|v| *v *= k);
}

/// `out = a b`. ndarray's fast product exists on x86-64 only.
pub(crate) fn product(a: ArrayView2<f32>, b: ArrayView2<f32>, mut out: ArrayViewMut2<f32>) {
    #[cfg(target_arch = "x86_64")]
    if ndarray::hpc::amx_matmul::matmul_f32(a, b, out.view_mut()).is_ok() {
        return;
    }
    ndarray::linalg::general_mat_mul(1.0, &a, &b, 0.0, &mut out);
}

/// Borrows a slice as a matrix with this many columns.
pub(crate) fn rows(x: &[f32], columns: usize) -> ArrayView2<'_, f32> {
    ArrayView2::from_shape((x.len() / columns, columns), x).expect("whole rows")
}

pub(crate) fn rows_mut(x: &mut [f32], columns: usize) -> ArrayViewMut2<'_, f32> {
    ArrayViewMut2::from_shape((x.len() / columns, columns), x).expect("whole rows")
}
