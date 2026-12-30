//! Shared by the unit tests.

/// Numbers within ±1, the same as `noise` in `tests/fixtures/make.py`.
pub(crate) fn noise(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 16) as f32 / 32_768.0 - 1.0
        })
        .collect()
}

pub(crate) fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-5 * size, "at {i}: {g} instead of {w}");
    }
}
