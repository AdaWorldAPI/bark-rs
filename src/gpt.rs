//! The transformer that all three stages share.

use ndarray::backend::axpy_f32;
use ndarray::hpc::models::layers::{layer_norm, matmul_vec};
use ndarray::simd::UnaryFn;
use ndarray::{s, ArrayView1, ArrayViewMut1};

use crate::checkpoint::Tensors;
use crate::linear::{Linear, Precision};
use crate::math::{product, rows, rows_mut, softmax};
use crate::Error;

/// Numbers per attention head, in the small and in the large models.
const HEAD: usize = 64;

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn new(t: &mut Tensors, name: &str, width: usize) -> Result<Self, Error> {
        Ok(Norm {
            weight: t.exact(&format!("{name}.weight"), &[width])?,
            bias: t
                .exact(&format!("{name}.bias"), &[width])
                .unwrap_or_else(|_| vec![0.0; width]),
        })
    }

    fn run(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.weight.len()) {
            layer_norm(row, &self.weight, &self.bias);
        }
    }
}

struct Block {
    before_attention: Norm,
    before_mlp: Norm,
    qkv: Linear,
    mix: Linear,
    widen: Linear,
    narrow: Linear,
}

/// One stage's network without its embeddings.
pub(crate) struct Gpt {
    blocks: Vec<Block>,
    last: Norm,
    positions: Vec<f32>,
    pub width: usize,
}

/// What a running sequence keeps, and the working memory. Allocated once.
pub(crate) struct State {
    keys: Vec<f32>,
    values: Vec<f32>,
    capacity: usize,
    /// Steps taken so far.
    pub len: usize,
    /// The rows of the next step, and after it their outcome.
    pub x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    y: Vec<f32>,
    wide: [Vec<f32>; 2],
    scores: Vec<f32>,
    none: Vec<f32>,
}

impl Gpt {
    pub fn new(t: &mut Tensors, precision: Precision) -> Result<Self, Error> {
        let positions = t.take("transformer.wpe.weight")?;
        let width = match positions.shape[..] {
            [_, w] if w > 0 && w % HEAD == 0 => w,
            _ => return Err(Error::Tensor("transformer.wpe.weight".into())),
        };
        let mut blocks = vec![];
        loop {
            let p = format!("transformer.h.{}", blocks.len());
            if !t.0.contains_key(&format!("{p}.ln_1.weight")) {
                break;
            }
            let mut linear = |n: &str, i, o| Linear::new(t, &format!("{p}.{n}"), i, o, precision);
            blocks.push(Block {
                qkv: linear("attn.c_attn", width, 3 * width)?,
                mix: linear("attn.c_proj", width, width)?,
                widen: linear("mlp.c_fc", width, 4 * width)?,
                narrow: linear("mlp.c_proj", 4 * width, width)?,
                before_attention: Norm::new(t, &format!("{p}.ln_1"), width)?,
                before_mlp: Norm::new(t, &format!("{p}.ln_2"), width)?,
            });
        }
        if blocks.is_empty() {
            return Err(Error::Tensor("transformer.h.0.ln_1.weight".into()));
        }
        Ok(Gpt {
            blocks,
            last: Norm::new(t, "transformer.ln_f", width)?,
            positions: positions.data,
            width,
        })
    }

    /// Room for `capacity` steps, at most `steps` of them at once.
    pub fn state(&self, capacity: usize, steps: usize) -> State {
        let (w, l) = (self.width, self.blocks.len());
        let zeros = |n| vec![0f32; n];
        State {
            keys: zeros(l * capacity * w),
            values: zeros(l * capacity * w),
            capacity,
            len: 0,
            x: zeros(steps * w),
            h: zeros(steps * w),
            qkv: zeros(3 * steps * w),
            y: zeros(steps * w),
            wide: [zeros(4 * steps * w), zeros(4 * steps * w)],
            scores: zeros(steps * capacity),
            none: zeros(capacity),
        }
    }

    /// Sets row `row` of the next step to the sum of `tokens` out of `table`, at `position`.
    pub fn embed<'t>(
        &self, st: &mut State, row: usize, position: usize, tokens: impl IntoIterator<Item = (&'t [f32], usize)>,
    ) {
        let w = self.width;
        let x = &mut st.x[row * w..(row + 1) * w];
        x.copy_from_slice(&self.positions[position * w..(position + 1) * w]);
        for (table, token) in tokens {
            x.iter_mut()
                .zip(&table[token * w..(token + 1) * w])
                .for_each(|(x, e)| *x += e);
        }
    }

    /// Takes `steps` rows from `st.x` through the network. With `causal`, no row sees a
    /// later one.
    pub fn run(&self, st: &mut State, steps: usize, causal: bool) {
        let w = self.width;
        assert!(st.len + steps <= st.capacity, "the sequence is full");
        for (l, b) in self.blocks.iter().enumerate() {
            let n = steps * w;
            st.h[..n].copy_from_slice(&st.x[..n]);
            b.before_attention.run(&mut st.h[..n]);
            b.qkv.run(&st.h, &mut st.qkv, steps);
            for head in 0..w / HEAD {
                let at = (l * w / HEAD + head) * st.capacity * HEAD;
                self.attend(st, at, head * HEAD, steps, causal);
            }
            b.mix.run(&st.y, &mut st.h, steps);
            add(&mut st.x, &st.h[..n]);

            st.h[..n].copy_from_slice(&st.x[..n]);
            b.before_mlp.run(&mut st.h[..n]);
            let [wide, bent] = &mut st.wide;
            b.widen.run(&st.h, wide, steps);
            UnaryFn::Gelu.apply(ArrayView1::from(&wide[..4 * n]), ArrayViewMut1::from(&mut bent[..4 * n]));
            b.narrow.run(bent, &mut st.h, steps);
            add(&mut st.x, &st.h[..n]);
        }
        st.len += steps;
        self.last.run(&mut st.x[..steps * w]);
    }

    /// One head: `at` is where its keys and values start, `column` where it reads and
    /// writes within a row.
    fn attend(&self, st: &mut State, at: usize, column: usize, steps: usize, causal: bool) {
        let w = self.width;
        let (past, all) = (st.len, st.len + steps);
        for (r, qkv) in st.qkv[..steps * 3 * w].chunks_exact(3 * w).enumerate() {
            let to = at + (past + r) * HEAD;
            st.keys[to..to + HEAD].copy_from_slice(&qkv[w + column..][..HEAD]);
            st.values[to..to + HEAD].copy_from_slice(&qkv[2 * w + column..][..HEAD]);
        }
        let (keys, values) = (&st.keys[at..at + all * HEAD], &st.values[at..at + all * HEAD]);
        let scores = &mut st.scores[..steps * all];
        let window = s![.., column..column + HEAD];
        if steps == 1 {
            matmul_vec(&st.qkv[column..column + HEAD], keys, &st.none[..all], scores, HEAD, all);
        } else {
            let q = rows(&st.qkv[..steps * 3 * w], 3 * w);
            product(q.slice(window), rows(keys, HEAD).t(), rows_mut(scores, all));
        }
        for (r, row) in scores.chunks_exact_mut(all).enumerate() {
            let (seen, hidden) = row.split_at_mut(if causal { past + r + 1 } else { all });
            seen.iter_mut().for_each(|v| *v /= (HEAD as f32).sqrt());
            softmax(seen);
            hidden.fill(0.0);
        }
        if steps == 1 {
            let y = &mut st.y[column..column + HEAD];
            y.fill(0.0);
            for (&p, v) in scores.iter().zip(values.chunks_exact(HEAD)) {
                axpy_f32(p, v, y);
            }
        } else {
            let mut y = rows_mut(&mut st.y[..steps * w], w);
            product(rows(scores, all), rows(values, HEAD), y.slice_mut(window));
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// `scores = table · row`: how well each token follows.
pub(crate) fn score(row: &[f32], table: &[f32], scores: &mut Vec<f32>) {
    let n = table.len() / row.len();
    scores.clear();
    scores.resize(n, 0.0);
    let none = vec![0.0; n];
    matmul_vec(row, table, &none, scores, row.len(), n);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Tensor;
    use crate::tests::{close, noise};

    const WIDTH: usize = 128;
    const WORDS: usize = 11;

    /// Two layers with drawn weights, and the table of its words.
    fn tiny(precision: Precision) -> (Gpt, Vec<f32>) {
        let mut t = Tensors::default();
        let mut seed = 60;
        let mut put = |n: String, shape: &[usize], size: f32| {
            let mut data = noise(seed, shape.iter().product());
            data.iter_mut().for_each(|v| *v *= size);
            seed += 1;
            t.0.insert(
                n,
                Tensor {
                    shape: shape.to_vec(),
                    data,
                },
            );
        };
        let w = WIDTH;
        put("transformer.wpe.weight".into(), &[16, w], 1.0);
        for l in 0..2 {
            let p = format!("transformer.h.{l}");
            put(format!("{p}.ln_1.weight"), &[w], 1.0);
            put(format!("{p}.attn.c_attn.weight"), &[3 * w, w], 0.2);
            put(format!("{p}.attn.c_proj.weight"), &[w, w], 0.2);
            put(format!("{p}.ln_2.weight"), &[w], 1.0);
            put(format!("{p}.mlp.c_fc.weight"), &[4 * w, w], 0.2);
            put(format!("{p}.mlp.c_proj.weight"), &[w, 4 * w], 0.2);
        }
        put("transformer.ln_f.weight".into(), &[w], 1.0);
        let words = noise(99, WORDS * w);
        (Gpt::new(&mut t, precision).unwrap(), words)
    }

    fn run(precision: Precision, causal: bool, cuts: &[usize]) -> Vec<f32> {
        let (g, words) = tiny(precision);
        let mut st = g.state(16, 16);
        let mut last = vec![];
        for &steps in cuts {
            for r in 0..steps {
                let at = st.len + r;
                g.embed(&mut st, r, at, [(&words[..], at * 7 % WORDS)]);
            }
            g.run(&mut st, steps, causal);
            last = st.x[(steps - 1) * WIDTH..steps * WIDTH].to_vec();
        }
        let mut out = vec![];
        score(&last, &words, &mut out);
        out
    }

    #[test]
    fn scores_equal_pytorchs() {
        // expected values: Bark's own model.py and model_fine.py, see tests/fixtures/make.py
        let causal = include!("../tests/fixtures/causal.in");
        close(&run(Precision::F32, true, &[16]), &causal);
        // in pieces, with what is kept from step to step
        close(&run(Precision::F32, true, &[9, 1, 1, 4, 1]), &causal);
        let open = include!("../tests/fixtures/open.in");
        close(&run(Precision::F32, false, &[16]), &open);
        assert_ne!(causal, open);
    }

    #[test]
    fn eight_bits_stay_near() {
        let exact = run(Precision::F32, true, &[16]);
        let size = exact.iter().fold(0f32, |m, v| m.max(v.abs()));
        for p in [Precision::Int8, Precision::Codec9] {
            for cuts in [&[16][..], &[10, 1, 1, 1, 1, 1, 1]] {
                for (a, b) in run(p, true, cuts).iter().zip(&exact) {
                    assert!((a - b).abs() < 0.1 * size, "{p:?} {cuts:?}: {a} for {b}");
                }
            }
        }
    }
}
