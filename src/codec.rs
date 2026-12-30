//! EnCodec's decoder: eight streams of codes to a 24 kHz waveform.

use lance_graph_onnx::recurrent::lstm_f32;
use ndarray::linalg::general_mat_mul;
use ndarray::simd::UnaryFn;
use ndarray::{s, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut1};

use crate::checkpoint::{Tensor, Tensors};
use crate::math::{rows, rows_mut};
use crate::Error;

/// Upsampling of the four stages; their product is the samples per code.
const STRIDES: [usize; 4] = [8, 5, 4, 2];
pub(crate) const SAMPLES_PER_CODE: usize = 320;
const CODES: usize = 1024;
const DIM: usize = 128;
/// Channels before the first stage; every stage halves them.
const WIDEST: usize = 512;

/// Channels by time.
#[derive(Clone)]
struct Signal {
    channels: usize,
    data: Vec<f32>,
}

impl Signal {
    fn time(&self) -> usize {
        self.data.len() / self.channels
    }

    fn view(&self) -> ArrayView2<'_, f32> {
        rows(&self.data, self.time())
    }

    fn elu(&mut self) {
        let x = self.data.clone();
        UnaryFn::Elu { alpha: 1.0 }.apply(ArrayView1::from(&x[..]), ArrayViewMut1::from(&mut self.data[..]));
    }
}

/// A convolution; `weight` is `[outputs, inputs, kernel]`, transposed ones
/// `[inputs, outputs, kernel]`.
struct Conv {
    weight: Tensor,
    bias: Vec<f32>,
}

impl Conv {
    /// PyTorch stores the weight as a direction and a length per first index.
    fn new(t: &mut Tensors, name: &str, shape: [usize; 3], outputs: usize) -> Result<Self, Error> {
        let mut data = t.exact(&format!("{name}.weight_v"), &shape)?;
        let g = t.exact(&format!("{name}.weight_g"), &[shape[0], 1, 1])?;
        let bias = t.exact(&format!("{name}.bias"), &[outputs])?;
        for (v, g) in data.chunks_exact_mut(shape[1] * shape[2]).zip(g) {
            let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x *= g / length);
        }
        let shape = shape.to_vec();
        Ok(Conv {
            weight: Tensor { shape, data },
            bias,
        })
    }

    fn view(&self) -> ArrayView3<'_, f32> {
        let s = &self.weight.shape;
        ArrayView3::from_shape((s[0], s[1], s[2]), &self.weight.data).expect("three axes")
    }

    fn start(&self, time: usize) -> Vec<f32> {
        self.bias
            .iter()
            .flat_map(|&b| std::iter::repeat_n(b, time))
            .collect()
    }

    /// Looks only back; the missing past is the start of the signal, mirrored.
    fn run(&self, x: &Signal) -> Signal {
        let (w, t) = (self.view(), x.time());
        let (outputs, inputs, kernel) = w.dim();
        let pad = kernel - 1;
        let mut padded = Vec::with_capacity(inputs * (t + pad));
        for row in x.data.chunks_exact(t) {
            // A signal shorter than the padding counts as followed by silence.
            padded.extend((1..=pad).rev().map(|i| row.get(i).unwrap_or(&0.0)));
            padded.extend_from_slice(row);
        }
        let padded = rows(&padded, t + pad);
        let mut data = self.start(t);
        for k in 0..kernel {
            let past = padded.slice(s![.., k..k + t]);
            general_mat_mul(1.0, &w.slice(s![.., .., k]), &past, 1.0, &mut rows_mut(&mut data, t));
        }
        Signal {
            channels: outputs,
            data,
        }
    }

    /// Transposed: `stride` samples per input, the tail beyond them dropped.
    fn widen(&self, x: &Signal, stride: usize) -> Signal {
        let (w, t) = (self.view(), x.time());
        let (_, outputs, kernel) = w.dim();
        let full = (t - 1) * stride + kernel;
        let mut data = self.start(full);
        for k in 0..kernel {
            let mut out = rows_mut(&mut data, full);
            let mut out = out.slice_mut(s![.., k..k + (t - 1) * stride + 1; stride]);
            general_mat_mul(1.0, &w.slice(s![.., .., k]).t(), &x.view(), 1.0, &mut out);
        }
        let kept = data
            .chunks_exact(full)
            .flat_map(|r| &r[..t * stride])
            .copied()
            .collect();
        Signal {
            channels: outputs,
            data: kept,
        }
    }
}

/// Two layers over time, plus the input itself.
struct Lstm {
    layers: Vec<[Vec<f32>; 3]>,
}

impl Lstm {
    fn new(t: &mut Tensors, name: &str, n: usize) -> Result<Self, Error> {
        // PyTorch orders the gates i f c o, ONNX i o f c.
        let mut gates = |part: String| {
            let shape = if part.starts_with("bias") {
                vec![4 * n]
            } else {
                vec![4 * n, n]
            };
            let v = t.exact(&format!("{name}.{part}"), &shape)?;
            let q = v.len() / 4;
            Ok::<_, Error>([0, 3, 1, 2].map(|g| &v[g * q..(g + 1) * q]).concat())
        };
        let layers = (0..2)
            .map(|l| {
                let mut bias = gates(format!("bias_ih_l{l}"))?;
                bias.extend(gates(format!("bias_hh_l{l}"))?);
                Ok([gates(format!("weight_ih_l{l}"))?, gates(format!("weight_hh_l{l}"))?, bias])
            })
            .collect::<Result<_, Error>>()?;
        Ok(Lstm { layers })
    }

    fn run(&self, x: &mut Signal) {
        let (n, t) = (x.channels, x.time());
        let mut seq: Vec<f32> = x.view().t().iter().copied().collect();
        for [w, r, b] in &self.layers {
            let shape = [1, 4 * n, n];
            let out =
                lstm_f32(&seq, &[t, 1, n], w, &shape, r, &shape, Some(b), None, None, None, Some(n), "forward", None)
                    .expect("the shapes were checked on loading");
            seq = out.into_iter().next().expect("the sequence").0;
        }
        for (i, row) in seq.chunks_exact(n).enumerate() {
            for (c, v) in row.iter().enumerate() {
                x.data[c * t + i] += v;
            }
        }
    }
}

struct Stage {
    widen: Conv,
    shortcut: Conv,
    block: [Conv; 2],
}

pub(crate) struct Codec {
    books: Vec<Vec<f32>>,
    first: Conv,
    lstm: Lstm,
    stages: Vec<Stage>,
    last: Conv,
}

impl Codec {
    /// The names in the checkpoint that [`Codec::new`] needs.
    pub fn wants(name: &str) -> bool {
        name.starts_with("decoder.") || (name.starts_with("quantizer.") && name.ends_with("_codebook.embed"))
    }

    pub fn new(t: &mut Tensors) -> Result<Self, Error> {
        let books = (0..8)
            .map(|q| t.exact(&format!("quantizer.vq.layers.{q}._codebook.embed"), &[CODES, DIM]))
            .collect::<Result<_, _>>()?;
        let mut conv = |name: &str, [o, i, k]: [usize; 3]| Conv::new(t, &format!("decoder.model.{name}"), [o, i, k], o);
        let first = conv("0.conv.conv", [WIDEST, DIM, 7])?;
        let last = conv("15.conv.conv", [1, WIDEST >> STRIDES.len(), 7])?;
        let stages = STRIDES
            .iter()
            .enumerate()
            .map(|(i, stride)| {
                let (at, o) = (3 + 3 * i, WIDEST >> (i + 1));
                let widen = format!("decoder.model.{at}.convtr.convtr");
                let next = at + 1;
                let mut conv = |name: &str, [o, i, k]: [usize; 3]| {
                    Conv::new(t, &format!("decoder.model.{next}.{name}.conv.conv"), [o, i, k], o)
                };
                Ok(Stage {
                    shortcut: conv("shortcut", [o, o, 1])?,
                    block: [conv("block.1", [o / 2, o, 3])?, conv("block.3", [o, o / 2, 1])?],
                    widen: Conv::new(t, &widen, [2 * o, o, 2 * stride], o)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Codec {
            books,
            first,
            lstm: Lstm::new(t, "decoder.model.1.lstm", WIDEST)?,
            stages,
            last,
        })
    }

    /// `codes` holds the eight codes of each moment in turn.
    pub fn decode(&self, codes: &[[u16; 8]]) -> Vec<f32> {
        if codes.is_empty() {
            return vec![];
        }
        let t = codes.len();
        let mut x = Signal {
            channels: DIM,
            data: vec![0.0; DIM * t],
        };
        for (i, moment) in codes.iter().enumerate() {
            for (book, &code) in self.books.iter().zip(moment) {
                for (c, v) in book[usize::from(code) * DIM..][..DIM].iter().enumerate() {
                    x.data[c * t + i] += v;
                }
            }
        }
        x = self.first.run(&x);
        self.lstm.run(&mut x);
        for (stage, stride) in self.stages.iter().zip(STRIDES) {
            x.elu();
            x = stage.widen.widen(&x, stride);
            let short = stage.shortcut.run(&x);
            for conv in &stage.block {
                x.elu();
                x = conv.run(&x);
            }
            x.data
                .iter_mut()
                .zip(&short.data)
                .for_each(|(x, s)| *x += s);
        }
        x.elu();
        self.last.run(&x).data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{close, noise};

    fn conv(shape: [usize; 3], outputs: usize, seed: u32) -> Conv {
        let mut t = Tensors::default();
        let mut put = |n: &str, shape: &[usize], seed| {
            let data = noise(seed, shape.iter().product());
            t.0.insert(
                n.into(),
                Tensor {
                    shape: shape.to_vec(),
                    data,
                },
            );
        };
        put("c.weight_v", &shape, seed);
        put("c.weight_g", &[shape[0], 1, 1], seed + 1);
        put("c.bias", &[outputs], seed + 2);
        Conv::new(&mut t, "c", shape, outputs).unwrap()
    }

    // expected values: PyTorch, see tests/fixtures/make.py

    #[test]
    fn convolutions_sound_like_encodec() {
        let x = Signal {
            channels: 2,
            data: noise(20, 18),
        };
        close(&conv([3, 2, 7], 3, 21).run(&x).data, &include!("../tests/fixtures/conv.in"));
        close(&conv([2, 3, 8], 3, 24).widen(&x, 4).data, &include!("../tests/fixtures/widen.in"));
        let short = Signal {
            channels: 2,
            data: noise(20, 4),
        };
        close(&conv([3, 2, 7], 3, 21).run(&short).data, &include!("../tests/fixtures/conv_short.in"));
    }

    #[test]
    fn the_lstm_adds_what_pytorch_adds() {
        let mut t = Tensors::default();
        for (l, seed) in [(0, 40), (1, 44)] {
            for (k, (n, shape)) in
                [("weight_ih", vec![12, 3]), ("weight_hh", vec![12, 3]), ("bias_ih", vec![12]), ("bias_hh", vec![12])]
                    .into_iter()
                    .enumerate()
            {
                let data = noise(seed + k as u32, shape.iter().product());
                t.0.insert(format!("m.{n}_l{l}"), Tensor { shape, data });
            }
        }
        let mut x = Signal {
            channels: 3,
            data: noise(48, 15),
        };
        Lstm::new(&mut t, "m", 3).unwrap().run(&mut x);
        close(&x.data, &include!("../tests/fixtures/lstm.in"));
    }
}
