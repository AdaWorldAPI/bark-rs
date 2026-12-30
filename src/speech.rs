//! The three loops from text to codes.

use std::path::Path;
use std::time::Instant;

use crate::checkpoint::{self, Tensors};
use crate::codec::{Codec, SAMPLES_PER_CODE};
use crate::gpt::{score, Gpt};
use crate::linear::Precision;
use crate::tokens::{Draw, Tokenizer};
use crate::Error;

/// Samples per second.
pub const SAMPLE_RATE: u32 = 24_000;

/// Steps a network can hold.
const BLOCK: usize = 1024;
/// Text, or words, in front of what a stage writes.
const PROMPT: usize = 256;

const TEXT_OFFSET: usize = 10_048;
const TEXT_PAD: usize = 129_595;
const TEXT_START: usize = 129_599;
/// Number of word tokens; the token with this number ends the speech.
const WORDS: usize = 10_000;
const MOST_WORDS: usize = 768;

const COARSE_PAD: usize = 12_048;
const COARSE_START: usize = 12_050;
const COARSE_CODES: usize = 2;
/// Coarse codes kept in view, and written before the view moves on.
const COARSE_PAST: usize = 630;
const COARSE_HOP: usize = 60;
/// Coarse codes per word: 75 codes a second in two streams, 49.9 words a second.
const COARSE_PER_WORD: f64 = 75.0 / 49.9 * 2.0;

const CODES: usize = 1024;
const FINE_CODES: usize = 8;

/// How to speak. The defaults are Bark's.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The same seed gives the same speech. Another one gives another voice.
    pub seed: u64,
    /// Freedom in what is said and how. 0 always takes the likeliest.
    pub words: f32,
    /// Freedom in the coarse sound.
    pub coarse: f32,
    /// Freedom in the fine sound.
    pub fine: f32,
    /// Ends the speech as soon as the end is this likely.
    pub end: f32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            seed: 0,
            words: 0.7,
            coarse: 0.7,
            fine: 0.5,
            end: 0.2,
        }
    }
}

/// Computing time of each stage.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seconds {
    /// Text to words.
    pub words: f64,
    /// Words to coarse codes.
    pub coarse: f64,
    /// Coarse to fine codes.
    pub fine: f64,
    /// Codes to sound.
    pub decode: f64,
}

impl Seconds {
    /// All four together.
    pub fn total(&self) -> f64 {
        self.words + self.coarse + self.fine + self.decode
    }
}

/// What was said.
#[derive(Clone, Debug, PartialEq)]
pub struct Speech {
    /// The sound at [`SAMPLE_RATE`], nominally within ±1.
    pub samples: Vec<f32>,
    /// Word tokens.
    pub words: Vec<u16>,
    /// The eight EnCodec codes of every 1/75 second.
    pub codes: Vec<[u16; FINE_CODES]>,
    /// Computing time.
    pub seconds: Seconds,
}

impl Speech {
    /// Length in seconds.
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / f64::from(SAMPLE_RATE)
    }

    /// The sound as a WAV file, 16 bits, one channel.
    pub fn wav(&self) -> Vec<u8> {
        let bytes = 2 * self.samples.len() as u32;
        let mut out = Vec::with_capacity(44 + bytes as usize);
        out.extend(b"RIFF");
        out.extend((36 + bytes).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(SAMPLE_RATE.to_le_bytes());
        out.extend((2 * SAMPLE_RATE).to_le_bytes());
        out.extend(2u16.to_le_bytes());
        out.extend(16u16.to_le_bytes());
        out.extend(b"data");
        out.extend(bytes.to_le_bytes());
        for s in &self.samples {
            out.extend(((s.clamp(-1.0, 1.0) * 32_767.0) as i16).to_le_bytes());
        }
        out
    }
}

/// A network with the table of its tokens and the table that scores the next one.
struct Reader {
    gpt: Gpt,
    tokens: Vec<f32>,
    head: Vec<f32>,
}

impl Reader {
    fn load(path: &Path, precision: Precision, tokens: usize, scores: usize) -> Result<Self, Error> {
        let mut t = checkpoint::load(path, |_| true)?;
        let gpt = Gpt::new(&mut t, precision)?;
        Ok(Reader {
            tokens: table(&mut t, "transformer.wte.weight", tokens, gpt.width)?,
            head: table(&mut t, "lm_head.weight", scores, gpt.width)?,
            gpt,
        })
    }
}

/// A table with at least `rows` rows.
fn table(t: &mut Tensors, name: &str, rows: usize, width: usize) -> Result<Vec<f32>, Error> {
    let v = t.take(name)?;
    match v.shape[..] {
        [r, w] if r >= rows && w == width => Ok(v.data),
        _ => Err(Error::Tensor(name.into())),
    }
}

/// The loaded models.
pub struct Bark {
    tokenizer: Tokenizer,
    words: Reader,
    coarse: Reader,
    fine: Gpt,
    /// One table per code stream; they also score the next stream's codes.
    fine_tokens: Vec<Vec<f32>>,
    codec: Codec,
}

impl Bark {
    /// Reads `text.pt`, `coarse.pt`, `fine.pt`, `encodec_24khz-d7cc33bc.th` and
    /// `vocab.txt` from `folder`.
    ///
    /// The large models work as well, under the same names.
    pub fn load(folder: impl AsRef<Path>, precision: Precision) -> Result<Self, Error> {
        let folder = folder.as_ref();
        let tokenizer = Tokenizer::load(&folder.join("vocab.txt"))?;
        let mut t = checkpoint::load(&folder.join("fine.pt"), |n| !n.starts_with("lm_heads."))?;
        let fine = Gpt::new(&mut t, precision)?;
        let fine_tokens = (0..FINE_CODES)
            .map(|c| table(&mut t, &format!("transformer.wtes.{c}.weight"), CODES + 1, fine.width))
            .collect::<Result<_, _>>()?;
        drop(t);
        let mut t = checkpoint::load(&folder.join("encodec_24khz-d7cc33bc.th"), Codec::wants)?;
        Ok(Bark {
            tokenizer,
            words: Reader::load(&folder.join("text.pt"), precision, TEXT_START + 1, WORDS + 1)?,
            coarse: Reader::load(&folder.join("coarse.pt"), precision, COARSE_START + 1, WORDS + COARSE_CODES * CODES)?,
            fine,
            fine_tokens,
            codec: Codec::new(&mut t)?,
        })
    }

    /// Says `text`, up to about 15 seconds.
    ///
    /// # Errors
    ///
    /// [`Error::Empty`] and [`Error::TooLong`].
    pub fn say(&self, text: &str, options: &Options) -> Result<Speech, Error> {
        let text = self.tokenizer.encode(text);
        if text.is_empty() {
            return Err(Error::Empty);
        }
        if text.len() > PROMPT {
            return Err(Error::TooLong(text.len()));
        }
        let mut draw = Draw(options.seed);
        let mut seconds = Seconds::default();
        let mut clock = Instant::now();
        let mut lap = |to: &mut f64| {
            *to = clock.elapsed().as_secs_f64();
            clock = Instant::now();
        };
        let words = self.say_words(&text, options, &mut draw);
        lap(&mut seconds.words);
        let coarse = self.sound_coarsely(&words, options.coarse, &mut draw);
        lap(&mut seconds.coarse);
        let codes = self.refine(&coarse, options.fine, &mut draw);
        lap(&mut seconds.fine);
        let samples = self.codec.decode(&codes);
        lap(&mut seconds.decode);
        debug_assert_eq!(samples.len(), codes.len() * SAMPLES_PER_CODE);
        Ok(Speech {
            samples,
            words,
            codes,
            seconds,
        })
    }

    fn say_words(&self, text: &[usize], options: &Options, draw: &mut Draw) -> Vec<u16> {
        let Reader { gpt, tokens, head } = &self.words;
        let mut st = gpt.state(BLOCK, PROMPT + 1);
        for r in 0..PROMPT {
            let t = text.get(r).map_or(TEXT_PAD, |t| t + TEXT_OFFSET);
            // Text and earlier words share a row; there are no earlier words.
            gpt.embed(&mut st, r, r, [(&tokens[..], t), (&tokens[..], WORDS)]);
        }
        gpt.embed(&mut st, PROMPT, PROMPT, [(&tokens[..], TEXT_START)]);
        let (mut steps, mut scores, mut said) = (PROMPT + 1, vec![], vec![]);
        while said.len() < MOST_WORDS {
            gpt.run(&mut st, steps, true);
            score(&st.x[(steps - 1) * gpt.width..steps * gpt.width], head, &mut scores);
            scores.truncate(WORDS + 1);
            let next = draw.pick(&mut scores, options.words);
            if next == WORDS || scores[WORDS] >= options.end {
                break;
            }
            said.push(next as u16);
            if st.len == BLOCK {
                break;
            }
            let at = st.len;
            gpt.embed(&mut st, 0, at, [(&tokens[..], next)]);
            steps = 1;
        }
        said
    }

    /// Two codes for each moment, first and second stream in turn.
    fn sound_coarsely(&self, words: &[u16], temperature: f32, draw: &mut Draw) -> Vec<u16> {
        let Reader { gpt, tokens, head } = &self.coarse;
        let moments = (words.len() as f64 * COARSE_PER_WORD / COARSE_CODES as f64).floor() as usize;
        let all = moments * COARSE_CODES;
        let words_back = (COARSE_PAST as f64 / COARSE_PER_WORD).floor() as usize;
        let mut st = gpt.state(BLOCK, PROMPT + 1 + COARSE_PAST);
        let token = |at: usize, code: u16| WORDS + at % COARSE_CODES * CODES + usize::from(code);
        let (mut codes, mut scores): (Vec<u16>, _) = (Vec::with_capacity(all), vec![]);
        while codes.len() < all {
            // The view moves on every 60 codes, and everything in it is read again.
            let at = (codes.len() as f64 / COARSE_PER_WORD).round_ties_even() as usize;
            let from = at.saturating_sub(words_back);
            st.len = 0;
            for r in 0..PROMPT {
                let t = words.get(from + r).map_or(COARSE_PAD, |&w| usize::from(w));
                gpt.embed(&mut st, r, r, [(&tokens[..], t)]);
            }
            gpt.embed(&mut st, PROMPT, PROMPT, [(&tokens[..], COARSE_START)]);
            let past = codes.len().saturating_sub(COARSE_PAST);
            for (i, &code) in codes[past..].iter().enumerate() {
                let r = PROMPT + 1 + i;
                gpt.embed(&mut st, r, r, [(&tokens[..], token(past + i, code))]);
            }
            let mut steps = PROMPT + 1 + codes.len() - past;
            for k in 0..COARSE_HOP.min(all - codes.len()) {
                if k > 0 {
                    let (at, last) = (st.len, codes.len() - 1);
                    gpt.embed(&mut st, 0, at, [(&tokens[..], token(last, codes[last]))]);
                    steps = 1;
                }
                gpt.run(&mut st, steps, true);
                let first = token(codes.len(), 0);
                let head = &head[first * gpt.width..(first + CODES) * gpt.width];
                score(&st.x[(steps - 1) * gpt.width..steps * gpt.width], head, &mut scores);
                codes.push(draw.pick(&mut scores, temperature) as u16);
            }
        }
        codes
    }

    /// Fills in the other six streams, one after the other, 1024 moments at a time.
    fn refine(&self, coarse: &[u16], temperature: f32, draw: &mut Draw) -> Vec<[u16; FINE_CODES]> {
        let moments = coarse.len() / COARSE_CODES;
        if moments == 0 {
            return vec![];
        }
        let g = &self.fine;
        let mut codes = vec![[CODES as u16; FINE_CODES]; moments.max(BLOCK)];
        for (to, from) in codes.iter_mut().zip(coarse.chunks_exact(COARSE_CODES)) {
            to[..COARSE_CODES].copy_from_slice(from);
        }
        let (mut st, mut scores) = (g.state(BLOCK, BLOCK), vec![]);
        for turn in 0..=moments.saturating_sub(BLOCK).div_ceil(BLOCK / 2) {
            let start = (turn * BLOCK / 2).min(codes.len() - BLOCK);
            let fresh = (turn * BLOCK / 2).min(codes.len() - BLOCK / 2) - start;
            for stream in COARSE_CODES..FINE_CODES {
                st.len = 0;
                for r in 0..BLOCK {
                    let known = codes[start + r];
                    let known = (0..=stream).map(|c| (&self.fine_tokens[c][..], usize::from(known[c])));
                    g.embed(&mut st, r, r, known);
                }
                g.run(&mut st, BLOCK, false);
                let head = &self.fine_tokens[stream][..CODES * g.width];
                for r in fresh..BLOCK {
                    score(&st.x[r * g.width..(r + 1) * g.width], head, &mut scores);
                    codes[start + r][stream] = draw.pick(&mut scores, temperature) as u16;
                }
            }
        }
        codes.truncate(moments);
        codes
    }
}
