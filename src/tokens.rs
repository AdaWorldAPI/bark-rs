//! Text to numbers, and drawing the next number.

use std::collections::HashMap;
use std::path::Path;

use crate::math::softmax;
use crate::Error;

/// BERT's cased word pieces.
pub(crate) struct Tokenizer {
    ids: HashMap<String, usize>,
    unknown: usize,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let file = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(file.clone(), e))?;
        Self::new(&text).ok_or_else(|| Error::Format(file, "no [UNK] in the vocabulary".into()))
    }

    fn new(vocabulary: &str) -> Option<Self> {
        let ids: HashMap<_, _> = vocabulary
            .lines()
            .enumerate()
            .map(|(i, l)| (l.to_string(), i))
            .collect();
        let unknown = *ids.get("[UNK]")?;
        Some(Tokenizer { ids, unknown })
    }

    /// Splits at spaces, punctuation and Chinese characters, then takes the longest
    /// known piece first.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let alone = |c: char| {
            c.is_ascii_punctuation()
                || (!c.is_ascii() && !c.is_alphanumeric() && !c.is_whitespace())
                || matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2CEAF)
        };
        let mut words = vec![String::new()];
        for c in text.chars() {
            if c.is_whitespace() {
                words.push(String::new());
            } else if alone(c) {
                words.push(c.into());
                words.push(String::new());
            } else if let Some(w) = words.last_mut() {
                w.push(c);
            }
        }
        words
            .iter()
            .filter(|w| !w.is_empty())
            .flat_map(|w| self.pieces(w).unwrap_or_else(|| vec![self.unknown]))
            .collect()
    }

    fn pieces(&self, word: &str) -> Option<Vec<usize>> {
        if word.chars().count() > 100 {
            return None;
        }
        let (mut rest, mut out) = (word, vec![]);
        while !rest.is_empty() {
            let prefix = if out.is_empty() { "" } else { "##" };
            let (end, id) = rest
                .char_indices()
                .rev()
                .map(|(i, c)| i + c.len_utf8())
                .find_map(|end| {
                    self.ids
                        .get(&format!("{prefix}{}", &rest[..end]))
                        .map(|&id| (end, id))
                })?;
            out.push(id);
            rest = &rest[end..];
        }
        Some(out)
    }
}

/// SplitMix64: the same seed gives the same speech.
pub(crate) struct Draw(pub u64);

impl Draw {
    /// At least 0, below 1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Turns `scores` into probabilities and draws one index. At temperature 0 it takes
    /// the best one.
    pub fn pick(&mut self, scores: &mut [f32], temperature: f32) -> usize {
        if temperature <= 0.0 {
            let best = (0..scores.len()).fold(0, |b, i| if scores[i] > scores[b] { i } else { b });
            softmax(scores);
            return best;
        }
        scores.iter_mut().for_each(|v| *v /= temperature);
        softmax(scores);
        let at = self.next() * scores.iter().map(|&p| f64::from(p)).sum::<f64>();
        let mut sum = 0.0;
        scores
            .iter()
            .position(|&p| {
                sum += f64::from(p);
                sum > at
            })
            .unwrap_or(scores.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_like_bert() {
        let t =
            Tokenizer::new("[PAD]\n[UNK]\nhel\nhello\n##lo\n,\nwo\n##rl\n##d\n!\n\u{4f60}\n\u{fc}ber\n##s").unwrap();
        // expected values from transformers' BertTokenizer, see tests/fixtures/make.py
        assert_eq!(t.encode("hello, world!"), [3, 5, 6, 7, 8, 9]);
        assert_eq!(t.encode("  hello\n\u{4f60}hello "), [3, 10, 3]);
        assert_eq!(t.encode("\u{fc}bers xyz worldx"), [11, 12, 1, 1]);
        assert_eq!(t.encode(""), [0usize; 0]);
        assert_eq!(t.encode(&"hello".repeat(30)), [1]);
        assert!(Tokenizer::new("a\nb").is_none());
    }

    #[test]
    fn draws_by_probability() {
        let mut d = Draw(1);
        let mut seen = [0; 3];
        for _ in 0..20_000 {
            let mut s = [0.0, f32::NEG_INFINITY, 3f32.ln()];
            seen[d.pick(&mut s, 1.0)] += 1;
        }
        assert_eq!(seen[1], 0);
        assert!((14_700..15_300).contains(&seen[2]), "{seen:?}");
        assert_eq!(d.pick(&mut [1.0, 3.0, 2.0], 0.0), 1);
    }
}
