//! Bark in Rust: text in, 24 kHz sound out, on `ndarray`'s kernels.
//!
//! [Bark](https://github.com/suno-ai/bark) is three transformers and a decoder:
//!
//! ```text
//! text ──► words (50 a second) ──► coarse codes (2 × 75) ──► fine codes (8 × 75) ──► waveform
//!          text.pt                 coarse.pt                 fine.pt                 encodec
//! ```
//!
//! [`Bark::load`] reads PyTorch's own checkpoints. No Python runs, and no weights are
//! part of this crate; the README says where to get them.
//!
//! Without a voice preset, which this crate does not read yet, every seed speaks with
//! another voice.
//!
//! # Example
//!
//! ```no_run
//! use bark::{Bark, Options, Precision};
//!
//! let bark = Bark::load("weights", Precision::Int8)?;
//! let speech = bark.say("Hello, my name is Suno.", &Options::default())?;
//! std::fs::write("hello.wav", speech.wav())?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod checkpoint;
mod codec;
mod error;
mod gpt;
mod linear;
mod math;
mod speech;
#[cfg(test)]
mod tests;
mod tokens;

pub use error::Error;
pub use linear::Precision;
pub use speech::{Bark, Options, Seconds, Speech, SAMPLE_RATE};
