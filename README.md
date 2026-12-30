# bark-rs

Text to speech in Rust: [Bark](https://github.com/suno-ai/bark) small, from the
written sentence to 24 kHz sound, without Python and without an ONNX runtime.

```sh
cargo run --release --example say -- weights "Hello there." hello.wav int8 2
```

The arguments are the weights folder, the text, the file to write, the
precision (`f32`, `int8` or `codec9`) and the seed.

```rust
let bark = bark::Bark::load("weights", bark::Precision::Int8)?;
let speech = bark.say("Hello there.", &bark::Options::default())?;
std::fs::write("hello.wav", speech.wav())?;
```

## Weights

They are not in this repository. Put these five files in one folder:

| file | from | SHA-256 |
|---|---|---|
| `text.pt` | Hugging Face `suno/bark` | `ecd798cf39a5ecbec30ef41a3d9d63fb61ea09b78d3bd5dfebb2f7343087b1be` |
| `coarse.pt` | Hugging Face `suno/bark` | `110580140ce5319b5b26849e24378d7594eb75ad11e7203e3091a876a07e4536` |
| `fine.pt` | Hugging Face `suno/bark` | `7ec1eb35cd3e21506b0c045ded225271d9a25d9fa608662585cfd749590a0eac` |
| `encodec_24khz-d7cc33bc.th` | `https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th` | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` |
| `vocab.txt` | Hugging Face `bert-base-multilingual-cased` | `fe0fda7c425b48c516fc8f160d594c8022a0808447475c1a7c6d6479763f310c` |

The `.pt` files are PyTorch pickles. The reader takes tensors out of them and
runs nothing that is in them.

## Precision

| | weights in the linear layers | needs |
|---|---|---|
| `f32` | 32-bit floats | any CPU |
| `int8` | 8 bits with a zero point, AMX tiles where there are any | x86-64 |
| `codec9` | 8 bits of magnitude and a sign | any CPU |

Attention scores, softmax and the EnCodec decoder are `f32` in all three.

Seconds of work for one second of sound, two sentences, one run each, on one
shared cloud machine with AVX-512 and AMX:

| | words | coarse | fine | decoder | all |
|---|---|---|---|---|---|
| `int8` | 0.7 | 3.4 | 2.1 | 0.2 | 6.4 |
| `codec9` | 1.0 | 6.4 | 1.7 | 0.2 | 9.3 |
| `f32` | 2.3 | 13.1 | 2.1 | 0.2 | 17.7 |

None of them is real time. The three also say the same sentence at different
lengths, because a rounded weight changes which token is drawn.

## Checks

- `cargo test` compares each layer with numbers written by the original Python
  (`tests/fixtures/make.py`).
- `BARK_WEIGHTS=weights cargo test --release -- --ignored` speaks a sentence
  with the real weights. With `f32`, all words and all codes equal the
  original's for the same random numbers, and the sound is within 0.001 of it.

`.cargo/config.toml` builds for the CPU at hand. A program that depends on this
crate has to set `target-cpu` itself; without it the kernels are many times
slower.

## Limits

- The small models only.
- One utterance of up to about 15 seconds.
- Voice presets such as `en_speaker_9` are not read yet, so the voice depends
  on the seed.

## Licence

MIT. The generation rules are ported from Bark (Suno, MIT), the decoder from
EnCodec (Meta, MIT). The weights keep the terms of their own publishers.
