//! Needs the weights: `BARK_WEIGHTS=<folder> cargo test --release -- --ignored`
//!
//! Compares with what the original Python code said, given the same random numbers;
//! see fixtures/speak.py.

use bark::{Bark, Error, Options, Precision};

fn load(precision: Precision) -> Bark {
    let folder = std::env::var("BARK_WEIGHTS").expect("BARK_WEIGHTS names the folder of the weights");
    Bark::load(folder, precision).unwrap()
}

fn numbers<T: std::str::FromStr<Err: std::fmt::Debug>>(text: &str) -> Vec<T> {
    text.split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect()
}

#[test]
#[ignore = "needs the weights"]
fn says_what_the_original_says() {
    let bark = load(Precision::F32);
    let options = Options {
        seed: 2,
        ..Options::default()
    };
    let speech = bark.say("Hello there.", &options).unwrap();
    assert_eq!(speech.words, numbers::<u16>(include_str!("fixtures/words.txt")));
    let codes: Vec<u16> = numbers(include_str!("fixtures/codes.txt"));
    assert_eq!(speech.codes.as_flattened(), codes);
    let sound: Vec<f32> = numbers(include_str!("fixtures/sound.txt"));
    let off = speech
        .samples
        .iter()
        .step_by(97)
        .zip(&sound)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert_eq!(speech.samples.len().div_ceil(97), sound.len());
    assert!(off < 1e-3, "off by {off}");
    assert_eq!(speech.wav().len(), 44 + 2 * speech.samples.len());

    assert!(matches!(bark.say(" \n", &options), Err(Error::Empty)));
    assert!(matches!(bark.say(&"a ".repeat(257), &options), Err(Error::TooLong(257))));
}

#[test]
#[ignore = "needs the weights"]
fn eight_bits_repeat_themselves_and_end() {
    for precision in [Precision::Int8, Precision::Codec9] {
        let bark = load(precision);
        let options = Options {
            seed: 2,
            ..Options::default()
        };
        let speech = bark.say("Hello there.", &options).unwrap();
        assert!((0.5..5.0).contains(&speech.duration()), "{precision:?}: {:.1} s", speech.duration());
        assert!(speech.samples.iter().all(|s| s.is_finite()));
        let again = bark.say("Hello there.", &options).unwrap();
        assert_eq!(speech.codes, again.codes);
    }
}
