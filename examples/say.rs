//! `cargo run --release --example say -- <weights folder> <text> [out.wav] [f32|int8|codec9] [seed]`

use bark::{Bark, Options, Precision};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, text, rest @ ..] = &args[..] else {
        return Err("usage: say <weights folder> <text> [out.wav] [f32|int8|codec9] [seed]".into());
    };
    let out = rest.first().map_or("bark.wav", String::as_str);
    let precision = match rest.get(1).map_or("int8", String::as_str) {
        "f32" => Precision::F32,
        "int8" => Precision::Int8,
        "codec9" => Precision::Codec9,
        other => return Err(format!("unknown precision {other}").into()),
    };
    let seed = rest.get(2).map_or(Ok(0), |s| s.parse())?;

    let bark = Bark::load(folder, precision)?;
    let speech = bark.say(
        text,
        &Options {
            seed,
            ..Options::default()
        },
    )?;
    std::fs::write(out, speech.wav())?;
    let s = speech.seconds;
    println!(
        "{out}: {:.2} s of sound in {:.1} s (words {:.1}, coarse {:.1}, fine {:.1}, decoding {:.1})",
        speech.duration(),
        s.total(),
        s.words,
        s.coarse,
        s.fine,
        s.decode
    );
    Ok(())
}
