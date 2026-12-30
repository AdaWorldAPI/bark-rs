use std::fmt;

/// Why something could not be loaded or said.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A file could not be read.
    Io(String, std::io::Error),
    /// A file is not what it should be.
    Format(String, String),
    /// A model lacks this tensor, or it has the wrong shape.
    Tensor(String),
    /// Nothing to say.
    Empty,
    /// More than 256 text tokens. Holds their number; say the text in parts.
    TooLong(usize),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(file, e) => write!(f, "{file}: {e}"),
            Self::Format(file, what) => write!(f, "{file}: {what}"),
            Self::Tensor(name) => write!(f, "tensor {name} is missing or has the wrong shape"),
            Self::Empty => write!(f, "the text is empty"),
            Self::TooLong(n) => write!(f, "the text has {n} tokens, at most 256 fit"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(_, e) => Some(e),
            _ => None,
        }
    }
}
