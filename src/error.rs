use std::fmt;

/// The result of running a [`Pipeline`](crate::Pipeline).
pub type Result<T> = std::result::Result<T, Error>;

/// Why a [`Pipeline`](crate::Pipeline) failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Reading the input or writing the output failed.
    Io(std::io::Error),
    /// The input is damaged, truncated or in an unsupported format.
    Decode(String),
    /// The output format cannot hold the result.
    Encode(String),
    /// A requested size, crop or quality is out of range.
    InvalidArgument(String),
    /// The image is over the pixel or memory limit.
    LimitExceeded(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Decode(m) => write!(f, "could not decode image: {m}"),
            Error::Encode(m) => write!(f, "could not encode image: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Error::LimitExceeded(m) => write!(f, "limit exceeded: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
