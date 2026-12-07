use std::{fmt, io};

pub(crate) type Result<T> = std::result::Result<T, IndexError>;

#[derive(Debug)]
pub enum IndexError {
    Io(io::Error),
    Invalid(String),
    InvalidQuery(&'static str),
    State(String),
}

impl IndexError {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub(crate) fn state(message: impl Into<String>) -> Self {
        Self::State(message.into())
    }
}

impl fmt::Display for IndexError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::Invalid(message) | Self::State(message) => formatter.write_str(message),
            Self::InvalidQuery(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for IndexError {}

impl From<io::Error> for IndexError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(feature = "python")]
impl From<IndexError> for pyo3::PyErr {
    fn from(error: IndexError) -> Self {
        use pyo3::exceptions::{PyRuntimeError, PyValueError};

        match error {
            IndexError::Io(error) => error.into(),
            IndexError::Invalid(message) => PyValueError::new_err(message),
            IndexError::InvalidQuery(message) => PyValueError::new_err(message),
            IndexError::State(message) => PyRuntimeError::new_err(message),
        }
    }
}
