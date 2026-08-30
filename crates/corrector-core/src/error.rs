use std::fmt::{self, Display, Formatter};

#[derive(Debug)]
pub enum BuildError {
    EmptyDictionary,
    DictionaryTooLarge,
    InvalidUnigram { line: usize },
    InvalidBigram { line: usize },
    InvalidFrequency { line: usize },
    Fst(fst::Error),
}

impl Display for BuildError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDictionary => formatter.write_str("the unigram dictionary is empty"),
            Self::DictionaryTooLarge => {
                formatter.write_str("the unigram dictionary exceeds the supported size")
            }
            Self::InvalidUnigram { line } => {
                write!(formatter, "invalid unigram entry on line {line}")
            }
            Self::InvalidBigram { line } => {
                write!(formatter, "invalid bigram entry on line {line}")
            }
            Self::InvalidFrequency { line } => {
                write!(formatter, "invalid frequency on line {line}")
            }
            Self::Fst(error) => Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for BuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fst(error) => Some(error),
            _ => None,
        }
    }
}

impl From<fst::Error> for BuildError {
    fn from(error: fst::Error) -> Self {
        Self::Fst(error)
    }
}
