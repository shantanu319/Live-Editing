#![allow(clippy::cast_precision_loss, clippy::missing_errors_doc)]

mod distance;
mod error;
mod token;

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use distance::weighted_damerau_levenshtein;
pub use error::BuildError;
use fst::automaton::Levenshtein;
use fst::{IntoStreamer, Map, Streamer};
use token::{
    CasePattern, apply_case, case_pattern, contains_context_barrier, normalize_word, word_spans,
};

const MAX_EDIT_DISTANCE: u32 = 2;
const MIN_SCORE_MARGIN: f64 = 0.72;
const MIN_ORIGINAL_MARGIN: f64 = 0.50;
const MIN_CONFIDENCE: f64 = 0.94;
const MIN_CONTEXT_CONFIDENCE: f64 = 0.90;
const MIN_CANDIDATE_SCORE: f64 = -18.5;
const MIN_FREQUENCY: u64 = 10;
const STRONG_CONTEXT: f64 = 0.01;

type BigramEntry = ((String, String), u64);

#[derive(Debug, Clone, PartialEq)]
pub struct TokenCorrection {
    pub original: String,
    pub replacement: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    pub start: usize,
    pub end: usize,
    pub original: String,
    pub replacement: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextCorrection {
    pub text: String,
    pub corrections: Vec<Correction>,
}

pub struct Corrector {
    words: Map<Vec<u8>>,
    dictionary: Vec<String>,
    frequencies: Vec<u64>,
    bigrams: HashMap<(u32, u32), u64>,
    bigram_totals: HashMap<u32, u64>,
    unigram_total: f64,
    maximum_frequency: u64,
}

struct RankedCandidate {
    id: u32,
    score: f64,
    cost: f64,
    context_strength: f64,
}

impl Corrector {
    pub fn from_frequency_text(
        unigram_text: &str,
        bigram_text: Option<&str>,
    ) -> Result<Self, BuildError> {
        let unigrams = parse_unigrams(unigram_text)?;
        let bigrams = bigram_text.map_or_else(|| Ok(Vec::new()), parse_bigrams)?;
        Self::from_frequencies(unigrams, bigrams)
    }

    pub fn from_frequencies<U, B>(unigrams: U, bigrams: B) -> Result<Self, BuildError>
    where
        U: IntoIterator<Item = (String, u64)>,
        B: IntoIterator<Item = ((String, String), u64)>,
    {
        let mut normalized_unigrams = BTreeMap::<String, u64>::new();
        for (word, frequency) in unigrams {
            let word = normalize_word(word.trim().trim_start_matches('\u{feff}'));
            if word.is_empty() || frequency == 0 {
                continue;
            }
            let entry = normalized_unigrams.entry(word).or_default();
            *entry = entry.saturating_add(frequency);
        }
        if normalized_unigrams.is_empty() {
            return Err(BuildError::EmptyDictionary);
        }

        let word_entries = normalized_unigrams
            .keys()
            .enumerate()
            .map(|(index, word)| {
                let id = u32::try_from(index).map_err(|_| BuildError::DictionaryTooLarge)?;
                Ok((word, u64::from(id)))
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        let words = Map::from_iter(word_entries)?;
        let dictionary: Vec<String> = normalized_unigrams.keys().cloned().collect();
        let frequencies: Vec<u64> = normalized_unigrams.values().copied().collect();
        let unigram_total = normalized_unigrams
            .values()
            .map(|frequency| *frequency as f64)
            .sum();
        let maximum_frequency = frequencies.iter().copied().max().unwrap_or_default();
        let mut normalized_bigrams = HashMap::<(u32, u32), u64>::new();
        let mut bigram_totals = HashMap::<u32, u64>::new();

        for ((left, right), frequency) in bigrams {
            if frequency == 0 {
                continue;
            }
            let left = normalize_word(left.trim());
            let right = normalize_word(right.trim());
            let Some(left_id) = words.get(&left).and_then(|id| u32::try_from(id).ok()) else {
                continue;
            };
            let Some(right_id) = words.get(&right).and_then(|id| u32::try_from(id).ok()) else {
                continue;
            };
            let total = bigram_totals.entry(left_id).or_default();
            *total = total.saturating_add(frequency);
            let entry = normalized_bigrams.entry((left_id, right_id)).or_default();
            *entry = entry.saturating_add(frequency);
        }

        Ok(Self {
            words,
            dictionary,
            frequencies,
            bigrams: normalized_bigrams,
            bigram_totals,
            unigram_total,
            maximum_frequency,
        })
    }

    #[must_use]
    pub fn correct_token(
        &self,
        token: &str,
        left_context: Option<&str>,
    ) -> Option<TokenCorrection> {
        let spans = word_spans(token);
        if spans.len() != 1 || spans[0].start != 0 || spans[0].end != token.len() {
            return None;
        }

        let normalized = normalize_word(token);
        if self.words.get(&normalized).is_some() {
            return None;
        }
        let pattern = case_pattern(token)?;
        let context_id = left_context
            .and_then(last_normalized_word)
            .and_then(|word| self.words.get(&word))
            .and_then(|id| u32::try_from(id).ok());
        let (candidate, confidence) = self.best_candidate(&normalized, context_id, pattern)?;

        Some(TokenCorrection {
            original: token.to_owned(),
            replacement: apply_case(&candidate, pattern),
            confidence,
        })
    }

    #[must_use]
    pub fn correct_text(&self, input: &str) -> TextCorrection {
        let spans = word_spans(input);
        let mut text = String::with_capacity(input.len());
        let mut corrections = Vec::new();
        let mut cursor = 0;
        let mut left_context: Option<String> = None;

        for span in spans {
            let gap = &input[cursor..span.start];
            if contains_context_barrier(gap) {
                left_context = None;
            }
            text.push_str(gap);
            let original = &input[span.clone()];
            let correction = self.correct_token(original, left_context.as_deref());
            if let Some(correction) = correction {
                text.push_str(&correction.replacement);
                left_context = Some(normalize_word(&correction.replacement));
                corrections.push(Correction {
                    start: span.start,
                    end: span.end,
                    original: correction.original,
                    replacement: correction.replacement,
                    confidence: correction.confidence,
                });
            } else {
                text.push_str(original);
                left_context = Some(normalize_word(original));
            }
            cursor = span.end;
        }
        text.push_str(&input[cursor..]);

        TextCorrection { text, corrections }
    }

    fn best_candidate(
        &self,
        query: &str,
        left_context: Option<u32>,
        pattern: CasePattern,
    ) -> Option<(String, f64)> {
        let automaton = Levenshtein::new(query, MAX_EDIT_DISTANCE).ok()?;
        let mut stream = self.words.search(automaton).into_stream();
        let mut best = None;
        let mut runner_up = None;
        let query_length = query
            .chars()
            .filter(|character| character.is_alphabetic())
            .count();
        let maximum_cost = maximum_cost(query_length);
        let minimum_frequency = self.minimum_frequency(pattern);

        while let Some((bytes, raw_id)) = stream.next() {
            let Ok(word) = std::str::from_utf8(bytes) else {
                continue;
            };
            if word == query
                || word
                    .chars()
                    .filter(|character| character.is_alphabetic())
                    .count()
                    < 3
            {
                continue;
            }
            let cost = weighted_damerau_levenshtein(query, word);
            if cost > maximum_cost {
                continue;
            }
            let Ok(id) = u32::try_from(raw_id) else {
                continue;
            };
            let Some(&frequency) = self.frequencies.get(id as usize) else {
                continue;
            };
            if frequency < minimum_frequency {
                continue;
            }
            let (probability, context_strength) =
                self.language_probability(id, frequency, left_context);
            let score = probability.ln() - 2.05 * cost;
            insert_ranked(
                RankedCandidate {
                    id,
                    score,
                    cost,
                    context_strength,
                },
                &mut best,
                &mut runner_up,
            );
        }

        let best = best?;
        if best.score < MIN_CANDIDATE_SCORE {
            return None;
        }
        if pattern == CasePattern::Title && best.cost > 0.80 {
            return None;
        }
        if short_token_is_unsafe(query_length, &best, runner_up.as_ref()) {
            return None;
        }
        if best.context_strength < STRONG_CONTEXT && best.cost > 1.20 {
            return None;
        }
        let original_score = unknown_word_probability(query_length).ln();
        if best.score - original_score < MIN_ORIGINAL_MARGIN {
            return None;
        }
        let margin = runner_up.map_or(4.0, |candidate| best.score - candidate.score);
        if margin < MIN_SCORE_MARGIN {
            return None;
        }

        let confidence = confidence(margin, best.cost, maximum_cost);
        let minimum_confidence = if best.context_strength >= STRONG_CONTEXT {
            MIN_CONTEXT_CONFIDENCE
        } else {
            MIN_CONFIDENCE
        };
        let word = self.dictionary.get(best.id as usize)?.clone();
        (confidence >= minimum_confidence).then_some((word, confidence))
    }

    fn minimum_frequency(&self, pattern: CasePattern) -> u64 {
        let general = MIN_FREQUENCY.max(self.maximum_frequency / 1_000_000);
        if pattern == CasePattern::Title {
            general.max(100).max(self.maximum_frequency / 500)
        } else {
            general
        }
    }

    fn language_probability(
        &self,
        word: u32,
        frequency: u64,
        left_context: Option<u32>,
    ) -> (f64, f64) {
        let unigram = frequency as f64 / self.unigram_total;
        let Some(left) = left_context else {
            return (unigram, 0.0);
        };
        let Some(total) = self.bigram_totals.get(&left) else {
            return (unigram, 0.0);
        };
        let bigram = self.bigrams.get(&(left, word)).copied().unwrap_or(0) as f64 / *total as f64;
        (0.86f64.mul_add(bigram, 0.14 * unigram), bigram)
    }
}

fn short_token_is_unsafe(
    query_length: usize,
    best: &RankedCandidate,
    runner_up: Option<&RankedCandidate>,
) -> bool {
    if query_length > 4 || best.context_strength >= STRONG_CONTEXT {
        return false;
    }
    if best.cost >= 0.85 {
        return true;
    }
    best.cost > 0.70 && runner_up.is_some_and(|runner| runner.cost - best.cost < 0.30)
}

fn insert_ranked(
    candidate: RankedCandidate,
    best: &mut Option<RankedCandidate>,
    runner_up: &mut Option<RankedCandidate>,
) {
    if best
        .as_ref()
        .is_none_or(|current| ranks_before(&candidate, current))
    {
        *runner_up = best.replace(candidate);
        return;
    }
    if runner_up
        .as_ref()
        .is_none_or(|current| ranks_before(&candidate, current))
    {
        *runner_up = Some(candidate);
    }
}

fn ranks_before(left: &RankedCandidate, right: &RankedCandidate) -> bool {
    match left.score.total_cmp(&right.score) {
        Ordering::Greater => true,
        Ordering::Equal => left.id < right.id,
        Ordering::Less => false,
    }
}

fn last_normalized_word(value: &str) -> Option<String> {
    word_spans(value)
        .last()
        .map(|span| normalize_word(&value[span.clone()]))
}

fn maximum_cost(length: usize) -> f64 {
    match length {
        0..=4 => 1.08,
        5..=7 => 1.62,
        _ => 2.04,
    }
}

fn unknown_word_probability(length: usize) -> f64 {
    if length <= 5 { 1e-5 } else { 1e-6 }
}

fn confidence(margin: f64, cost: f64, maximum_cost: f64) -> f64 {
    let runner_up = 1.0 / (1.0 + (-margin).exp());
    let edit = 1.0 - 0.42 * cost / maximum_cost;
    0.76f64.mul_add(runner_up, 0.24 * edit).clamp(0.0, 0.99)
}

fn parse_unigrams(text: &str) -> Result<Vec<(String, u64)>, BuildError> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            let line_number = index + 1;
            let mut fields = line.trim_start_matches('\u{feff}').split_whitespace();
            let word = fields
                .next()
                .ok_or(BuildError::InvalidUnigram { line: line_number })?;
            let frequency = fields
                .next()
                .ok_or(BuildError::InvalidUnigram { line: line_number })?;
            if fields.next().is_some() {
                return Err(BuildError::InvalidUnigram { line: line_number });
            }
            let frequency = frequency
                .parse()
                .map_err(|_| BuildError::InvalidFrequency { line: line_number })?;
            Ok((word.to_owned(), frequency))
        })
        .collect()
}

fn parse_bigrams(text: &str) -> Result<Vec<BigramEntry>, BuildError> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            let line_number = index + 1;
            let mut fields = line.split_whitespace();
            let left = fields
                .next()
                .ok_or(BuildError::InvalidBigram { line: line_number })?;
            let right = fields
                .next()
                .ok_or(BuildError::InvalidBigram { line: line_number })?;
            let frequency = fields
                .next()
                .ok_or(BuildError::InvalidBigram { line: line_number })?;
            if fields.next().is_some() {
                return Err(BuildError::InvalidBigram { line: line_number });
            }
            let frequency = frequency
                .parse()
                .map_err(|_| BuildError::InvalidFrequency { line: line_number })?;
            Ok(((left.to_owned(), right.to_owned()), frequency))
        })
        .collect()
}
