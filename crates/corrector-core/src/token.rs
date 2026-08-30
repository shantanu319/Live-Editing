use std::ops::Range;

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CasePattern {
    Lower,
    Title,
}

pub(crate) fn normalize_word(word: &str) -> String {
    word.replace('\u{2019}', "'")
        .chars()
        .flat_map(char::to_lowercase)
        .nfc()
        .collect()
}

pub(crate) fn case_pattern(word: &str) -> Option<CasePattern> {
    let letters: Vec<char> = word
        .chars()
        .filter(|character| character.is_alphabetic())
        .collect();
    if letters.len() < 3 {
        return None;
    }
    if letters.iter().all(|character| character.is_lowercase()) {
        return Some(CasePattern::Lower);
    }
    if letters.iter().all(|character| character.is_uppercase()) {
        return None;
    }
    let title = letters[0].is_uppercase()
        && letters[1..]
            .iter()
            .all(|character| character.is_lowercase());
    title.then_some(CasePattern::Title)
}

pub(crate) fn apply_case(word: &str, pattern: CasePattern) -> String {
    match pattern {
        CasePattern::Lower => word.to_owned(),
        CasePattern::Title => {
            let mut characters = word.chars();
            let Some(first) = characters.next() else {
                return String::new();
            };
            first.to_uppercase().chain(characters).collect()
        }
    }
}

pub(crate) fn word_spans(input: &str) -> Vec<Range<usize>> {
    let mut spans = Vec::new();
    let mut chunk_start = None;

    for (index, character) in input.char_indices() {
        if character.is_whitespace() {
            if let Some(start) = chunk_start.take() {
                append_chunk_spans(input, start..index, &mut spans);
            }
        } else if chunk_start.is_none() {
            chunk_start = Some(index);
        }
    }
    if let Some(start) = chunk_start {
        append_chunk_spans(input, start..input.len(), &mut spans);
    }
    spans
}

pub(crate) fn contains_context_barrier(input: &str) -> bool {
    input
        .chars()
        .any(|character| matches!(character, '.' | '!' | '?' | ';' | ':' | '\n' | '\r'))
        || input.split_whitespace().any(is_protected_chunk)
}

fn append_chunk_spans(input: &str, range: Range<usize>, spans: &mut Vec<Range<usize>>) {
    let chunk = &input[range.clone()];
    if is_protected_chunk(chunk) {
        return;
    }

    let characters: Vec<(usize, char)> = chunk.char_indices().collect();
    let mut position = 0;
    while position < characters.len() {
        if !characters[position].1.is_alphabetic() {
            position += 1;
            continue;
        }

        let start = characters[position].0;
        position += 1;
        while position < characters.len() {
            let character = characters[position].1;
            if character.is_alphabetic() || is_combining_mark(character) {
                position += 1;
                continue;
            }
            let internal_apostrophe = is_apostrophe(character)
                && position + 1 < characters.len()
                && characters[position + 1].1.is_alphabetic();
            if !internal_apostrophe {
                break;
            }
            position += 1;
        }

        let end = characters
            .get(position)
            .map_or(chunk.len(), |(index, _)| *index);
        spans.push(range.start + start..range.start + end);
    }
}

fn is_protected_chunk(chunk: &str) -> bool {
    let trimmed = chunk.trim_matches(is_edge_punctuation);
    let lowercase = trimmed.to_ascii_lowercase();
    let url = lowercase.contains("://")
        || lowercase.starts_with("www.")
        || lowercase.starts_with("mailto:")
        || trimmed.contains('@');
    let identifier = trimmed.contains('_')
        || trimmed.contains("::")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.starts_with('#')
        || trimmed.chars().any(char::is_numeric)
        || trimmed.contains('.')
        || has_lower_to_upper_transition(trimmed);
    url || identifier
}

fn is_edge_punctuation(character: char) -> bool {
    matches!(
        character,
        ',' | '!'
            | '?'
            | ';'
            | ':'
            | '.'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '"'
            | '\u{201c}'
            | '\u{201d}'
    )
}

fn is_apostrophe(character: char) -> bool {
    matches!(character, '\'' | '\u{2019}')
}

fn has_lower_to_upper_transition(value: &str) -> bool {
    value
        .chars()
        .zip(value.chars().skip(1))
        .any(|(left, right)| left.is_lowercase() && right.is_uppercase())
}

#[cfg(test)]
mod tests {
    use super::{apply_case, case_pattern, word_spans};

    #[test]
    fn finds_words_without_consuming_punctuation() {
        assert_eq!(word_spans("(helo), wrld!"), vec![1..5, 8..12]);
    }

    #[test]
    fn keeps_contractions_together() {
        assert_eq!(word_spans("don't, you"), vec![0..5, 7..10]);
    }

    #[test]
    fn protects_machine_shaped_chunks() {
        assert!(word_spans("https://exmaple.com test_value v2beta").is_empty());
    }

    #[test]
    fn reapplies_supported_case_patterns() {
        assert_eq!(
            apply_case("spelling", case_pattern("Speling").unwrap()),
            "Spelling"
        );
        assert!(case_pattern("SPELNG").is_none());
    }
}
