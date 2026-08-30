use corrector_core::{BuildError, Corrector};

const UNIGRAMS: &str = "\u{feff}the 100000\nthis 80000\nhello 50000\nworld 40000\nspelling 35000\ndon't 30000\nword 15000\nweird 12000\nsantana 10000\nthere 9000\ntheir 8000\ncake 7500\ncat 7000\ncut 6800\nstrange 6500\nspoken 6400\nover 6300\nbirthday 6200\nwe 6100\na 6000\nis 6000\nnasa 5000\n";
const BIGRAMS: &str = "hello world 9000\nstrange weird 8000\nspoken word 7000\nover there 6000\nbirthday cake 5000\nwe don't 4000\nover their 2\n";

fn corrector() -> Corrector {
    Corrector::from_frequency_text(UNIGRAMS, Some(BIGRAMS)).unwrap()
}

#[test]
fn parses_a_bom_and_corrects_a_transposition() {
    let corrector = Corrector::from_frequency_text("\u{feff}receive 100000\n", None).unwrap();
    let correction = corrector.correct_token("recieve", None).unwrap();
    assert_eq!(correction.replacement, "receive");
    assert!(correction.confidence >= 0.94);
}

#[test]
fn preserves_spacing_punctuation_and_original_offsets() {
    let result = corrector().correct_text("  hlelo,   wrold!  ");
    assert_eq!(result.text, "  hello,   world!  ");
    assert_eq!(result.corrections.len(), 2);
    assert_eq!(result.corrections[0].start, 2);
    assert_eq!(result.corrections[0].end, 7);
    assert_eq!(result.corrections[1].start, 11);
    assert_eq!(result.corrections[1].end, 16);
}

#[test]
fn handles_repeated_and_length_changing_edits() {
    let result = corrector().correct_text("speling speling");
    assert_eq!(result.text, "spelling spelling");
    assert_eq!(result.corrections[0].start, 0);
    assert_eq!(result.corrections[0].end, 7);
    assert_eq!(result.corrections[1].start, 8);
    assert_eq!(result.corrections[1].end, 15);
}

#[test]
fn preserves_lower_and_title_case_while_protecting_uppercase() {
    assert_eq!(
        corrector()
            .correct_token("speling", None)
            .unwrap()
            .replacement,
        "spelling"
    );
    assert_eq!(
        corrector()
            .correct_token("Speling", None)
            .unwrap()
            .replacement,
        "Spelling"
    );
    assert!(corrector().correct_token("SPELILNG", None).is_none());
}

#[test]
fn supports_contractions_without_touching_valid_ones() {
    assert_eq!(
        corrector().correct_token("dont", None).unwrap().replacement,
        "don't"
    );
    assert!(corrector().correct_token("don't", None).is_none());
    assert!(corrector().correct_token("don’t", None).is_none());
}

#[test]
fn never_changes_a_known_word() {
    assert!(corrector().correct_token("word", Some("strange")).is_none());
    assert!(corrector().correct_token("their", Some("over")).is_none());
}

#[test]
fn skips_urls_emails_identifiers_numbers_acronyms_and_short_tokens() {
    let input = "https://exmaple.com me@exmaple.com speling_test someVaraible abc123 CPU an";
    let result = corrector().correct_text(input);
    assert_eq!(result.text, input);
    assert!(result.corrections.is_empty());
}

#[test]
fn bigram_context_changes_an_ambiguous_ranking() {
    let without_context = corrector().correct_token("wird", None);
    let with_context = corrector().correct_token("wird", Some("strange")).unwrap();
    assert!(without_context.is_none());
    assert_eq!(with_context.replacement, "weird");
}

#[test]
fn short_tokens_require_strong_evidence() {
    assert!(corrector().correct_token("ths", None).is_none());
    assert!(corrector().correct_token("cke", None).is_none());
}

#[test]
fn protects_unknown_title_case_names() {
    assert!(corrector().correct_token("Shantanu", None).is_none());
}

#[test]
fn normalizes_decomposed_unicode_before_membership_checks() {
    let corrector = Corrector::from_frequency_text("café 1000\n", None).unwrap();
    let decomposed = "cafe\u{301}";
    let result = corrector.correct_text(decomposed);
    assert_eq!(result.text, decomposed);
    assert!(result.corrections.is_empty());
}

#[test]
fn protected_chunks_reset_bigram_context() {
    let result = corrector().correct_text("birthday https://example.test cke");
    assert_eq!(result.text, "birthday https://example.test cke");
    assert!(result.corrections.is_empty());
}

#[test]
fn sentence_and_line_boundaries_reset_bigram_context() {
    for input in ["birthday. cke", "birthday! cke", "birthday\ncke"] {
        let result = corrector().correct_text(input);
        assert_eq!(result.text, input);
        assert!(result.corrections.is_empty());
    }
}

#[test]
fn bundled_dictionary_passes_precision_regressions() {
    let corrector = Corrector::from_frequency_text(
        include_str!("../../../data/frequency_dictionary_en_82_765.txt"),
        Some(include_str!(
            "../../../data/frequency_bigramdictionary_en_243_342.txt"
        )),
    )
    .unwrap();
    assert!(corrector.correct_token("ths", None).is_none());
    assert_eq!(
        corrector.correct_token("teh", None).unwrap().replacement,
        "the"
    );
    assert_eq!(
        corrector
            .correct_token("cke", Some("birthday"))
            .unwrap()
            .replacement,
        "cake"
    );
    assert!(corrector.correct_token("Shantanu", None).is_none());
    for token in [
        "shantanu", "clippy", "serde", "tokio", "postgres", "sqlite", "numpy", "bluesky", "nixos",
        "pydantic", "vishal", "sundar", "workos", "gradio", "slite", "iterm", "ASCII", "UUIDS",
    ] {
        assert!(
            corrector.correct_token(token, None).is_none(),
            "unexpected correction for {token}"
        );
    }
    let technical_text = "using serde with tokio about postgres use sqlite install numpy on bluesky run nixos with vishal ask sundar use workos try gradio";
    assert_eq!(corrector.correct_text(technical_text).text, technical_text);
}

#[test]
fn rejects_an_ambiguous_runner_up() {
    let dictionary = "cat 1000\ncut 990\n";
    let corrector = Corrector::from_frequency_text(dictionary, None).unwrap();
    assert!(corrector.correct_token("czt", None).is_none());
}

#[test]
fn reports_malformed_frequency_data() {
    assert!(matches!(
        Corrector::from_frequency_text("word nope", None),
        Err(BuildError::InvalidFrequency { line: 1 })
    ));
}
