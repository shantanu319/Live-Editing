# Live Editing

Live Editing is a local, deterministic autocorrect engine rewritten in Rust.
It replaces the original Python/OpenAI prototype with an offline statistical
corrector and a platform text-input architecture.

## What works

- Correct a token with optional left context.
- Correct full text while preserving punctuation, spacing, and byte offsets.
- Rank local candidates using edit cost, keyboard adjacency, unigram frequency,
  and bigram context.
- Refuse known words, ambiguous guesses, URLs, email addresses, paths,
  identifiers, numbers, short tokens, and acronyms.
- Run without an API key, network request, or raw-text log.

Automatic replacement is intentionally precision-first. The current policy
will leave some real misspellings unchanged rather than guess at names,
technical terms, or ambiguous words.

The first system-wide adapter targets macOS InputMethodKit. “System-wide” means
normal text fields in the current user session while the Live Editing input
source is selected. Secure fields, the login window, paste, dictation, other
sessions, and nonconforming clients are intentionally outside that boundary.

## Build and test

Rust 1.85 or newer is required.

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI

```sh
cargo run -p live-editing-cli -- check "Ths is a smple sentence."
cargo run -p live-editing-cli -- check --explain < draft.txt
cargo run -p live-editing-cli -- suggest recieve
cargo run -p live-editing-cli -- suggest cke --previous birthday
```

The CLI is also the deterministic test and evaluation harness for the platform
adapters.

## Design

See [Architecture](docs/ARCHITECTURE.md) and
[Privacy](docs/PRIVACY.md) for the product boundaries and rationale.

## Security note

The original Git history contains an OpenAI API key. Treat it as compromised
and revoke it. This branch removes the key from the current tree but does not
rewrite existing commits or forks. See [Security](SECURITY.md).

## License

The source is MIT licensed. Bundled English frequency data has separate
attribution in [data/NOTICE.md](data/NOTICE.md).
