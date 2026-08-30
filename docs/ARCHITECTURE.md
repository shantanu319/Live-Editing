# Architecture

Live Editing is an offline autocorrect engine with small platform adapters.
It does not send typed text to a network service.

## Correction pipeline

```text
completed token
  -> shape and safety filters
  -> exact dictionary lookup
  -> edit-distance candidate search
  -> typo, frequency, and left-context scoring
  -> confidence and ambiguity gates
  -> case restoration
  -> replace or keep
```

Only completed out-of-vocabulary tokens are eligible. Known words are never
changed, so real-word errors such as `form` versus `from` remain out of scope.
URLs, email addresses, paths, identifiers, mixed alphanumeric text, short
tokens, and all-caps tokens are ignored.

The shipped English language pack contains unigram and bigram frequencies.
Candidate retrieval uses a compact finite-state dictionary. Candidates are
reranked with transposition-aware edit cost, QWERTY adjacency, unigram
frequency, and the previous word. A correction must beat both the unchanged
token and the runner-up by conservative margins. The confidence value is a
ranking heuristic, not a calibrated probability. Automatic replacement uses a
higher threshold than strong-context corrections.

## Platform boundary

The core accepts a token and optional left context, then returns a proposed
text edit. It does not know about key codes, windows, applications, or input
permissions.

Production adapters should use each operating system's supported text-service
API:

| Platform | Adapter |
| --- | --- |
| macOS | InputMethodKit input source |
| Windows | Text Services Framework text service |
| Linux | IBus or Fcitx input method |

The macOS adapter is first because it can be built and tested in this
repository. A user must enable and select the input source. This cannot cover
password fields, the login window, another user session, paste or dictation,
or applications that do not participate correctly in the platform text-input
system. It also should not compete with a language IME.

## Why not a global keyboard hook

A Quartz event tap can observe and synthesize key events after Accessibility
permission, but it is a poor product foundation. It behaves like a keylogger,
breaks around secure input and composition, has weak undo semantics, and must
guess how each application handles synthetic deletion. It is useful only as
an explicitly enabled development experiment.

## Why not an LLM

Autocorrect is a constrained candidate-ranking problem. An LLM adds network
latency, cost, nondeterminism, privacy risk, and the possibility of changing
meaning. A local statistical corrector is faster, reproducible, explainable,
and easy to test. An LLM could later support an opt-in rewrite command with a
preview, but it does not belong in the automatic typing path.

## Future quality work

- Calibrate thresholds on clean prose and real typo corpora for greater than
  99% automatic-correction precision.
- Expose lower-confidence candidates as suggestions instead of applying them.
- Add a local personal dictionary and pair-specific suppression after undo.
- Add keyboard layouts instead of assuming QWERTY adjacency.
- Quantize and memory-map language models for lower startup time and memory.
- Add per-application policies, with terminals and code editors disabled by
  default.
