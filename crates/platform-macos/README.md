# Live Editing for macOS

This crate packages Live Editing as a macOS InputMethodKit input source. It holds only the active marked token in each client session and loads the shared deterministic correction model once per process. The model is embedded in the executable, so input never leaves the Mac and no keystrokes are logged.

The input source marks ordinary word characters while they are typed. On punctuation or whitespace it asks `corrector-core` for a correction, then commits the corrected token and boundary in one client operation. Command, Control, and Option combinations are passed through. Navigation or unrelated editing commands commit the original marked token before passing through, which avoids corrupting application state.

## Build and install

Run on macOS:

```sh
./crates/platform-macos/scripts/package.sh --install
```

Then open System Settings, choose Keyboard, open Text Input settings, add `Live Editing`, and select it from the input menu. Logging out and back in may be needed after the first local installation.

The bundle is also written to `crates/platform-macos/dist/Live Editing.app`. The script uses an ad-hoc signature for local development. Distribution requires a Developer ID signature and notarization.

## Scope

InputMethodKit is intentionally used instead of a global event tap. It participates in the text input protocol, makes marked-text replacement atomic, requires no Accessibility or Input Monitoring permission, and does not synthesize backspaces or reinjected key events.

The input source works in applications that accept macOS text input sources. Password and secure-entry controls may bypass or restrict third-party input methods. Applications with custom text stacks can also decline marked-text behavior. Live Editing does not attempt to observe or replace text in those controls.
