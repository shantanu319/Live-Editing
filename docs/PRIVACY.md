# Privacy and safety model

Live Editing processes text locally and has no network dependency.

The default policy is:

- Keep only the active token and one previous token in memory.
- Never log raw input text.
- Do not attempt to bypass secure-entry restrictions.
- Isolate state by client input session.
- Commit the active token before passing through navigation, unrelated commands,
  shortcuts, or multi-scalar input.
- Never change a known dictionary word.
- Keep uncertain or ambiguous tokens unchanged.
- Store no personal words or correction history until the user opts in.

Installing an input method gives it access to text typed while that input
source is selected. Users should only install a signed build they trust and
should be able to disable it immediately from the macOS input menu.

## Explicit exclusions

“System-wide” means participating text fields in the current user session. It
does not mean passwords, secure input, the login window, other user sessions,
paste, dictation, elevated applications, or clients that bypass operating
system text services. macOS is responsible for withholding secure-entry input;
the adapter does not probe fields through Accessibility APIs.
