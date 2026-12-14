# Listening test (Phase 3, Stage 3)

Static page for the human MOS / similarity / CMOS test. Public LibriStutter/LibriSpeech samples only.

- `index.html`: the test (no build step, no external scripts).
- `config.js`: `sheetUrl` (optional Google Apps Script endpoint) and `organiser`.
- `apps_script.gs`: the endpoint that appends each finished session to a Google Sheet.

Build the site (audio + design) with `python -m fluency.listening_test build`. It is published
from the `gh-pages` branch, which holds the built site only. The clip-to-system key stays in
`outputs/listening_key.json` (git-ignored) until the test closes. Score with
`python -m fluency.listening_test score --csv sheet.csv [--txt pasted_messages.txt]`.
