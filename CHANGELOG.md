# Changelog

## 0.2.5 - 2026-12-07

### Security
- Updated the transitive dependency `filelock` (via `huggingface-hub`) from 4.2.9 to 4.3.3 in `uv.lock`, which includes the upstream security fix (GHSA-jcf5-mpj4-xfg8, GHSA-gvhc-qmqx-22pq, GHSA-69rv-9gxw-r2jh). No behaviour change.

## 0.2.4 - 2026-11-17

### Fixed
- `--top-k 0` or a negative value (`ask`, `eval`, `index`) was accepted and gave wrong output (all-zero score card, or 20 candidates for `-3`) with exit 0. It is now a usage error with exit code 2. Values of 1 or more behave as before.

## 0.2.3 - 2026-11-17

### Fixed
- `rag-rerank ask` with an empty or whitespace-only question crashed with a traceback (exit 1). It now prints a one-line usage error in the chosen screen language (`question must not be empty` / `질문이 비어 있습니다`) and exits with code 2, before indexing or embedding. Same for every `--retriever` and with `--json`.

### Known limits
- The web API still answers HTTP 500 for a whitespace-only question on `/api/compare` (an empty string already gives 422).

## 0.2.2 - 2026-11-13

### Changed
- Updated `onnxruntime` from 1.31.1 to 1.32.0. No behaviour change.

## 0.2.1 - 2026-11-12

### Fixed
- CI could hang for hours without output. The workflow job now has `timeout-minutes: 15`, the `run:` steps have their own time limits (the `uses:` steps are covered by the job limit only), and the test suite uses `pytest-timeout` (120 s per test) so a stuck test fails instead of waiting forever. No runtime behaviour changed.

### Known limits
- `tests/test_ci_guard.py` checks the workflow with text patterns, not by parsing the YAML.
- The `scales` labels returned by `/api/compare` stay in Korean whatever the screen language; the web screen translates them itself.

## 0.2.0 - 2026-11-12

### Added
- English and Korean screen language. CLI: `--lang en|ko` (anywhere on the command line) > `RAG_LANG` > `LC_ALL` > `LC_MESSAGES` > `LANG`; anything that is not Korean is English. Web UI: an `English / 한국어` menu in the header, stored in `localStorage` (key `rag-rerank-lang`), decided from the browser language only on the first visit; `?lang=en|ko` also works.
- `src/rag_rerank/i18n.py` holds all CLI/server messages in one table per language; `static/i18n.js` holds the web table. Tests check that both languages have the same keys and placeholders.
- Library errors carry a `code` and `params` (`RagError`) and are rendered by the CLI or the server in the chosen language. API error `detail` texts follow `?lang=` or `Accept-Language`.

### Changed
- The default language now follows the environment, so human-readable CLI output is English unless the locale (or `--lang` / `RAG_LANG`) says Korean. Machine-readable output is unchanged: `--json` output, `/api/*` JSON keys and shapes, exit codes, cache files.
- Error and notice texts are English by default (`폴더가 아닙니다: <path>` is now `Not a folder: <path>`; use `--lang ko` for the old text).

### Fixed
- `index <folder>` / `ask --docs <folder>` no longer end with a `PermissionError` traceback when a document is unreadable (or the cache folder is not writable); they print one line and exit with code 1.

## 0.1.2 - 2026-11-10

### Fixed
- CLI `index <folder>` and `ask --docs <folder>` no longer print a traceback for a missing folder. They print `폴더가 아닙니다: <경로>` to stderr and exit with code 1.
- A folder with no `.md`/`.txt` files is now rejected with `.md 또는 .txt 문서를 찾지 못했습니다.` (exit 1), matching the web API.

### Changed
- Package version metadata now matches the release tag.

## 0.1.1 - 2026-11-08

### Added
- Practice (mock) mode can show the rerank lesson without a model.

## 0.1.0 - 2026-11-08

- First release.
