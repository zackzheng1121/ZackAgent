# ZackAgent — Claude Code instructions

## Git / GitHub
- Do NOT add any Claude attribution to commits or pull requests:
  no `Co-Authored-By: Claude ...`, no `Claude-Session: ...`,
  no "Generated with Claude Code" lines.

## Project conventions
- Python 3.11+, FastAPI, SQLite. Core (`hardware`, `llm`, `tools`, `agent`, `storage`) must not import FastAPI; `api/` is only an adapter.
- Local-first / privacy-first: loopback-only defaults, no telemetry, no network calls outside the configured local LLM.
- Tools must be explicitly registered on a `ToolRegistry`; no global registry or auto-discovery.
- Every code change comes with tests; run `pytest` before committing.
- Do not document or claim features that are not implemented.
