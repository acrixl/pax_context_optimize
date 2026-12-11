# Tests for `context_optimize`

Stdlib `unittest` suite — no pytest, no network, no Pax host. Runs against the plugin
module in the repository root and the installed `pydantic-ai` / `pydantic-ai-harness`
packages, using the uv tool interpreter that ships with Pax:

```bash
PY=/home/acr/.local/share/uv/tools/pydantic-ai-pax/bin/python
$PY -m unittest discover -t . -s tests -v
```

Note `-t .`: discovery must keep the `tests` package importable (relative imports in
`support.py`).

## Layout

| File | Covers |
|---|---|
| `support.py` | `FakeHost` (settings, save, send_input), `FakeCtx` (messages, enqueue), synthetic histories, plugin factory |
| `test_apply_edits.py` | the pure edit logic: all three edit kinds, every guard (first message, protected tail, user messages, pairing, overlap, payoff gate, edit cap), batch semantics |
| `test_capability.py` | toolset registration, system-prompt instructions, settings validation, `after_tool_execute` (apply / refuse / disabled / per-run limit / stats callback), `for_run` isolation, `before_model_request` (forced notice, growth advisory, cooldown, disabled) |
| `test_commands.py` | `/context_optimize` registration, `status`, forced review, `on|off` persistence, status segment, settings flow |
| `test_settings_menu.py` | menu rows cover every settings field, value rendering, validation, `apply`/`reset` through the host, reload-from-saved-settings |
| `test_stats_store.py` | sidecar round trip, corrupt/non-dict/garbage files, swallowed write failures, memory-only mode, restart persistence, `forced` not persisted |
| `test_audit_log.py` | JSONL trail round trip, corrupt lines, failures swallowed; integration: metadata-only records (no content leaks), refusals and malformed edits recorded, disabled leaves no trail |

## Conventions

- Synthetic histories are built in `support.py` so structural assertions read clearly
  (`part_kinds()`).
- Tests never touch `~/.config/pydantic-ai-pax/`; anything writing to disk uses
  `tempfile.mkdtemp()`.
- Mid-run realities the guards deliberately allow (a pending call in the latest
  response, a history already ending on a response) have their own tests — they exist
  because earlier versions of the guards false-refused those states.
