# TODO — context_optimize

Possible improvements, roughly ordered by value-per-effort. Completed items are kept
at the bottom for context.

## High value, low effort

### 1. Accurate savings accounting
`tokens_saved` and the batch payoff gate are measured with text estimates. The next
model request reports real usage; reconcile estimate-vs-actual in `before_model_request`
and keep a running correction factor so `min_saved_tokens` does not lie over long runs.
Also makes the status segment and statistics trustworthy.

### 2. Predictive refusals in `edit_context` receipts
Run the batch in dry-run and return not just "refused" but "here is what would apply,
here is what would not and why — with the corrected indices". After a `drop_block` the
index shift is deterministic, so receipts can show the new positions of edited
messages immediately instead of forcing a fresh `context_map()` call per retry.

### 3. Stable addressing for edits
Index fragility is the main usability pain: indices shift after every batch. Options:
- stable message IDs (short hash of position + first tokens) accepted by
  `condense_reasoning`/`drop_block` alongside plain indices;
- `drop_block` extension accepting a `tool_call_id` and dropping that exchange
  (call + result) without indices.
`prune_result` is already immune (addresses by tool_call_id).

## Medium value, needs design

### 4. Coordination with built-in compaction
Currently uncoordinated: compaction can remove an edit's target (edit then refuses with
"no tool result with that ID"), and savings may double-count what compaction was going
to remove anyway. Options: consult already-pruned markers (`context_optimize.pruned`)
when computing savings; or declare `CapabilityOrdering` relative to the harness's
compaction hooks (verify against `harness/compaction` docs first — do not invent APIs).

### 5. Event-based advisory triggers
The size trigger (>5% of window per step) misses slow accumulation: many small stale
tool results never trip it. Additional trigger: fraction of prunable plain tool returns
older than N messages. Enqueue the same request-scoped notice, same cooldown.

### 6. `undo` for the last batch
`/context_optimize undo` re-applies a saved snapshot of the pre-edit history. The audit
trail has the metadata but not the content, so undo needs a bounded content snapshot
(the edited messages only, not the whole history) written beside the trail. Decide the
size cap and retention first.

## Low value / polish

### 7. Audit trail viewer
`/context_optimize audit [n]` showing the last n records from `AuditLog.recent()`.
The file and reader exist; only the command surface is missing.

### 8. Audit trail rotation
The JSONL file grows without bound (one line per call; slow in practice, but unbounded).
Cap at N records with rotation, or prune records older than a month on load.

### 9. Version bump discipline
`0.1a` predates settings menu, persistence, smart condense and the audit trail. Bump to
`0.2a` at the next release and remember the three places that carry it: `__version__`,
the class docstring (shown by `/plugins`, read statically), and README.

### 10. Session-scoped vs lifetime statistics split
Statistics are cumulative forever; "how did this session go" is no longer answerable.
Consider writing a per-session summary line into the audit trail at run end, so
lifetime totals stay in the sidecar while per-run history lives in the JSONL.

## Done

- Version visible in `/plugins` description, `/context_optimize status`, and the
  `ctx-opt` status segment (0.1a).
- All settings editable and persisted in the `/plugins` settings menu; `on|off`
  persisted via `host.save_settings`.
- Statistics persisted across restarts (JSON sidecar, atomic write, best-effort).
- Smart condense: `protect_recent_thinking` guard + `thinking_keep_first` for
  multi-block responses.
- Metadata-only audit trail (`context_optimize.audit.jsonl`), refusals included.
- Formal test suite in `tests/` (71 tests, stdlib unittest).
