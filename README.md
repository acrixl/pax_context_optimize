# `context_optimize` — model-driven context pruning for Pax

*Version 0.1a*

A Pax plugin that gives the model an `edit_context()` tool: at any step the model can
decide which parts of the current conversation context are no longer relevant and remove
or condense them itself. It also nudges the model to review the context when one step adds
a large amount of tokens, and provides a `/context_optimize` command that forces a review.

All code, docstrings, tool descriptions, and prompts are in English.

---

## Table of contents

- [What it does](#what-it-does)
- [Installation](#installation)
- [The `edit_context` tool](#the-edit_context-tool)
- [The `context_map` tool](#the-context_map-tool)
- [When the model is prompted to review](#when-the-model-is-prompted-to-review)
- [The `/context_optimize` command](#the-context_optimize-command)
- [Guardrails and refusals](#guardrails-and-refusals)
- [Design decisions and why](#design-decisions-and-why)
- [Configuration](#configuration)
- [Possible problems and limitations](#possible-problems-and-limitations)
- [Architecture overview](#architecture-overview)
- [Testing](#testing)

---

## What it does

Long agent runs accumulate context that stops paying for itself:

- long reasoning whose conclusion has already been reached,
- tool results that failed, were useless, or were superseded by later reads,
- whole exchanges belonging to abandoned approaches or stale file versions.

This plugin lets the **model itself** decide, at each step, what to drop:

1. The model calls `edit_context()` with a batch of small, targeted edits.
2. A size trigger advises a review when one step adds more than a configurable fraction
   (default **5%**) of the model's context window.
3. `/context_optimize` makes a review mandatory on the model's next step.

Edits are applied to the live message history, persist for the rest of the run, and are
reported back to the model with an honest receipt (what was applied, what was refused,
how many tokens were saved).

---

## Installation

The plugin is a drop-in file:

```bash
mkdir -p ~/.config/pydantic-ai-pax/plugins
cp context_optimize.py ~/.config/pydantic-ai-pax/plugins/context_optimize.py
```

Then, inside a Pax session:

```text
/plugins reload context_optimize        # if Pax was already running
```

or simply restart Pax. To change settings, re-declare the plugin with JSON:

```text
/plugins add context_optimize /home/you/.config/pydantic-ai-pax/plugins/context_optimize.py:ContextOptimize '{"trigger_fraction": 0.04, "keep_recent_messages": 6}'
```

The module defines exactly one public `Plugin` subclass (`ContextOptimize`), which is what
the drop-in loader requires. Its settings model (`ContextOptimizeSettings`) is discovered
from the `Plugin[...]` type parameter, so the JSON above is validated at load time.

---

## The `edit_context` tool

```python
edit_context(reason: str, edits: list[Edit]) -> str
```

`edits` is a discriminated union on `action`, with three variants:

### `prune_result`

```json
{"action": "prune_result", "tool_call_id": "call_abc", "summary": "Search matched 3 files; irrelevant."}
```

Replaces the content of one tool result with `[pruned] <summary>`. The `ToolCallPart`
stays paired with its (now short) `ToolReturnPart`, so history remains well-formed. The
pruned part is marked in its `metadata` (`context_optimize.pruned`) so other tooling can
recognize it without trusting the visible text.

Only **plain** `ToolReturnPart`s are prunable. Typed structured returns (for example
tool-search discoveries, whose content core re-parses and trusts on every request) are
refused, mirroring the rule the harness's own `ClearToolResults` applies.

The summary **must be shorter** than the original result; otherwise the edit is refused.

### `condense_reasoning`

```json
{"action": "condense_reasoning", "message_index": 3,
 "conclusion": "Use approach A.", "rationale": "It is simpler and matches the existing code."}
```

Replaces the `ThinkingPart`s of one assistant response with a single `TextPart`:

```
[reasoning condensed] <conclusion> Why: <rationale>
```

The decision and its rationale survive; the deliberation itself does not. If the targeted
message has no reasoning parts, or is not an assistant response, the edit is refused.

**Smart mode** (two settings, both on by default) makes condensing provider-safe:

- **Recent-turn protection** (`protect_recent_thinking`, default `2`): a condense on one
  of the most recent N messages is refused — providers that validate thinking-block
  sequences (Anthropic's extended thinking, whose signed blocks must stay intact in the
  newest turns) keep seeing their reasoning. `0` disables the guard.
- **Keep-first** (`thinking_keep_first`, default `true`): when a response carries several
  thinking blocks, the first (signed) one is kept and only the rest are condensed into
  the replacement text. A lone block is sequence-safe to remove, so it condenses fully,
  exactly as before.

### `drop_block`

```json
{"action": "drop_block", "first_index": 4, "last_index": 7, "reason": "Exploration of the abandoned approach B."}
```

Drops a whole range of messages. Indices refer to positions in the history as returned by
`context_map()`. The range must not touch the first message or the protected recent tail,
must not contain user messages, and must not split a tool call from its result.

### Batch semantics

- All edits in one call are validated against **the same snapshot** of the history and
  applied atomically: either the whole batch (minus individually refused edits) lands, or
  nothing does.
- At most **10 edits per call** (`MAX_EDITS_PER_CALL`).
- If the batch's total estimated saving is below `min_saved_tokens` (default 500), the
  whole batch is refused — an optimization with no payoff is worse than none, and refusing
  it teaches the model to make bigger, more meaningful edits.
- At most `max_edits_per_run` (default 3) accepted calls per run.
- The tool return tells the model exactly what happened: applied edits, refusals with
  reasons, tokens saved, and a reminder that **indices have shifted** — call
  `context_map()` again before further index-based edits.

---

## The `context_map` tool

```python
context_map(preview_chars: int = 80) -> str
```

Index-based edits (`condense_reasoning`, `drop_block`) are blind without an addressing
scheme: message indices are not visible to the model anywhere else. `context_map()` lists
the history one line per message:

```
[0] user message, ~1250 tokens 'Fix the login bug...'
[1] assistant response (parts: tool_call, text), ~210 tokens tool_call_ids=['call_abc'] ''
[2] tool results, ~4100 tokens tool_call_ids=['call_abc'] ''
[3] assistant response (parts: thinking, text), ~2300 tokens 'Decision: use approach A.'
```

This gives the model stable references for one edit batch. The system prompt instructs the
model to call `context_map` first whenever its edits need indices or tool call IDs.

---

## When the model is prompted to review

### Automatic size trigger (default: >5% of the window per step)

In `before_model_request`, the capability:

1. estimates the current history size with the harness's `estimate_token_count`
   (provider-anchored accounting, same estimator the built-in compaction triggers use);
2. computes the growth since the previous model request of this run;
3. resolves the model's real context window via `resolve_context_window`, falling back to
   `fallback_context_window` when the model is unknown to the pricing registry;
4. if growth ≥ `trigger_fraction × window`, enqueues a request-scoped notice telling the
   model roughly how much was added and what to look for.

The notice is an `InstructionCapabilityPart` (`ContextOptimizeNotice`, kind
`context_optimize.notice`) enqueued through `ctx.enqueue(..., scope='request')` — the same
mechanism the harness's `WarnNearLimits` uses. Consequences of that choice:

- it reaches the model **in the application's voice**, as a mid-conversation system note,
  not as a fake user message;
- it is **request-scoped**: it does not become a lasting part of the transcript and does
  not invalidate the prompt-cache prefix;
- code can find it later **by type**, never by parsing text.

A cooldown (`advisory_cooldown_steps`, default 3 model requests) prevents nagging: the
notice fires at most once per cooldown window, and any forced review resets it.

The trigger only fires when the history ends on a `ModelRequest` — the only moment a new
model request is actually about to be sent.

### Mandatory review (`/context_optimize`)

See the command section below. It enqueues the same kind of notice, but with `forced=True`
and stronger wording: the model must call `edit_context()` **or explicitly state** that
nothing can be removed.

---

## The `/context_optimize` command

Built with `Command.subcommands`:

| Invocation | Effect |
|---|---|
| `/context_optimize` | Sets the forced flag and submits a review prompt through `host.send_input`, so a turn runs immediately and the model is guaranteed to face the mandatory notice. |
| `/context_optimize status` | Prints the version, settings and session statistics: edits applied, tokens saved, automatic and forced notices. |
| `/context_optimize on` / `off` | Enables or disables the tool and the notices, and **persists** the choice. `off` also clears a pending forced review. |

While disabled, `edit_context` calls are refused with an explanatory message, so the model
learns why nothing happened instead of silently retrying.

**Why `send_input` and not a silent internal turn:** the review prompt is visible in the
transcript as a normal prompt. This keeps the transcript honest (the user sees what
triggered the optimization) and reuses the documented, supported path for driving the
prompt from plugin code. The alternative — a fully invisible forced turn — was rejected;
see [Design decisions](#design-decisions-and-why).

---

## Guardrails and refusals

Every rule below is enforced in `apply_edits`, which is a pure function over the message
list — no run context needed, fully unit-testable:

| Rule | Refusal message (abridged) |
|---|---|
| First message is never dropped | range overlaps the first message |
| Most recent `keep_recent_messages` (default 4) are never dropped | range overlaps the N most recent messages |
| Messages containing a `UserPromptPart` are never dropped | range contains a user message |
| A batch may not drop a message another edit replaces | range overlaps another edit |
| Tool call / result pairing must stay intact | would split a tool call from its result |
| History must not end up ending on an assistant response (unless it already did, mid-run) | would leave the history ending on an assistant response |
| Prune summary must be shorter than the result | summary is not shorter than the result |
| Structured (typed) tool returns are not prunable | structured data that cannot be replaced |
| ≤10 edits per call | too many edits |
| Batch saving ≥ `min_saved_tokens` | would save about N tokens, below the minimum |
| ≤`max_edits_per_run` accepted calls per run | limit reached |
| Unknown `tool_call_id` | no tool result with that ID |
| Malformed edit objects | invalid edit |

Pairing integrity deserves a note: a mid-run history can **legitimately** end on a
response with a pending tool call, or contain a result whose call is not yet visible. The
check therefore compares *newly* unpaired IDs against the pre-edit baseline and refuses
only pairings this batch would newly break. An earlier version checked absolute integrity
and false-refused legal mid-run states — the tests caught it.

---

## Design decisions and why

### 1. Reuse harness primitives instead of reinventing compaction

Pax ships `PruneToolResults`, `ClearToolResults`, `CompactOnRequest`, `WarnNearLimits`,
and the token estimators in `pydantic_ai_harness.compaction`. This plugin borrows their
**patterns** (hook-based application, `ctx.messages[:]` rewrites, request-scoped
capability-part notices, provider-anchored token estimation) but implements its own edit
logic, because the requested feature — a single `edit_context()` tool covering reasoning
condensation, result pruning, and block dropping with model-chosen targets — is not any
one of the existing capabilities, and layering on top of several of them would produce a
confusing tool surface for the model.

### 2. Apply edits in `after_tool_execute`, not deferred to the next request

The harness's `CompactOnRequest` defers compaction to the next `before_model_request`.
This plugin applies edits **immediately** in the `after_tool_execute` hook, following
`PruneToolResults` instead. Reasons:

- The edit is small, synchronous, and validated; there is no summarizer model call to
  schedule.
- Immediate application survives a run that ends or pauses for approval right after the
  tool call — a deferred edit could be lost.
- `PruneToolResults` documents exactly this persistence property for the
  `ctx.messages[:] = ...` rewrite; we inherit the same guarantee.

The work still lives in the **hook**, not in the tool function, because under durable
execution the tool may run in an activity that sees neither the history nor run state.
The tool function is a stub that only carries the argument schema and docstring.

### 3. `context_map` as the addressing scheme

Message indices are invisible to the model otherwise. An earlier design considered
referencing messages by role or recency ("the second-to-last exchange"); that is fragile
and ambiguous. A numbered map costs one cheap tool call and makes indices exact. The
trade-off: indices shift after every applied batch, so the tool receipt explicitly warns
and the system prompt instructs the model to re-map. `prune_result` deliberately addresses
by `tool_call_id`, which is stable and immune to shifting.

### 4. Request-scoped notices instead of injected user messages

Fake user messages pollute the transcript, misattribute instructions to the user, and
break the cached prompt prefix. `InstructionCapabilityPart` with `scope='request'` is the
documented mechanism for "the application tells the model something mid-conversation":
correct voice, no transcript pollution, cache-safe, type-recognizable. This mirrors
`WarnNearLimits` exactly.

### 5. Atomic batches with a minimum payoff

Partial application of a batch would make index reasoning inside the batch ambiguous
(an edit targeting index 7 after index 3 was dropped). Atomicity keeps the model's mental
model simple. The `min_saved_tokens` floor exists because every mid-history edit
invalidates part of the prompt cache (see below); edits that save almost nothing are not
worth that cost, and refusing them nudges the model toward meaningful edits.

### 6. Forced review via `send_input` (visible prompt)

The requirement was "the model must think about removals". A command cannot itself run a
model turn; the documented way to drive a turn from plugin code is `host.send_input`. The
prompt is visible in the transcript — accepted deliberately for honesty and simplicity.
The forced flag additionally guarantees that even if the user types something else first,
the next request still carries the mandatory notice.

### 7. Per-run state isolation via `for_run`, shared session state

`max_edits_per_run` counters and the growth baseline are per-run: `for_run()` returns a
fresh copy. Lifetime statistics (edits, tokens saved, notices) and the forced flag live in
a shared `SessionState` object referenced by every copy, so the plugin's command handlers
and the running capability see the same values.

### 8. English-only code and prompts

Per project instruction, all user-facing strings — tool docstrings (which become the tool
schema the model sees), notices, refusals, the system-prompt section, command output —
are in English. The tool descriptions the model reads are written as instructions to the
model, in the imperative, with explicit rules.

---

## Configuration

Every setting is editable in the **settings menu**: press Enter (or Space) on the plugin
in `/plugins`, press `c` there, or run `/plugins configure context_optimize`. The menu
is declared through Pax's `settings_menu()` extension point using `ModelFieldSource`,
so each row:

- shows its current value and is edited in place (typed text, validated against the
  settings model — `abc` for a float field is rejected with the validation message);
- **saves immediately** through `host.save_settings`, as the user makes each change;
- supports `R` to reset a row to its default;
- the `Enabled` row cycles between `true`/`false` with Space.

When the menu closes, Pax reloads the plugin, so edits take effect from the next step
without a manual restart. The same settings can also be set as JSON when declaring the
plugin (`/plugins add ... '{"trigger_fraction": 0.04}'`, validated at load), and
`/context_optimize on|off` is now just a shortcut that writes the persisted `enabled`
field.

| Setting | Default | Menu row | Meaning |
|---|---|---|---|
| `enabled` | `true` | Enabled | Whether `edit_context` and the review notices are active. Persisted across restarts. |
| `trigger_fraction` | `0.05` | Trigger fraction | Advise a review once one step adds at least this fraction of the context window. |
| `advisory_cooldown_steps` | `3` | Advisory cooldown | Minimum model requests between automatic notices. |
| `min_saved_tokens` | `500` | Minimum saved tokens | Refuse a batch saving less than this estimate. |
| `max_edits_per_run` | `3` | Max edit calls per run | Cap on accepted `edit_context` calls per run; `null` disables. |
| `keep_recent_messages` | `4` | Keep recent messages | Most recent messages `drop_block` may never touch. |
| `protect_recent_thinking` | `2` | Protect recent thinking | Most recent messages whose reasoning `condense_reasoning` may never touch; `0` disables. |
| `thinking_keep_first` | `true` | Keep first thinking block | With several thinking blocks, keep the first one and condense the rest. |
| `fallback_context_window` | harness default | Fallback context window | Window assumed when the model's window cannot be resolved. |
| `optimize_prompt` | (see source) | Forced review prompt | The prompt submitted by bare `/context_optimize`. |

### Persistent statistics

Lifetime counters — edits applied, estimated tokens saved, automatic and forced notices —
are cumulative **across restarts**. They are kept in a small JSON sidecar
(`context_optimize.stats.json`) next to Pax's settings database, or under
`~/.config/pydantic-ai-pax/` when the host has no database, and written atomically
(temp file + rename) after every change. Persistence is best-effort: an unreadable or
unwritable file degrades to memory-only counters, never failing a run. The pending
forced-review flag stays in memory — a review demanded before a restart is not replayed
after it. `/context_optimize status` shows the cumulative totals; the `ctx-opt -Nk tok`
status segment reflects them too, so the plugin's lifetime savings are always visible.

### Audit trail

Every `edit_context` call appends one **metadata-only** record to
`context_optimize.audit.jsonl` beside the statistics sidecar: timestamp, the call's
`reason`, one line per submitted edit (action, target — tool call ID / message index /
range — and its own reason field), and the batch outcome (applied, refused, tokens
saved). The trail records *what was targeted and why*, never conversation content:
conclusions, summaries beyond the reason field, and message text stay out of the file.
Refused and malformed calls are recorded too — the trail doubles as a window into where
guardrails stopped the model. Appends are best-effort and never fail a run.

The plugin's version (`__version__`) is visible in three places: the `/plugins` listing
description (from the class docstring, which `/plugins` reads statically via AST), the
`/context_optimize status` header, and the `ctx-opt v…` status segment, which now shows
right after load — before any edits — so it is always clear which code is running.

---

## Possible problems and limitations

### Prompt-cache invalidation

Any edit that rewrites a message **before** the end of the history invalidates the
provider's prompt cache from that point on: the next request re-processes everything
after the edit. This is inherent to the feature — the whole point is removing stale
mid-history content — but it means:

- edits near the end of the history are cheap; edits early in it cost a cache miss;
- the `min_saved_tokens` floor partially compensates by refusing low-payoff edits;
- the harness documents the same trade-off for `ClearToolResults`.

### Token estimates are estimates

Growth and savings are measured with the harness text estimator, anchored on
provider-reported usage where available. It errs high on dense content but can still
undercount some scripts. The 5% trigger is a heuristic cue, not a hard budget — the
built-in compaction remains the safety net for actually exceeding the window.

### Removing thinking parts is provider-sensitive

`condense_reasoning` drops `ThinkingPart`s. Some providers (notably Anthropic with
extended thinking) attach signatures to thinking blocks and have opinions about their
presence in history. Dropping old, lone blocks entirely is generally accepted practice,
but a provider that strictly validates thinking-block sequences could reject a request.

Since 0.1a this is mitigated by default: the **two most recent messages are protected**
from condensing (`protect_recent_thinking`), and multi-block responses keep their first
(signed) thinking block (`thinking_keep_first`). Both can be loosened in the settings
menu if a deployment proves the guard unnecessary.

### The model can edit badly

The model chooses what to remove, and it can be wrong:

- it may condense reasoning whose details were still needed (the summary is all that
  remains in history);
- it may drop a block that mattered, forcing re-work;
- it may spam edits until the per-run limit.

Mitigations in place: the guardrails table above, the payoff floor, the per-run cap, the
refusal texts that teach, and the fact that removed content still exists in the persisted
step store (searchable via the conversation-history search tooling), so a bad edit is
recoverable at the retrieval level. What is **not** mitigated: a confidently wrong model
can still degrade its own context; the per-run cap bounds the damage per run.

### Index staleness

Indices from `context_map` are valid only until the next applied batch. The receipt warns
about this, but a model that ignores the warning can produce confusing refusals
("index out of range", "overlaps another edit"). Refusals name the problem precisely so
the model can re-map and retry.

### Interaction with built-in compaction

This plugin does not coordinate with the built-in `compaction` plugin's strategies
(`ClearToolResults`, `SummarizingCompaction`, ...). In practice they compose: compaction
rewrites history on its own triggers, and this plugin's edits validate against whatever
the current history is. Two consequences:

- if compaction already removed the target of an edit, the edit is refused
  ("no tool result with that ID") — correct, but the model may need a re-map;
- a compaction can make `tokens_saved` statistics slightly off, since saved tokens are
  measured against the pre-edit snapshot only.

The ordering contract (`CapabilityOrdering`) that `CompactOnRequest` uses to run inside
the automatic compactions was deliberately **not** adopted: this plugin never compacts,
it only prunes, so there is no double-compaction hazard to guard against.

### Mid-run edge cases handled

Discovered through testing and handled explicitly:

- history legitimately ending on a response with a pending tool call (no false refusal);
- results whose call is not yet visible (baseline-based pairing check);
- empty trailing `ModelRequest` (appended by pydantic-ai on empty-response retry) is not
  treated as droppable content that breaks the "ends on request" invariant.

### Not persisted

- The pending forced-review flag lives in memory only: a restart forgets a demanded
  review rather than replaying it into an unrelated conversation. Everything else —
  settings (including `enabled`, since 0.1a) and the cumulative statistics — is saved
  to disk.

---

## Architecture overview

```
context_optimize.py
├── Edit specifications          Pydantic models: PruneResultEdit,
│   (discriminated union)        CondenseReasoningEdit, DropBlockEdit -> EditSpec
├── apply_edits()                Pure function: validate + atomically rewrite a
│                                message list; returns EditOutcome(applied,
│                                refused, saved_tokens, messages)
├── ContextOptimizeNotice        Request-scoped InstructionCapabilityPart
├── SessionState                 Shared lifetime state (forced flag, stats)
├── EditContextCapability        AbstractCapability:
│   ├── get_instructions()       System-prompt section: when and how to edit
│   ├── get_toolset()            edit_context + context_map
│   ├── for_run()                Per-run counter isolation
│   ├── after_tool_execute       Validate + apply edits, receipt or refusal
│   └── before_model_request     Growth trigger + forced/mandatory notices
└── ContextOptimize(Plugin[ContextOptimizeSettings])
    ├── get_capabilities()
    ├── get_commands()           /context_optimize [+ status/on/off]
    └── get_status_segments()    "ctx-opt -Nk tok"
```

Key Pax/harness APIs used (all verified against the installed sources, Pax 0.80.0):

- `AbstractCapability` with `get_toolset`, `get_instructions`, `for_run`,
  `after_tool_execute`, `before_model_request`;
- `Tool(..., tool_kind=ToolKind('context_optimize', 'edit_context'))` — kind-based
  recognition, robust against tool renaming;
- `ctx.messages[:] = ...` persistent history rewrite (the `PruneToolResults` pattern);
- `ctx.enqueue(part, scope='request')` with `InstructionCapabilityPart` +
  `OperatorText`/`OperatorSource` (the `WarnNearLimits` pattern);
- `estimate_token_count` / `estimate_message_tokens` / `resolve_context_window` from
  `pydantic_ai_harness.compaction`;
- `Command.subcommands`, `PluginHost.send_input`, `Plugin[Settings]`,
  `get_status_segments`.

---

## Testing

A stdlib `unittest` suite lives in `tests/` (no pytest needed); see `tests/README.md`
for the layout and how to run it:

```bash
/home/acr/.local/share/uv/tools/pydantic-ai-pax/bin/python -m unittest discover -t . -s tests -v
```

Coverage (71 tests, all passing):

- **Edit logic** (`apply_edits`): condense variants (single/multi-block, keep-first,
  protected tail, guards off), prune (content, metadata, unknown ID, not-shorter),
  drop (first message, tail, user message, pairing split/joint, overlap), batch
  semantics (payoff gate, per-call cap, atomicity).
- **Capability**: toolset registration, instructions content, settings validation,
  `after_tool_execute` (apply/refuse/disabled/per-run limit/stats callback),
  `for_run` isolation, `before_model_request` (forced notice, growth advisory,
  cooldown, disabled silence).
- **Commands**: registration, `status`, forced review via `send_input`, `on|off`
  persistence, status segment, settings flow.
- **Settings menu**: full field coverage, validation messages, `apply`/`reset`,
  reload-from-saved-settings.
- **Statistics persistence**: round trip, corrupt files, swallowed write failures,
  memory-only fallback, restart survival, `forced` not persisted.
- **Audit trail**: append/recent round trip, corrupt lines skipped, failures swallowed;
  integration — one metadata-only record per call (no conclusions or message content
  leak), refusals and malformed edits recorded, disabled calls leave no trail.

The suite caught real bugs during development (definition order, over-strict
mid-run guards, unvalidated dict inputs), and encodes the mid-run edge cases as
regression tests.