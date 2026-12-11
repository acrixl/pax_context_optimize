"""`context_optimize` -- (v0.1a) let the model prune its own conversation history.

A Pax plugin giving the model an `edit_context()` tool it can call at any step to
remove or condense parts of the current context that are no longer relevant:

- tool results that were useless, failed, or superseded (`prune_result`),
- long reasoning whose conclusion has already been reached (`condense_reasoning`),
- whole message ranges that the task has moved past (`drop_block`).

A `/context_optimize` command forces a review step, and a size trigger advises the
model to review whenever one step adds more than `trigger_fraction` of the context
window.

Install as a drop-in: copy to ~/.config/pydantic-ai-pax/plugins/context_optimize.py
and run `/plugins reload context_optimize` (or restart Pax).
"""

from __future__ import annotations

__version__ = '0.1a'

import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from pydantic_ai import ToolKind
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext, Tool, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    estimate_message_tokens,
    estimate_token_count,
    resolve_context_window,
)
from pydantic_ai_pax.plugins import Command, FieldRow, ModelFieldSource, Plugin, SettingsMenu

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestContext

EDIT_CONTEXT_KIND = ToolKind('context_optimize', 'edit_context')
"""The kind of the `edit_context` tool, so the capability recognizes it under any name."""

PRUNED_PLACEHOLDER = '[pruned]'
"""Prefix of the content that replaces a pruned tool result."""

PRUNED_METADATA_KEY = 'context_optimize.pruned'
"""Model-invisible `ToolReturnPart.metadata` key marking a result this plugin pruned."""

CONDENSED_PREFIX = '[reasoning condensed]'
"""Prefix of the text part that replaces condensed reasoning."""

MAX_EDITS_PER_CALL = 10
"""Upper bound on the edits one `edit_context` call may carry."""


# ---------------------------------------------------------------------------
# Edit specifications
# ---------------------------------------------------------------------------


class PruneResultEdit(BaseModel):
    """Replace one tool result with a short summary."""

    action: Literal['prune_result']
    tool_call_id: str = Field(description='The ID of the tool call whose result to replace.')
    summary: str = Field(description='What the result contained and anything from it still needed, in a line or two.')


class CondenseReasoningEdit(BaseModel):
    """Replace the reasoning of one response with its conclusion."""

    action: Literal['condense_reasoning']
    message_index: int = Field(description='Index of the assistant response whose reasoning to condense.')
    conclusion: str = Field(description='The decision or result the reasoning led to, stated plainly.')
    rationale: str = Field(description='One short sentence on why this decision was made.')


class DropBlockEdit(BaseModel):
    """Drop a range of messages the task has moved past."""

    action: Literal['drop_block']
    first_index: int = Field(description='First message index to drop (inclusive).')
    last_index: int = Field(description='Last message index to drop (inclusive).')
    reason: str = Field(description='Why this range is no longer needed for the current task.')


EditSpec = Annotated[
    Union[PruneResultEdit, CondenseReasoningEdit, DropBlockEdit],
    FieldInfo(discriminator='action'),
]
"""One atomic edit to the conversation history."""


# ---------------------------------------------------------------------------
# The advisory the capability enqueues mid-conversation
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class ContextOptimizeNotice(InstructionCapabilityPart, namespace='context_optimize', name='notice'):
    """The request-scoped notice `EditContextCapability` enqueues to prompt a review.

    The model finds notices of this kind by type. `forced` marks the notice that
    `/context_optimize` guarantees, which asks for an explicit answer even when
    nothing can be removed.
    """

    forced: bool = False


# ---------------------------------------------------------------------------
# Pure edit application (unit-testable, no run context needed)
# ---------------------------------------------------------------------------


@dataclass
class EditOutcome:
    """What applying a batch of edits produced."""

    messages: list[ModelMessage]
    applied: list[str]
    refused: list[str]
    saved_tokens: int


def _has_user_prompt(message: ModelMessage) -> bool:
    return isinstance(message, ModelRequest) and any(
        isinstance(part, UserPromptPart) for part in message.parts
    )


def _unpaired_ids(messages: Sequence[ModelMessage]) -> set[str]:
    """Tool call IDs without a result, and results without a call.

    Calls in the latest response are exempt: its results arrive in the next request, which
    is normal mid-run state.
    """
    last_response = max(
        (index for index, message in enumerate(messages) if isinstance(message, ModelResponse)),
        default=-1,
    )
    calls = {
        part.tool_call_id
        for index, message in enumerate(messages)
        if isinstance(message, ModelResponse) and index != last_response
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    returns = {
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    return calls ^ returns


def _pairing_intact(messages: Sequence[ModelMessage]) -> bool:
    return not _unpaired_ids(messages)


def _is_prunable(part: ToolReturnPart) -> bool:
    """Plain tool results only; typed structured returns are re-parsed by core and left alone."""
    return type(part) is ToolReturnPart


def _pruned_content(summary: str) -> str:
    return f'{PRUNED_PLACEHOLDER} {summary}'


def apply_edits(
    messages: Sequence[ModelMessage],
    edits: Sequence[EditSpec],
    *,
    keep_recent: int,
    min_saved_tokens: int,
    tokenizer: Any = None,
    protect_recent_thinking: int = 2,
    thinking_keep_first: bool = True,
) -> EditOutcome:
    """Validate *edits* against the *messages* snapshot and apply the whole batch at once.

    The batch is atomic: when the total saving is below `min_saved_tokens`, nothing is
    applied. Indices refer to positions in *messages* as of the call, so all edits are
    validated against the same snapshot and combined into one rebuilt list.
    """
    applied: list[str] = []
    refused: list[str] = []
    if not edits:
        return EditOutcome(list(messages), applied, ['No edits were provided.'], 0)
    if len(edits) > MAX_EDITS_PER_CALL:
        return EditOutcome(list(messages), applied, [f'Too many edits: at most {MAX_EDITS_PER_CALL} per call.'], 0)

    # Accept validated models or raw dicts, so a hand-built batch works the same as a tool call.
    adapter: TypeAdapter[Any] = TypeAdapter(EditSpec)
    validated: list[EditSpec] = []
    for raw in edits:
        try:
            validated.append(adapter.validate_python(raw))
        except ValidationError as exc:
            refused.append(f'Invalid edit: {exc.errors()[0]["msg"]}')
    edits = validated
    if not edits:
        return EditOutcome(list(messages), applied, refused, 0)

    per_message = estimate_message_tokens(messages, tokenizer)
    total_tokens = sum(per_message)
    protected_from = len(messages) - max(keep_recent, 0)

    dropped: set[int] = set()
    replaced: dict[int, ModelMessage] = {}
    seen_call_ids: set[str] = set()

    for edit in edits:
        match edit:
            case PruneResultEdit(tool_call_id=call_id, summary=summary):
                found = [
                    (index, part)
                    for index, message in enumerate(messages)
                    if isinstance(message, ModelRequest)
                    for part in message.parts
                    if isinstance(part, ToolReturnPart) and part.tool_call_id == call_id
                ]
                if not found:
                    refused.append(f'prune_result: no tool result with ID {call_id!r} in the history.')
                    continue
                index, part = found[-1]
                if index in dropped:
                    refused.append(f'prune_result: the result of {call_id!r} sits in a range being dropped.')
                    continue
                if not _is_prunable(part):
                    refused.append(f'prune_result: the result of {call_id!r} is structured data that cannot be replaced.')
                    continue
                metadata = part.metadata
                if metadata is None or isinstance(metadata, dict):
                    metadata = {**(metadata or {}), PRUNED_METADATA_KEY: True}
                else:
                    refused.append(f'prune_result: the result of {call_id!r} cannot be marked and is left alone.')
                    continue
                content = _pruned_content(summary)
                if len(content) >= len(str(part.content)):
                    refused.append(f'prune_result: the summary for {call_id!r} is not shorter than the result.')
                    continue
                new_part = replace(part, content=content, metadata=metadata)
                replaced[index] = replace(messages[index], parts=[new_part if p is part else p for p in messages[index].parts])
                seen_call_ids.add(call_id)
                applied.append(f'prune_result {call_id}')

            case CondenseReasoningEdit(message_index=index, conclusion=conclusion, rationale=rationale):
                if not 0 <= index < len(messages):
                    refused.append(f'condense_reasoning: index {index} is out of range.')
                    continue
                message = messages[index]
                if not isinstance(message, ModelResponse):
                    refused.append(f'condense_reasoning: message {index} is not an assistant response.')
                    continue
                # Providers that validate thinking-block sequences (Anthropic's extended
                # thinking) need the reasoning of the newest turns intact; refuse there.
                if protect_recent_thinking and index >= len(messages) - protect_recent_thinking:
                    refused.append(
                        f'condense_reasoning: message {index} is among the {protect_recent_thinking} '
                        'most recent messages, whose reasoning is kept intact for the provider.'
                    )
                    continue
                thinking = [p for p in message.parts if isinstance(p, ThinkingPart)]
                if not thinking:
                    refused.append(f'condense_reasoning: message {index} has no reasoning to condense.')
                    continue
                if index in dropped:
                    refused.append(f'condense_reasoning: message {index} sits in a range being dropped.')
                    continue
                text = TextPart(content=f'{CONDENSED_PREFIX} {conclusion} Why: {rationale}')
                # Smart condense: with several thinking blocks, keep the first one so the
                # response's signed head stays intact, and condense the rest into one text.
                # A lone block is sequence-safe to remove, so it condenses like before.
                keep_head = thinking_keep_first and len(thinking) > 1
                parts: list[Any] = []
                inserted = False
                for part in message.parts:
                    if isinstance(part, ThinkingPart):
                        if keep_head and part is thinking[0]:
                            parts.append(part)
                        elif not inserted:
                            parts.append(text)
                            inserted = True
                    else:
                        parts.append(part)
                replaced[index] = replace(message, parts=parts)
                applied.append(f'condense_reasoning {index}')

            case DropBlockEdit(first_index=first, last_index=last, reason=reason):
                if first < 1 or last < first or last >= protected_from:
                    refused.append(
                        f'drop_block: indices {first}..{last} overlap the first message or the '
                        f'{max(keep_recent, 0)} most recent messages, which are always kept.'
                    )
                    continue
                block = list(range(first, last + 1))
                if any(_has_user_prompt(messages[i]) for i in block):
                    refused.append(f'drop_block: the range {first}..{last} contains a user message, which is never dropped.')
                    continue
                if any(i in replaced for i in block):
                    refused.append(f'drop_block: the range {first}..{last} overlaps another edit; drop whole untouched messages.')
                    continue
                dropped.update(block)
                applied.append(f'drop_block {first}..{last}')

    if not applied:
        return EditOutcome(list(messages), applied, refused, 0)

    # Rebuild in one pass so replacements keep their original positions.
    before_unpaired = _unpaired_ids(messages)
    kept = [replaced.get(index, message) for index, message in enumerate(messages) if index not in dropped]

    if _unpaired_ids(kept) - before_unpaired:
        # Only newly broken pairings refuse the batch; a history that was already unpaired
        # mid-run (a call whose result is still pending) stays as it was.
        refused.append('drop_block: the edit would split a tool call from its result; the batch was not applied.')
        return EditOutcome(list(messages), [], refused, 0)
    # A history mid-run may already end on a response with a pending call; only a *newly*
    # response-ending history is refused, since the next request must end on a request.
    already_ended_on_response = bool(messages) and isinstance(messages[-1], ModelResponse)
    if dropped and kept and isinstance(kept[-1], ModelResponse) and not already_ended_on_response:
        refused.append('drop_block: the edit would leave the history ending on an assistant response; the batch was not applied.')
        return EditOutcome(list(messages), [], refused, 0)

    saved = total_tokens - estimate_token_count(kept, tokenizer)
    if saved < min_saved_tokens:
        refused.append(
            f'The edits would save about {saved} tokens, below the minimum of {min_saved_tokens}; '
            'nothing was applied. Prefer edits with a larger payoff.'
        )
        return EditOutcome(list(messages), [], refused, 0)

    return EditOutcome(kept, applied, refused, saved)


@dataclass
class SessionState:
    """Lifetime state shared between the plugin, its command handlers, and per-run capability copies."""

    forced: bool = False
    """Whether `/context_optimize` demanded a mandatory review on the next model request."""

    edits_applied: int = 0
    """Individual edits applied; a cumulative counter, persisted across restarts."""

    tokens_saved: int = 0
    """Estimated tokens saved; a cumulative counter, persisted across restarts."""

    advisories: int = 0
    """Automatic review notices enqueued; a cumulative counter, persisted across restarts."""

    forced_notices: int = 0
    """Mandatory review notices enqueued; a cumulative counter, persisted across restarts."""


# ---------------------------------------------------------------------------
# The capability
# ---------------------------------------------------------------------------


async def _edit_context(reason: str, edits: list[EditSpec]) -> str:
    """Remove or condense parts of the conversation history that the current task no longer needs.

    Call this proactively whenever part of the history has become stale: reasoning that
    already produced its decision, tool results that were useless or superseded, or whole
    exchanges the task has moved past. Call `context_map` first when you need message
    indices or tool call IDs.

    Args:
        reason: Why you are editing the context now, in one sentence.
        edits: The edits to apply. Each one must be smaller in payoff than what it
            replaces, and the batch as a whole must save a meaningful amount of context.
    """
    del reason, edits
    return 'Edits recorded.'


async def _context_map(ctx: RunContext[AgentDepsT], preview_chars: int = 80) -> str:
    """List the current conversation history with the indices `edit_context` edits refer to.

    Each line shows the message index, its kind, an estimated token count, the tool call
    IDs it carries, and a short preview. Indices are only valid until the next edit.

    Args:
        preview_chars: Maximum preview length per message.
    """
    messages = list(ctx.messages)
    per_message = estimate_message_tokens(messages)
    lines = []
    for index, (message, tokens) in enumerate(zip(messages, per_message, strict=True)):
        if isinstance(message, ModelResponse):
            kinds = [part.part_kind for part in message.parts]
            call_ids = [part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)]
            preview = next(
                (str(part.content)[:preview_chars] for part in message.parts if isinstance(part, TextPart)),
                '',
            )
            label = f'assistant response (parts: {", ".join(kinds)})'
        elif isinstance(message, ModelRequest):
            if any(isinstance(part, UserPromptPart) for part in message.parts):
                label = 'user message'
                preview = next(
                    (str(part.content)[:preview_chars] for part in message.parts if isinstance(part, UserPromptPart)),
                    '',
                )
                call_ids = []
            else:
                label = 'tool results'
                call_ids = [
                    part.tool_call_id for part in message.parts if isinstance(part, ToolReturnPart)
                ]
                preview = ''
        else:  # pragma: no cover - defensive
            label = type(message).__name__
            call_ids = []
            preview = ''
        ids = f' tool_call_ids={call_ids}' if call_ids else ''
        lines.append(f'[{index}] {label}, ~{tokens} tokens,{ids} {preview!r}')
    return '\n'.join(lines)


@dataclass
class EditContextCapability(AbstractCapability[AgentDepsT]):
    """Give the model an `edit_context` tool to prune its own history, plus a size-triggered review cue.

    The tool applies edits to `ctx.messages` as soon as the call is accepted, in an
    `after_tool_execute` hook, so the rewrite holds even when the run then ends or pauses
    for an approval, and it persists in the run's message history as a cleared result does.
    Tool calls stay paired with their results; the first message, user messages, and the
    most recent exchanges are never dropped.

    In `before_model_request`, when one step has added more than `trigger_fraction` of
    the model's context window, a request-scoped notice prompts the model to review the
    history with `edit_context`. `/context_optimize` forces such a review through the
    shared session state.
    """

    trigger_fraction: float = 0.05
    """Advise a review once one step adds at least this fraction of the context window."""

    advisory_cooldown_steps: int = 3
    """Minimum number of model requests between two automatic review notices."""

    min_saved_tokens: int = 500
    """Refuse a batch of edits whose total saving is below this estimate."""

    max_edits_per_run: int = 3
    """Refuse `edit_context` calls once this many were accepted in the run. `None` disables the cap."""

    keep_recent_messages: int = 4
    """Number of most recent messages `drop_block` may never touch."""

    fallback_context_window: int = DEFAULT_CONTEXT_WINDOW
    """Window assumed when the request's model has no resolvable context window."""

    tokenizer: Any = field(default=None, repr=False, compare=False)
    """Optional token counter; defaults to the built-in text estimate."""

    protect_recent_thinking: int = 2
    """Number of most recent messages whose thinking blocks are never condensed."""

    thinking_keep_first: bool = True
    """Keep the first thinking block of a multi-block response when condensing the rest."""

    enabled: bool = True
    """Whether the tool and the notices are active; `/context_optimize off` clears this."""

    id: str | None = field(default='context_optimize', kw_only=True)

    session: SessionState = field(default_factory=SessionState, repr=False, compare=False)
    """State shared with the plugin (and with per-run copies): forced flag and lifetime stats."""

    on_stats_changed: Callable[[], None] | None = field(default=None, kw_only=True, repr=False, compare=False)
    """Called after every lifetime-counter change so the plugin can persist them."""

    on_audit: Callable[[dict], None] | None = field(default=None, kw_only=True, repr=False, compare=False)
    """Called once per edit_context call with an audit record, so the plugin can append it."""

    _accepted: int = field(default=0, init=False, repr=False, compare=False)
    _last_total: int | None = field(default=None, init=False, repr=False, compare=False)
    _steps_since_notice: int = field(default=0, init=False, repr=False, compare=False)

    _toolset: FunctionToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not 0 < self.trigger_fraction < 1:
            raise ValueError('trigger_fraction must be between 0 and 1.')
        if self.advisory_cooldown_steps < 0:
            raise ValueError('advisory_cooldown_steps must not be negative.')
        if self.keep_recent_messages < 0:
            raise ValueError('keep_recent_messages must not be negative.')
        if self.max_edits_per_run is not None and self.max_edits_per_run < 1:
            raise ValueError('max_edits_per_run must be positive or None.')
        if self.protect_recent_thinking < 0:
            raise ValueError('protect_recent_thinking must not be negative.')

    def _note_stats(self) -> None:
        """Tell the plugin the lifetime counters changed; persistence never breaks a run."""
        if self.on_stats_changed is not None:
            self.on_stats_changed()

    @staticmethod
    def _edit_audit_line(edit: Any) -> dict:
        """Metadata-only audit line for one submitted edit: what it targets and why."""
        if isinstance(edit, dict):
            try:
                edit = TypeAdapter(EditSpec).validate_python(edit)
            except (ValidationError, TypeError):
                return {'action': 'invalid', 'target': '', 'reason': ''}
        match edit:
            case PruneResultEdit(tool_call_id=call_id, summary=summary):
                return {'action': 'prune_result', 'target': call_id, 'reason': summary}
            case CondenseReasoningEdit(message_index=index, rationale=rationale):
                return {'action': 'condense_reasoning', 'target': str(index), 'reason': rationale}
            case DropBlockEdit(first_index=first, last_index=last, reason=edit_reason):
                return {'action': 'drop_block', 'target': f'{first}..{last}', 'reason': edit_reason}
            case _:
                return {'action': 'unknown', 'target': '', 'reason': ''}

    def _note_audit(self, reason: str, edits: Sequence[Any], outcome: EditOutcome) -> None:
        """Record one edit_context call in the audit trail; never breaks a run."""
        if self.on_audit is None:
            return
        self.on_audit(
            {
                'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'reason': reason,
                'edits': [self._edit_audit_line(edit) for edit in edits],
                'applied': len(outcome.applied),
                'refused': len(outcome.refused),
                'saved_tokens': outcome.saved_tokens,
            }
        )

    # -- contribution --

    def get_instructions(self) -> str:
        """The system prompt section describing the tool and when to use it."""
        return (
            '## Context hygiene: `edit_context`\n\n'
            'You can remove parts of the conversation history that the current task no longer '
            'needs, by calling `edit_context`. Review the history as you work and edit it when:\n\n'
            '- A line of reasoning reached a decision: keep the decision and one sentence on '
            'why it was made (`condense_reasoning`), and drop the deliberation itself.\n'
            '- A tool call failed, or its result was useless or has been superseded '
            '(`prune_result`): replace it with a one-line summary of what it contained.\n'
            '- A whole exchange belongs to an abandoned approach or a stale file version '
            '(`drop_block`): drop the range once the task has moved past it.\n'
            f'- Since your last step, roughly {self.trigger_fraction:.0%} of the context window '
            'was added: treat that as a cue to prune.\n\n'
            'Rules:\n'
            '- Call `context_map` first whenever your edits need message indices or tool call IDs.\n'
            '- Never plan to remove user messages, the original task statement, or the most '
            'recent exchanges; the tool refuses them anyway.\n'
            '- Summaries must be honest and shorter than what they replace: the decision and '
            'its rationale, not a paraphrase of the reasoning.\n'
            '- Prefer several small targeted edits over one large `drop_block`.\n'
            '- Name a concrete reason tied to the current task in every edit.\n'
            '- If nothing is worth removing, do not call the tool: an empty optimization is '
            'worse than none.\n'
            '- When a call is refused, read the reason and adjust; the refusal text tells you '
            'what violated a rule.\n'
        )

    def get_toolset(self) -> FunctionToolset[AgentDepsT] | None:
        """Register the `edit_context` and `context_map` tools."""
        if self._toolset is None:
            tools = [
                Tool(_edit_context, name='edit_context', tool_kind=EDIT_CONTEXT_KIND),
                Tool(_context_map, name='context_map'),
            ]
            self._toolset = FunctionToolset(tools, id=self.id or 'context_optimize')
        return self._toolset

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> EditContextCapability[AgentDepsT]:
        """Return a copy with per-run counters reset; session state stays shared by reference."""
        clone = replace(self)
        clone._toolset = self._toolset
        clone._accepted = 0
        clone._last_total = None
        clone._steps_since_notice = 0
        return clone

    # -- run hooks --

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: Any,
        result: Any,
    ) -> Any:
        """Validate and apply an `edit_context` call, or answer with the reason it was refused.

        The work happens here rather than in the tool function: under durable execution the
        tool can run in an activity that sees neither the message history nor this run's state.
        """
        if tool_def.tool_kind != EDIT_CONTEXT_KIND.id:
            return result
        if not self.enabled:
            return 'Not applied: context optimization is currently disabled (/context_optimize on re-enables it).'
        if self.max_edits_per_run is not None and self._accepted >= self.max_edits_per_run:
            return (
                f'Not applied: the limit of {self.max_edits_per_run} context edits for this run '
                'has been reached.'
            )

        edits: list[EditSpec] = list(args['edits'])
        outcome = apply_edits(
            ctx.messages,
            edits,
            keep_recent=self.keep_recent_messages,
            min_saved_tokens=self.min_saved_tokens,
            tokenizer=self.tokenizer,
            protect_recent_thinking=self.protect_recent_thinking,
            thinking_keep_first=self.thinking_keep_first,
        )
        self._note_audit(str(args.get('reason', '')), edits, outcome)
        if not outcome.applied:
            return 'Not applied: ' + ' '.join(outcome.refused)

        ctx.messages[:] = outcome.messages
        self._accepted += 1
        self.session.edits_applied += len(outcome.applied)
        self.session.tokens_saved += outcome.saved_tokens
        self._note_stats()
        report = [f'Applied {len(outcome.applied)} edit(s), saving about {outcome.saved_tokens} tokens.']
        if outcome.refused:
            report.append('Refused: ' + ' '.join(outcome.refused))
        report.append('Indices have shifted: call context_map again before further index-based edits.')
        return ' '.join(report)

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Enqueue a review notice when a step grew the context too much, or when forced.

        Enqueued from `before_model_request`, the notice goes into this request and into the
        run's history as a request-scoped part, so the cached prefix stays valid.
        """
        if not self.enabled:
            return request_context
        self._steps_since_notice += 1
        messages = list(request_context.messages)
        total = estimate_token_count(messages, self.tokenizer)
        growth = 0 if self._last_total is None else total - self._last_total
        self._last_total = total

        if not messages or not isinstance(messages[-1], ModelRequest):
            return request_context

        forced = self.session.forced
        if forced:
            self.session.forced = False
            self.session.forced_notices += 1
            self._note_stats()
            ctx.enqueue(
                ContextOptimizeNotice(
                    content=OperatorText(
                        'MANDATORY: a context optimization was requested. Review the conversation '
                        'history now and call edit_context() with every safe removal you can find, '
                        'even if the conclusion is that nothing can be removed -- in that case say so '
                        'explicitly in your reply. Prefer condense_reasoning and prune_result over '
                        'drop_block.'
                    ),
                    source=OperatorSource(),
                    scope='request',
                    forced=True,
                )
            )
            self._steps_since_notice = 0
            return request_context

        if self._steps_since_notice < self.advisory_cooldown_steps:
            return request_context
        window = resolve_context_window(request_context.model) or self.fallback_context_window
        if growth < self.trigger_fraction * window:
            return request_context

        self._steps_since_notice = 0
        self.session.advisories += 1
        self._note_stats()
        ctx.enqueue(
            ContextOptimizeNotice(
                content=OperatorText(
                    f'Your last step added about {growth:,} tokens, roughly '
                    f'{growth / window:.0%} of the context window. Review the history and '
                    'consider calling edit_context() to remove reasoning that already reached its '
                    'conclusion, tool results that were useless or superseded, and exchanges the '
                    'task has moved past. Skip it if nothing is worth removing.'
                ),
                source=OperatorSource(),
                scope='request',
            )
        )
        return request_context


# ---------------------------------------------------------------------------
# The plugin
# ---------------------------------------------------------------------------


class ContextOptimizeSettings(BaseModel):
    """Settings for the `context_optimize` plugin, set as JSON with `/plugins add` or the settings menu."""

    enabled: bool = True
    trigger_fraction: float = 0.05
    advisory_cooldown_steps: int = 3
    min_saved_tokens: int = 500
    max_edits_per_run: int = 3
    keep_recent_messages: int = 4
    fallback_context_window: int = DEFAULT_CONTEXT_WINDOW
    protect_recent_thinking: int = 2
    thinking_keep_first: bool = True
    optimize_prompt: str = (
        '[context-optimize] Review the conversation history so far and call edit_context() '
        'with every safe removal: reasoning that already reached its conclusion, tool results '
        'that were useless or superseded, exchanges the task has moved past. If nothing can be '
        'removed, say so explicitly.'
    )


# Rows for the settings menu in /plugins; each key matches a ContextOptimizeSettings field.
_SETTING_ROWS: tuple[FieldRow, ...] = (
    FieldRow(
        key='enabled',
        label='Enabled',
        description='Whether edit_context and the review notices are active.',
        default='true',
        choices=('true', 'false'),
    ),
    FieldRow(
        key='trigger_fraction',
        label='Trigger fraction',
        description='Advise a review once one step adds this fraction of the context window.',
        default='0.05',
    ),
    FieldRow(
        key='advisory_cooldown_steps',
        label='Advisory cooldown (steps)',
        description='Minimum model requests between automatic review notices.',
        default='3',
    ),
    FieldRow(
        key='min_saved_tokens',
        label='Minimum saved tokens',
        description='Refuse an edit batch that would save less than this estimate.',
        default='500',
    ),
    FieldRow(
        key='max_edits_per_run',
        label='Max edit calls per run',
        description='Cap on accepted edit_context calls per run; null allows unlimited.',
        default='3',
    ),
    FieldRow(
        key='keep_recent_messages',
        label='Keep recent messages',
        description='Most recent messages that drop_block may never touch.',
        default='4',
    ),
    FieldRow(
        key='fallback_context_window',
        label='Fallback context window',
        description='Window assumed when the model\'s real window cannot be resolved.',
        default=str(DEFAULT_CONTEXT_WINDOW),
    ),
    FieldRow(
        key='protect_recent_thinking',
        label='Protect recent thinking',
        description='Most recent messages whose reasoning is never condensed; 0 disables.',
        default='2',
    ),
    FieldRow(
        key='thinking_keep_first',
        label='Keep first thinking block',
        description='With several thinking blocks, keep the first one and condense the rest.',
        default='true',
        choices=('true', 'false'),
    ),
    FieldRow(
        key='optimize_prompt',
        label='Forced review prompt',
        description='The prompt submitted by a bare /context_optimize.',
        default='(the built-in review prompt)',
    ),
)


@dataclass
class StatsStore:
    """Lifetime statistics kept in a JSON sidecar beside Pax's settings database.

    Persistence is best-effort: a missing, unreadable, or unwritable file degrades to
    memory-only counters rather than failing a run.
    """

    path: Path | None = None

    def load(self) -> dict[str, int]:
        """The saved counters; empty when nothing was saved or the file cannot be read."""
        if self.path is None:
            return {}
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {key: value for key, value in data.items() if isinstance(value, int)}

    def save(self, session: SessionState) -> None:
        """Atomically write the current counters; ignore failures, the run continues."""
        if self.path is None:
            return
        payload = json.dumps(
            {
                'edits_applied': session.edits_applied,
                'tokens_saved': session.tokens_saved,
                'advisories': session.advisories,
                'forced_notices': session.forced_notices,
            },
            indent=2,
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + '.tmp')
            tmp.write_text(payload, encoding='utf-8')
            tmp.replace(self.path)
        except OSError:
            pass


@dataclass
class AuditLog:
    """Append-only JSONL trail of edit_context calls: metadata and reasons, never content.

    One line per call, so "what was removed and why" is reconstructable after the fact
    without the file growing with conversation content. Like StatsStore, persistence is
    best-effort: failures degrade to no trail rather than failing a run.
    """

    path: Path | None = None

    def append(self, record: dict) -> None:
        """Add one record; ignore failures, the run continues."""
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        except OSError:
            pass

    def recent(self, count: int = 10) -> list[dict]:
        """The last `count` readable records; unparseable lines are skipped."""
        if self.path is None:
            return []
        try:
            lines = self.path.read_text(encoding='utf-8').splitlines()
        except OSError:
            return []
        records: list[dict] = []
        for line in lines[-count:]:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        return records


class ContextOptimize(Plugin[ContextOptimizeSettings]):
    """context_optimize v0.1a: model-driven context pruning -- the edit_context tool, review triggers, and /context_optimize.

    The version literal above is what /plugins shows: the listing reads docstrings
    statically via AST, without running the module, so it cannot interpolate
    __version__. Keep the two in sync when bumping the version.
    """

    _capability: EditContextCapability | None = None
    _store: StatsStore | None = None
    _audit: AuditLog | None = None

    def _sidecar_base(self) -> Path | None:
        """Directory for the plugin's sidecar files: beside the settings database, or the config dir."""
        database = getattr(self.host, 'settings_database', None)
        if database is not None:
            return Path(database).parent
        fallback = Path.home() / '.config' / 'pydantic-ai-pax'
        return fallback if fallback.is_dir() else None

    def _stats_store(self) -> StatsStore:
        """The statistics sidecar beside the settings database."""
        if self._store is None:
            base = self._sidecar_base()
            self._store = StatsStore(None if base is None else base / 'context_optimize.stats.json')
        return self._store

    def _audit_log(self) -> AuditLog:
        """The audit trail beside the statistics sidecar."""
        if self._audit is None:
            base = self._sidecar_base()
            self._audit = AuditLog(None if base is None else base / 'context_optimize.audit.jsonl')
        return self._audit

    def _ensure_capability(self) -> EditContextCapability:
        if self._capability is None:
            settings = self.settings
            store = self._stats_store()
            saved = store.load()
            session = SessionState(
                edits_applied=saved.get('edits_applied', 0),
                tokens_saved=saved.get('tokens_saved', 0),
                advisories=saved.get('advisories', 0),
                forced_notices=saved.get('forced_notices', 0),
            )
            self._capability = EditContextCapability(
                enabled=settings.enabled,
                trigger_fraction=settings.trigger_fraction,
                advisory_cooldown_steps=settings.advisory_cooldown_steps,
                min_saved_tokens=settings.min_saved_tokens,
                max_edits_per_run=settings.max_edits_per_run,
                keep_recent_messages=settings.keep_recent_messages,
                fallback_context_window=settings.fallback_context_window,
                protect_recent_thinking=settings.protect_recent_thinking,
                thinking_keep_first=settings.thinking_keep_first,
                session=session,
                on_stats_changed=lambda: store.save(session),
                on_audit=lambda record: self._audit_log().append(record),
            )
        return self._capability

    def get_capabilities(self) -> Sequence[Any]:
        return (self._ensure_capability(),)

    def get_commands(self) -> Sequence[Command]:
        return (
            Command.subcommands(
                'context_optimize',
                'Force a context review by the model, or show or change optimization settings',
                {
                    'status': self._status,
                    'off': lambda: self._set_enabled(False),
                    'on': lambda: self._set_enabled(True),
                },
                default=self._force_review,
            ),
        )

    def get_status_segments(self) -> Sequence[Any]:
        def segment() -> str:
            # Always show the plugin version so it is visible which code is loaded;
            # the savings counter is appended once any edits have been applied.
            saved = self._capability.session.tokens_saved if self._capability else 0
            base = f'ctx-opt v{__version__}'
            if saved <= 0:
                return base
            saved_part = f'-{saved // 1000}k tok' if saved >= 1000 else f'-{saved} tok'
            return f'{base} {saved_part}'

        return (segment,)

    # -- command handlers --

    def _force_review(self) -> str:
        capability = self._ensure_capability()
        capability.enabled = True
        capability.session.forced = True
        self.host.send_input(self.settings.optimize_prompt)
        return (
            'Context optimization requested: a review is enforced on the model\'s next step. '
            'It will call edit_context() or state that nothing can be removed.'
        )

    def _status(self) -> str:
        capability = self._ensure_capability()
        session = capability.session
        state = 'on' if capability.enabled else 'off'
        return (
            f'context_optimize v{__version__}: {state}\n'
            f'- trigger: a step adding >= {capability.trigger_fraction:.0%} of the context window '
            f'prompts a review (cooldown {capability.advisory_cooldown_steps} steps)\n'
            f'- limits: min {capability.min_saved_tokens} tokens saved per batch, '
            f'{capability.max_edits_per_run} edit calls per run, '
            f'{capability.keep_recent_messages} recent messages always kept, '
            f'{capability.protect_recent_thinking} recent messages\' reasoning protected from condensing\n'
            f'- totals (persisted): {session.edits_applied} edits applied, ~{session.tokens_saved:,} tokens saved, '
            f'{session.advisories} auto notices, {session.forced_notices} forced reviews'
        )

    def _set_enabled(self, enabled: bool) -> str:
        capability = self._ensure_capability()
        capability.enabled = enabled
        capability.session.forced = False
        # Persist the toggle like the settings menu does, so it survives a restart.
        self.host.save_settings(self.current_settings().model_copy(update={'enabled': enabled}))
        return f'context_optimize {"enabled" if enabled else "disabled"} (saved).'

    # -- settings menu --

    def settings_menu(self) -> SettingsMenu:
        """Every setting is editable in the /plugins settings menu and saved immediately.

        Pax reloads the plugin when the menu closes, so edits take effect from the next
        step without a manual restart; /plugins configure context_optimize opens it too.
        """
        return SettingsMenu(
            source=ModelFieldSource(
                self.host,
                ContextOptimizeSettings,
                title=f'context_optimize v{__version__} settings',
                rows=lambda: _SETTING_ROWS,
            ),
        )