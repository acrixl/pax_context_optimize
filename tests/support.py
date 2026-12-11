"""Shared helpers for the context_optimize tests.

Everything here runs against the plugin module in the repository root and the
installed pydantic-ai / pydantic-ai-harness packages; no Pax host or network is
needed, so the suite runs under the plain uv tool interpreter:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import context_optimize as plugin  # noqa: E402
from pydantic_ai.messages import (  # noqa: E402
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

BIG = 'reasoning ' * 600
"""A thinking block large enough to clear the minimum-payoff gate comfortably."""


def thinking_response(*texts: str) -> ModelResponse:
    """An assistant response with one thinking block followed by text parts."""
    return ModelResponse(parts=[ThinkingPart(content=BIG), *(TextPart(content=t) for t in texts)])


def build_history() -> list:
    """A six-message history: user, response, user, multi-thinking response, user, response.

    Indices: 0..5. The two most recent messages (4, 5) are the default protected tail.
    """
    return [
        ModelRequest(parts=[UserPromptPart(content='task')]),
        thinking_response('a'),
        ModelRequest(parts=[UserPromptPart(content='go')]),
        ModelResponse(parts=[ThinkingPart(content=BIG), ThinkingPart(content=BIG), TextPart(content='b')]),
        ModelRequest(parts=[UserPromptPart(content='more')]),
        thinking_response('c'),
    ]


def call_result_history() -> list:
    """A history with one assistant tool call and its plain result in a ModelRequest."""
    return [
        ModelRequest(parts=[UserPromptPart(content='task')]),
        ModelResponse(parts=[ToolCallPart(tool_name='grep', tool_call_id='call_a'), TextPart(content='x')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='grep', tool_call_id='call_a', content='big ' * 1200)]),
    ]


def part_kinds(message) -> list[str]:
    """The part type names of one message, for structural assertions."""
    return [type(p).__name__ for p in message.parts]


class FakeHost:
    """The PluginHost surface the plugin and its settings menu use."""

    def __init__(self, settings: dict | None = None, database: Path | None = None) -> None:
        self.settings_database = database
        self._saved: dict = dict(plugin.ContextOptimizeSettings().model_dump())
        if settings:
            self._saved.update(settings)
        self.sent: list[str] = []

    def settings(self, model, /, *, requires=None):
        return model.model_validate(self._saved)

    def save_settings(self, settings, /) -> None:
        self._saved = dict(type(settings).model_validate(settings.model_dump()).model_dump())

    def send_input(self, text, /, *, images=()) -> None:
        self.sent.append(text)


class FakeCtx:
    """The RunContext surface the capability hooks touch."""

    def __init__(self, messages: list | None = None) -> None:
        self.messages = list(messages or [])
        self.enqueued: list = []

    def enqueue(self, part) -> None:
        self.enqueued.append(part)


class FakeToolDef:
    """A ToolDefinition stub carrying only the tool_kind the hook checks."""

    def __init__(self, kind: str) -> None:
        self.tool_kind = kind


class FakeRequestContext:
    """The ModelRequestContext surface before_model_request reads."""

    def __init__(self, messages: list, model=None) -> None:
        self.messages = list(messages)
        self.model = model


def make_plugin(host: FakeHost | None = None, **settings) -> plugin.ContextOptimize:
    """Build a plugin instance from a FakeHost, like the loader does via from_host."""
    host = host or FakeHost(settings=settings or None)
    return plugin.ContextOptimize(host=host, settings=host.settings(plugin.ContextOptimizeSettings))
