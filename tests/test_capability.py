"""Tests for EditContextCapability: toolset, instructions, run hooks, per-run isolation."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from .support import (
    BIG,
    FakeCtx,
    FakeRequestContext,
    FakeToolDef,
    build_history,
    make_plugin,
    part_kinds,
    plugin,
)
from pydantic_ai.messages import ModelRequest, UserPromptPart


def edit_args(edits):
    return {'reason': 'test batch', 'edits': edits}


class CapabilityTest(unittest.TestCase):
    def capability(self, **kwargs):
        return plugin.EditContextCapability(**kwargs)

    def edit_call(self):
        return plugin.ToolCallPart(tool_name='edit_context', tool_call_id='call_edit')

    def edit_tooldef(self):
        return FakeToolDef(plugin.EDIT_CONTEXT_KIND.id)

    def run_hook(self, coro):
        return asyncio.run(coro)

    # -- contribution --

    def test_toolset_registers_both_tools(self):
        toolset = self.capability().get_toolset()
        self.assertIsNotNone(toolset)
        names = set(getattr(toolset, 'tools', {}))
        self.assertTrue({'edit_context', 'context_map'} <= names, names)

    def test_instructions_describe_rules(self):
        text = self.capability().get_instructions()
        for needle in ('edit_context', 'condense_reasoning', 'prune_result', 'drop_block', 'context_map'):
            self.assertIn(needle, text)
        self.assertIn('5%', text)

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            self.capability(trigger_fraction=0)
        with self.assertRaises(ValueError):
            self.capability(keep_recent_messages=-1)
        with self.assertRaises(ValueError):
            self.capability(max_edits_per_run=0)
        with self.assertRaises(ValueError):
            self.capability(protect_recent_thinking=-1)

    # -- after_tool_execute --

    def test_hook_applies_edits_and_updates_session(self):
        cap = self.capability(min_saved_tokens=0)
        ctx = FakeCtx(build_history())
        args = edit_args([{'action': 'condense_reasoning', 'message_index': 1,
                           'conclusion': 'Use it.', 'rationale': 'Decided.'}])
        result = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                       tool_def=self.edit_tooldef(), args=args, result=None))
        self.assertIn('Applied 1 edit(s)', result)
        self.assertEqual(part_kinds(ctx.messages[1]), ['TextPart', 'TextPart'])  # thinking condensed away
        self.assertEqual(cap.session.edits_applied, 1)
        self.assertGreater(cap.session.tokens_saved, 0)

    def test_hook_passthrough_for_other_tools(self):
        cap = self.capability()
        ctx = FakeCtx(build_history())
        other = FakeToolDef('some_other.kind')
        result = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                       tool_def=other, args=edit_args([]), result='sentinel'))
        self.assertEqual(result, 'sentinel')
        self.assertEqual(len(ctx.messages), len(build_history()))

    def test_hook_disabled_gate(self):
        cap = self.capability(enabled=False, min_saved_tokens=0)
        ctx = FakeCtx(build_history())
        args = edit_args([{'action': 'condense_reasoning', 'message_index': 1,
                           'conclusion': 'c.', 'rationale': 'r.'}])
        result = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                      tool_def=self.edit_tooldef(), args=args, result=None))
        self.assertIn('disabled', result)
        self.assertEqual(len(ctx.messages), len(build_history()))

    def test_hook_refusal_leaves_history_untouched(self):
        cap = self.capability(min_saved_tokens=0)
        ctx = FakeCtx(build_history())
        args = edit_args([{'action': 'prune_result', 'tool_call_id': 'call_nope', 'summary': 'x'}])
        result = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                      tool_def=self.edit_tooldef(), args=args, result=None))
        self.assertTrue(result.startswith('Not applied'))
        self.assertEqual(len(ctx.messages), len(build_history()))

    def test_hook_per_run_limit(self):
        cap = self.capability(min_saved_tokens=0, max_edits_per_run=1)
        ctx = FakeCtx(build_history())
        edits = [{'action': 'condense_reasoning', 'message_index': i,
                  'conclusion': 'c.', 'rationale': 'r.'} for i in (1, 3)]
        first = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                     tool_def=self.edit_tooldef(), args=edit_args([edits[0]]), result=None))
        second = self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                                      tool_def=self.edit_tooldef(), args=edit_args([edits[1]]), result=None))
        self.assertIn('Applied', first)
        self.assertIn('limit', second)

    def test_hook_calls_stats_callback(self):
        calls = []
        cap = self.capability(min_saved_tokens=0, on_stats_changed=lambda: calls.append(1))
        ctx = FakeCtx(build_history())
        args = edit_args([{'action': 'condense_reasoning', 'message_index': 1,
                           'conclusion': 'c.', 'rationale': 'r.'}])
        self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                             tool_def=self.edit_tooldef(), args=args, result=None))
        self.assertEqual(len(calls), 1)

    # -- for_run --

    def test_for_run_resets_counters_shares_session(self):
        cap = self.capability(min_saved_tokens=0)
        ctx = FakeCtx(build_history())
        args = edit_args([{'action': 'condense_reasoning', 'message_index': 1,
                           'conclusion': 'c.', 'rationale': 'r.'}])
        self.run_hook(cap.after_tool_execute(ctx, call=self.edit_call(),
                                             tool_def=self.edit_tooldef(), args=args, result=None))
        clone = self.run_hook(cap.for_run(SimpleNamespace()))
        self.assertEqual(clone._accepted, 0)
        self.assertIsNot(clone.session, None)
        self.assertIs(clone.session, cap.session)  # shared by reference

    # -- before_model_request --

    def test_forced_notice_enqueued_once(self):
        cap = self.capability()
        cap.session.forced = True
        ctx = FakeCtx(build_history())
        model = SimpleNamespace(context_window=2000)
        # the history must end on a request: the hook only fires before a real model request
        history = build_history() + [ModelRequest(parts=[UserPromptPart(content='next')])]
        self.run_hook(cap.before_model_request(ctx, FakeRequestContext(history, model)))
        self.assertEqual(len(ctx.enqueued), 1)
        self.assertTrue(ctx.enqueued[0].forced)
        self.assertIn('MANDATORY', str(ctx.enqueued[0].content))
        self.assertFalse(cap.session.forced)
        self.assertEqual(cap.session.forced_notices, 1)

    def test_growth_advisory_fires(self):
        cap = self.capability(trigger_fraction=0.05, advisory_cooldown_steps=0, fallback_context_window=1000)
        model = SimpleNamespace(context_window=1000)
        small = [ModelRequest(parts=[UserPromptPart(content='hi')])]
        ctx = FakeCtx()
        self.run_hook(cap.before_model_request(ctx, FakeRequestContext(small, model)))  # baseline
        big = small + [ModelRequest(parts=[UserPromptPart(content=BIG)])]
        self.run_hook(cap.before_model_request(ctx, FakeRequestContext(big, model)))
        self.assertEqual(len(ctx.enqueued), 1)
        self.assertFalse(ctx.enqueued[0].forced)
        self.assertIn('tokens', str(ctx.enqueued[0].content))
        self.assertEqual(cap.session.advisories, 1)

    def test_growth_advisory_respects_cooldown(self):
        cap = self.capability(trigger_fraction=0.05, advisory_cooldown_steps=5, fallback_context_window=1000)
        model = SimpleNamespace(context_window=1000)
        small = [ModelRequest(parts=[UserPromptPart(content='hi')])]
        big = small + [ModelRequest(parts=[UserPromptPart(content=BIG)])]
        ctx = FakeCtx()
        for i in range(4):
            self.run_hook(cap.before_model_request(ctx, FakeRequestContext(big if i else small, model)))
        self.assertEqual(ctx.enqueued, [])

    def test_disabled_capability_silent(self):
        cap = self.capability(enabled=False)
        cap.session.forced = True
        ctx = FakeCtx()
        model = SimpleNamespace(context_window=2000)
        history = build_history() + [ModelRequest(parts=[UserPromptPart(content='next')])]
        self.run_hook(cap.before_model_request(ctx, FakeRequestContext(history, model)))
        self.assertEqual(ctx.enqueued, [])
        self.assertTrue(cap.session.forced)  # stays pending


if __name__ == '__main__':
    unittest.main()
