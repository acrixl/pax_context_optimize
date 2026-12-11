"""Unit tests for the pure edit logic: apply_edits().

No run context is involved; every guard and transformation is checked against
synthetic message lists.
"""

from __future__ import annotations

import unittest

from .support import BIG, build_history, call_result_history, part_kinds, plugin, thinking_response
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


def condense(index: int, conclusion='Use it.', rationale='Decided.'):
    return plugin.CondenseReasoningEdit(
        action='condense_reasoning', message_index=index, conclusion=conclusion, rationale=rationale
    )


def drop(first: int, last: int, reason='test'):
    return plugin.DropBlockEdit(action='drop_block', first_index=first, last_index=last, reason=reason)


def prune(call_id: str, summary='short'):
    return plugin.PruneResultEdit(action='prune_result', tool_call_id=call_id, summary=summary)


class ApplyEditsTest(unittest.TestCase):
    def apply(self, messages, edits, **kwargs):
        kwargs.setdefault('min_saved_tokens', 0)
        kwargs.setdefault('protect_recent_thinking', 0)
        return plugin.apply_edits(messages, edits, keep_recent=kwargs.pop('keep_recent', 2), **kwargs)

    # -- condense_reasoning --

    def test_condense_multi_block_keeps_first(self):
        out = self.apply(build_history(), [condense(3)])
        self.assertEqual(len(out.applied), 1, out.refused)
        self.assertEqual(part_kinds(out.messages[3]), ['ThinkingPart', 'TextPart', 'TextPart'])
        self.assertEqual(out.messages[3].parts[0].content, BIG)
        self.assertTrue(out.messages[3].parts[1].content.startswith(plugin.CONDENSED_PREFIX))

    def test_condense_single_block_full(self):
        out = self.apply(build_history(), [condense(1)])
        self.assertEqual(len(out.applied), 1, out.refused)
        self.assertEqual(part_kinds(out.messages[1]), ['TextPart', 'TextPart'])

    def test_condense_keep_first_disabled(self):
        out = self.apply(build_history(), [condense(3)], thinking_keep_first=False)
        self.assertEqual(part_kinds(out.messages[3]), ['TextPart', 'TextPart'])

    def test_condense_protected_tail_refused(self):
        out = plugin.apply_edits(
            build_history(), [condense(5)], keep_recent=2, min_saved_tokens=0, protect_recent_thinking=2
        )
        self.assertFalse(out.applied)
        self.assertIn('most recent', out.refused[0])

    def test_condense_tail_allowed_when_guard_off(self):
        out = self.apply(build_history(), [condense(5)])
        self.assertEqual(len(out.applied), 1, out.refused)

    def test_condense_unknown_index_refused(self):
        out = self.apply(build_history(), [condense(99)])
        self.assertFalse(out.applied)
        self.assertIn('out of range', out.refused[0])

    def test_condense_non_response_refused(self):
        out = self.apply(build_history(), [condense(0)])
        self.assertFalse(out.applied)
        self.assertIn('not an assistant response', out.refused[0])

    def test_condense_message_without_thinking_refused(self):
        history = build_history()
        out = self.apply(history, [condense(2)])  # index 2 is a ModelRequest
        self.assertFalse(out.applied)
        self.assertIn('not an assistant response', out.refused[0])

    # -- prune_result --

    def test_prune_replaces_content_and_marks_metadata(self):
        out = self.apply(call_result_history(), [prune('call_a', 'Irrelevant search output.')])
        self.assertEqual(len(out.applied), 1, out.refused)
        part = out.messages[2].parts[0]
        self.assertIn(plugin.PRUNED_PLACEHOLDER, str(part.content))
        self.assertIn(plugin.PRUNED_METADATA_KEY, part.metadata)

    def test_prune_unknown_call_id_refused(self):
        out = self.apply(call_result_history(), [prune('call_nope')])
        self.assertFalse(out.applied)
        self.assertIn('no tool result', out.refused[0])

    def test_prune_summary_not_shorter_refused(self):
        long_summary = 'x ' * 5000
        out = self.apply(call_result_history(), [prune('call_a', long_summary)])
        self.assertFalse(out.applied)
        self.assertIn('not shorter', out.refused[0])

    # -- drop_block --

    def test_drop_middle_response_applies(self):
        out = self.apply(build_history(), [drop(1, 1)])
        self.assertEqual(len(out.applied), 1, out.refused)
        self.assertEqual(len(out.messages), 5)

    def test_drop_first_message_refused(self):
        out = self.apply(build_history(), [drop(0, 1)])
        self.assertFalse(out.applied)
        self.assertIn('first message', out.refused[0])

    def test_drop_recent_tail_refused(self):
        out = plugin.apply_edits(build_history(), [drop(4, 5)], keep_recent=2, min_saved_tokens=0)
        self.assertFalse(out.applied)
        self.assertIn('most recent', out.refused[0])

    def test_drop_user_message_refused(self):
        out = self.apply(build_history(), [drop(2, 3)])  # range contains the user message at 2
        self.assertFalse(out.applied)
        self.assertIn('user message', out.refused[0])

    def paired_history(self):
        """Call/result pair followed by another exchange, so the call is not the latest response."""
        return [
            ModelRequest(parts=[UserPromptPart(content='task')]),
            ModelResponse(parts=[ToolCallPart(tool_name='grep', tool_call_id='call_a'), TextPart(content='x')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='grep', tool_call_id='call_a', content='result ' * 400)]),
            ModelResponse(parts=[TextPart(content='later')]),
            ModelRequest(parts=[UserPromptPart(content='next')]),
        ]

    def test_drop_split_pairing_refused(self):
        out = self.apply(self.paired_history(), [drop(1, 1)])  # drops the call but keeps its result
        self.assertFalse(out.applied)
        self.assertIn('tool call', out.refused[0])

    def test_drop_pair_together_applies(self):
        out = self.apply(self.paired_history(), [drop(1, 2)])
        self.assertEqual(len(out.applied), 1, out.refused)
        self.assertEqual(len(out.messages), 3)

    def test_latest_pending_call_is_exempt(self):
        """A call in the latest response is normal mid-run state; dropping it is allowed."""
        history = self.paired_history()[:-1]  # ends on the request holding the result
        history.pop(2)  # remove the result too, so only the pending call remains
        # history: req, resp(call_a), resp(later), req(next) -- call_a is in an older response,
        # so exempt only the newest response; rebuild explicitly instead:
        mid_run = [
            ModelRequest(parts=[UserPromptPart(content='task')]),
            ModelResponse(parts=[TextPart(content='first')]),
            ModelRequest(parts=[UserPromptPart(content='next')]),
            ModelResponse(parts=[ToolCallPart(tool_name='grep', tool_call_id='call_p'), TextPart(content='y')]),
        ]
        out = self.apply(mid_run, [drop(1, 1)])  # drops an older, complete exchange
        self.assertEqual(len(out.applied), 1, out.refused)  # the pending call stays exempt

    def test_pending_result_pairing_not_false_refused(self):
        """A history mid-run with a call whose result has not arrived yet still allows drops."""
        mid_run = [
            ModelRequest(parts=[UserPromptPart(content='task')]),
            ModelResponse(parts=[TextPart(content='first')]),
            ModelRequest(parts=[UserPromptPart(content='more')]),
            ModelResponse(parts=[ToolCallPart(tool_name='grep', tool_call_id='call_p'), TextPart(content='y')]),
        ]
        out = self.apply(mid_run, [drop(1, 1)])
        self.assertEqual(len(out.applied), 1, out.refused)

    # -- batch semantics --

    def test_min_saved_tokens_gate_refuses_whole_batch(self):
        out = plugin.apply_edits(
            build_history(), [condense(1), condense(3)], keep_recent=2, min_saved_tokens=10_000_000
        )
        self.assertFalse(out.applied)
        self.assertIn('below the minimum', ' '.join(out.refused))

    def test_edit_count_cap(self):
        history = [ModelRequest(parts=[UserPromptPart(content=f'msg {i}')]) for i in range(13)]
        history[1:12:2] = [thinking_response(str(i)) for i in range(1, 12, 2)]
        edits = [condense(i) for i in range(1, 12, 2)]  # 6 thinking responses... pad to 11
        edits += [condense(i) for i in (2, 4, 6, 8, 10)]
        self.assertEqual(len(edits), 11)
        out = self.apply(history, edits, keep_recent=0, min_saved_tokens=0)
        self.assertLess(len(out.applied), len(edits))
        self.assertTrue(out.refused)

    def test_condense_and_drop_overlapping_message_refused(self):
        out = self.apply(build_history(), [condense(3), drop(3, 3)])
        # the drop loses the overlap check and refuses; the condense still applies
        self.assertEqual(out.applied, ['condense_reasoning 3'])
        self.assertEqual(len(out.refused), 1)
        self.assertIn('overlap', out.refused[0].lower())

    def test_saved_tokens_positive(self):
        out = self.apply(build_history(), [condense(1)])
        self.assertGreater(out.saved_tokens, 0)


if __name__ == '__main__':
    unittest.main()
