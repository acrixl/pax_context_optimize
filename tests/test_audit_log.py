"""Tests for AuditLog: the metadata-only trail of edit_context calls."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .support import FakeCtx, FakeToolDef, build_history, make_plugin, plugin


def edit_call():
    return plugin.ToolCallPart(tool_name='edit_context', tool_call_id='call_edit')


class AuditLogTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.log = plugin.AuditLog(self.dir / 'audit.jsonl')

    def test_append_and_recent_round_trip(self):
        self.log.append({'action': 'batch', 'edits': []})
        self.log.append({'action': 'batch', 'edits': [{'action': 'drop_block', 'target': '1..2', 'reason': 'r'}]})
        records = self.log.recent()
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]['action'], 'batch')
        self.assertEqual(records[1]['edits'][0]['target'], '1..2')

    def test_recent_returns_last_n(self):
        for i in range(5):
            self.log.append({'i': i})
        self.assertEqual([r['i'] for r in self.log.recent(2)], [3, 4])

    def test_missing_file_reads_empty(self):
        self.assertEqual(self.log.recent(), [])

    def test_corrupt_lines_skipped(self):
        (self.dir / 'audit.jsonl').write_text('{"i": 1}\nnot json\n{"i": 2}\n')
        self.assertEqual([r['i'] for r in self.log.recent()], [1, 2])

    def test_append_failure_swallowed(self):
        blocker = self.dir / 'audit.jsonl'
        blocker.mkdir()  # a directory where the file should be: writes fail
        store = plugin.AuditLog(blocker / 'nested' / 'audit.jsonl')
        store.append({'i': 1})  # must not raise

    def test_no_path_is_memory_only(self):
        log = plugin.AuditLog(None)
        log.append({'i': 1})
        self.assertEqual(log.recent(), [])


class AuditTrailIntegrationTest(unittest.TestCase):
    """The capability writes one metadata-only record per edit_context call."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        from .support import FakeHost

        self.host = FakeHost(database=self.dir / 'settings.db')
        self.plugin = make_plugin(self.host)

    def run_hook(self, cap, ctx, args):
        import asyncio

        return asyncio.run(
            cap.after_tool_execute(
                ctx,
                call=edit_call(),
                tool_def=FakeToolDef(plugin.EDIT_CONTEXT_KIND.id),
                args=args,
                result=None,
            )
        )

    def test_record_written_with_metadata_only(self):
        cap = self.plugin._ensure_capability()
        cap.min_saved_tokens = 0
        ctx = FakeCtx(build_history())
        self.run_hook(
            cap,
            ctx,
            {
                'reason': 'cleanup after tests passed',
                'edits': [
                    {'action': 'condense_reasoning', 'message_index': 1,
                     'conclusion': 'SECRET CONTENT MUST NOT LEAK', 'rationale': 'Decision reached.'},
                    {'action': 'drop_block', 'first_index': 2, 'last_index': 3, 'reason': 'User message: refused.'},
                ],
            },
        )
        path = self.dir / 'context_optimize.audit.jsonl'
        self.assertTrue(path.exists())
        record = json.loads(path.read_text().strip())
        self.assertEqual(record['reason'], 'cleanup after tests passed')
        self.assertIn('ts', record)
        lines = record['edits']
        self.assertEqual(lines[0], {'action': 'condense_reasoning', 'target': '1', 'reason': 'Decision reached.'})
        self.assertEqual(lines[1], {'action': 'drop_block', 'target': '2..3', 'reason': 'User message: refused.'})
        # metadata only: no edit content (conclusion) and no message content in the trail
        text = path.read_text()
        self.assertNotIn('SECRET CONTENT MUST NOT LEAK', text)
        self.assertNotIn('reasoning reasoning', text)
        self.assertNotIn('Use it.', text)

    def test_refused_calls_also_recorded(self):
        cap = self.plugin._ensure_capability()
        ctx = FakeCtx(build_history())
        self.run_hook(cap, ctx, {'reason': 'bad probe', 'edits': [
            {'action': 'prune_result', 'tool_call_id': 'call_nope', 'summary': 'x'},
        ]})
        record = self.plugin._audit_log().recent()[-1]
        self.assertEqual(record['applied'], 0)
        self.assertEqual(record['refused'], 1)

    def test_invalid_edit_recorded_as_invalid(self):
        cap = self.plugin._ensure_capability()
        ctx = FakeCtx(build_history())
        self.run_hook(cap, ctx, {'reason': 'malformed', 'edits': [{'action': 'no_such_action'}]})
        record = self.plugin._audit_log().recent()[-1]
        self.assertEqual(record['edits'][0]['action'], 'invalid')

    def test_disabled_calls_leave_no_trail(self):
        cap = self.plugin._ensure_capability()
        cap.enabled = False
        ctx = FakeCtx(build_history())
        self.run_hook(cap, ctx, {'reason': 'nope', 'edits': []})
        self.assertFalse((self.dir / 'context_optimize.audit.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
