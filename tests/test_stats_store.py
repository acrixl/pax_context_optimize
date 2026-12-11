"""Tests for StatsStore: the persistence sidecar for lifetime counters."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .support import make_plugin, plugin


class StatsStoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.store = plugin.StatsStore(self.dir / 'stats.json')
        self.session = plugin.SessionState(
            edits_applied=7, tokens_saved=42000, advisories=2, forced_notices=1
        )

    def test_round_trip(self):
        self.store.save(self.session)
        self.assertEqual(self.store.load(), json.loads((self.dir / 'stats.json').read_text()))
        loaded = plugin.StatsStore(self.dir / 'stats.json').load()
        self.assertEqual(loaded['edits_applied'], 7)
        self.assertEqual(loaded['tokens_saved'], 42000)

    def test_missing_file_loads_empty(self):
        self.assertEqual(self.store.load(), {})

    def test_corrupt_file_degrades_to_empty(self):
        (self.dir / 'stats.json').write_text('{ not json')
        self.assertEqual(self.store.load(), {})

    def test_non_dict_json_degrades_to_empty(self):
        (self.dir / 'stats.json').write_text('[1, 2, 3]')
        self.assertEqual(self.store.load(), {})

    def test_non_int_values_dropped(self):
        (self.dir / 'stats.json').write_text('{"edits_applied": "seven", "tokens_saved": 5}')
        self.assertEqual(self.store.load(), {'tokens_saved': 5})

    def test_save_failure_is_swallowed(self):
        """A parent path that is a file makes writes fail; save must not raise."""
        blocker = self.dir / 'stats.json'
        blocker.write_text('x')  # a file where a directory would go
        store = plugin.StatsStore(blocker / 'nested' / 'stats.json')
        store.save(self.session)  # must not raise

    def test_no_path_is_memory_only(self):
        store = plugin.StatsStore(None)
        store.save(self.session)  # no-op
        self.assertEqual(store.load(), {})

    def test_plugin_persists_across_restart(self):
        host_settings = {'enabled': True}
        from .support import FakeHost

        host = FakeHost(settings=host_settings, database=self.dir / 'settings.db')
        first = make_plugin(host)
        first._ensure_capability().session.tokens_saved = 1234
        first._ensure_capability()._note_stats()
        self.assertTrue((self.dir / 'context_optimize.stats.json').exists())

        second = make_plugin(host)  # "restart"
        self.assertEqual(second._ensure_capability().session.tokens_saved, 1234)

    def test_forced_flag_not_persisted(self):
        from .support import FakeHost

        host = FakeHost(database=self.dir / 'settings.db')
        first = make_plugin(host)
        first._ensure_capability().session.forced = True
        first._ensure_capability()._note_stats()
        payload = json.loads((self.dir / 'context_optimize.stats.json').read_text())
        self.assertNotIn('forced', payload)


if __name__ == '__main__':
    unittest.main()
