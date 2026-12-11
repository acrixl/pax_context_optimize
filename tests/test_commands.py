"""Tests for the /context_optimize command handlers and the plugin wiring."""

from __future__ import annotations

import unittest

from .support import FakeHost, make_plugin, plugin


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.host = FakeHost()
        self.plugin = make_plugin(self.host)

    def test_command_registered_with_name_and_subcommands(self):
        commands = self.plugin.get_commands()
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].name, 'context_optimize')
        self.assertTrue(commands[0].description)

    def test_status_shows_version_settings_and_stats(self):
        text = self.plugin._status()
        self.assertIn(f'v{plugin.__version__}', text)
        self.assertIn('trigger', text)
        self.assertIn('limits', text)
        self.assertIn('persisted', text)

    def test_force_review_submits_prompt_and_sets_flag(self):
        message = self.plugin._force_review()
        self.assertIn('review', message.lower())
        self.assertEqual(len(self.host.sent), 1)
        self.assertIn('edit_context', self.host.sent[0])
        capability = self.plugin._ensure_capability()
        self.assertTrue(capability.session.forced)
        self.assertTrue(capability.enabled)

    def test_set_enabled_persists(self):
        self.plugin._set_enabled(False)
        self.assertFalse(self.host._saved['enabled'])
        self.assertFalse(self.plugin._ensure_capability().enabled)
        self.plugin._set_enabled(True)
        self.assertTrue(self.host._saved['enabled'])

    def test_capabilities_include_the_capability(self):
        capabilities = self.plugin.get_capabilities()
        self.assertEqual(len(capabilities), 1)
        self.assertIsInstance(capabilities[0], plugin.EditContextCapability)

    def test_status_segment_shows_version_and_savings(self):
        segments = self.plugin.get_status_segments()
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0](), f'ctx-opt v{plugin.__version__}')
        self.plugin._ensure_capability().session.tokens_saved = 42000
        self.assertIn('42k tok', segments[0]())

    def test_settings_flow_into_capability(self):
        host = FakeHost(settings={'trigger_fraction': 0.01, 'keep_recent_messages': 7})
        plugin_instance = make_plugin(host)
        capability = plugin_instance._ensure_capability()
        self.assertEqual(capability.trigger_fraction, 0.01)
        self.assertEqual(capability.keep_recent_messages, 7)


if __name__ == '__main__':
    unittest.main()
