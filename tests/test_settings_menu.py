"""Tests for the /plugins settings menu (settings_menu + ModelFieldSource rows)."""

from __future__ import annotations

import unittest

from .support import FakeHost, make_plugin, plugin


class SettingsMenuTest(unittest.TestCase):
    def setUp(self):
        self.host = FakeHost()
        self.plugin = make_plugin(self.host)
        self.menu = self.plugin.settings_menu()
        self.rows = self.menu.source.rows()

    def test_rows_cover_every_settings_field(self):
        keys = {row.key for row in self.rows}
        self.assertEqual(keys, set(plugin.ContextOptimizeSettings.model_fields))

    def test_title_shows_version(self):
        self.assertIn(plugin.__version__, self.menu.source.title)

    def test_current_values_render(self):
        row = next(r for r in self.rows if r.key == 'trigger_fraction')
        self.assertEqual(self.menu.source.current(row), '0.05')

    def test_invalid_input_rejected_with_validation_message(self):
        row = next(r for r in self.rows if r.key == 'trigger_fraction')
        problem = self.menu.source.problem(row, 'abc')
        self.assertIsNotNone(problem)
        self.assertIn('number', problem.lower())
        self.assertIsNone(self.menu.source.problem(row, '0.9'))

    def test_apply_saves_through_host(self):
        row = next(r for r in self.rows if r.key == 'trigger_fraction')
        self.menu.source.apply(row, '0.08')
        self.assertEqual(self.host._saved['trigger_fraction'], 0.08)

    def test_reset_restores_default(self):
        row = next(r for r in self.rows if r.key == 'trigger_fraction')
        self.host._saved['trigger_fraction'] = 0.5
        self.menu.source.reset(row)
        self.assertEqual(self.host._saved['trigger_fraction'], 0.05)

    def test_enabled_row_has_boolean_choices(self):
        row = next(r for r in self.rows if r.key == 'enabled')
        self.assertEqual(row.choices, ('true', 'false'))
        self.menu.source.apply(row, 'false')
        self.assertFalse(self.host._saved['enabled'])

    def test_reloaded_plugin_reads_saved_values(self):
        """What the menu-close reload does: rebuild from the saved settings."""
        self.host._saved.update({'min_saved_tokens': 900, 'enabled': False})
        reloaded = make_plugin(self.host)
        capability = reloaded._ensure_capability()
        self.assertEqual(capability.min_saved_tokens, 900)
        self.assertFalse(capability.enabled)


if __name__ == '__main__':
    unittest.main()
