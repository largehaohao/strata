"""Run-config reasoning_effort / effort / thinking normalization (backported from main 4d6733f9 / ca4837d9 / 36743a2c)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve import qwen4_dialect  # noqa: E402
from serve.server_parts.http_api import clean_shared_defaults  # noqa: E402


class ConfigReasoningEffort(unittest.TestCase):
    def test_off_is_none_for_every_family(self):
        for kwargs in ({}, {"hy4": True}, {"qwen4": True}):
            for word in ("off", "OFF", " off ", "false", "disabled", False, "none"):
                self.assertEqual(clean_shared_defaults({"reasoning_effort": word}, **kwargs), {"reasoning_effort": "none"}, (word, kwargs))

    def test_qwen4_max_is_xhigh_and_unknown_words_raise(self):
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "max"}, qwen4=True), {"reasoning_effort": "xhigh"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "xhigh"}, qwen4=True), {"reasoning_effort": "xhigh"})
        for kwargs in ({}, {"qwen4": True}, {"hy4": True}):
            with self.assertRaises(ValueError):
                clean_shared_defaults({"reasoning_effort": "bogus"}, **kwargs)
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": "max"})

    def test_qwen4_config_effort_and_thinking_precedence(self):
        self.assertEqual(qwen4_dialect.config_effort_default({"effort": "high"}), "high")
        self.assertEqual(qwen4_dialect.config_effort_default({"effort": "off"}), "none")
        self.assertEqual(qwen4_dialect.config_effort_default({"thinking": "off"}), "none")
        self.assertEqual(qwen4_dialect.config_effort_default({"thinking": "on"}), "high")
        # Without ui_thinking_written (older install), effort wins over thinking: off
        self.assertEqual(qwen4_dialect.config_effort_default({"effort": "high", "thinking": "off"}), "high")
        # When ui_thinking_written was "on", thinking: "off" is a hand edit and beats effort
        cfg_override = {"effort": "high", "thinking": "off", "ui_thinking_written": "on"}
        self.assertEqual(qwen4_dialect.config_effort_default(cfg_override), "none")
        self.assertIn('wins over effort "high"', qwen4_dialect.config_effort_source(cfg_override))
        # When ui_thinking_written was "off", app saving effort="high" alone wins over stale thinking="off"
        self.assertEqual(qwen4_dialect.config_effort_default({"effort": "high", "thinking": "off", "ui_thinking_written": "off"}), "high")
        # Explicit reasoning_effort always wins (empty string counts as unset)
        self.assertEqual(qwen4_dialect.config_effort_default({"reasoning_effort": "", "effort": "high"}), "high")
        self.assertEqual(qwen4_dialect.config_effort_source({"reasoning_effort": "", "effort": "high"}), 'effort "high" in the config')
        self.assertIsNone(qwen4_dialect.config_effort_default({"reasoning_effort": "low", "effort": "high", "thinking": "off", "ui_thinking_written": "on"}))
        self.assertEqual(qwen4_dialect.config_effort_source({"reasoning_effort": "off"}), "reasoning_effort in the config")

    def test_config_reasoning_effort_off_reaches_qwen4_dialect(self):
        level = clean_shared_defaults({"reasoning_effort": "off"}, qwen4=True)["reasoning_effort"]
        self.assertEqual(level, "none")
        self.assertEqual(qwen4_dialect.effort_kwargs(level), {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
