"""Unit tests for Qwen4-35B-A3B dialect, effort mapping, sampling defaults, and server/frontend wiring."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import frontend as F
from serve import qwen4_dialect as D
from serve import server as S
from serve.server_parts.http_api import clean_shared_defaults, load_shared_settings, model_card_sampling, mtp_greedy_default


class Qwen4Dialect(unittest.TestCase):
    def test_template_detection(self):
        qwen4_src = "Reasoning effort is set to high. <tool_call>\n<function={function-name}>\n</tool_call>"
        self.assertTrue(D.is_qwen4_template(qwen4_src))
        self.assertFalse(D.is_qwen4_template((TERMINAL / "serve" / "chat_template.jinja").read_text(encoding="utf-8")))

    def test_effort_kwargs_mapping(self):
        self.assertEqual(D.effort_kwargs(None), {})
        self.assertEqual(D.effort_kwargs(""), {})
        self.assertEqual(D.effort_kwargs(False), {"enable_thinking": False})
        for off in ("none", "off", "minimal", "disabled", "false"):
            self.assertEqual(D.effort_kwargs(off), {"enable_thinking": False})
        self.assertEqual(D.effort_kwargs("low"), {"reasoning_effort": "low"})
        self.assertEqual(D.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(D.effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertEqual(D.effort_kwargs("xhigh"), {"reasoning_effort": "xhigh"})
        self.assertEqual(D.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        with self.assertRaises(ValueError):
            D.effort_kwargs("ultra")

    def test_template_kwargs_sanitization(self):
        self.assertEqual(D.template_kwargs({"reasoning_effort": "medium"}), {"reasoning_effort": "high"})
        self.assertEqual(D.template_kwargs({"reasoning_effort": "max"}), {"reasoning_effort": "xhigh"})
        self.assertEqual(D.template_kwargs({"reasoning_effort": "off"}), {"enable_thinking": False})
        self.assertEqual(D.template_kwargs({"enable_thinking": False, "reasoning_effort": "low"}), {"enable_thinking": False})
        self.assertEqual(D.template_kwargs({"enable_thinking": True, "reasoning_effort": "off"}), {"enable_thinking": False})

    def test_thinking_enabled(self):
        self.assertTrue(D.thinking_enabled({}))
        self.assertTrue(D.thinking_enabled({"reasoning_effort": "high"}))
        self.assertFalse(D.thinking_enabled({"enable_thinking": False}))
        self.assertFalse(D.thinking_enabled({"reasoning_effort": "off"}))

    def test_server_and_frontend_wiring(self):
        cfg = {"model": "Qwen4-35B-A3B-UD-Q4_K_XL", "effort_position": "end"}
        self.assertTrue(S._is_qwen4_cfg(cfg))
        self.assertIsNone(S.effort_end_args(cfg, "nonexistent", None))
        with self.assertRaises(ValueError):
            S.effort_end_args({"model": "Qwen4-35B-A3B-UD-Q4_K_XL", "effort_position": "bogus"}, "nonexistent", None)

        try:
            F.use_family("qwen4")
            self.assertEqual(F.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(F.effort_kwargs("medium"), {"reasoning_effort": "high"})
            self.assertEqual(F.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
            self.assertEqual(F.effort_kwargs("off"), {"enable_thinking": False})
        finally:
            F.use_family(None)

        self.assertEqual(clean_shared_defaults({"reasoning_effort": "xhigh"}, qwen4=True), {"reasoning_effort": "xhigh"})
        self.assertEqual(model_card_sampling("qwen4exp_q4_lite", True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(model_card_sampling("qwen4exp_q4_lite", False),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        self.assertFalse(mtp_greedy_default("qwen4exp_q4_lite", True, {}, {}, {}))
        self.assertFalse(mtp_greedy_default("qwen4exp", True, {}, {}, {}))
        self.assertTrue(mtp_greedy_default("qwen35moe", True, {}, {}, {}))

    def test_shared_settings_xhigh_requires_qwen4(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shared.json"
            p.write_text(json.dumps({"reasoning_effort": "xhigh", "temperature": 0.8}), encoding="utf-8")
            warns = []
            self.assertEqual(load_shared_settings(p, warn=warns.append, qwen4=True),
                             {"reasoning_effort": "xhigh", "temperature": 0.8})
            self.assertEqual(warns, [])
            self.assertEqual(load_shared_settings(p, warn=warns.append, qwen4=False),
                             {"temperature": 0.8})
            self.assertEqual(len(warns), 1)

        tok = S.ByteTokenizer()
        svc = S.Service(S.MockEngine(tok, ["ok"], max_context=4096), tok,
                        F.ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"))
        try:
            svc.set_family("qwen4")
            self.assertEqual(svc.set_shared({"reasoning_effort": "xhigh"}), {"reasoning_effort": "xhigh"})
            svc.set_family(None)
            with self.assertRaises(ValueError):
                svc.set_shared({"reasoning_effort": "xhigh"})
        finally:
            svc.set_family(None)

    def test_chat_template_render_sanitizes_qwen4_kwargs(self):
        tpl_src = (
            "{%- set enable_thinking = enable_thinking | default(none) -%}"
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
            "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
            "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
            "{%- endif -%}"
            "{%- if enable_thinking is false -%}{%- set effort = 'off' -%}"
            "{%- else -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}{%- endif -%}"
            "Reasoning effort is set to {{ effort }}. <tool_call>\n<function={function-name}>\n</tool_call>"
        )
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "chat_template.jinja"
            tp.write_text(tpl_src, encoding="utf-8")
            tpl = F.ChatTemplate(tp)
            self.assertTrue(tpl._is_qwen4)
            self.assertIn("Reasoning effort is set to high.",
                          tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="medium"))
            self.assertIn("Reasoning effort is set to xhigh.",
                          tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max"))
            self.assertIn("Reasoning effort is set to off.",
                          tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="off"))

    def test_tool_markup_retry_stays_armed_for_qwen4(self):
        tok = S.ByteTokenizer()
        eng = S.MockEngine(tok, [
            "</think>\n\n<tool_call>\n<function=exec>\n</function>\n</tool_call>",
            "<tool_call>\n<function=pwsh>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        ], max_context=8192)
        svc = S.Service(eng, tok, F.ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"))
        try:
            svc.set_family("qwen4")
            tools = [{"name": "pwsh", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "list"}], tools, {}, 4096)
            events = list(svc.run(ids, thinking, tools, max_new, {}, threading.Event()))
            calls = [ev.call.name for kind, ev in events if kind == "event" and ev.kind == "tool_call"]
            done = [ev for kind, ev in events if kind == "done"][0]
            self.assertEqual(calls, ["pwsh"])
            self.assertEqual(done.get("tool_markup_retry"), {"reason": "rejected", "chars": 52, "names": ["exec"]})
        finally:
            svc.set_family(None)


    def test_thinking_enabled_unnormalized_off_words(self):
        for word in ("off", "none", " off ", "disabled", "false"):
            self.assertFalse(D.thinking_enabled({"reasoning_effort": word}))
        self.assertTrue(D.thinking_enabled({"reasoning_effort": "high"}))
        self.assertTrue(D.thinking_enabled({}))


if __name__ == "__main__":
    unittest.main()
