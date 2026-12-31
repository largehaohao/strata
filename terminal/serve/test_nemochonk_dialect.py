"""Tests for NemoChonk-Nano-95B-A7B dialect, output parser, template kwargs, sampling, and serve wiring."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend, nemochonk_dialect, server, toolformat  # noqa: E402
from serve.server_parts import http_api  # noqa: E402


OFFICIAL_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- if messages and messages[0]['role'] == 'system' -%}"
    "{{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' -}}"
    "{%- endif -%}"
    "{%- if tools -%}"
    "{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}"
    "{%- endif -%}"
    "{%- set effort = reasoning_effort | default('high', true) -%}"
    "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + effort + '\"}[/MODEL_SETTINGS]' -}}"
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'user' -%}"
    "{{- '[INST]' + m['content'] + '[/INST]' -}}"
    "{%- elif m['role'] == 'assistant' -%}"
    "{%- if m.get('reasoning_content') -%}{{- '[THINK]' + m['reasoning_content'] + '[/THINK]' -}}{%- endif -%}"
    "{{- m['content'] or '' -}}"
    "{%- for c in m.get('tool_calls', []) -%}"
    "{{- '[TOOL_CALLS]' + c['function']['name'] + '[ARGS]' + (c['function']['arguments'] | tojson) -}}"
    "{%- endfor -%}"
    "{{- eos_token -}}"
    "{%- elif m['role'] == 'tool' -%}"
    "{{- '[TOOL_RESULTS]' + m['content'] + '[/TOOL_RESULTS]' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


class NemoChonkDialectTests(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_template_detection_and_bos_eos_injection(self):
        self.assertTrue(nemochonk_dialect.is_nemochonk_template(OFFICIAL_TEMPLATE))
        self.assertEqual(toolformat.tool_format(OFFICIAL_TEMPLATE), "nemochonk")
        tags = toolformat.thinking_tags(OFFICIAL_TEMPLATE)
        self.assertTrue(tags["has_think_tags"])
        self.assertTrue(tags["enable_thinking_switch"])

        kw = nemochonk_dialect.template_kwargs({"enable_thinking": False})
        self.assertIsNone(kw["reasoning_effort"])
        self.assertEqual(kw["bos_token"], "<s>")
        self.assertEqual(kw["eos_token"], "</s>")

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chat_template.jinja"
            p.write_text(OFFICIAL_TEMPLATE, encoding="utf-8")
            ct = frontend.ChatTemplate(p)
            self.assertTrue(ct._is_nemochonk)
            rendered = ct.render([{"role": "user", "content": "hi"}], reasoning_effort="max")
            self.assertTrue(rendered.startswith("<s>[MODEL_SETTINGS]"))
            self.assertIn('"reasoning_effort": "max"', rendered)
            self.assertIn("[INST]hi[/INST]", rendered)
            self.assertTrue(ct.caps["supports_tools"])
            self.assertTrue(ct.caps["supports_tool_calls"])
            self.assertTrue(ct.caps["supports_parallel_tool_calls"])
            self.assertTrue(ct.caps["supports_system_role"])
            self.assertTrue(ct.caps["supports_preserve_reasoning"])

    def test_effort_kwargs_and_sampling_defaults(self):
        frontend.use_family("nemochonk")
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(frontend.effort_kwargs("xhigh"), {"reasoning_effort": "max"})

        self.assertEqual(http_api.FAMILY_MODEL_NAMES["nemochonk"], "nemochonk-nano-95b-a7b")
        s = http_api.model_card_sampling("nemochonk", thinking=True)
        self.assertEqual(s, {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        keys = server.StrataEngine.sampling_keys({"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005}, nemochonk=True)
        self.assertIn("top_k=0", keys)
        self.assertNotIn("top_k=64", keys)

    def test_streaming_think_and_parallel_tool_calls(self):
        cls = frontend.parser_for_template(OFFICIAL_TEMPLATE)
        self.assertIs(cls, frontend.NemoChonkOutputParser)
        tools = [
            {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"name": "calc", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        ]
        parser = cls(tools=tools)
        raw = (
            "[THINK]step 1\nstep 2[/THINK]"
            "Calling tools:"
            "[TOOL_CALLS]read_file[ARGS]{\"path\": \"a}b[c\"}"
            "[TOOL_CALLS]calc[ARGS]{\"x\": 42}"
        )
        events = []
        # Stream 3 chars at a time to test split-tag buffering across arbitrary token boundaries
        for i in range(0, len(raw), 3):
            events.extend(parser.feed(raw[i:i + 3]))
        events.extend(parser.finish("stop"))

        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual(reasoning, "step 1\nstep 2")
        self.assertEqual(content, "Calling tools:")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "a}b[c"})
        self.assertEqual(calls[1].name, "calc")
        self.assertEqual(calls[1].arguments, {"x": 42})

    def test_truncated_and_malformed_tool_calls_close_cleanly(self):
        # 1. Truncated mid-JSON args at final=True emit raw text (never executes a half-written call)
        d = nemochonk_dialect.NemoChonkDialect()
        out = d.feed("[TOOL_CALLS]read_file[ARGS]{\"path\": \"unclosed", final=True)
        self.assertEqual(out, "[TOOL_CALLS]read_file[ARGS]{\"path\": \"unclosed")
        self.assertEqual(d.state, "text")

        # 2. Truncated mid-name at final=True emits raw text (never runs an incomplete call)
        d2 = nemochonk_dialect.NemoChonkDialect()
        out2 = d2.feed("[TOOL_CALLS]ping", final=True)
        self.assertEqual(out2, "[TOOL_CALLS]ping")
        self.assertEqual(d2.state, "text")

        # 3. Non-JSON args followed by a valid tool call emit raw malformed text and still parse the valid call
        d3 = nemochonk_dialect.NemoChonkDialect()
        raw = "[TOOL_CALLS]bad[ARGS]not_json_value[TOOL_CALLS]calc[ARGS]{\"x\": 7}"
        parts = []
        for i in range(0, len(raw), 4):
            parts.append(d3.feed(raw[i:i + 4]))
        parts.append(d3.feed("", final=True))
        translated = "".join(parts)
        self.assertIn("not_json_value", translated)
        self.assertIn("<function=calc>\n<arguments>{\"x\": 7}</arguments>\n</function>\n</tool_call>", translated)

    def test_streaming_json_tool_args_emit_incrementally(self):
        import json
        cls = frontend.parser_for_template(OFFICIAL_TEMPLATE)
        tools = [{"name": "apply_patch", "parameters": {"type": "object", "properties": {"patch": {"type": "string"}}}}]
        parser = cls(tools=tools, stream_tools=True)
        raw = '[TOOL_CALLS]apply_patch[ARGS]{"patch": "line1\\nline2"}'
        events = []
        started_before_end = False
        args_before_end = []
        for i in range(0, len(raw) - 2, 4):
            chunk_evs = parser.feed(raw[i:i + 4])
            events.extend(chunk_evs)
            if any(e.kind == "tool_start" for e in events):
                started_before_end = True
            args_before_end.extend(e.text for e in chunk_evs if e.kind == "tool_args")
        self.assertTrue(started_before_end)
        self.assertTrue("".join(args_before_end))
        events.extend(parser.feed(raw[len(raw) - 2:]))
        events.extend(parser.finish("stop"))
        starts = [e for e in events if e.kind == "tool_start"]
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(starts[0].call.id, calls[0].call.id)
        streamed = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == calls[0].call.id)
        self.assertEqual(json.loads(streamed), {"patch": "line1\nline2"})
        self.assertEqual(calls[0].call.arguments, {"patch": "line1\nline2"})

        # Truncated streamed tool call leaves tool_start unclosed with no tool_call
        parser2 = cls(tools=tools, stream_tools=True)
        evs2 = parser2.feed('[TOOL_CALLS]apply_patch[ARGS]{"patch": "unclosed')
        evs2.extend(parser2.finish("length"))
        self.assertTrue(any(e.kind == "tool_start" for e in evs2))
        self.assertFalse(any(e.kind == "tool_call" for e in evs2))

    def test_the_off_words_turn_thinking_off_and_the_rest_name_a_level(self):
        for word in ("none", "off", "false", "0", "no", "no_think", "disabled", "Disabled "):
            self.assertEqual(nemochonk_dialect.effort_kwargs(word), {"enable_thinking": False}, word)
        for word, level in (("minimal", "low"), ("low", "low"), ("high", "high"), ("max", "max"), ("maximum", "max")):
            self.assertEqual(nemochonk_dialect.effort_kwargs(word), {"reasoning_effort": level}, word)

    def test_a_shared_effort_takes_this_familys_levels(self):
        for word, want in (("max", "max"), ("xhigh", "max"), ("high", "high"), ("disabled", "none")):
            self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": word}, nemochonk=True), {"reasoning_effort": want})
        with self.assertRaises(ValueError):
            http_api.clean_shared_defaults({"reasoning_effort": "max"})                 # the Qwen form has no max

    def test_thinking_is_a_clean_point_and_a_held_tag_is_not(self):
        p = frontend.NemoChonkOutputParser(stream_tools=True)
        p.feed("[THINK]some thought")
        self.assertTrue(p.reasoning_now and p.clean)
        p.feed("[/TH")
        self.assertFalse(p.clean)
        p.feed("INK][TOOL_CALLS]todo[ARGS]")
        self.assertFalse(p.reasoning_now or p.clean)

    def test_a_broken_streamed_call_of_an_undeclared_tool_stays_text(self):
        reply = '[TOOL_CALLS]nope[ARGS]{"list": ["a", "b"}, "op": 1}'
        p = frontend.NemoChonkOutputParser(tools=[{"name": "todo", "parameters": {"type": "object"}}], stream_tools=True, declared_only=True)
        events = [e for ch in reply for e in p.feed(ch)] + p.finish("stop")
        self.assertEqual("".join(e.text or "" for e in events if e.kind == "content"), reply)
        self.assertFalse([e for e in events if e.kind.startswith("tool")])

    def each_way(self, reply, reason="stop"):
        """The calls that run and the text of `reply`, read whole and streamed, in pieces of several sizes.  The streamed pieces of a call must add up to its arguments."""
        whole = nemochonk_dialect.call_text
        for stream, size in [(s, n) for s in (False, True) for n in (1, 3, 7, len(reply))]:
            d, calls, text, name, sent = nemochonk_dialect.NemochonkDialect(stream_tools=stream), [], "", "", ""
            events = [e for i in range(0, len(reply), size) for e in d.feed_channels(reply[i:i + size])]
            for kind, t in events + d.feed_channels("", final=True, reason=reason):
                if kind == "tool_start":
                    name, sent = t, ""
                elif kind == "tool_args":
                    sent += t
                elif kind == "tool_end":
                    self.assertEqual(whole(name, sent), t)
                    calls.append(t)
                elif kind == "tool_abort":
                    text += "<aborted>"
                elif t.startswith("<tool_call>"):
                    calls.append(t)
                elif kind != "reasoning":
                    text += t
            yield calls, text

    def test_a_list_left_open_at_the_end_of_its_object_is_closed(self):
        whole = nemochonk_dialect.call_text
        todo = '[TOOL_CALLS]todo[ARGS]{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"}, {"phase": "Test", "items": ["Run"}]}'
        fixed = whole("todo", '{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}]}')
        for after, more in (("", []), ("\n", []), ("[THINK]ok[/THINK]", []), ('[TOOL_CALLS]read[ARGS]{"path": "x"}', [whole("read", '{"path": "x"}')])):
            for calls, text in self.each_way(todo + after):
                self.assertEqual((calls, text.strip()), ([fixed, *more], ""), after)

    def test_one_extra_brace_between_objects_of_a_list_is_removed(self):
        whole = nemochonk_dialect.call_text
        read = '[TOOL_CALLS]read[ARGS]{"path": "x"}'
        for raw, args in (('{"tasks":[{"note":"}},{ \\u263a"}} \n , {"subject":"b"}]}', '{"tasks":[{"note":"}},{ \\u263a"} \n , {"subject":"b"}]}'),
                          ('{"p":[{"i":[{"x":1}},{"x":2}]}]}', '{"p":[{"i":[{"x":1},{"x":2}]}]}')):
            for after, more, rest in (("", [], ""), (" done [1]", [], " done [1]"), (read, [whole("read", '{"path": "x"}')], "")):
                for calls, text in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw + after):
                    self.assertEqual((calls, text), ([whole("todo", args), *more], rest), raw + after)

    def test_a_missing_inner_list_end_is_not_an_extra_brace(self):
        fixed = nemochonk_dialect.call_text("todo", '{"phases":[{"items":[{"x":1}]},{"items":[]}]}')
        for calls, text in self.each_way('[TOOL_CALLS]todo[ARGS]{"phases":[{"items":[{"x":1}},{"items":[]}]}'):
            self.assertEqual((calls, text), ([fixed], ""))

    def test_a_broken_call_is_not_guessed_and_takes_nothing_with_it(self):
        read = nemochonk_dialect.call_text("read", '{"path": "x"}')
        for raw in ('{"list": ["a", "b"}, "op": "init"}',                    # a `}` for the `]`: must not run without "op"
                    '{"list": [[1, 2]}',                                     # [[1, 2]] or [[1], 2]
                    '{"list": ["a", {"b": 1',                                # never closed
                    '{"list": [{"a": 1}}, {"b": 2}',                         # an extra brace, but never closed
                    '{"list": [{"a": 1}}, {"b": 2}}, {"c": 3}]}',            # more than one extra brace
                    '{"list": [{"a": 1}}, {"b": }]}',                        # no JSON without the brace either
                    '{"list": ["a"}, "text": "[TOOL_CALLS]rm[ARGS]{}"]',     # a call in one of its strings is no call
                    '{"op": "init"]\nNow the 5" case. '):                    # the text after it is not part of it
            for calls, text in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw + '[TOOL_CALLS]read[ARGS]{"path": "x"} done [1]'):
                self.assertEqual(calls, [read], raw)
                self.assertTrue(text.endswith(" done [1]"), text)
                if not text.startswith("<aborted>"):                         # streamed: the client already has the start of the call
                    self.assertEqual(text, "[TOOL_CALLS]todo[ARGS]" + raw + " done [1]")
        for reason in ("length", "cancel"):                                  # cut off here: `, "op": "init"}` may have been next
            for calls, _ in self.each_way('[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}', reason):
                self.assertEqual(calls, [], reason)

    def test_the_parser_tells_the_dialect_that_the_reply_was_cut(self):
        cls = frontend.parser_for_template(OFFICIAL_TEMPLATE)
        for reason, n in (("stop", 1), ("length", 0)):
            p = cls(tools=[{"name": "todo", "parameters": {"type": "object"}}])
            events = p.feed('[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}') + p.finish(reason)
            self.assertEqual(sum(e.kind == "tool_call" for e in events), n, reason)

    def test_no_streamed_piece_ends_inside_an_escape(self):
        args = r'{"t": "caf\u00e9 \\u00 \"q\" \n \\"}'
        for size in range(1, 9):
            d, reply = nemochonk_dialect.NemochonkDialect(stream_tools=True), "[TOOL_CALLS]w[ARGS]" + args
            sent = ""
            for i in range(0, len(reply), size):
                for kind, t in d.feed_channels(reply[i:i + size]):
                    if kind == "tool_args":
                        sent += t
                        self.assertNotIn("\\", re.sub(r"\\(u[0-9a-f]{4}|[^u])", "", sent), (size, sent))
            self.assertEqual(sent, args)


if __name__ == "__main__":
    unittest.main()
