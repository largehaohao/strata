"""Muse-Glimmer-1.5: the dialect, its output parser, the template and the server wiring."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend, glimmer_dialect as G, server, toolformat  # noqa: E402
from serve.server_parts import http_api  # noqa: E402

TEMPLATE = ROOT.parent / "configs/muse-glimmer-1.5-30b-rx7900xtx/tokenizer/chat_template.jinja"
SOURCE = "{{- '<|start|>assistant to=self<|message|>' }}<atem:function_calls>"
TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {
              "path": {"type": "string"}, "text": {"type": "string"}, "mode": {"type": "integer"},
              "tags": {"type": "array", "items": {"type": "string"}}, "force": {"type": "boolean"}}}},
         {"name": "ls", "parameters": {"type": "object", "properties": {}}}]


def call(name, **params):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>'


# An engine that answers a request with the top_k it was sent.
FAKE = '''import sys
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("GEN "):
        print("T", next(f[6:] for f in line.split() if f.startswith("top_k=")), flush=True)
        print("DONE 1 3 1 1 stop 0 0 0", flush=True)
'''


def parse(raw, step=3, tools=TOOLS, reason="stop", stream_tools=False):
    p = frontend.parser_for_template(SOURCE)(tools=tools, stream_tools=stream_tools)
    events = [e for i in range(0, len(raw), step) for e in p.feed(raw[i:i + step])] + p.finish(reason)
    text = lambda kind: "".join(e.text for e in events if e.kind == kind)   # noqa: E731
    return text("reasoning"), text("content"), [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], events


class GlimmerTests(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_detection_leaves_other_templates_alone(self):
        self.assertEqual(toolformat.tool_format(SOURCE), "glimmer")
        for other in ("[MODEL_SETTINGS][INST]reasoning_effort", "reasoning_effort xhigh <tool_call><function=x><parameter=y>",
                      "<|start|>assistant<|channel|>analysis<|message|>"):
            self.assertFalse(G.is_glimmer_template(other))
            self.assertNotEqual(toolformat.tool_format(other), "glimmer")

    def test_reasoning_commentary_and_answer(self):
        raw = (" to=self<|message|>step 1 < 2<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
               "<|start|>assistant to=user<|message|>Done: a <b> c<|eot|>")
        for step in (1, 3, 1000):
            self.assertEqual(parse(raw, step)[:3], ("step 1 < 2", "Checking.\n\nDone: a <b> c", []))

    def test_parallel_calls_with_typed_and_hostile_values(self):
        text = 'a "q"\n</parameter>\n</function>\n</tool_call>\n<tool_call> \\ end\n'
        raw = (" to=self<|message|>think<|eom|>" + call("write_file", path="/tmp/ü", text=text, mode="420", tags='["x", "<y>"]', force="true")
               + "<|eom|>" + call("ls") + "<|eot|>")
        for step in (1, 3, 1000):
            reasoning, content, calls, _ = parse(raw, step)
            self.assertEqual((reasoning, content.strip()), ("think", ""))
            self.assertEqual(calls, [("write_file", {"path": "/tmp/ü", "text": text, "mode": 420, "tags": ["x", "<y>"], "force": True}), ("ls", {})])

    def test_a_tool_name_written_as_its_own_namespace(self):
        """The template teaches `namespace.function`, so the model writes `ls.ls` for a tool without a namespace."""
        for step in (1, 3, 1000):
            self.assertEqual(parse(call("ls.ls") + "<|eot|>", step)[1:3], ("", [("ls", {})]))
            got = parse(call("write_file.write_file", path="p", text="007", mode="7") + "<|eot|>", step)[2]
            self.assertEqual(got, [("write_file", {"path": "p", "text": "007", "mode": 7})])   # typed by the tool's own schema
        for other in ("ls.write_file", "shell.ls", "ls.ls.ls"):     # another name is not guessed
            self.assertEqual(parse(call(other) + "<|eot|>")[2], [], other)
        both = [*TOOLS, {"name": "ls.ls", "parameters": {"type": "object", "properties": {}}}]
        self.assertEqual(parse(call("ls.ls") + "<|eot|>", tools=both)[2], [("ls.ls", {})])      # a declared name wins

    def test_a_value_without_its_end_tag(self):
        good = call("write_file", path="p", text="a </parameter> b </atem:invoke> c")
        for tail in ("<|eot|>", ""):
            for step in (1, 4, 1000):
                self.assertEqual(parse(good + tail, step)[2], [("write_file", {"path": "p", "text": "a </parameter> b </atem:invoke> c"})])
                for bad in ("</parameter>", ""):
                    raw = "</atem:parameter>".join(good.rsplit("</atem:parameter>", 1)[:1]) + bad + "\n</atem:invoke>\n</atem:function_calls>" + tail
                    got = parse(raw, step)[2]
                    self.assertEqual([(n, a["path"], a["text"].rstrip("\n")) for n, a in got], [("write_file", "p", "a </parameter> b </atem:invoke> c")], (bad, step))

    def test_text_for_a_nullable_string_stays_text(self):
        tools = [{"name": "put", "parameters": {"type": "object", "properties": {
            "a": {"type": ["string", "null"]}, "b": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "n": {"type": "number"}}}}]
        for step in (1, 3, 1000):
            for text in ('{"a": 1}', "true", "12", " x\n"):
                self.assertEqual(parse(call("put", a=text, b=text) + "<|eot|>", step, tools)[2], [("put", {"a": text, "b": text})])
            self.assertEqual(parse(call("put", a="null", b="null") + "<|eot|>", step, tools)[2], [("put", {"a": None, "b": None})])

    def test_a_number_json_does_not_have_stays_text(self):
        tools = [{"name": "put", "parameters": {"type": "object", "properties": {"n": {"type": "number"}}}}]
        for text, want in (("NaN", "NaN"), ("1e999", "1e999"), ("-Infinity", "-Infinity"), ("1.5", 1.5), ("3", 3)):
            self.assertEqual(parse(call("put", n=text) + "<|eot|>", tools=tools)[2], [("put", {"n": want})])

    def test_other_spellings_of_a_declared_tool(self):
        props = {"type": "object", "properties": {"cmd": {"type": "string"}}}
        tools = [{"name": n, "parameters": props} for n in ("exec_command", "read_file", "web_open", "web_find")]
        for step in (1, 1000):
            for written, name in (("exec", "exec_command"), ("read", "read_file"), ("read\u200b_file", "read_file"), ("read\u200bfile", "read_file"),
                                  ("\u200bexec", "exec_command"), ("exec_command", "exec_command")):
                self.assertEqual(parse(call(written, cmd="007") + "<|eot|>", step, tools)[2], [(name, {"cmd": "007"})], written)
            for written in ("web", "we", "ex", "file", "exec_commands"):      # two tools, too short, or no leading word
                self.assertEqual(parse(call(written, cmd="x") + "<|eot|>", step, tools)[2], [], written)
        both = [*tools, {"name": "exec", "parameters": props}]
        self.assertEqual(parse(call("exec", cmd="x") + "<|eot|>", tools=both)[2], [("exec", {"cmd": "x"})])

    def test_a_message_that_ends_right_behind_a_list(self):
        full = call("write_file", path="p", tags='["x", "<y>"]')
        cut = full[:full.rindex("</atem:parameter>")]
        want = ("write_file", {"path": "p", "tags": ["x", "<y>"]})
        for step in (1, 3, 1000):
            self.assertEqual(parse(cut + "<|eom|>" + call("ls") + "<|eot|>", step)[2], [want, ("ls", {})])
            self.assertEqual(parse(cut + "<|eot|>", step)[2], [want])
            self.assertEqual(parse(cut, step, reason="length")[2], [])

    def test_tool_choice_none_keeps_the_tools_in_the_prompt(self):
        """Only for this family: its tools stand in front of the conversation, so leaving them out costs the whole cached prompt."""
        svc = server.Service.__new__(server.Service)
        for family, want in (("glimmer", TOOLS), ("qwen4", None), (None, None)):
            svc.family = family
            self.assertEqual(svc.uncalled_tools(TOOLS), want)

    def test_pictures_reach_the_engine_as_files(self):
        import base64
        import io
        png = (b"\x89PNG\r\n\x1a\n" + b"broken")
        self.assertEqual(server.StrataEngine.sampling_keys({"strata_glimmer_images": ["/a b/1%.png", "/c.png"]}, glimmer=True),
                         " image=/a%20b/1%25.png image=/c.png")
        self.assertEqual(server.StrataEngine.sampling_keys({"strata_glimmer_images": ["/c.png"]}), "")
        svc = server.Service.__new__(server.Service)
        svc.vision, svc.hy4, svc.inkling, svc.family = None, False, False, "glimmer"
        for info, want in (({"images": 1}, True), ({}, False)):
            svc.engine = mock.Mock(info=info)
            self.assertEqual(svc.has_vision(), want)
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("needs Pillow")
        gif, big = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (4, 4), "red").save(gif, format="GIF")
        Image.new("1", (9000, 2)).save(big, format="PNG")
        self.assertEqual(server.Vision.checked(gif.getvalue())[:4], b"\x89PNG")
        for bad in (png, big.getvalue()):
            with self.assertRaises(ValueError):
                server.Vision.checked(bad)
        # The history's pictures come again every turn: each is decoded once, and a bad one is refused every time.
        with mock.patch.object(server.Vision, "_readable", set()), mock.patch("PIL.Image.open", wraps=Image.open) as opened:
            fine = io.BytesIO()
            Image.new("RGB", (5, 5), "blue").save(fine, format="PNG")
            self.assertEqual({server.Vision.checked(fine.getvalue()) for _ in range(3)}, {fine.getvalue()})
            self.assertEqual(opened.call_count, 1)
            for _ in range(2):
                with self.assertRaises(ValueError):
                    server.Vision.checked(png)
        # A tool's picture that cannot be read becomes a note; one that can stays.
        good = "data:image/png;base64," + base64.b64encode(server.Vision.checked(gif.getvalue())).decode()
        broken = "data:image/png;base64," + base64.b64encode(png).decode()
        svc.engine, svc.offline = mock.Mock(info={"images": 1}), False
        messages = [{"role": "tool", "content": [{"type": "image", "source": good}, {"type": "image", "source": broken}]}]
        svc._note_unreadable_tool_images(messages)
        self.assertEqual([p["type"] for p in messages[0]["content"]], ["image", "text"])

    def test_streamed_arguments_add_up_to_the_call(self):
        import json
        events = parse(call("write_file", path="p", text="line\n" * 20, mode="1"), 5, stream_tools=True)[3]
        self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"path": "p", "text": "line\n" * 20, "mode": 1})

    def test_cut_replies(self):
        self.assertEqual(parse(" to=self<|message|>half a thou", reason="length")[:3], ("half a thou", "", []))
        self.assertEqual(parse(" to=user<|message|>hi<|eom|><|start|>assist", reason="length")[:3], ("", "hi", []))
        cut = call("write_file", path="/tmp/x", text="never finished")
        self.assertEqual(parse(cut[:cut.index("finished")], reason="length")[2], [])
        self.assertEqual(parse("plain text with no header at all")[1], "plain text with no header at all")

    def test_empty_buffer_eos_closes_open_tool_call(self):
        no_close = '<|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">/tmp/x</atem:parameter>'
        open_val = '<|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">/tmp/x'
        for step in (1, 3, 1000):
            self.assertEqual(parse(no_close, step, reason="stop")[2], [("write_file", {"path": "/tmp/x"})])
            self.assertEqual(parse(no_close, step, reason="length")[2], [])
            self.assertEqual(parse(open_val, step, reason="stop")[2], [("write_file", {"path": "/tmp/x"})])
            self.assertEqual(parse(open_val, step, reason="length")[2], [])
            for reason in ("cancel", "error"):      # cut off, not finished: half a call must not run
                self.assertEqual(parse(no_close, step, reason=reason)[2], [])
                self.assertEqual(parse(open_val, step, reason=reason)[2], [])

    def test_effort_and_sampling(self):
        frontend.use_family("glimmer")
        self.assertEqual(frontend.effort_kwargs(None), {})
        self.assertEqual(frontend.effort_kwargs(False), {"reasoning_effort": "low"})
        self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertRaises(ValueError, frontend.effort_kwargs, "huge")
        self.assertEqual(G.template_kwargs({"enable_thinking": False}), {"reasoning_effort": "low", "bos_token": G.BOS_STR})
        self.assertEqual(http_api.model_card_sampling("muse-glimmer", thinking=True), G.SAMPLING_DEFAULT)
        self.assertIn("top_k=200", server.StrataEngine.sampling_keys({"top_k": 200}, glimmer=True))

    def test_a_request_reaches_the_engine_with_its_own_top_k(self):
        real = server.subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "engine.py"
            script.write_text(FAKE, encoding="utf-8")
            for exe, wide in (("strata-split-glimmer-2", [0, 40, 128]), ("strata-split-nemochonk-2", [0, 40, 128]), ("strata", [64, 40, 64])):
                with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script)], **kw)):
                    eng = server.StrataEngine(exe, [])
                try:
                    got = [t for k in (0, 40, 128) for t in eng.generate([1, 2, 3], 1, {"top_k": k}, threading.Event())]
                finally:
                    eng.close()
                self.assertEqual(got, wide, exe)

    def test_forced_call_opens_the_reply(self):
        opening = G.force_text("<tool_call>\n<function=ls>\n")
        self.assertEqual(parse(opening + "</atem:invoke>\n</atem:function_calls><|eot|>")[2], [("ls", {})])
        self.assertIsNone(G.force_text("<tool_call>\n"))
        self.assertIsNone(G.force_text(None))

    def test_wrap_up_closes_the_reasoning(self):
        self.assertEqual(parse(" to=self<|message|>hm" + G.wrap_up(False) + "42")[1], "42")

    @unittest.skipUnless(TEMPLATE.is_file(), "the model's chat template is not here")
    def test_the_models_own_template(self):
        t = frontend.ChatTemplate(TEMPLATE)
        self.assertTrue(all(t.caps.values()), t.caps)
        args = {"path": "/tmp/a", "mode": 7, "force": False}
        history = [{"role": "user", "content": "go"},
                   {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [{"function": {"name": "write_file", "arguments": args}},
                                                                                                    {"function": {"name": "ls", "arguments": {}}}]},
                   {"role": "tool", "content": "ok"}, {"role": "tool", "content": "a b"}]
        prompt = t.render(history, tools=TOOLS, reasoning_effort="low")
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("Reasoning strength: 8.", prompt)
        self.assertIn('<|start|>tool ls<|message|><tool_output name="ls">\na b\n</tool_output>', prompt)
        self.assertTrue(prompt.endswith("<|start|>assistant"))
        reply = prompt[prompt.index(" to=self<|message|>r"):prompt.index("<|start|>tool write_file")]   # what it renders reads back as the same turn
        self.assertEqual((parse(reply)[0], parse(reply)[2]), ("r", [("write_file", args), ("ls", {})]))


if __name__ == "__main__":
    unittest.main()
