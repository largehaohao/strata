"""Meta Muse-Glimmer-1.5-30B: how its chat template and its replies map onto the server's own forms.

A reply is a row of messages, each with a recipient, and the prompt ends right after `<|start|>assistant`:

     to=self<|message|>...<|eom|>                        the reasoning
    <|start|>assistant to=commentary<|message|>...<|eom|>  text for the user before a tool call
    <|start|>assistant to=NAME<|message|><atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="P">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eom|>                       a call (one per message; the last one ends with <|eot|>)
    <|start|>assistant to=user<|message|>...<|eot|>        the answer

So `<|eom|>` ends a message, not the reply: only `<|eot|>` and `<|end_of_text|>` stop the engine.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata

EOS_IDS = (200001, 200008)              # <|end_of_text|>, <|eot|>
BOS_STR = "<|begin_of_text|>"

SAMPLING_DEFAULT = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

# The template knows low, medium, high and xhigh (its default). It has no way to turn the thinking off: "none" is low.
EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low",
          "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
_ENDS = (EOM, EOT, START)
_VALUE_END = "</atem:parameter>"
_TOOL_TAG = re.compile(r'<atem:invoke name="([^"]*)">|<atem:parameter name="([^"]*)">|(</atem:invoke>)')
_CALL_END = "</atem:invoke></atem:function_calls><|"
_HEADER_MAX = 256                       # a header longer than this is not a header: the text is shown

_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer." + EOM + START + "assistant"


def is_glimmer_template(source: str) -> bool:
    """True for the Muse-Glimmer-1.5 chat template."""
    return isinstance(source, str) and "<atem:function_calls>" in source and "to=self<|message|>" in source


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template's kwargs."""
    if value is None or value == "":
        return {}
    key = "none" if value is False else str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use low, medium, high or xhigh")
    return {"reasoning_effort": EFFORT[key]}


def template_kwargs(kwargs: dict) -> dict:
    out = dict(kwargs or {})
    if out.pop("enable_thinking", None) is False:
        out["reasoning_effort"] = "low"
    elif out.get("reasoning_effort"):
        out["reasoning_effort"] = EFFORT.get(str(out["reasoning_effort"]).strip().lower(), "xhigh")
    out.setdefault("bos_token", BOS_STR)
    return out


def prepare_messages(messages: list[dict]) -> list[dict]:
    """The template refuses a tool result without a tool name. Results stand in call order (frontend._order_chat_tool_results),
    so each takes the name of the call at its place."""
    out, names = [], []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role == "tool":
            name = names.pop(0) if names else None
            if not m.get("name"):
                m = {**m, "name": name or "tool"}
        else:
            names = [(c.get("function") or {}).get("name") for c in m.get("tool_calls") or []] if role == "assistant" else []
        out.append(m)
    return out


def force_text(force):
    """The opening of a call to one named tool. Any-of-several has no opening here: the recipient is the tool's name, so the
    model decides."""
    m = re.fullmatch(r"<tool_call>\n<function=([^>\n]+)>\n", force) if isinstance(force, str) else None
    if not m:
        return None
    return f' to={m.group(1)}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{html.escape(m.group(1))}">\n'


def wrap_up(tools: bool) -> str:
    """Closes the reasoning when its budget is spent; with tools the model still picks who the next message is for."""
    return _WRAP_UP if tools else _WRAP_UP + " to=user" + MESSAGE


def _held(buf: str, tags) -> int:
    """How many characters at the end of `buf` may be the start of one of `tags`."""
    for k in range(min(len(buf), max(map(len, tags)) - 1), 0, -1):
        if any(t.startswith(buf[-k:]) for t in tags):
            return k
    return 0


def _call_end(buf: str, final: bool) -> tuple[int, int, bool]:
    """A value whose own end tag is missing or misspelt (`</parameter>`) still ends where the whole call does: the call's end
    tags, then the message's end. -> (start, length of the misspelt tag, True) there; (start, 0, False) where that may still
    turn out so; (len(buf), 0, False) when nothing looks like it."""
    for m in re.finditer(r"</", buf):
        i = m.start()
        skip = len("</parameter>") if buf.startswith("</parameter>", i) else 0
        rest = "".join(buf[i + skip:i + skip + 4 * len(_CALL_END)].split())
        if rest.startswith(_CALL_END) or (final and rest == _CALL_END[:-2]):
            return i, skip, True
        if not final and (_CALL_END.startswith(rest) or "</parameter>".startswith(buf[i:])):
            return i, 0, False
    return len(buf), 0, False


def _complete_json(text: str) -> bool:
    text = text.strip()
    if text[:1] not in ("{", "["):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _visible_spellings(name: str) -> list[str]:
    """What a name with invisible format characters (U+200B and the like) may stand for: without them, or with a separator
    where each run of them is."""
    marked = "".join("\0" if unicodedata.category(c) == "Cf" else c for c in name)
    return [re.sub("\0+", sep, marked) for sep in ("", ".", "_")] if "\0" in marked else []


def tool_resolver(declared, aliases: dict):
    """-> `resolve` for GlimmerDialect. A name nobody declared stands for a declared tool when it is one of `aliases`, that tool's
    name with invisible characters in it, or its leading words (`exec` for `exec_command`), and for exactly one tool. Else it
    stays as written."""
    short: dict[str, set[str]] = {}
    for name in declared:
        words = name.split("_") if isinstance(name, str) and "." not in name and not name.startswith("mcp__") else []
        for n in range(1, len(words)):
            short.setdefault("_".join(words[:n]), set()).add(name)

    def known(name: str) -> set[str]:
        if name in declared:
            return {name}
        if name in aliases:
            return {aliases[name]}
        return short.get(name, set()) if len(name) >= 3 else set()

    def resolve(name: str) -> str:
        found = known(name) or set().union(*map(known, _visible_spellings(name)))
        return next(iter(found)) if len(found) == 1 else name

    return resolve


class GlimmerDialect:
    """Streaming translator: ("reasoning", text) and ("content", text) pieces, a call as content in the form OutputParser reads,
    `<tool_call>\\n<function=NAME>\\n<arguments>{...}</arguments>\\n</function>\\n</tool_call>`.
    `convert(tool, parameter, text)` -> the JSON text of a complete value, None to leave the parameter out, or "stream" for a
    string that can go out as it arrives. `resolve(name)` -> the declared tool a written name stands for."""

    def __init__(self, convert=None, resolve=None):
        self.convert = convert or (lambda tool, name, text: "stream")
        self.resolve = resolve or (lambda name: name)
        self.state = "header"           # header | text | tool | value
        self.to = "user"
        self.buf = ""
        self.framed = False             # a header was read
        self.shown = False              # some text for the user is out: the next message starts a new paragraph
        self.tool = ""                  # the call being written; "" between calls
        self.called = False             # this message held a call
        self.param, self.value, self.first, self.streams = "", "", True, True

    @property
    def in_think(self) -> bool:
        return self.state == "text" and self.to == "self"

    def feed_channels(self, text: str = "", final: bool = False, *, close_open: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf and getattr(self, "_" + self.state)(out, final):
            pass
        if final and close_open:
            if self.state == "value":
                if self.streams:
                    out.append(("content", '"'))
                else:
                    done = self.convert(self.tool, self.param, self.value)
                    if done is not None:
                        self._key(out)
                        out.append(("content", done.replace("<", "\\u003c")))
                self.state = "tool"
            if self.state == "tool" and self.tool:
                self._close(out)
                self.state = "header"
        return [(k, s) for k, s in out if s]

    def _begin(self, out, to: str) -> None:
        self.to, self.called, self.framed = to, False, True
        self.state = "text" if to in ("self", "user", "commentary") else "tool"
        if self.state == "text" and to != "self" and self.shown:
            out.append(("content", "\n\n"))

    def _header(self, out, final) -> bool:
        i = self.buf.find(MESSAGE)
        if i >= 0:
            m = re.search(r"to=(\S+)", self.buf[:i])
            self.buf = self.buf[i + len(MESSAGE):]
            self._begin(out, m.group(1) if m else "user")
            return True
        head = self.buf
        for t in _ENDS:
            head = head.replace(t, "")
        if len(head) > _HEADER_MAX:
            self.buf = head
            self._begin(out, "user")
            return True
        if final:                       # a header cut short holds nothing for the user; a reply that never had one is text
            if not self.framed and START not in self.buf and not re.fullmatch(r"\s*(t|to|to=\S*\s*)?", head):
                out.append(("content", head))
            self.buf = ""
        return False

    def _end(self, final) -> tuple[str, bool]:
        """Text up to the message's end mark -> (text, whether the message ended)."""
        hits = [(self.buf.find(t), t) for t in _ENDS if t in self.buf]
        if hits:
            i, t = min(hits)
            piece, self.buf = self.buf[:i], self.buf[i + (0 if t == START else len(t)):]
            return piece, True
        keep = 0 if final else _held(self.buf, _ENDS)
        cut = len(self.buf) - keep
        piece, self.buf = self.buf[:cut], self.buf[cut:]
        return piece, False

    def _text(self, out, final) -> bool:
        piece, ended = self._end(final)
        out.append(("reasoning" if self.to == "self" else "content", piece))
        self.shown = self.shown or (self.to != "self" and bool(piece))
        if ended:
            self.state = "header"
        return ended

    def _tool(self, out, final) -> bool:
        """Between the tags of a call: only the tags count."""
        m = _TOOL_TAG.search(self.buf)
        ends = [i for i in map(self.buf.find, _ENDS) if i >= 0]
        if m and (not ends or m.start() < min(ends)):
            self.buf = self.buf[m.end():]
            if m.group(1) is not None:
                self._close(out)
                self.tool, self.first, self.called = self.resolve(html.unescape(m.group(1))), True, True
                out.append(("content", f"<tool_call>\n<function={self.tool}>\n<arguments>{{"))
            elif m.group(3):
                self._close(out)
            elif self.tool:
                self.param, self.value, self.state = html.unescape(m.group(2)), "", "value"
                self.streams = self.convert(self.tool, self.param, None) == "stream"
                if self.streams:
                    self._key(out)
                    out.append(("content", '"'))
            return True
        if ends or final:
            piece, ended = self._end(final)
            if ended:
                self._close(out)        # the model left </atem:invoke> out
                self.state = "header"
            if not self.called and piece.strip():
                out.append(("content", piece))      # a message to a tool with no call in it
                self.shown = True
            return ended
        return False

    def _key(self, out) -> None:
        out.append(("content", ("" if self.first else ", ") + json.dumps(self.param, ensure_ascii=False) + ": "))
        self.first = False

    def _close(self, out) -> None:
        if self.tool:
            out.append(("content", "}</arguments>\n</function>\n</tool_call>"))
            self.tool = ""

    def _value(self, out, final) -> bool:
        i, skip = self.buf.find(_VALUE_END), len(_VALUE_END)
        tags = (_VALUE_END,)
        if not self.streams:            # the message may end right behind a complete list or object, with every closing tag left out
            tags += _ENDS
            end = min((k for k in map(self.buf.find, _ENDS) if k >= 0), default=-1)
            if end >= 0 and (i < 0 or end < i) and _complete_json(self.value + self.buf[:end]):
                i, skip = end, 0
        if i >= 0:
            cut = i
        else:
            cut, skip, ended = _call_end(self.buf, final)
            if ended:
                i = cut
            elif not final:
                cut = min(cut, len(self.buf) - _held(self.buf, tags))
        piece, self.buf = self.buf[:cut], self.buf[cut + (skip if i >= 0 else 0):]
        if self.streams:                # \u003c: a tag quoted in a value must not end the call for the parser behind this
            out.append(("content", json.dumps(piece, ensure_ascii=False)[1:-1].replace("<", "\\u003c")))
        else:
            self.value += piece
        if i < 0:
            return False
        if self.streams:
            out.append(("content", '"'))
        else:
            done = self.convert(self.tool, self.param, self.value)
            if done is not None:
                self._key(out)
                out.append(("content", done.replace("<", "\\u003c")))
        self.state = "tool"
        return True
