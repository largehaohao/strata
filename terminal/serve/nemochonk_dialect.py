"""Mistral 5 NemoChonk-Nano-95B-A7B chat protocol dialect for Strata serve.

Matches the AtomicChat / llama.cpp PR #35028 Tekken chat template:
  - BOS: <s> (id 1), EOS: </s> (id 2)
  - System prompt: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
  - Model settings: [MODEL_SETTINGS]{"reasoning_effort": "low|high|max"}[/MODEL_SETTINGS]
  - User turn: [INST]...[/INST]
  - Assistant turn: ...</s> (optional [THINK]...[/THINK] reasoning block)
  - Tool calls: [TOOL_CALLS]name[ARGS]{...}
  - Recommended sampling: temperature=1.0, top_p=1.0, min_p=0.005
"""
from __future__ import annotations

import re

SIGNATURE = "[MODEL_SETTINGS]"
EFFORTS = ("low", "high", "max")
BOS_ID = 1
EOS_IDS = (2,)
BOS_STR = "<s>"
EOS_STR = "</s>"
SAMPLING_DEFAULT = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.005,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

#: client reasoning effort word -> NemoChonk effort level
EFFORT = {
    "none": "low",
    "off": "low",
    "minimal": "low",
    "disabled": "low",
    "false": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}

THINK = "[THINK]"
THINK_END = "[/THINK]"
CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"

_TEXT_TAGS = (THINK, THINK_END, CALLS)
_NAME_TAGS = (ARGS,)
_MAX_TAG = max(len(t) for t in (_TEXT_TAGS + _NAME_TAGS))


def is_nemochonk_template(source: str) -> bool:
    """True for the Mistral 5 NemoChonk chat template."""
    return SIGNATURE in source and "[INST]" in source and "reasoning_effort" in source


def effort_kwargs(value) -> dict:
    """Map client reasoning_effort to NemoChonk template kwargs (low, high, max)."""
    if value is None or value == "":
        return {"reasoning_effort": "high"}
    if value is False:
        return {"reasoning_effort": "low"}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use low, high or max")
    return {"reasoning_effort": EFFORT[key]}


def template_kwargs(kwargs: dict) -> dict:
    """Normalize raw chat_template_kwargs for NemoChonk and provide bos_token/eos_token."""
    out = dict(kwargs or {})
    if out.pop("enable_thinking", None) is False:
        out["reasoning_effort"] = "low"
    eff = out.get("reasoning_effort")
    if eff is not None:
        out["reasoning_effort"] = EFFORT.get(str(eff).strip().lower(), "high")
    else:
        out["reasoning_effort"] = "high"
    out.setdefault("bos_token", BOS_STR)
    out.setdefault("eos_token", EOS_STR)
    return out


class NemoChonkDialect:
    """Stateful streaming translator turning `[THINK]...[/THINK]` and `[TOOL_CALLS]NAME[ARGS]{...}`
    into `<think>...</think>` and `<tool_call>\\n<function=NAME>\\n<arguments>{...}</arguments>\\n</function>\\n</tool_call>`
    so serve's OutputParser handles reasoning, tool calls, and streaming incrementally."""

    def __init__(self):
        self.state = "text"
        self.in_think = False
        self.buf = ""
        self.acc = ""
        self.name = ""
        self.depth = 0
        self.in_str = False
        self.esc = False
        self.started_json = False

    def _split(self, tags):
        best, which = -1, None
        for t in tags:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        start = max(0, len(self.buf) - _MAX_TAG + 1)
        j = self.buf.find("[", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
            j = self.buf.find("[", j + 1)
        return -1, None, -1

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        """Incremental channel-tagged translation: emits ('reasoning', ...) for [THINK]...[/THINK]
        and ('content', ...) for plain text and <tool_call>...</tool_call> XML."""
        self.buf += text
        out: list[tuple[str, str]] = []

        def emit(kind: str, s: str):
            if not s:
                return
            if out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1] + s)
            else:
                out.append((kind, s))

        while self.buf:
            if self.state == "text":
                i, tag, hold = self._split(_TEXT_TAGS)
                ch = "reasoning" if self.in_think else "content"
                if tag is None:
                    end = len(self.buf) if (hold < 0 or final) else hold
                    chunk, self.buf = self.buf[:end], self.buf[end:]
                    emit(ch, chunk)
                    break
                chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
                emit(ch, chunk)
                if tag == THINK:
                    self.in_think = True
                elif tag == THINK_END:
                    if self.in_think:
                        self.in_think = False
                    else:
                        emit("content", tag)
                elif tag == CALLS:
                    self.in_think = False
                    self.state = "name"
                    self.acc = ""
                    self.name = ""
            elif self.state == "name":
                i, tag, hold = self._split(_NAME_TAGS)
                if tag is None:
                    end = len(self.buf) if (hold < 0 or final) else hold
                    chunk, self.buf = self.buf[:end], self.buf[end:]
                    self.acc += chunk
                    break
                chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
                self.acc += chunk
                self.name = self.acc.strip()
                self.acc = ""
                self.depth = 0
                self.in_str = False
                self.esc = False
                self.started_json = False
                self.state = "args"
                emit("content", f"<tool_call>\n<function={self.name}>\n<arguments>")
            elif self.state == "args":
                consumed = 0
                closed = False
                to_raw = False
                parts: list[str] = []
                for idx, ch in enumerate(self.buf):
                    if not self.started_json:
                        if ch.isspace():
                            consumed = idx + 1
                            parts.append(ch)
                            continue
                        if ch == "{":
                            consumed = idx + 1
                            self.started_json = True
                            self.depth = 1
                            parts.append(ch)
                            continue
                        # Non-object argument payload: switch to raw_args so the entire
                        # payload stays inside <arguments> until the next control tag or EOF.
                        consumed = idx
                        to_raw = True
                        break
                    consumed = idx + 1
                    parts.append(ch)
                    if self.esc:
                        self.esc = False
                    elif ch == "\\" and self.in_str:
                        self.esc = True
                    elif ch == '"':
                        self.in_str = not self.in_str
                    elif not self.in_str:
                        if ch == "{":
                            self.depth += 1
                        elif ch == "}":
                            self.depth -= 1
                            if self.depth == 0:
                                closed = True
                                break
                self.buf = self.buf[consumed:]
                emit("content", "".join(parts))
                if to_raw:
                    self.state = "raw_args"
                elif closed:
                    emit("content", "</arguments>\n</function>\n</tool_call>")
                    self.state = "text"
                else:
                    break
            elif self.state == "raw_args":
                i, tag, hold = self._split(_TEXT_TAGS)
                if tag is None:
                    end = len(self.buf) if (hold < 0 or final) else hold
                    chunk, self.buf = self.buf[:end], self.buf[end:]
                    emit("content", chunk)
                    break
                chunk, self.buf = self.buf[:i], self.buf[i:]
                emit("content", chunk)
                emit("content", "</arguments>\n</function>\n</tool_call>")
                self.state = "text"
        if final:
            if self.state == "name":
                name = self.acc.strip()
                if name:
                    emit("content", f"<tool_call>\n<function={name}>\n<arguments>{{}}</arguments>\n</function>\n</tool_call>")
                self.acc = ""
            elif self.state in ("args", "raw_args"):
                emit("content", "</arguments>\n</function>\n</tool_call>")
            self.state = "text"
            self.in_think = False
        return out

    def feed(self, text: str = "", final: bool = False) -> str:
        was_think = self.in_think
        chunks = self.feed_channels(text, final=final)
        out: list[str] = []
        for kind, s in chunks:
            if kind == "reasoning":
                if not was_think:
                    out.append("<think>")
                    was_think = True
                out.append(s)
            else:
                if was_think:
                    out.append("</think>")
                    was_think = False
                out.append(s)
        if was_think and (not self.in_think or final):
            out.append("</think>")
        return "".join(out)


def force_text(force):
    """Translate OutputParser's forced_call opener into NemoChonk syntax."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + (f"{m.group(1)}{ARGS}" if m.group(1) else "")


def translate(text: str) -> str:
    """Translate an entire NemoChonk reply at once."""
    return NemoChonkDialect().feed(text, final=True)
