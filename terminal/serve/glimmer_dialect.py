"""Meta Muse-Glimmer-1.5-30B chat & reasoning protocol dialect for Strata serve.

Aligned with Meta's official muse-inference & unsloth/Muse-Glimmer-1.5-30B-GGUF:
  - Architecture: muse-glimmer (tokenizer pre: inkling2)
  - Special tokens: BOS=200000, EOS=200001, EOM=200007, EOT=200008, PAD=200018,
                    START=200022, MESSAGE=200023, MASK(DFlash-2)=201818
  - Recommended sampling: temperature=1.0, top_p=0.95, top_k=64
  - Reasoning effort levels: low, medium, high, xhigh (template default: xhigh)
    Supports both `reasoning_effort` (Glimmer 1.5) and `reasoning_strength` (legacy templates).
  - Supports BOTH:
      1) Official Glimmer 1.5 recipient-routed streaming:
         `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
         (`to=self` -> reasoning_delta; `to=user` / `to=commentary` / tool channels -> content_delta)
      2) Legacy tag-delimited reasoning blocks:
         `<|thought|>...<|end_thought|>` and `<think>...</think>`
"""
from __future__ import annotations

BOS_ID = 200000
EOS_IDS = (200001, 200008)
EOM_ID = 200007
EOT_ID = 200008
PAD_ID = 200018
START_ID = 200022
MESSAGE_ID = 200023
MASK_ID = 201818

SAMPLING_DEFAULT = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

EFFORT = {
    "none": "low",
    "off": "low",
    "minimal": "low",
    "disabled": "low",
    "false": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
}

_THINK_OPEN = ("<|thought|>", "<think>")
_THINK_CLOSE = ("<|end_thought|>", "</think>")

# Official Glimmer 1.5 channel control tokens
_TOK_START = "<|start|>"
_TOK_MSG = "<|message|>"
_TOK_EOM = "<|eom|>"
_TOK_EOT = "<|eot|>"
_CHANNEL_STOP_TAGS = (_TOK_EOM, _TOK_EOT, _TOK_START)
_HEADER_MAX_LEN = 96


def is_glimmer_template(source: str) -> bool:
    """True for Meta Muse-Glimmer-1.5 chat templates (official or community)."""
    if not source or "[MODEL_SETTINGS]" in source:
        return False
    # Official Meta Glimmer 1.5 Jinja uses <|start|>, <|message|>, <|eom|>, to=self
    if "<|start|>" in source and "<|message|>" in source and ("<|eom|>" in source or "to=self" in source):
        return True
    if ("reasoning_effort" in source or "reasoning_strength" in source) and (
        "xhigh" in source or "<|thought|>" in source or "<|end_thought|>" in source
    ):
        return True
    return False


def effort_kwargs(value) -> dict:
    """Map client reasoning_effort to Muse-Glimmer template kwargs.

    Sets both `reasoning_effort` (Glimmer 1.5) and `reasoning_strength` (older templates),
    matching Meta's muse-inference SelectedTemplateChat adapter.
    """
    if value is None or value == "":
        eff = "xhigh"
    elif value is False:
        eff = "low"
    else:
        key = str(value).strip().lower()
        if key not in EFFORT:
            raise ValueError(f"unknown reasoning effort {value!r}: use low, medium, high or xhigh")
        eff = EFFORT[key]
    return {"reasoning_effort": eff, "reasoning_strength": eff}


def template_kwargs(kwargs: dict) -> dict:
    """Normalize chat_template_kwargs for Muse-Glimmer-1.5."""
    out = dict(kwargs or {})
    if out.pop("enable_thinking", None) is False:
        out["reasoning_effort"] = "low"
        out["reasoning_strength"] = "low"
        return out
    eff = out.get("reasoning_effort")
    if eff is None:
        eff = out.get("reasoning_strength")
    if eff is not None:
        norm = EFFORT.get(str(eff).strip().lower(), "xhigh")
        out["reasoning_effort"] = norm
        out["reasoning_strength"] = norm
    return out


def _partial_suffix_len(buf: str, tags: tuple[str, ...]) -> int:
    keep = 0
    for t in tags:
        max_k = min(len(buf), len(t) - 1)
        for k in range(max_k, 0, -1):
            if buf.endswith(t[:k]):
                if k > keep:
                    keep = k
                break
    return keep


def _parse_recipient(header: str) -> str:
    """Extract recipient from a Glimmer 1.5 header like 'assistant\\nto=self' or 'to=user'."""
    idx = header.rfind("to=")
    if idx == -1:
        return "user"
    rest = header[idx + 3:].strip()
    # Recipient ends at whitespace or control token
    end = 0
    while end < len(rest) and not rest[end].isspace() and rest[end] != "<":
        end += 1
    return rest[:end].lower() or "user"


class GlimmerDialect:
    """Streaming parser splitting Muse-Glimmer reasoning from visible assistant text.

    Handles both official Glimmer 1.5 recipient-routed channels
    (`to=self<|message|>...<|eom|>`, `to=user<|message|>...<|eot|>`, `to=commentary<|message|>...`)
    and legacy `<|thought|>...<|end_thought|>` / `<think>...</think>` blocks.
    """

    def __init__(self) -> None:
        self._buf = ""
        # Mode: "auto" (detecting first token), "channel" (official Glimmer 1.5), "legacy" (thought tags)
        self._mode = "auto"
        # Legacy mode state
        self._in_think = False
        # Channel mode state: "header" (awaiting <|message|>) or "body" (streaming channel payload)
        self._ch_state = "header"
        self._ch_recipient = "user"

    def _detect_mode(self) -> bool:
        """Return True if mode is decided, False if more characters are needed."""
        s = self._buf.lstrip()
        if not s:
            return False
        # Official Glimmer 1.5 generation prompt ends with `<|start|>assistant`,
        # so model output typically begins with `to=self<|message|>`, `to=user<|message|>`,
        # `\nto=self<|message|>`, or `<|start|>assistant...`.
        if s.startswith("to=") or s.startswith(_TOK_START) or _TOK_MSG in s:
            self._mode = "channel"
            self._ch_state = "header"
            return True
        if any(s.startswith(t) for t in _THINK_OPEN):
            self._mode = "legacy"
            return True
        # Could still be a prefix of "to=", "<|start|>", "<|thought|>", or "<think>"
        prefixes = ("to=", _TOK_START, _TOK_MSG) + _THINK_OPEN
        for p in prefixes:
            if len(s) < len(p) and p.startswith(s):
                return False
        # Plain text -> legacy mode (will still catch mid-stream <|thought|> or <think>)
        self._mode = "legacy"
        return True

    def _feed_channel(self, out_r: list[str], out_c: list[str]) -> None:
        while self._buf:
            if self._ch_state == "header":
                # Strip leading whitespace or repeated <|start|>/<|eom|>/<|eot|>
                stripped = self._buf.lstrip()
                if stripped.startswith(_TOK_EOM):
                    self._buf = stripped[len(_TOK_EOM):]
                    continue
                if stripped.startswith(_TOK_EOT):
                    self._buf = stripped[len(_TOK_EOT):]
                    continue
                if stripped.startswith(_TOK_START):
                    self._buf = stripped[len(_TOK_START):]
                    continue

                msg_idx = self._buf.find(_TOK_MSG)
                if msg_idx != -1:
                    header = self._buf[:msg_idx]
                    self._ch_recipient = _parse_recipient(header)
                    self._buf = self._buf[msg_idx + len(_TOK_MSG):]
                    self._ch_state = "body"
                    continue

                # Safety guard: if buffer grows beyond plausible header without <|message|>,
                # fall back to emitting as visible content.
                if len(self._buf) > _HEADER_MAX_LEN:
                    out_c.append(self._buf)
                    self._buf = ""
                    self._ch_state = "body"
                    self._ch_recipient = "user"
                break
            else:
                # Streaming channel body until <|eom|>, <|eot|>, or <|start|>
                best_idx = -1
                best_tag = ""
                for t in _CHANNEL_STOP_TAGS:
                    idx = self._buf.find(t)
                    if idx != -1 and (best_idx == -1 or idx < best_idx):
                        best_idx = idx
                        best_tag = t
                if best_idx != -1:
                    before = self._buf[:best_idx]
                    if before:
                        (out_r if self._ch_recipient == "self" else out_c).append(before)
                    self._buf = self._buf[best_idx + len(best_tag):]
                    self._ch_state = "header"
                    continue

                keep = _partial_suffix_len(self._buf, _CHANNEL_STOP_TAGS)
                emit = self._buf[:len(self._buf) - keep] if keep else self._buf
                self._buf = self._buf[len(self._buf) - keep:] if keep else ""
                if emit:
                    (out_r if self._ch_recipient == "self" else out_c).append(emit)
                break

    def _feed_legacy(self, out_r: list[str], out_c: list[str]) -> None:
        while self._buf:
            tags = _THINK_CLOSE if self._in_think else _THINK_OPEN
            best_idx = -1
            best_tag = ""
            for t in tags:
                idx = self._buf.find(t)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_tag = t
            if best_idx != -1:
                before = self._buf[:best_idx]
                if before:
                    (out_r if self._in_think else out_c).append(before)
                self._buf = self._buf[best_idx + len(best_tag):]
                self._in_think = not self._in_think
                continue

            keep = _partial_suffix_len(self._buf, tags)
            emit = self._buf[:len(self._buf) - keep] if keep else self._buf
            self._buf = self._buf[len(self._buf) - keep:] if keep else ""
            if emit:
                (out_r if self._in_think else out_c).append(emit)
            break

    def feed(self, piece: str) -> tuple[str, str]:
        """Return (reasoning_delta, content_delta) for an incoming text piece."""
        if not piece:
            return "", ""
        self._buf += piece
        out_r: list[str] = []
        out_c: list[str] = []

        if self._mode == "auto":
            if not self._detect_mode():
                return "", ""

        if self._mode == "channel":
            self._feed_channel(out_r, out_c)
        else:
            self._feed_legacy(out_r, out_c)

        return "".join(out_r), "".join(out_c)

    def flush(self) -> tuple[str, str]:
        """Flush any buffered tail at end of generation."""
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self._mode == "channel":
            if self._ch_state == "header":
                # Drop incomplete trailing control header (e.g., partial `<|start|>assistant`)
                return "", ""
            return (rem, "") if self._ch_recipient == "self" else ("", rem)
        return (rem, "") if self._in_think else ("", rem)
