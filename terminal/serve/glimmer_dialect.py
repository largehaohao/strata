"""Meta Muse-Glimmer-1.5-30B chat & reasoning protocol dialect for Strata serve.

Matches unsloth/Muse-Glimmer-1.5-30B-GGUF metadata:
  - Architecture: muse-glimmer (tokenizer pre: inkling2)
  - BOS: 200000, EOS: 200001, EOT: 200008, PAD: 200018, MASK (DFlash-2): 201818
  - Recommended sampling: temperature=1.0, top_p=0.95, top_k=64
  - Reasoning effort levels: low, medium, high, xhigh (template default: xhigh)
  - Supports streaming <|thought|>...<|end_thought|> / <think>...</think> reasoning blocks.
"""
from __future__ import annotations

BOS_ID = 200000
EOS_IDS = (200001, 200008)
EOT_ID = 200008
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
_MAX_TAG = max(len(t) for t in (_THINK_OPEN + _THINK_CLOSE))


def is_glimmer_template(source: str) -> bool:
    """True for Meta Muse-Glimmer-1.5 chat templates."""
    if not source:
        return False
    return ("reasoning_effort" in source and
            ("xhigh" in source or "<|thought|>" in source or "<|end_thought|>" in source) and
            "[MODEL_SETTINGS]" not in source)


def effort_kwargs(value) -> dict:
    """Map client reasoning_effort to Muse-Glimmer template kwargs."""
    if value is None or value == "":
        return {"reasoning_effort": "xhigh"}
    if value is False:
        return {"reasoning_effort": "low"}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use low, medium, high or xhigh")
    return {"reasoning_effort": EFFORT[key]}


def template_kwargs(kwargs: dict) -> dict:
    """Normalize chat_template_kwargs for Muse-Glimmer-1.5."""
    out = dict(kwargs or {})
    if out.pop("enable_thinking", None) is False:
        out["reasoning_effort"] = "low"
    eff = out.get("reasoning_effort")
    if eff is not None:
        out["reasoning_effort"] = EFFORT.get(str(eff).strip().lower(), "xhigh")
    return out


class GlimmerDialect:
    """Streaming parser splitting Muse-Glimmer reasoning blocks from visible assistant text."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, piece: str) -> tuple[str, str]:
        """Return (reasoning_delta, content_delta) for an incoming text piece."""
        self._buf += piece
        out_r: list[str] = []
        out_c: list[str] = []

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

            # Keep potential partial tag suffix buffered
            keep = 0
            for t in tags:
                max_k = min(len(self._buf), len(t) - 1)
                for k in range(max_k, 0, -1):
                    if self._buf.endswith(t[:k]):
                        keep = max(keep, k)
                        break
            emit = self._buf[:len(self._buf) - keep] if keep else self._buf
            self._buf = self._buf[len(self._buf) - keep:] if keep else ""
            if emit:
                (out_r if self._in_think else out_c).append(emit)
            break

        return "".join(out_r), "".join(out_c)

    def flush(self) -> tuple[str, str]:
        """Flush any buffered tail at end of generation."""
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return (rem, "") if self._in_think else ("", rem)
