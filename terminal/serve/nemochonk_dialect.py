"""Mistral 5 NemoChonk-Nano-95B-A7B chat protocol dialect for Strata serve.

Matches the AtomicChat / llama.cpp PR #35028 Tekken chat template:
  - BOS: <s> (id 1), EOS: </s> (id 2)
  - System prompt: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
  - Model settings: [MODEL_SETTINGS]{"reasoning_effort": "low|high|max"}[/MODEL_SETTINGS]
  - User turn: [INST]...[/INST]
  - Assistant turn: ...</s> (optional [THINK]...[/THINK] reasoning block)
  - Recommended sampling: temperature=1.0, top_p=1.0, min_p=0.005
"""
from __future__ import annotations

SIGNATURE = "[MODEL_SETTINGS]"
EFFORTS = ("low", "high", "max")
BOS_ID = 1
EOS_IDS = (2,)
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
    """Normalize raw chat_template_kwargs for NemoChonk."""
    out = dict(kwargs or {})
    if out.pop("enable_thinking", None) is False:
        out["reasoning_effort"] = "low"
    eff = out.get("reasoning_effort")
    if eff is not None:
        out["reasoning_effort"] = EFFORT.get(str(eff).strip().lower(), "high")
    else:
        out["reasoning_effort"] = "high"
    return out
