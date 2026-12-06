"""Qwen4-35B-A3B's chat protocol, as serve needs it (the template is tests/data/qwen4/chat_template.jinja = tokenizer-compat/chat_template.jinja of the HF repo).

What differs from the Qwen3.8-Flash-Next template serve already knows (checked by tools/qwen4_tok_intake.py against the reference encoder and the owner's BF16
transcripts: every prompt token count equal, 8 turns up to 55,708 tokens):

  * Effort words are `xhigh`, `high`, `low`, `off` (default `high`).  The template writes `Reasoning effort is set to <word>.` as the whole system header and raises on
    anything else: `medium` and `max` are errors, and `enable_thinking=false` with a level other than `off` (or `enable_thinking=true` with `off`) is an error.
    Flash-Next's map sends `high` to `xhigh` and `medium` to `medium`: both are wrong here (`EFFORT` below is the Qwen4 map).
  * Thinking ON ends the generation prompt with `<think>` (no newline), OFF with `<think></think>`.  History turns are `<think>REASONING</think>CONTENT` with no newlines;
    with `reasoning_effort` off and no reasoning the turn is `<think></think>CONTENT`.
  * `preserve_thinking` (default true) keeps the reasoning of earlier turns; false keeps only the reasoning on and after the last user turn.
  * Tool calls are the Qwen3-coder XML serve's OutputParser already reads (`<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`);
    a tool result is its own turn `<|im_start|>tool\n...\n<|im_end|>`, not a user turn with `<tool_response>`.
  * Stop ids: <|im_end|> 248046 and <|endoftext|> 248044.  Sampling defaults: thinking temperature 1.0 / top_p 0.95 / top_k 20; non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5.
"""
from __future__ import annotations

import json

SIGNATURE = "Reasoning effort is set to"            # the system header every Qwen4 prompt starts with (template source)
EFFORTS = ("xhigh", "high", "low", "off")
EOS_IDS = (248046, 248044)                          # <|im_end|>, <|endoftext|>
THINK_ID, THINK_END_ID = 248068, 248069
TOOL_CALL_ID, TOOL_CALL_END_ID = 248058, 248059
SAMPLING_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
SAMPLING_NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def is_qwen4_template(source: str) -> bool:
    """True for the Qwen4 template: the effort header and the Qwen3-coder tool-call form together."""
    return SIGNATURE in source and "<function={function-name}>" in source


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template kwargs.  Off is `enable_thinking=False` (the template maps it to `off`)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use off, low, high or xhigh")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def template_kwargs(kwargs: dict) -> dict:
    """Request kwargs (possibly raw `chat_template_kwargs`) made safe for the template: an unknown or conflicting pair would make it raise.
    `reasoning_effort: off` becomes `enable_thinking: False`; `enable_thinking: False` wins over a level; `medium` / `max` are mapped like a client word."""
    out = dict(kwargs or {})
    eff = out.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        level = EFFORT.get(key, "high")
        if level is None:
            out.pop("reasoning_effort")
            out["enable_thinking"] = False
        else:
            out["reasoning_effort"] = level
    if out.get("enable_thinking") is False:
        out.pop("reasoning_effort", None)
    elif out.get("enable_thinking") is True and out.get("reasoning_effort") == "off":
        out.pop("reasoning_effort")
    return out


def thinking_enabled(kwargs: dict) -> bool:
    """Does the rendered generation prompt end inside `<think>` (the parser then starts in reasoning)?  Off is `enable_thinking=False` or any off-mapped `reasoning_effort`."""
    kw = kwargs or {}
    if kw.get("enable_thinking") is False:
        return False
    eff = kw.get("reasoning_effort")
    if eff is not None and eff != "":
        if EFFORT.get(str(eff).strip().lower(), "high") is None:
            return False
    return True


#: Config-level effort / thinking switch parsing (backported from main ca4837d9 / 36743a2c / c41053f0).
THINKING_WRITTEN_KEY = "ui_thinking_written"
_CONFIG_WORDS = {
    "off": "off", "none": "off", "minimal": "off", "disabled": "off", "false": "off", "no": "off", "0": "off",
    "on": "high", "true": "high", "yes": "high", "1": "high",
    "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "x-high": "xhigh", "max": "xhigh", "maximum": "xhigh",
}


def config_effort_word(value) -> str | None:
    """Normalize a run-config `effort` or `thinking` value to one of EFFORTS, or None when unset/unknown."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return "high" if value else "off"
    return _CONFIG_WORDS.get(str(value).strip().lower())


def _thinking_is_user_override(cfg: dict) -> bool:
    """`thinking: off` beats a non-off `effort` when `ui_thinking_written` recorded it was written as on (hand edit)."""
    written = config_effort_word(cfg.get(THINKING_WRITTEN_KEY))
    return written is not None and written != "off"


def config_effort_default(cfg: dict) -> str | None:
    """Default `reasoning_effort` for Qwen4 requests that name none, derived from `effort` / `thinking` when `reasoning_effort` is absent."""
    if not isinstance(cfg, dict) or cfg.get("reasoning_effort") not in (None, ""):
        return None
    effort = config_effort_word(cfg.get("effort"))
    switch = config_effort_word(cfg.get("thinking"))
    if switch == "off" and effort not in (None, "off") and _thinking_is_user_override(cfg):
        level = "off"
    else:
        level = effort or switch
    if level is None:
        return None
    return "none" if level == "off" else level


def config_effort_source(cfg: dict) -> str | None:
    """Human-readable source of the Qwen4 default thinking level for the server start-up line."""
    if not isinstance(cfg, dict):
        return None
    if cfg.get("reasoning_effort") not in (None, ""):
        return "reasoning_effort in the config"
    effort_raw, thinking_raw = cfg.get("effort"), cfg.get("thinking")
    effort, switch = config_effort_word(effort_raw), config_effort_word(thinking_raw)
    if switch == "off" and effort not in (None, "off") and _thinking_is_user_override(cfg):
        return f'thinking {json.dumps(thinking_raw)} in the config, which wins over effort {json.dumps(effort_raw)}'
    if effort:
        return f'effort {json.dumps(effort_raw)} in the config'
    return f'thinking {json.dumps(thinking_raw)} in the config' if switch else None
