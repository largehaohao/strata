"""Shared test fixtures for Strata terminal tests."""

from __future__ import annotations

import struct


def df2p_pack(hidden: int = 2048, vocab: int = 248320, taps=(19, 23, 27, 31, 35), tensor_bytes: int = 2 << 20, magic: bytes = b"DF2P",
              version: int = 1, truncate: int = 0) -> bytes:
    """A whole DFlash2 runtime pack as tools/dflash2_pack.py writes one: "DF2P", u32 version 1, u32 index length (padded so the data starts on a 4096
    multiple), the index ("cfg <key> <value>" lines and one "t <name> <dtype> <rows> <cols> <offset> <bytes>" tensor), then the tensor's bytes.  `truncate`
    cuts that many bytes off the end (a pack that is shorter than its index says); `magic` / `version` make files the loader must refuse."""
    lines = [f"cfg hidden {hidden}", f"cfg vocab {vocab}", "cfg taps " + ",".join(str(t) for t in taps),
             "t w q8_0 1 %d 0 %d" % (tensor_bytes, tensor_bytes), "end"]
    index = ("\n".join(lines) + "\n").encode()
    index += b" " * ((-(len(index) + 12)) % 4096)
    body = magic + struct.pack("<II", version, len(index)) + index + b"\0" * tensor_bytes
    return body[:-truncate] if truncate else body
