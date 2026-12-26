#!/usr/bin/env python3
"""Extract Mistral5 / NemoChonk native MTP weights into a compact ~1.77 GB GGUF sidecar.

Reads ONLY the 2,081 `mtp_*` tensors (~1.88 GB raw across shards 1, 3, 4 of
`mistralai/NemoChonk-Nano-95B-A7B-Preview`), converts BF16 matrices to Q8_0,
repacks OCP MXFP4 routed experts (interleaved nibbles -> GGML split-half nibbles),
and writes a single GGUF v3 file ready for `strata-split-nemochonk-2 --mtp <file>`.
"""

import argparse
import concurrent.futures
import json
import os
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_MXFP4 = 39

# Exact NemoChonk MTP dimensions from params.json
N = 3072
N_HEAD = 16
HD = 256
IDX_HEADS = 4
IDX_DIM = 128
NEXP = 512
MOE_LATENT = 768
FF_EXP = 4096
FF_SH = 4096

SHARDS = [
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
]

# Non-expert tensor map: src_name -> (dst_name, ggml_type, gguf_ne)
# PyTorch [out, in] corresponds to GGUF ne=[in, out]
F32_MAP: Dict[str, Tuple[str, Tuple[int, ...]]] = {
    "mtp_norm_e.weight": ("mtp.norm_e.weight", (N,)),
    "mtp_norm_h.weight": ("mtp.norm_h.weight", (N,)),
    "mtp_norm.weight": ("mtp.norm.weight", (N,)),
    "mtp_layers.0.attention_norm.weight": ("mtp.0.attn_norm.weight", (N,)),
    "mtp_layers.0.attention.indexer.q_input_norm.weight": ("mtp.0.indexer_q_norm.weight", (N,)),
    "mtp_layers.0.attention.indexer.q_input_norm.bias": ("mtp.0.indexer_q_norm.bias", (N,)),
    "mtp_layers.0.attention.indexer.k_norm.weight": ("mtp.0.indexer_k_norm.weight", (IDX_DIM,)),
    "mtp_layers.0.attention.indexer.k_norm.bias": ("mtp.0.indexer_k_norm.bias", (IDX_DIM,)),
    "mtp_layers.0.ffn_norm.weight": ("mtp.0.ffn_norm.weight", (N,)),
    "mtp_layers.0.shortcut_moe_pre_norm.weight": ("mtp.0.ffn_pre_exp_norm.weight", (N,)),
    "mtp_layers.0.routed_expert_norm.weight": ("mtp.0.ffn_routed_norm.weight", (MOE_LATENT,)),
    "mtp_layers.0.gate.weight": ("mtp.0.ffn_gate_inp.weight", (N, NEXP)),
    "mtp_layers.0.router_biases": ("mtp.0.exp_probs_b.bias", (NEXP,)),
}

Q8_MAP: Dict[str, Tuple[str, Tuple[int, ...]]] = {
    "mtp_linear.weight": ("mtp.linear.weight", (2 * N, N)),
    "mtp_layers.0.attention.wq.weight": ("mtp.0.attn_q.weight", (N, N_HEAD * HD)),
    "mtp_layers.0.attention.wk.weight": ("mtp.0.attn_k.weight", (N, HD)),
    "mtp_layers.0.attention.wv.weight": ("mtp.0.attn_v.weight", (N, HD)),
    "mtp_layers.0.attention.wo.weight": ("mtp.0.attn_output.weight", (N_HEAD * HD, N)),
    "mtp_layers.0.attention.indexer.wq_b.weight": ("mtp.0.indexer_wq_b.weight", (N, IDX_HEADS * IDX_DIM)),
    "mtp_layers.0.attention.indexer.wk.weight": ("mtp.0.indexer_wk.weight", (N, IDX_DIM)),
    "mtp_layers.0.attention.indexer.weights_proj.weight": ("mtp.0.indexer_proj.weight", (N, IDX_HEADS)),
    "mtp_layers.0.routed_expert_down_proj.weight": ("mtp.0.ffn_latent_down.weight", (N, MOE_LATENT)),
    "mtp_layers.0.routed_expert_up_proj.weight": ("mtp.0.ffn_latent_up.weight", (MOE_LATENT, N)),
    "mtp_layers.0.shared_experts.w1.weight": ("mtp.0.ffn_up_shexp.weight", (N, FF_SH)),
    "mtp_layers.0.shared_experts.w2.weight": ("mtp.0.ffn_down_shexp.weight", (FF_SH, N)),
}

EXP_RE = re.compile(r"^mtp_layers\.0\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")


def bf16_bytes_to_f32(raw: bytes, nelem: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2", count=nelem)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_bytes_to_f32(raw: bytes, nelem: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4", count=nelem).copy()


def decode_to_f32(raw: bytes, dtype: str, nelem: int) -> np.ndarray:
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, nelem)
    if dtype == "F32":
        return f32_bytes_to_f32(raw, nelem)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2", count=nelem).astype(np.float32)
    raise ValueError(f"Unsupported scalar weight dtype: {dtype}")


def round_e4m3(x: np.ndarray) -> np.ndarray:
    """The nearest FP8 E4M3 values (largest 448, smallest step 2^-9)."""
    a = np.abs(x)
    _, e = np.frexp(a)
    step = np.ldexp(np.float32(1.0), np.maximum(e - 1, -6) - 3)
    return np.copysign(np.minimum(np.rint(a / step) * step, 448.0), x).astype(np.float32)


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Quantize flat float32 array (multiple of 32) to GGML_TYPE_Q8_0 (34B per 32)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires multiple of 32 elements, got {flat.size}")
    blks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)[:, None]
    inv = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 > 0.0)
    qs = np.clip(np.rint(blks * inv), -127, 127).astype(np.int8)

    out = np.empty((blks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def ocp_mxfp4_to_ggml(w_u8: np.ndarray, scale_u8: np.ndarray) -> bytes:
    """Convert OCP MXFP4 (weight [rows, K/2] + e8m0 [rows, K/32]) to GGML_TYPE_MXFP4 ([rows, K/32, 17]).

    OCP packs byte b[j] = (x[2j] & 0x0F) | ((x[2j+1] & 0x0F) << 4) for j=0..15.
    GGML packs byte q[j] = (x[j] & 0x0F) | ((x[j+16] & 0x0F) << 4) for j=0..15.
    """
    rows, half_k = w_u8.shape
    if half_k % 16 != 0:
        raise ValueError(f"Expected K/2 divisible by 16, got {half_k}")
    nb = half_k // 16
    if scale_u8.shape != (rows, nb):
        raise ValueError(f"Scale shape mismatch: {scale_u8.shape} vs {(rows, nb)}")

    b = w_u8.reshape(rows, nb, 16)
    lo, hi = b[:, :, :8], b[:, :, 8:]   # x[0..15] and x[16..31]
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale_u8
    out[:, :, 1::2] = (lo & 0x0F) | (hi << 4)
    out[:, :, 2::2] = (lo >> 4) | (hi & 0xF0)
    return out.tobytes()


def f32_to_ocp_mxfp4_ref(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Reference encoder for --self-test: quantize float32 [rows, K] to OCP MXFP4 + e8m0."""
    lut = np.array([
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ], dtype=np.float32)
    rows, K = vals.shape
    nb = K // 32
    blks = vals.reshape(rows, nb, 32)
    w_u8 = np.zeros((rows, nb, 16), dtype=np.uint8)
    s_u8 = np.zeros((rows, nb), dtype=np.uint8)
    for r in range(rows):
        for b in range(nb):
            v = blks[r, b]
            amax = float(np.max(np.abs(v)))
            if amax == 0.0:
                s_u8[r, b] = 127
                continue
            exp_val = int(np.ceil(np.log2(amax / 6.0)))
            exp_byte = max(1, min(254, exp_val + 127))
            s_u8[r, b] = exp_byte
            sc = 2.0 ** (exp_byte - 127)
            codes = np.argmin(np.abs(v[:, None] - lut[None, :] * sc), axis=1).astype(np.uint8)
            w_u8[r, b] = (codes[0::2] & 0x0F) | ((codes[1::2] & 0x0F) << 4)
    return w_u8.reshape(rows, K // 2), s_u8


def dequant_ggml_mxfp4(raw: bytes, rows: int, K: int) -> np.ndarray:
    """Reference GGML_TYPE_MXFP4 decoder (matches nc_model/nc_kernels kvalues/2 * 2^(e-127), 255->0)."""
    kvalues_half = np.array([
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ], dtype=np.float32)
    nb = K // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 17)
    exp = arr[:, :, 0].astype(np.int32)
    valid = (exp > 0) & (exp < 255)
    sc = np.where(valid, np.ldexp(1.0, np.where(valid, exp - 127, 0)), 0.0).astype(np.float32)[:, :, None]
    qs = arr[:, :, 1:]
    out = np.empty((rows, nb, 32), dtype=np.float32)
    out[:, :, :16] = kvalues_half[qs & 0x0F] * sc
    out[:, :, 16:] = kvalues_half[qs >> 4] * sc
    return out.reshape(rows, K)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class GgufWriter:
    def __init__(self, out_path: str):
        self.out_path = out_path
        self.kv: List[Tuple[str, int, bytes]] = []
        self.tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []  # name, ne, ggml_type, nbytes
        self.data_parts: List[bytes] = []
        self.cur_offset = 0

    def add_str(self, k: str, v: str) -> None:
        self.kv.append((k, GGUF_TYPE_STRING, _pack_str(v)))

    def add_u32(self, k: str, v: int) -> None:
        self.kv.append((k, GGUF_TYPE_UINT32, struct.pack("<I", v)))

    def add_tensor(self, name: str, ne: Tuple[int, ...], ggml_type: int, data: bytes) -> None:
        pad = (GGUF_ALIGN - (self.cur_offset % GGUF_ALIGN)) % GGUF_ALIGN
        if pad:
            self.data_parts.append(b"\x00" * pad)
            self.cur_offset += pad
        self.tensors.append((name, ne, ggml_type, self.cur_offset))
        self.data_parts.append(data)
        self.cur_offset += len(data)

    def write(self) -> int:
        hdr = bytearray(GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv)))
        for k, vtype, vbytes in self.kv:
            hdr += _pack_str(k)
            hdr += struct.pack("<I", vtype)
            hdr += vbytes
        for name, ne, gtype, off in self.tensors:
            hdr += _pack_str(name)
            hdr += struct.pack("<I", len(ne))
            for d in ne:
                hdr += struct.pack("<Q", d)
            hdr += struct.pack("<IQ", gtype, off)

        pad = (GGUF_ALIGN - (len(hdr) % GGUF_ALIGN)) % GGUF_ALIGN
        hdr += b"\x00" * pad

        tmp_path = self.out_path + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(hdr)
            for part in self.data_parts:
                f.write(part)
        os.replace(tmp_path, self.out_path)
        return len(hdr) + self.cur_offset


def parse_safetensors_local_header(path: Path) -> Tuple[int, Dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def http_get_range(url: str, start: int, end_inclusive: int, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "strata-mtp-extract/1.0", "Range": f"bytes={start}-{end_inclusive}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    expect = end_inclusive - start + 1
    if len(data) != expect:
        raise RuntimeError(f"Short HTTP range read from {url}: got {len(data)}, expected {expect}")
    return data


def download_mtp_spans_from_url(base_url: str, cache_dir: Path, workers: int) -> List[Tuple[str, Path, int, Dict]]:
    """Download ONLY MTP byte spans from HF shards 1, 3, 4 into cache_dir sparse/span files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for shard in SHARDS:
        url = base_url.rstrip("/") + "/" + shard
        hdr_path = cache_dir / (shard + ".hdr.json")
        if hdr_path.exists():
            meta = json.loads(hdr_path.read_text("utf-8"))
            data_base = int(meta["data_base"])
            hdr = meta["hdr"]
        else:
            print(f"[fetch] Reading safetensors header: {shard}")
            hlen = struct.unpack("<Q", http_get_range(url, 0, 7))[0]
            hdr = json.loads(http_get_range(url, 8, 8 + hlen - 1).decode("utf-8"))
            data_base = 8 + hlen
            hdr_path.write_text(json.dumps({"data_base": data_base, "hdr": hdr}), encoding="utf-8")

        spans: List[Tuple[int, int]] = []
        for k, v in hdr.items():
            if k == "__metadata__" or not k.startswith("mtp_"):
                continue
            a, b = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            spans.append((data_base + a, data_base + b))
        spans.sort()
        merged: List[List[int]] = []
        for a, b in spans:
            if merged and a <= merged[-1][1] + (1 << 20):
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])

        total_bytes = sum(b - a for a, b in merged)
        print(f"[fetch] {shard}: {len(spans)} MTP tensors in {len(merged)} span(s), {total_bytes / 1e6:.2f} MB")
        span_index = []
        tasks = []
        for idx, (a, b) in enumerate(merged):
            sp_path = cache_dir / f"{shard}.span_{idx}.bin"
            span_index.append((a, b, str(sp_path)))
            if not sp_path.exists() or sp_path.stat().st_size != (b - a):
                tasks.append((idx, a, b, sp_path))

        # Split large spans into 16 MB resumable chunks
        CHUNK = 4 << 20
        for idx, a, b, sp_path in tasks:
            sz = b - a
            tmp_sp = Path(str(sp_path) + ".part")
            if not tmp_sp.exists() or tmp_sp.stat().st_size != sz:
                with open(tmp_sp, "wb") as f:
                    f.truncate(sz)
            done_file = Path(str(sp_path) + ".chunks.json")
            done_set = set(json.loads(done_file.read_text("utf-8")) if done_file.exists() else [])
            chunks = [(c0, min(sz, c0 + CHUNK)) for c0 in range(0, sz, CHUNK) if c0 not in done_set]
            print(f"[fetch] Downloading {sp_path.name}: {len(chunks)} chunks remaining ({sz / 1e6:.2f} MB)")

            def dl_chunk(c0: int, c1: int) -> int:
                for attempt in range(12):
                    try:
                        buf = http_get_range(url, a + c0, a + c1 - 1, timeout=60)
                        break
                    except (OSError, RuntimeError):
                        if attempt == 11:
                            raise
                        time.sleep(min(2 * (attempt + 1), 15))
                with open(tmp_sp, "r+b") as f:
                    f.seek(c0)
                    f.write(buf)
                return c0

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(dl_chunk, c0, c1): c0 for c0, c1 in chunks}
                for fut in concurrent.futures.as_completed(futs):
                    c0 = fut.result()
                    done_set.add(c0)
                    done_file.write_text(json.dumps(sorted(done_set)))
                    print(f"[fetch] {sp_path.name}: {len(done_set) * CHUNK / 1e6:.0f}/{sz / 1e6:.0f} MB", flush=True)
            os.replace(tmp_sp, sp_path)
            if done_file.exists():
                done_file.unlink()

        result.append((shard, cache_dir, data_base, {"hdr": hdr, "spans": span_index}))
    return result


class TensorReader:
    def __init__(self, src_dir: Path | None, span_sources: list | None, prefix: str = "mtp_"):
        self.items: Dict[str, Tuple[Path, int, int, str, List[int]]] = {}
        if src_dir is not None:
            for shard in (SHARDS if prefix == "mtp_" else sorted(q.name for q in src_dir.glob("consolidated-*.safetensors"))):
                p = src_dir / shard
                if not p.exists():
                    raise FileNotFoundError(f"Missing shard: {p}")
                data_base, hdr = parse_safetensors_local_header(p)
                for k, v in hdr.items():
                    if k != "__metadata__" and k.startswith(prefix):
                        a, b = int(v["data_offsets"][0]), int(v["data_offsets"][1])
                        self.items[k] = (p, data_base + a, b - a, v["dtype"], v["shape"])
        else:
            assert span_sources is not None
            for _shard, _cdir, data_base, meta in span_sources:
                hdr = meta["hdr"]
                spans = meta["spans"]
                for k, v in hdr.items():
                    if not k.startswith("mtp_"):
                        continue
                    abs_a = data_base + int(v["data_offsets"][0])
                    abs_b = data_base + int(v["data_offsets"][1])
                    found = None
                    for sa, sb, sp_path in spans:
                        if abs_a >= sa and abs_b <= sb:
                            found = (Path(sp_path), abs_a - sa, abs_b - abs_a)
                            break
                    if found is None:
                        raise RuntimeError(f"Span missing for {k}")
                    self.items[k] = (found[0], found[1], found[2], v["dtype"], v["shape"])

    def read_raw(self, name: str) -> Tuple[bytes, str, List[int]]:
        if name not in self.items:
            raise KeyError(f"Missing MTP tensor: {name}")
        path, off, sz, dtype, shape = self.items[name]
        with open(path, "rb") as f:
            f.seek(off)
            raw = f.read(sz)
        if len(raw) != sz:
            raise RuntimeError(f"Short read for {name}: {len(raw)} vs {sz}")
        return raw, dtype, shape

    def read_f32(self, name: str, rows: Tuple[int, int] | None = None) -> np.ndarray:
        """The tensor as float32, `rows` = (first, count) for a part of it. A matrix with FP8 scales is rounded to FP8, as the model runs it."""
        path, off, sz, dtype, shape = self.items[name]
        r0, n = rows or (0, shape[0])
        rb = sz // shape[0]
        with open(path, "rb") as f:
            f.seek(off + r0 * rb)
            raw = f.read(n * rb)
        w = decode_to_f32(raw, dtype, n * int(np.prod(shape[1:], dtype=np.int64))).reshape(n, *shape[1:])
        qs = name[: -len(".weight")] + ".qscale_weight"
        if name.endswith(".weight") and qs in self.items:
            scale = self.read_f32(qs, rows)[:, :, None]
            w_blk = w.reshape(n, -1, 32)
            safe_scale = np.where(scale != 0.0, scale, 1.0)
            w = np.where(scale != 0.0, round_e4m3(w_blk / safe_scale) * scale, 0.0).reshape(w.shape)
        return w


def build_gguf_from_reader(reader: TensorReader, out_path: str) -> None:
    w = GgufWriter(out_path)
    w.add_str("general.architecture", "nemochonk-mtp")
    w.add_u32("nemochonk.mtp.n_layers", 1)
    w.add_u32("nemochonk.mtp.depth", 3)

    for src, (dst, ne) in F32_MAP.items():
        arr = reader.read_f32(src)
        if arr.size != int(np.prod(ne)):
            raise RuntimeError(f"Unexpected shape of {src}: {arr.shape}")
        w.add_tensor(dst, ne, GGML_TYPE_F32, np.ascontiguousarray(arr, dtype="<f4").tobytes())

    for src, (dst, ne) in Q8_MAP.items():
        arr = reader.read_f32(src)
        if arr.size != int(np.prod(ne)):
            raise RuntimeError(f"Unexpected shape of {src}: {arr.shape}")
        w.add_tensor(dst, ne, GGML_TYPE_Q8_0, quantize_q8_0(arr))

    # Pack 512 routed MXFP4 experts for up (w1) and down (w2)
    up_parts = []
    dn_parts = []
    for e in range(NEXP):
        rw_up, dt_up, sh_up = reader.read_raw(f"mtp_layers.0.experts.{e}.w1.weight")
        rs_up, _, ss_up = reader.read_raw(f"mtp_layers.0.experts.{e}.w1.weight_scale")
        if dt_up != "U8" or sh_up != [FF_EXP, MOE_LATENT // 2] or ss_up != [FF_EXP, MOE_LATENT // 32]:
            raise RuntimeError(f"Unexpected up expert {e} shape {sh_up}/{ss_up} dtype {dt_up}")
        up_parts.append(ocp_mxfp4_to_ggml(np.frombuffer(rw_up, dtype=np.uint8).reshape(FF_EXP, MOE_LATENT // 2),
                                          np.frombuffer(rs_up, dtype=np.uint8).reshape(FF_EXP, MOE_LATENT // 32)))

        rw_dn, dt_dn, sh_dn = reader.read_raw(f"mtp_layers.0.experts.{e}.w2.weight")
        rs_dn, _, ss_dn = reader.read_raw(f"mtp_layers.0.experts.{e}.w2.weight_scale")
        if dt_dn != "U8" or sh_dn != [MOE_LATENT, FF_EXP // 2] or ss_dn != [MOE_LATENT, FF_EXP // 32]:
            raise RuntimeError(f"Unexpected down expert {e} shape {sh_dn}/{ss_dn} dtype {dt_dn}")
        dn_parts.append(ocp_mxfp4_to_ggml(np.frombuffer(rw_dn, dtype=np.uint8).reshape(MOE_LATENT, FF_EXP // 2),
                                          np.frombuffer(rs_dn, dtype=np.uint8).reshape(MOE_LATENT, FF_EXP // 32)))

    w.add_tensor("mtp.0.ffn_up_exps.weight", (MOE_LATENT, FF_EXP, NEXP), GGML_TYPE_MXFP4, b"".join(up_parts))
    w.add_tensor("mtp.0.ffn_down_exps.weight", (FF_EXP, MOE_LATENT, NEXP), GGML_TYPE_MXFP4, b"".join(dn_parts))

    total = w.write()
    print(f"[ok] Wrote {out_path} ({total / 1e6:.2f} MB, {len(w.tensors)} tensors)")


def make_synthetic_gguf(out_path: str) -> None:
    """Create a valid deterministic synthetic nemochonk-mtp.gguf with exact production shapes."""
    rng = np.random.default_rng(42)
    w = GgufWriter(out_path)
    w.add_str("general.architecture", "nemochonk-mtp")
    w.add_u32("nemochonk.mtp.n_layers", 1)
    w.add_u32("nemochonk.mtp.depth", 3)

    for src, (dst, ne) in F32_MAP.items():
        if "probs_b" in dst or ".bias" in dst:
            arr = np.zeros(int(np.prod(ne)), dtype=np.float32)
        elif "gate_inp" in dst:
            arr = rng.normal(0.0, 0.02, size=int(np.prod(ne))).astype(np.float32)
        else:
            arr = np.ones(int(np.prod(ne)), dtype=np.float32)
        w.add_tensor(dst, ne, GGML_TYPE_F32, np.ascontiguousarray(arr, dtype="<f4").tobytes())

    for src, (dst, ne) in Q8_MAP.items():
        nelem = int(np.prod(ne))
        # Fast pattern Q8_0 blocks (exact valid Q8_0, ~100ms total instead of large RNG quantize)
        nblk = nelem // 32
        blk = np.empty((nblk, 34), dtype=np.uint8)
        d16 = np.float16(0.005)
        blk[:, :2] = np.frombuffer(d16.tobytes(), dtype=np.uint8)
        pattern = np.array([((i * 7 + 3) % 9) - 4 for i in range(32)], dtype=np.int8).view(np.uint8)
        blk[:, 2:] = pattern[None, :]
        w.add_tensor(dst, ne, GGML_TYPE_Q8_0, blk.tobytes())

    # 1 template expert pattern repeated across 512 experts
    up_blk = np.zeros((FF_EXP, MOE_LATENT // 32, 17), dtype=np.uint8)
    up_blk[:, :, 0] = 122  # 2^-5
    up_blk[:, :, 1:] = 0x21
    up_bytes = up_blk.tobytes()
    dn_blk = np.zeros((MOE_LATENT, FF_EXP // 32, 17), dtype=np.uint8)
    dn_blk[:, :, 0] = 122
    dn_blk[:, :, 1:] = 0x12
    dn_bytes = dn_blk.tobytes()

    w.add_tensor("mtp.0.ffn_up_exps.weight", (MOE_LATENT, FF_EXP, NEXP), GGML_TYPE_MXFP4, up_bytes * NEXP)
    w.add_tensor("mtp.0.ffn_down_exps.weight", (FF_EXP, MOE_LATENT, NEXP), GGML_TYPE_MXFP4, dn_bytes * NEXP)
    total = w.write()
    print(f"[ok] Wrote synthetic {out_path} ({total / 1e6:.2f} MB, {len(w.tensors)} tensors)")


def run_self_test() -> None:
    rng = np.random.default_rng(12345)
    # 1. Test BF16 -> Q8_0 roundtrip (including all-zero block without divide warning)
    x = rng.normal(0.0, 1.5, size=(128, 64)).astype(np.float32)
    x[0, :32] = 0.0
    q8 = quantize_q8_0(x)
    assert len(q8) == (128 * 64 // 32) * 34
    arr = np.frombuffer(q8, dtype=np.uint8).reshape(-1, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    deq = (qs * d).reshape(128, 64)
    max_q8_err = float(np.max(np.abs(deq - x)))
    assert max_q8_err < 0.08, f"Q8_0 roundtrip error too high: {max_q8_err}"
    assert np.all(deq[0, :32] == 0.0)

    # 2. Test OCP -> GGML MXFP4 nibble repacking against reference dequantization (incl. E8M0=255 sentinel)
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    rows, K = 8, 96
    idx = rng.integers(0, 16, size=(rows, K), dtype=np.uint8)
    s_u8 = rng.integers(124, 130, size=(rows, K // 32), dtype=np.uint8)
    s_u8[0, 0] = 255
    valid = (s_u8 > 0) & (s_u8 < 255)
    sc = np.where(valid, np.ldexp(1.0, np.where(valid, s_u8.astype(np.int32) - 127, 0)), 0.0).astype(np.float32)
    ref_vals = lut[idx] * np.repeat(sc, 32, axis=1)
    # Encode in OCP interleaved nibble layout: byte j = (x[2j] | (x[2j+1] << 4))
    idx_b = idx.reshape(rows, K // 32, 32)
    ocp_w = (idx_b[:, :, 0::2] & 0x0F) | ((idx_b[:, :, 1::2] & 0x0F) << 4)
    ocp_w = ocp_w.reshape(rows, K // 2)
    ggml_raw = ocp_mxfp4_to_ggml(ocp_w, s_u8)
    got_vals = dequant_ggml_mxfp4(ggml_raw, rows, K)
    assert np.array_equal(got_vals, ref_vals), f"OCP->GGML MXFP4 nibble mismatch!"
    assert np.all(got_vals[0, :32] == 0.0)

    e = np.array([1.0, 1.0625, 1.1875, 0.0, 500.0, 2.0 ** -9, 0.6 * 2.0 ** -9, -17.0], dtype=np.float32)
    assert round_e4m3(e).tolist() == [1.0, 1.0, 1.25, 0.0, 448.0, 2.0 ** -9, 2.0 ** -9, -16.0]

    # 3. Test GGUF v3 header + tensor alignment write
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.gguf")
        gw = GgufWriter(p)
        gw.add_str("general.architecture", "nemochonk-mtp")
        gw.add_u32("nemochonk.mtp.depth", 3)
        gw.add_tensor("mtp.norm.weight", (32,), GGML_TYPE_F32, np.ones(32, dtype="<f4").tobytes())
        gw.add_tensor("mtp.linear.weight", (64, 32), GGML_TYPE_Q8_0, quantize_q8_0(np.ones(64 * 32, dtype=np.float32)))
        sz = gw.write()
        with open(p, "rb") as f:
            data = f.read()
        assert len(data) == sz
        assert data[:4] == GGUF_MAGIC
        ver, nt, nkv = struct.unpack("<IQQ", data[4:24])
        assert ver == 3 and nt == 2 and nkv == 2
    print(f"[PASS] extract_nemochonk_mtp.py self-test passed (Q8_0 err={max_q8_err:.4f}, OCP->GGML MXFP4 exact)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract NemoChonk-Nano MTP weights to compact GGUF.")
    ap.add_argument("--src-dir", help="Local safetensors checkpoint directory")
    ap.add_argument("--base-url", help="HF resolve/main base URL for resumable MTP-only Range fetch")
    ap.add_argument("--cache-dir", default="/tmp/nc_mtp_cache", help="Cache directory for HTTP Range downloads")
    ap.add_argument("--workers", type=int, default=8, help="Parallel chunk download workers")
    ap.add_argument("--out", help="Output GGUF file path")
    ap.add_argument("--make-synth", help="Write deterministic synthetic MTP GGUF for testing")
    ap.add_argument("--self-test", action="store_true", help="Run unit tests on quantization & GGUF writer")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.make_synth:
        make_synthetic_gguf(args.make_synth)
        return 0
    if not args.out:
        ap.error("--out is required unless --self-test or --make-synth is set")
    if args.src_dir:
        reader = TensorReader(Path(args.src_dir), None)
        build_gguf_from_reader(reader, args.out)
        return 0
    if args.base_url:
        spans = download_mtp_spans_from_url(args.base_url, Path(args.cache_dir), args.workers)
        reader = TensorReader(None, spans)
        build_gguf_from_reader(reader, args.out)
        return 0
    ap.error("Specify one of --self-test, --make-synth, --src-dir, or --base-url")
    return 1


if __name__ == "__main__":
    sys.exit(main())
