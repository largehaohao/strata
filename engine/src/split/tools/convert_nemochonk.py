#!/usr/bin/env python3
"""Convert the official NemoChonk-Nano-95B-A7B safetensors to the GGUF files that strata-split-nemochonk reads.

    python convert_nemochonk.py --src-dir <folder with params.json and consolidated-*.safetensors> --out-dir <folder>

It writes NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf (about 52 GB) and mtp.gguf (about 1.8 GB).
The routed experts keep their exact MXFP4 values. The other matrices become Q8_0. A matrix with FP8 scales is first
rounded to FP8, because that is what the model computes with. The vision tower is left out: the split engine has none.
"""

import argparse
import concurrent.futures
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_nemochonk_mtp as mtp  # noqa: E402
from extract_nemochonk_mtp import FF_EXP, GGML_TYPE_F32, GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, MOE_LATENT, N, NEXP  # noqa: E402

MAIN_NAME = "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf"
MAX_FORGET = 0.1            # params.json residual.wide_residual.retention.max_forget is checked against it
T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR = 4, 5, 6, 7, 8, 9


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def blocks_of(pattern: str):
    """The 72 sublayers as 40 blocks: (mixer sublayer, is attention, FFN kind, FFN sublayer). An MoE sublayer 'E' has its tensors under the mixer's number, a dense one '-' under its own."""
    out = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            nxt = pattern[i + 1] if i + 1 < len(pattern) else ""
            kind = {"E": "moe", "-": "dense"}.get(nxt)
            out.append((i, ch == "*", kind, i if kind == "moe" else i + 1))
        elif ch not in "E-":
            raise ValueError(f"unknown sublayer kind {ch!r}")
    return out


class Plan:
    """The tensors to write: name -> (ne, type, bytes, writer). A writer yields (byte offset, bytes)."""

    def __init__(self, reader):
        self.r = reader
        self.items = []

    def f32(self, name, ne, fn):
        size = int(np.prod(ne)) * 4

        def write():
            a = np.ascontiguousarray(fn(), dtype="<f4")
            if a.nbytes != size:
                raise ValueError(f"{name}: {a.nbytes} bytes, expected {size}")
            yield 0, a.tobytes()
        self.items.append((name, tuple(ne), GGML_TYPE_F32, size, write))

    def vec(self, name, src, ne):
        self.f32(name, ne, lambda: self.r.read_f32(src))

    def q8(self, name, src, ne, perm=None):
        cols, rows = ne
        rb = cols // 32 * 34

        def write():
            for r0 in range(0, rows, 8192):
                n = min(8192, rows - r0)
                a = self.r.read_f32(src, (r0, n)) if perm is None else self.r.read_f32(src)[perm]
                yield r0 * rb, mtp.quantize_q8_0(a)
                if perm is not None:
                    return
        if perm is not None and len(perm) != rows:
            raise ValueError(f"{name}: bad row order")
        self.items.append((name, tuple(ne), GGML_TYPE_Q8_0, rows * rb, write))

    def experts(self, name, src, w, cols, rows):
        size = rows * (cols // 32) * 17

        def write(e):
            def gen():
                raw = [np.frombuffer(self.r.read_raw(f"{src}.experts.{e}.{w}.{k}")[0], np.uint8) for k in ("weight", "weight_scale")]
                yield e * size, mtp.ocp_mxfp4_to_ggml(raw[0].reshape(rows, cols // 2), raw[1].reshape(rows, cols // 32))
            return gen
        self.items.append((name, (cols, rows, NEXP), GGML_TYPE_MXFP4, size * NEXP, [write(e) for e in range(NEXP)]))


def plan_model(r, p):
    pl = Plan(r)
    blocks = blocks_of(p["hybrid_layer_pattern"])
    g = p["gdp"]
    H, R, D, V = g["n_qk_heads"], g["num_householder"], g["qk_head_dim"], g["v_head_dim"]

    def step_first(width):     # rows [head, step, width] -> [step, head, width]
        return np.arange(H * R * width).reshape(H, R, width).transpose(1, 0, 2).reshape(-1)

    def conn(name, src):
        pl.f32(f"{name}_read.weight", (3,), lambda: sigmoid(r.read_f32(src + ".reader.read_logit")))
        pl.f32(f"{name}_write.weight", (3,), lambda: 2.0 * sigmoid(r.read_f32(src + ".writer.write_logit")))
        pl.f32(f"{name}_mix.weight", (3, 3), lambda: np.diag(1.0 - MAX_FORGET + MAX_FORGET * sigmoid(r.read_f32(src + ".writer.discount.retention_logit"))))

    pl.q8("token_embd.weight", "tok_embeddings.weight", (N, p["vocab_size"]))
    pl.vec("output_norm.weight", "norm.weight", (N,))
    pl.q8("output.weight", "output.weight", (N, p["vocab_size"]))
    pl.f32("hc_head_read.weight", (3,), lambda: sigmoid(r.read_f32("wide_residual_readout.read_logit")))
    for b, (mix, is_attn, kind, ffn) in enumerate(blocks):
        d, a = f"blk.{b}.", f"layers.{mix}.attention."
        pl.vec(d + "attn_norm.weight", f"layers.{mix}.attention_norm.weight", (N,))
        conn(d + "hc_attn", f"layers.{mix}.attention_connection")
        if is_attn:
            hd = p["head_dim"]
            pl.q8(d + "attn_q.weight", a + "wq.weight", (N, p["n_heads"] * hd))
            pl.q8(d + "attn_k.weight", a + "wk.weight", (N, hd))
            pl.q8(d + "attn_v.weight", a + "wv.weight", (N, hd))
            pl.q8(d + "attn_output.weight", a + "wo.weight", (p["n_heads"] * hd, N))
            ih, idim = p["dsa"]["n_heads"], p["dsa"]["head_dim"]
            for k in ("weight", "bias"):
                pl.vec(d + f"indexer.q_norm.{k}", a + f"indexer.q_input_norm.{k}", (N,))
                pl.vec(d + f"indexer.k_norm.{k}", a + f"indexer.k_norm.{k}", (idim,))
            pl.q8(d + "indexer.attn_q_b.weight", a + "indexer.wq_b.weight", (N, ih * idim))
            pl.q8(d + "indexer.attn_k.weight", a + "indexer.wk.weight", (N, idim))
            pl.q8(d + "indexer.proj.weight", a + "indexer.weights_proj.weight", (N, ih))
        else:
            pl.q8(d + "attn_q.weight", a + "wq.weight", (N, H * D))
            pl.q8(d + "attn_k.weight", a + "wk.weight", (N, H * R * D), step_first(D))
            pl.q8(d + "attn_v.weight", a + "wv.weight", (N, H * R * V), step_first(V))
            pl.q8(d + "attn_gate.weight", a + "wo_gate.weight", (N, H * V))
            pl.q8(d + "attn_output.weight", a + "wo.weight", (H * V, N))
            pl.q8(d + "ssm_alpha.weight", a + "w_decay.weight", (N, H))
            pl.q8(d + "ssm_beta.weight", a + "w_beta.weight", (N, H * R), step_first(1))
            pl.f32(d + "ssm_conv1d.weight", (4, H * (D + R * (D + V))), lambda a=a: np.concatenate([
                r.read_f32(a + "q_conv1d.weight"), r.read_f32(a + "k_conv1d.weight")[step_first(D)], r.read_f32(a + "v_conv1d.weight")[step_first(V)]]))
            pl.f32(d + "ssm_a.weight", (H,), lambda a=a: -np.exp(r.read_f32(a + "decay.A_log").astype(np.float64)))
            pl.vec(d + "ssm_dt.bias", a + "decay.dt_bias", (H,))
            pl.vec(d + "ssm_norm.weight", a + "o_norm.weight", (H * V,))
        if kind is None:
            continue
        f = f"layers.{ffn}."
        pl.vec(d + "ffn_norm.weight", f + "ffn_norm.weight", (N,))
        conn(d + "hc_ffn", f + "ffn_connection")
        if kind == "dense":
            pl.q8(d + "ffn_up.weight", f + "ffn.ffn.w1.weight", (N, p["hidden_dim"]))
            pl.q8(d + "ffn_down.weight", f + "ffn.ffn.w2.weight", (p["hidden_dim"], N))
            continue
        pl.f32(d + "hc_moe_read.weight", (3,), lambda f=f: sigmoid(r.read_f32(f + "shortcut_moe_reader.read_logit")))
        pl.vec(d + "ffn_pre_exp_norm.weight", f + "shortcut_moe_pre_norm.weight", (N,))
        pl.vec(d + "ffn_routed_norm.weight", f + "routed_expert_norm.weight", (MOE_LATENT,))
        pl.vec(d + "ffn_gate_inp.weight", f + "gate.weight", (N, NEXP))
        pl.vec(d + "exp_probs_b.bias", f + "router_biases", (NEXP,))
        pl.q8(d + "ffn_latent_down.weight", f + "routed_expert_down_proj.weight", (N, MOE_LATENT))
        pl.q8(d + "ffn_latent_up.weight", f + "routed_expert_up_proj.weight", (MOE_LATENT, N))
        pl.q8(d + "ffn_up_shexp.weight", f + "shared_experts.w1.weight", (N, FF_EXP))
        pl.q8(d + "ffn_down_shexp.weight", f + "shared_experts.w2.weight", (FF_EXP, N))
        pl.experts(d + "ffn_up_exps.weight", f[:-1], "w1", MOE_LATENT, FF_EXP)
        pl.experts(d + "ffn_down_exps.weight", f[:-1], "w2", FF_EXP, MOE_LATENT)
    return pl, blocks


def metadata(p, blocks):
    m, d, g = p["moe"], p["dsa"], p["gdp"]
    want = {"residual max_forget": (p["residual"]["wide_residual"]["retention"]["max_forget"], MAX_FORGET),
            "renorm_strategy": (m["renorm_strategy"], "NORMALIZED_SIGMOID"), "decay lower_bound": (g["decay"]["lower_bound"], None),
            "experts_fake_quant": (m["experts_fake_quant"], "mxfp4")}
    for k, (got, exp) in want.items():
        if got != exp:
            raise ValueError(f"params.json: {k} is {got!r}, this converter knows {exp!r}")
    k = "nemochonk."
    return [
        ("general.architecture", T_STR, "nemochonk"), ("general.name", T_STR, "NemoChonk-Nano-95B-A7B-Preview"),
        (k + "block_count", T_U32, len(blocks)), (k + "context_length", T_U32, p["max_position_embeddings"]),
        (k + "embedding_length", T_U32, p["dim"]), (k + "vocab_size", T_U32, p["vocab_size"]),
        (k + "attention.head_count", T_U32, p["n_heads"]), (k + "attention.key_length", T_U32, p["head_dim"]),
        (k + "attention.head_count_kv", T_ARR, [int(b[1]) for b in blocks]),
        (k + "feed_forward_length", T_ARR, [p["hidden_dim"] if b[2] == "dense" else 0 for b in blocks]),
        (k + "expert_feed_forward_length", T_ARR, [m["expert_hidden_dim"] if b[2] == "moe" else 0 for b in blocks]),
        (k + "attention.layer_norm_rms_epsilon", T_F32, p["norm_eps"]), (k + "attention.layer_norm_epsilon", T_F32, d["norm_eps"]),
        (k + "attention.indexer.head_count", T_U32, d["n_heads"]), (k + "attention.indexer.key_length", T_U32, d["head_dim"]),
        (k + "attention.indexer.top_k", T_U32, d["topk"]),
        (k + "expert_count", T_U32, m["num_experts"]), (k + "expert_used_count", T_U32, m["num_experts_per_tok"]),
        (k + "expert_shared_count", T_U32, m["num_shared_experts"]), (k + "moe_latent_size", T_U32, m["expert_latent_dim"]),
        (k + "expert_weights_scale", T_F32, m["routed_scale"]), (k + "expert_weights_norm", T_BOOL, True),
        (k + "router_bias_space", T_STR, m["router_bias_space"]), (k + "squared_relu_clamp_scale", T_F32, p["squared_relu_tanh_clamp_scale"]),
        (k + "hyper_connection.count", T_U32, p["residual"]["wide_residual"]["num_residuals"]),
        (k + "ssm.conv_kernel", T_U32, g["conv_kernel_size"]), (k + "ssm.group_count", T_U32, g["n_qk_heads"]),
        (k + "ssm.state_size", T_U32, g["qk_head_dim"]), (k + "ssm.time_step_rank", T_U32, g["n_v_heads"]),
        (k + "ssm.inner_size", T_U32, g["n_v_heads"] * g["v_head_dim"]),
        ("tokenizer.ggml.bos_token_id", T_U32, 1), ("tokenizer.ggml.eos_token_id", T_U32, 2),
    ]


def pack_value(t, v):
    if t == T_STR:
        return mtp._pack_str(v)
    if t == T_ARR:
        return struct.pack("<IQ", T_I32, len(v)) + struct.pack(f"<{len(v)}i", *v)
    return struct.pack({T_U32: "<I", T_F32: "<f", T_BOOL: "<?"}[t], v)


def write_gguf(path: Path, kv, items, workers: int):
    align = mtp.GGUF_ALIGN
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kv)))
    for k, t, v in kv:
        hdr += mtp._pack_str(k) + struct.pack("<I", t) + pack_value(t, v)
    off, offs = 0, []
    for name, ne, typ, size, _ in items:
        hdr += mtp._pack_str(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", typ, off)
        offs.append(off)
        off += (size + align - 1) // align * align
    hdr += b"\0" * (-len(hdr) % align)
    total = len(hdr) + off
    tmp = Path(str(path) + ".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
    try:
        os.posix_fallocate(fd, 0, total)
        os.pwrite(fd, hdr, 0)

        def run(name, size, base, write):
            done = 0
            for o, data in write():
                if o + len(data) > size:
                    raise ValueError(f"{name}: writes past its end")
                done += os.pwrite(fd, data, base + o)
            return done
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            futs = {}
            for (name, _, _, size, w), o in zip(items, offs):
                for one in (w if isinstance(w, list) else [w]):
                    futs[ex.submit(run, name, size, len(hdr) + o, one)] = name
            written = {}
            for i, f in enumerate(concurrent.futures.as_completed(futs)):
                written[futs[f]] = written.get(futs[f], 0) + f.result()
                if i % 4000 == 0:
                    print(f"  {sum(written.values()) / 1e9:.1f} of {off / 1e9:.1f} GB", flush=True)
        for name, _, _, size, _ in items:
            if written[name] != size:
                raise RuntimeError(f"{name}: wrote {written[name]} of {size} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    print(f"[ok] {path} ({total / 1e9:.2f} GB, {len(items)} tensors)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["model", "mtp"], help="write only one of the two files")
    args = ap.parse_args()
    params = json.loads((args.src_dir / "params.json").read_text("utf-8"))
    reader = mtp.TensorReader(args.src_dir, None, prefix="")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only != "mtp":
        pl, blocks = plan_model(reader, params)
        write_gguf(args.out_dir / MAIN_NAME, metadata(params, blocks), pl.items, args.workers)
    if args.only != "model":
        mtp.build_gguf_from_reader(reader, str(args.out_dir / "mtp.gguf"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
