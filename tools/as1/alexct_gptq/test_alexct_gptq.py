#!/usr/bin/env python3
"""CPU tests of alexct_gptq.py (Alex_C.T lab / Claude Duet, 2026-12-14) on tiny random Qwen3.5-family models: a
dense one (the Qwen3.8 shape: GDN on 3 of 4 layers, V heads != K heads) and an MoE one (the Qwen3.6 shape).

The source GGUFs are made here the way llama.cpp's converter makes them (conversion/qwen.py: V-head reorder from
grouped to tiled, merged attn_qkv_gate / ssm_beta_alpha or separate tensors, fused or separate expert gate/up; the
reorder is re-implemented below from llama.cpp's code, not taken from gguf_map), with a mix of IQ4_XS, IQ4_NL, Q8_0
and F32 tensors.

  forward     no GPTQ, BF16 weights: final hidden state = transformers' own model (Qwen3_5*ForCausalLM)
  gptq        GPTQ of the GGUF's IQ4 tensors beats the source GGUF's own (direct-search) IQ4 on held-out tokens
  gguf        output GGUF: same tensors, names and types; non-IQ4 tensors byte-identical; IQ4 tensors = the cache
  identity    same CPU: rerun, --stream and --devices cpu,cpu give bit-identical caches and hidden states
  layout      a GGUF from another checkpoint is refused; fused ffn_gate_up_exps = separate gate/up results;
              ffn_gate_inp_shexp is written 1-D Q8_0, as llama.cpp squeezes it

  python tools/as1/alexct_gptq/test_alexct_gptq.py"""

import hashlib
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import alexct_gptq as A  # noqa: E402
from alexct_quant import gguf_out, gptq, iq4  # noqa: E402

LAYERS = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


def tiny_config(moe):
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
    kw = dict(vocab_size=512, hidden_size=256, num_hidden_layers=4, layer_types=LAYERS, num_attention_heads=4,
              num_key_value_heads=2, head_dim=128, linear_num_key_heads=2, linear_num_value_heads=4,
              linear_key_head_dim=64, linear_value_head_dim=64, linear_conv_kernel_dim=4,
              max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
              rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                               "mrope_section": [6, 5, 5], "mrope_interleaved": True})
    if moe:
        return Qwen3_5MoeTextConfig(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=256,
                                    shared_expert_intermediate_size=256, **kw)
    return Qwen3_5TextConfig(intermediate_size=512, **kw)


def make_model(tc, seed):
    import transformers
    torch.manual_seed(seed)
    tc._attn_implementation = "eager"
    cls = transformers.Qwen3_5MoeForCausalLM if hasattr(tc, "num_experts") else transformers.Qwen3_5ForCausalLM
    model = cls(tc).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("norm.weight"):
                p.normal_(0, 0.1)
            elif p.dim() >= 2:
                p.normal_(0, 0.05)
    return model


def save_snapshot(model, d):
    """HF layout: per-expert checkpoint tensors (as the released Qwen3.5 MoE checkpoints)."""
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    tc = model.config
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith("mlp.experts.gate_up_proj"):
            pre, I = k.removesuffix("gate_up_proj"), tc.moe_intermediate_size
            for e in range(v.shape[0]):
                sd[f"{pre}{e}.gate_proj.weight"] = v[e, :I]
                sd[f"{pre}{e}.up_proj.weight"] = v[e, I:]
        elif k.endswith("mlp.experts.down_proj"):
            for e in range(v.shape[0]):
                sd[f"{k.removesuffix('down_proj')}{e}.down_proj.weight"] = v[e]
        else:
            sd[k] = v
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
    save_file(sd, d / "model.safetensors")
    tc.save_pretrained(d)
    # the checkpoint is BF16: reload the model from it so the reference sees the same weights
    with torch.no_grad():
        for k, p in model.state_dict().items():
            p.copy_(p.to(torch.bfloat16).float())


# ---------------------------------------------------------------------------------------------------- GGUF


def _reorder_v_heads(tensor, dim, num_k_heads, num_v_per_k, head_dim):
    """llama.cpp convert: conversion/qwen.py _LinearAttentionVReorderBase._reorder_v_heads (copied)."""
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1:]
    tensor = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tensor.permute(*perm).contiguous().reshape(*shape)


def convert(model, merged, fused):
    """{gguf name: float32 tensor} like llama.cpp's convert_hf_to_gguf for qwen35 / qwen35moe."""
    tc = model.config
    nk, nv, dk, dv = tc.linear_num_key_heads, tc.linear_num_value_heads, tc.linear_key_head_dim, \
        tc.linear_value_head_dim
    vpk = nv // nk
    out = {"token_embd.weight": model.model.embed_tokens.weight, "output_norm.weight": model.model.norm.weight + 1,
           "output.weight": model.lm_head.weight}
    for L, layer in enumerate(model.model.layers):
        b = f"blk.{L}."
        out[b + "attn_norm.weight"] = layer.input_layernorm.weight + 1
        out[b + "post_attention_norm.weight"] = layer.post_attention_layernorm.weight + 1
        if tc.layer_types[L] == "linear_attention":
            la = layer.linear_attn
            w = la.in_proj_qkv.weight
            qkv = torch.cat([w[:2 * nk * dk], _reorder_v_heads(w[2 * nk * dk:], 0, nk, vpk, dv)])
            z = _reorder_v_heads(la.in_proj_z.weight, 0, nk, vpk, dv)
            beta = _reorder_v_heads(la.in_proj_b.weight, 0, nk, vpk, 1)
            alpha = _reorder_v_heads(la.in_proj_a.weight, 0, nk, vpk, 1)
            if merged:
                out[b + "attn_qkv_gate.weight"] = torch.cat([qkv, z])
                out[b + "ssm_beta_alpha.weight"] = torch.cat([beta, alpha])
            else:
                out[b + "attn_qkv.weight"], out[b + "attn_gate.weight"] = qkv, z
                out[b + "ssm_beta.weight"], out[b + "ssm_alpha.weight"] = beta, alpha
            out[b + "ssm_out.weight"] = _reorder_v_heads(la.out_proj.weight, 1, nk, vpk, dv)
            out[b + "ssm_conv1d.weight"] = la.conv1d.weight.squeeze()
        else:
            sa = layer.self_attn
            for n, m in (("attn_q", sa.q_proj), ("attn_k", sa.k_proj), ("attn_v", sa.v_proj),
                         ("attn_output", sa.o_proj)):
                out[b + n + ".weight"] = m.weight
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            I = tc.moe_intermediate_size
            out[b + "ffn_gate_inp.weight"] = mlp.gate.weight
            out[b + "ffn_gate_inp_shexp.weight"] = mlp.shared_expert_gate.weight
            for n, m in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                out[b + f"ffn_{n}_shexp.weight"] = getattr(mlp.shared_expert, m).weight
            gu = mlp.experts.gate_up_proj
            if fused:
                out[b + "ffn_gate_up_exps.weight"] = gu
            else:
                out[b + "ffn_gate_exps.weight"], out[b + "ffn_up_exps.weight"] = gu[:, :I], gu[:, I:]
            out[b + "ffn_down_exps.weight"] = mlp.experts.down_proj
        else:
            for n in ("gate", "up", "down"):
                out[b + f"ffn_{n}.weight"] = getattr(mlp, f"{n}_proj").weight
    return {k: v.detach().float().contiguous() for k, v in out.items()}


def qtype_for(name):
    """A production-like mix: IQ4_XS for most matrices, IQ4_NL for some, Q8_0 / F32 for the small ones."""
    s = name.split(".")[2] if name.startswith("blk.") else name
    if s in ("attn_norm", "post_attention_norm", "ssm_conv1d", "ffn_gate_inp", "ssm_beta",
             "ssm_alpha", "ssm_beta_alpha") or not name.startswith("blk."):
        return "F32"
    if s in ("attn_k", "ffn_up_shexp", "ffn_gate_inp_shexp"):
        return "Q8_0"
    if s in ("ssm_out", "attn_v", "ffn_down_exps", "ffn_down_shexp", "attn_gate"):
        return "IQ4_NL"
    return "IQ4_XS"


def write_source_gguf(path, arch, tensors):
    import gguf
    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(max(int(n.split(".")[1]) for n in tensors if n.startswith("blk.")) + 1)
    w.add_string("general.name", "tiny test")
    for name, t in tensors.items():
        q = qtype_for(name)
        if name.endswith("ffn_gate_inp_shexp.weight"):
            t = t.reshape(-1)                      # llama.cpp squeezes [1, K] to 1-D (as in the real pas8r8 GGUF)
        if q == "F32":
            w.add_tensor(name, t.numpy())
            continue
        if q == "Q8_0":
            w.add_tensor(name, gguf.quants.quantize(t.numpy(), gguf.GGMLQuantizationType.Q8_0),
                         raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            continue
        W = t if t.dim() == 3 else t.unsqueeze(0)
        ch = iq4.make_chooser("ggml-xs", "xs") if q == "IQ4_XS" else iq4.make_chooser("ggml-nl", "fp16")
        blocks = gguf_out.ggml_blocks(gptq.quantize_direct(W, torch.ones(W.shape[0], W.shape[-1]), ch), q)
        w.add_tensor(name, blocks if t.dim() == 3 else blocks[0], raw_dtype=gguf.GGMLQuantizationType[q])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# ---------------------------------------------------------------------------------------------------- runs


def reference_hidden(model, ids):
    got = {}
    h = model.model.layers[-1].register_forward_hook(lambda m, i, o: got.__setitem__("h", o))
    with torch.no_grad():
        model(input_ids=ids)
    h.remove()
    return got["h"]


def run(snap, gguf_path, cache, tokfile, **kw):
    args = Namespace(snapshot=snap, src_gguf=gguf_path, cache=cache, quantizer="gptq-ggml-xs", gptq_damp=0.01,
                     gptq_blocksize=256, calib_tokens=32 * 64, seq_len=64, calib_file=[tokfile], tokenizer=None,
                     min_expert_tokens=None, layers="all", forward_others="gguf", batch_seqs=8, expert_batch=4,
                     steps=7, refit=2, fma=False, threads=4, device="cpu", devices=None, stream=None,
                     max_gpu_gb=None, resume=False, check_error=False, save_final=Path(cache) / "final.pt",
                     stop_after=None)
    vars(args).update(kw)
    A.calibrate(args)
    return torch.load(args.save_final)


def cache_hashes(cache):
    from safetensors import safe_open
    out = {}
    for f in sorted(Path(cache).glob("layer_*.safetensors")):
        with safe_open(f, framework="pt") as st:
            for k in sorted(st.keys()):
                v = st.get_tensor(k).contiguous()
                out[f.name + ":" + k] = hashlib.sha256(v.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    return out


def rel(a, b):
    return float((a - b).norm() / b.norm())


def check_gguf(src, out, cache):
    import gguf
    rs, ro = gguf.GGUFReader(str(src)), gguf.GGUFReader(str(out))
    ts, to = {t.name: t for t in rs.tensors}, {t.name: t for t in ro.tensors}
    assert list(ts) == list(to), "tensor order / names differ"
    targets = {}
    for p in Path(cache).glob("layer_*.json"):
        targets.update(json.loads(p.read_text())["targets"])
    for n, t in ts.items():
        o = to[n]
        assert t.tensor_type == o.tensor_type, f"{n}: type {t.tensor_type.name} -> {o.tensor_type.name}"
        if n in targets:
            L = int(n.split(".")[1])
            res, _ = A.load_layer(cache, L)
            want = gguf_out.ggml_blocks(res[n], t.tensor_type.name)
            assert np.array_equal(np.asarray(o.data).reshape(want.shape), want), f"{n}: blocks != cache"
            assert not np.array_equal(np.asarray(o.data), np.asarray(t.data)), f"{n}: unchanged by GPTQ"
        else:
            assert np.array_equal(np.asarray(o.data), np.asarray(t.data)), f"{n}: bytes changed"
    iq4n = [n for n, t in ts.items() if t.tensor_type.name in ("IQ4_XS", "IQ4_NL")]
    assert sorted(iq4n) == sorted(targets), "not every IQ4 tensor was GPTQ'd"
    return len(targets), len(ts)


def test_model(d, moe):
    tag = "moe" if moe else "dense"
    tc = tiny_config(moe)
    model = make_model(tc, seed=3 if moe else 4)
    snap = d / f"{tag}-snap"
    save_snapshot(model, snap)
    arch = "qwen35moe" if moe else "qwen35"
    src = d / f"{tag}.gguf"
    write_source_gguf(src, arch, convert(model, merged=not moe, fused=False))
    if moe:                                       # the 1-D tensor that crashed the first real Qwen3.6 run
        assert len(A.gguf_map.GGUFIndex(src).tensors["blk.0.ffn_gate_inp_shexp.weight"].shape) == 1
    rng = np.random.default_rng(7)
    toks = rng.integers(0, tc.vocab_size, size=(64, 64))
    np.save(d / "calib.npy", toks[:32].reshape(-1))
    np.save(d / "held.npy", toks[32:48].reshape(-1))
    held = torch.from_numpy(toks[32:48])
    ref = reference_hidden(model, held)

    # forward: BF16 weights, no GPTQ == transformers
    h = run(snap, src, d / f"{tag}-fwd", d / "held.npy", layers="none", stop_after=3, forward_others="bf16",
            calib_tokens=16 * 64)
    e = rel(h, ref)
    assert e < 1e-4, f"{tag}: forward differs from transformers ({e:.2e})"
    print(f"{tag}: forward == transformers (rel {e:.1e})")

    # GPTQ on the calibration tokens, then held-out: GPTQ vs the GGUF's own IQ4
    run(snap, src, d / f"{tag}-gptq", d / "calib.npy", check_error=True)
    h_gptq = run(snap, src, d / f"{tag}-gptq", d / "held.npy", calib_tokens=16 * 64)       # cached layers
    h_src = run(snap, src, d / f"{tag}-src", d / "held.npy", layers="none", stop_after=3, calib_tokens=16 * 64)
    eg, es = rel(h_gptq, ref), rel(h_src, ref)
    assert eg < es, f"{tag}: GPTQ {eg:.4f} not better than the source GGUF {es:.4f}"
    print(f"{tag}: held-out error GPTQ {eg:.4f} < source GGUF IQ4 {es:.4f}")
    receipt = json.loads((d / f"{tag}-gptq" / "layer_03.json").read_text())
    print(f"{tag}: layer 3 receipt: {len(receipt['targets'])} tensors, "
          + ", ".join(f"{k}={v:.3f}" for k, v in receipt.items() if k.endswith("rel_error")))

    # GGUF round trip
    out = d / f"{tag}-out.gguf"
    A.main(["gguf", "--cache", str(d / f"{tag}-gptq"), "--src-gguf", str(src), "--out", str(out)])
    n_t, n_all = check_gguf(src, out, d / f"{tag}-gptq")
    print(f"{tag}: GGUF ok: {n_t} GPTQ tensors swapped, {n_all - n_t} byte-identical, types kept")

    # identity on one CPU: rerun, streamed, two devices
    base = cache_hashes(d / f"{tag}-gptq")
    h0 = run(snap, src, d / f"{tag}-again", d / "calib.npy")
    for name, kw in (("rerun", {}), ("stream+2 devices", {"stream": True, "devices": "cpu,cpu"})):
        c = d / f"{tag}-id-{name.replace(' ', '').replace('+', '')}"
        hh = h0 if name == "rerun" else run(snap, src, c, d / "calib.npy", **kw)
        got = cache_hashes(d / f"{tag}-again" if name == "rerun" else c)
        diff = [k for k in base if base[k] != got.get(k)]
        assert not diff and set(base) == set(got), f"{tag} {name}: {len(diff)} tensors differ, e.g. {diff[:3]}"
        if name != "rerun":
            assert torch.equal(hh, h0), f"{tag} {name}: hidden state differs"
        print(f"{tag}: {name}: {len(base)} cache tensors bit-identical")
    return model, snap, src


def test_layout(d, moe_model, moe_snap, moe_src):
    # fused gate_up GGUF gives the same codes as separate gate / up
    fused = d / "moe-fused.gguf"
    write_source_gguf(fused, "qwen35moe", convert(moe_model, merged=False, fused=True))
    run(moe_snap, fused, d / "moe-fused", d / "calib.npy", layers="0")
    run(moe_snap, moe_src, d / "moe-sep", d / "calib.npy", layers="0")
    rf, _ = A.load_layer(d / "moe-fused", 0)
    rs, _ = A.load_layer(d / "moe-sep", 0)
    I = moe_model.config.moe_intermediate_size
    a = rf["blk.0.ffn_gate_up_exps.weight"].idx
    b = torch.cat([rs["blk.0.ffn_gate_exps.weight"].idx, rs["blk.0.ffn_up_exps.weight"].idx], 1)
    assert a.shape == b.shape and a.shape[1] == 2 * I
    same = float((a == b).float().mean())
    assert same == 1.0, f"fused vs separate gate/up codes agree on {same:.4f} only"
    print("layout: fused ffn_gate_up_exps = separate gate/up, codes identical")
    # a GGUF converted from another checkpoint is refused
    other = make_model(tiny_config(True), seed=11)
    bad = d / "other.gguf"
    write_source_gguf(bad, "qwen35moe", convert(other, merged=False, fused=False))
    try:
        run(moe_snap, bad, d / "moe-bad", d / "calib.npy", layers="0")
    except ValueError as e:
        assert "no layout matches" in str(e), e
        print("layout: GGUF from another checkpoint refused")
    else:
        raise AssertionError("mismatched GGUF was accepted")


def main():
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        test_model(d, moe=False)
        m, snap, src = test_model(d, moe=True)
        test_layout(d, m, snap, src)
    print("ALL ALEXCT_GPTQ TESTS PASSED")


if __name__ == "__main__":
    main()
