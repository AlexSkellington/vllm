#!/usr/bin/env python3
"""CPU test of qwen4_gptq.py on a tiny random Qwen4 config, against transformers' own Qwen4ExpTextModel.

  python tools/as1/qwen4_builder/test_qwen4_gptq.py

1. identity: the driver's layer-by-layer forward (BF16 experts, PLE rows read from sharded checkpoint files) matches
   the full HF model's hidden state before the final mixer;
2. GPTQ through every layer beats the direct (diagonal) search on the final hidden state error, and on each layer's
   routed output error;
3. experts below --min-expert-tokens fall back to the direct search and are counted in the receipt;
4. gguf: the cached experts written into a GGUF (fused gate_up and separate gate/up layers, IQ4_XS and IQ4_NL)
   decode with gguf-py's IQ4 dequantizers to exactly the weights the calibration forward used.
"""

import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_gptq as q  # noqa: E402

from transformers.models.qwen4_exp import modeling_qwen4_exp as m  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig  # noqa: E402


def tiny_config():
    return Qwen4ExpTextConfig(
        vocab_size=512, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=256, shared_expert_intermediate_size=64, num_experts=16,
        num_experts_per_tok=4, hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=32, heads_per_ngram=2,
        ngram_vocab_size_base=1000, eos_token_id=1, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_budget=16, indexer_compress_ratio=4)


def make_snapshot(root, tc, seed=0):
    """Random model saved with the real checkpoint's naming: model.language_model.* and the PLE table in shards."""
    from safetensors.torch import save_file
    torch.manual_seed(seed)
    tc._attn_implementation = "eager"
    model = m.Qwen4ExpTextModel(tc).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1 / p.shape[-1] ** 0.5)
            elif "norm" not in name:
                p.normal_(0, 0.1)
    sd = {}
    for k, v in model.state_dict().items():
        name = "model.language_model." + k
        if k.endswith("ngram_embedding.weight"):
            for i, part in enumerate(v.chunk(3)):
                sd[name[:-len("weight")] + f"shard_{i}.weight"] = part.to(torch.bfloat16).contiguous()
        else:
            sd[name] = (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
    with torch.no_grad():                                         # the reference sees the stored BF16 values
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                v.copy_(v.to(torch.bfloat16).float())
    half = len(sd) // 2
    names = sorted(sd)
    shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    for shard, keys in shards.items():
        save_file({k: sd[k] for k in keys}, root / shard)
    (root / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: s for s, keys in shards.items() for k in keys}}))
    Qwen4ExpConfig(text_config=tc.to_dict()).save_pretrained(root)
    return model


def reference_hidden(model, ids):
    seen = {}
    h = model.hyper_connection_mixer.register_forward_pre_hook(lambda mod, a: seen.setdefault("h", a[0]))
    with torch.no_grad():
        model(input_ids=ids)
    h.remove()
    return seen["h"]


def run(snapshot, cache, tokfile, **kw):
    args = Namespace(snapshot=snapshot, cache=cache, quantizer="gptq-own", format="bf16", gptq_damp=0.01,
                     gptq_blocksize=64, calib_tokens=32 * 128, seq_len=128, calib_file=[tokfile], tokenizer=None,
                     min_expert_tokens=None, layers="all", forward_unselected="direct", imatrix=None, batch_seqs=4,
                     expert_batch=8, steps=7, refit=2, fma=False, threads=4, resume=False, check_error=False,
                     save_final=Path(cache) / "final.pt", stop_after=None)
    vars(args).update(kw)
    q.finish_args(args)
    q.calibrate(args)
    return torch.load(args.save_final)


def main():
    torch.set_num_threads(4)
    tc = tiny_config()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        snap = d / "snap"
        snap.mkdir()
        model = make_snapshot(snap, tc)
        rng = np.random.default_rng(1)
        toks = rng.integers(2, tc.vocab_size, size=32 * 128)
        toks[rng.integers(0, toks.size, 20)] = 1                      # some EOS: PLE n-gram segment resets
        np.save(d / "tokens.npy", toks)
        ids = torch.from_numpy(toks).view(32, 128)
        ref = reference_hidden(model, ids)

        h = run(snap, d / "c0", d / "tokens.npy", layers="none", forward_unselected="bf16", stop_after=3)
        err = float((h - ref).abs().max() / ref.abs().max())
        print(f"identity: max rel diff vs transformers {err:.2e}")
        assert err < 1e-5, err

        h_direct = run(snap, d / "c1", d / "tokens.npy", layers="none", forward_unselected="direct", stop_after=3)
        h_gptq = run(snap, d / "c2", d / "tokens.npy", check_error=True)
        e_direct = float((h_direct - ref).norm() / ref.norm())
        e_gptq = float((h_gptq - ref).norm() / ref.norm())
        print(f"final hidden rel. error: direct {e_direct:.4f}  gptq {e_gptq:.4f}  ratio {e_gptq / e_direct:.3f}")
        assert e_gptq < 0.9 * e_direct

        # held-out tokens: quantize from the cache, run identity forward with the cached experts
        toks2 = np.random.default_rng(7).integers(2, tc.vocab_size, size=8 * 128)
        np.save(d / "tokens2.npy", toks2)
        ref2 = reference_hidden(model, torch.from_numpy(toks2).view(8, 128))
        h2 = run(snap, d / "c2", d / "tokens2.npy", calib_tokens=8 * 128)                   # all layers cached -> just forwards
        h2d = run(snap, d / "c1x", d / "tokens2.npy", calib_tokens=8 * 128, layers="none", forward_unselected="direct",
                  stop_after=3)                                     # direct search tuned on the held-out tokens
        e2g = float((h2 - ref2).norm() / ref2.norm())
        e2d = float((h2d - ref2).norm() / ref2.norm())
        print(f"held-out hidden rel. error: direct (imatrix of these tokens) {e2d:.4f}  gptq {e2g:.4f}")
        assert e2g < e2d

        for L in range(4):
            res, meta = q.load_layer(d / "c2", L)
            st = q.SafeTensorsMap(snap)
            w = st.get(q.LAYER_PREFIX.format(L) + "mlp.experts.gate_up_proj")
            r = res["gate_up"]
            assert r.idx.shape == w.shape and r.idx.max() <= 15
            assert set(meta["tokens_per_expert"]) >= {"min", "median", "max", "zero", "histogram_log2"}
            print(f"layer {L} ({meta['layer_type']}): tokens/expert {meta['tokens_per_expert']['min']}.."
                  f"{meta['tokens_per_expert']['max']}, fallback {meta['fallback_experts']}")

        h_fb = run(snap, d / "c3", d / "tokens.npy", min_expert_tokens=900)
        fb = sum(q.load_layer(d / "c3", L)[1]["fallback_experts"]["gate_up"] for L in range(4))
        e_fb = float((h_fb - ref).norm() / ref.norm())
        print(f"min tokens 900: {fb} fallback experts over 4 layers, final error {e_fb:.4f}")
        assert fb > 0 and e_gptq <= e_fb < e_direct * 1.02

        check_gguf(d, snap, tc)
        check_builder_hook(d, snap, tc)
    print("ALL QWEN4 GPTQ TESTS PASSED")


def check_builder_hook(d, snap, tc):
    """qwen4_iq4nl_ct.py --quantizer gptq-*: the CT quantize hook returns the cached codes and scales exactly, for
    gate_proj / up_proj (split of the fused gate_up) and down_proj, in bf16 and in fp32 (xs) scale formats."""
    import qwen4_iq4nl_ct as ct
    base = ct.base
    st = q.SafeTensorsMap(snap)
    for cache, quantizer, scales in ((d / "c2", "gptq-own", "bf16"), (d / "g_xs", "gptq-ggml-xs", "fp32")):
        args = Namespace(quantizer=quantizer, scales=scales, gptq_format=None, mode="all", steps=7, refit=2,
                         from_gguf=None, imp_zero="keep", layer_mode=None, layer_effort=None, gain="lsq",
                         imp_unobserved="ones", src_round="none", fma=False, w5_native_lsq=None, gptq_cache=cache)
        base.q_rtn_ops = lambda path, torch_, device: (None, None)        # no q_rtn library here
        ct.install_gptq(args, torch)
        quant, _ = base.q_rtn_ops(None, torch, "cpu")
        I = tc.moe_intermediate_size
        for L in range(tc.num_hidden_layers):
            res, _ = q.load_layer(cache, L)
            gu = st.get(q.LAYER_PREFIX.format(L) + "mlp.experts.gate_up_proj")
            dn = st.get(q.LAYER_PREFIX.format(L) + "mlp.experts.down_proj")
            for e in (0, tc.num_experts - 1):
                for proj, w, r, rows in (("gate_proj", gu[e, :I], res["gate_up"], slice(0, I)),
                                         ("up_proj", gu[e, I:], res["gate_up"], slice(I, 2 * I)),
                                         ("down_proj", dn[e], res["down"], slice(None))):
                    ct.CUR.update(layer=L, projection=proj, expert=e)
                    codes, sc = quant(w, 4, 32, None)
                    assert torch.equal(codes.long() + 8, r.idx[e, rows].long())
                    assert sc.dtype == (torch.float32 if scales == "fp32" else torch.bfloat16)
                    assert torch.equal(sc.float(), r.scale[e, rows])
        print(f"CT builder hook ({quantizer}, --scales {scales}, format {args.gptq_format}): cached codes and "
              "scales returned exactly")


def check_gguf(d, snap, tc):
    import gguf
    from gguf.quants import dequantize
    E, I, H = tc.num_experts, tc.moe_intermediate_size, tc.hidden_size
    src = d / "src.gguf"
    w = gguf.GGUFWriter(str(src), "qwen4exp")
    w.add_block_count(tc.num_hidden_layers)
    w.add_string("general.name", "tiny")
    rng = np.random.default_rng(3)
    w.add_tensor("token_embd.weight", rng.standard_normal((tc.vocab_size, H), dtype=np.float32))
    for L in range(tc.num_hidden_layers):
        r16 = lambda *s: rng.standard_normal(s).astype(np.float16)            # noqa: E731
        if L < 2:
            w.add_tensor(f"blk.{L}.ffn_gate_up_exps.weight", r16(E, 2 * I, H))
        else:
            w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", r16(E, I, H))
            w.add_tensor(f"blk.{L}.ffn_up_exps.weight", r16(E, I, H))
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", r16(E, H, I))
        w.add_tensor(f"blk.{L}.attn_norm.weight", np.ones(H, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    for name, quantizer, fmt, qtype in (("xs", "gptq-ggml-xs", "xs", "IQ4_XS"), ("nl", "gptq-ggml-nl", "fp16", "IQ4_NL"),
                                        ("own16", "gptq-own", "fp16", "IQ4_NL")):
        cache = d / f"g_{name}"
        run(snap, cache, d / "tokens.npy", quantizer=quantizer, format=fmt, gptq_blocksize=256, stop_after=None)
        out = d / f"out_{name}.gguf"
        q.write_gguf(Namespace(cache=cache, src_gguf=src, out=out))
        rd = gguf.GGUFReader(str(out))
        rs = gguf.GGUFReader(str(src))
        t_out = {t.name: t for t in rd.tensors}
        for L in range(tc.num_hidden_layers):
            res, _ = q.load_layer(cache, L)
            gu, dn = res["gate_up"].dequant(), res["down"].dequant()
            want = {"ffn_down_exps": dn}
            if L < 2:
                want["ffn_gate_up_exps"] = gu
            else:
                want["ffn_gate_exps"], want["ffn_up_exps"] = gu[:, :I], gu[:, I:]
            for suffix, ref in want.items():
                t = t_out[f"blk.{L}.{suffix}.weight"]
                assert t.tensor_type.name == qtype, (t.name, t.tensor_type)
                got = torch.from_numpy(np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32))
                assert got.shape == ref.shape and torch.equal(got, ref), (name, t.name)
        for t in rs.tensors:
            if "exps" not in t.name:
                assert np.array_equal(np.asarray(t.data), np.asarray(t_out[t.name].data)), t.name
        assert rd.fields["general.name"].contents() == "tiny"
        print(f"gguf {qtype} ({quantizer}, {fmt}): expert tensors decode exactly, other tensors unchanged")



if __name__ == "__main__":
    main()
