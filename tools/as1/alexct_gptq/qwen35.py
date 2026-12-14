"""qwen35.py (Alex_C.T lab / Claude Duet, 2026-12-14): alexct_gptq adapter for the Qwen3.5 family as converted by
llama.cpp (GGUF arch qwen35 / qwen35moe): Qwen3.8-27B (dense, GDN on 3 of 4 layers) and Qwen3.6-35B-A3B (MoE, 256
experts + shared expert). The forward is transformers' own decoder layer (models/qwen3_5, models/qwen3_5_moe) in fp32.

GGUF tensor -> HF weights (llama.cpp conversion/qwen.py, _LinearAttentionVReorderBase + Qwen2MoeModel):
  attn_qkv / attn_gate / attn_qkv_gate   linear_attn.in_proj_qkv (V rows reordered) / in_proj_z (reordered) / both
  ssm_beta / ssm_alpha / ssm_beta_alpha  linear_attn.in_proj_b / in_proj_a (heads reordered) / both
  ssm_out                                linear_attn.out_proj, V columns reordered
  attn_q, attn_k, attn_v, attn_output    self_attn.q_proj (q and gate interleaved per head), k_proj, v_proj, o_proj
  ffn_gate, ffn_up, ffn_down             mlp.gate_proj, up_proj, down_proj (dense)
  ffn_gate_inp, ffn_gate_inp_shexp       mlp.gate (router), mlp.shared_expert_gate
  ffn_{gate,up,down}_shexp               mlp.shared_expert.{gate,up,down}_proj
  ffn_gate_exps / ffn_up_exps / ffn_gate_up_exps / ffn_down_exps   mlp.experts.gate_up_proj rows / down_proj
The V reorder (grouped by K head -> tiled) applies when linear_num_key_heads != linear_num_value_heads; both layouts
are offered and gguf_map.pick keeps the one the GGUF has.

Stages of one layer (each GPTQ target sees the inputs produced by the already quantized targets before it):
  attn_in    input_layernorm(h)                                   qkv, gate, beta/alpha, q, k, v
  attn_out   input of out_proj / o_proj (with quantized attn_in)    ssm_out, attn_output
  mlp_in     post_attention_layernorm(h + attention)               ffn_gate/up, router, shared gate/up, shared gate
  mlp_down   act(gate x) * up x (quantized gate/up)                ffn_down (dense)
  exps_in / exps_down   routed tokens per expert, then their SwiGLU with quantized gate/up   (moe.quantize)
  shexp_down act(shared gate x) * shared up x                      ffn_down_shexp"""

import importlib

import numpy as np
import torch

from alexct_quant import moe
from alexct_quant.gguf_map import Target, reorder_v_heads_index
from alexct_quant.runtime import GIB

_F32 = torch.float32
ARCHS = ("qwen35", "qwen35moe")


class _Stop(Exception):
    pass


class Context:
    """Per sequence-batch inputs shared by every layer (Qwen3_5TextModel.forward without cache or padding)."""

    def __init__(self, tc, ids, rot):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        B, T = ids.shape
        dummy = torch.empty(B, T, 1, device=ids.device)
        pos = torch.arange(T, device=ids.device).view(1, 1, -1).expand(4, B, -1)
        self.text_pos = pos[0]
        kw = dict(config=tc, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=self.text_pos)
        self.masks = {"full_attention": create_causal_mask(**kw),
                      "linear_attention": create_recurrent_attention_mask(**kw)}
        self.pe = rot(dummy, pos[1:])


class Adapter:
    def __init__(self, tc, st):
        self.tc, self.st = tc, st
        self.moe = getattr(tc, "num_experts", None) is not None
        mt = tc.model_type.removesuffix("_text")
        m = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
        pre = "Qwen3_5Moe" if self.moe else "Qwen3_5"
        self.archs = ARCHS
        self.layer_cls = getattr(m, f"{pre}DecoderLayer")
        self.rot_cls = getattr(m, f"{pre}TextRotaryEmbedding")
        if st is None:                       # memory estimates only
            return
        for p in ("model.language_model.layers.", "model.layers."):
            if any(n.startswith(p) for n in st.where):
                self.prefix = p + "{}."
                self.embed = p.removesuffix("layers.") + "embed_tokens.weight"
                break
        else:
            raise KeyError("no decoder layers found in the snapshot")

    # ------------------------------------------------------------------------------------------------ weights

    def build_layer(self, L, device):
        """transformers' decoder layer L in fp32 with the snapshot's weights (per-expert checkpoint tensors fused
        into gate_up_proj [E, 2I, H] = cat(gate, up) and down_proj [E, H, I], as transformers' converter does)."""
        with torch.device("meta"):
            layer = self.layer_cls(self.tc, L)
        prefix = self.prefix.format(L)
        sd, per_expert = {}, {}
        for name in self.st.where:
            if not name.startswith(prefix):
                continue
            k = name[len(prefix):]
            parts = k.split(".")
            if k.startswith("mlp.experts.") and parts[2].isdigit():
                per_expert[(int(parts[2]), parts[3])] = name
            else:
                sd[k] = name
        if per_expert:
            E = self.tc.num_experts
            g = lambda e, p: self.st.get(per_expert[(e, p)], None)   # noqa: E731
            sd["mlp.experts.gate_up_proj"] = lambda: torch.stack(
                [torch.cat([g(e, "gate_proj"), g(e, "up_proj")]) for e in range(E)])
            sd["mlp.experts.down_proj"] = lambda: torch.stack([g(e, "down_proj") for e in range(E)])
        layer = layer.to_empty(device=device).float()
        params = dict(layer.state_dict())
        missing, extra = set(params) - set(sd), set(sd) - set(params)
        if missing or extra:
            raise KeyError(f"layer {L}: missing {sorted(missing)[:6]} unexpected {sorted(extra)[:6]}")
        for k, v in params.items():
            src = sd[k]
            v.copy_((src() if callable(src) else self.st.get(src, None)).to(v.dtype))
        layer.eval()
        return layer

    def place(self, layer, plan):
        """Experts to home (pinned CPU when streaming), the rest on the primary device. Returns the expert weights."""
        if not self.moe:
            return {}
        ex = layer.mlp.experts
        w = {"mlp.experts.gate_up_proj": ex.gate_up_proj.data, "mlp.experts.down_proj": ex.down_proj.data}
        if plan.stream:
            ex.gate_up_proj = ex.down_proj = None
            layer.to(plan.primary)
            w = {k: plan.to_home(v) for k, v in w.items()}
        return w

    @staticmethod
    def getter(layer, ex):
        return lambda name: ex[name] if name in ex else layer.get_parameter(name).data

    def embedding(self, ids):
        return self.st.get(self.embed, _F32)[ids]

    def contexts(self, ids, bs, dev):
        """One Context per batch shape, shared: positions and masks depend only on (B, T), and the causal mask alone
        is B x T x T fp32 (64 x 2048 tokens would hold 1 GiB of identical masks on the GPU)."""
        rot = self.rot_cls(config=self.tc).to(dev)
        made = {}
        for b in range(0, ids.shape[0], bs):
            n = min(bs, ids.shape[0] - b)
            if n not in made:
                made[n] = Context(self.tc, ids[b:b + n].to(dev), rot)
        return [made[min(bs, ids.shape[0] - b)] for b in range(0, ids.shape[0], bs)]

    # ------------------------------------------------------------------------------------------------ GGUF layout

    def candidates(self, L, names):
        """{GGUF tensor name: [candidate Targets]} for the GGUF tensors of layer L that map to HF weights."""
        tc = self.tc
        out = {}
        full = lambda n: np.arange(n)                       # noqa: E731

        def add(sfx, stage, variants, experts=False):
            name = f"blk.{L}.{sfx}.weight"
            if name in names:
                out[name] = [Target(name, parts, stage, cols, experts, var) for var, parts, cols in variants]

        if tc.layer_types[L] == "linear_attention":
            nk, nv = tc.linear_num_key_heads, tc.linear_num_value_heads
            kd, vd = nk * tc.linear_key_head_dim, nv * tc.linear_value_head_dim
            lay = [("plain", full(vd), full(nv))]
            if nk != nv:
                lay.append(("v-reorder", reorder_v_heads_index(nk, nv // nk, tc.linear_value_head_dim),
                            reorder_v_heads_index(nk, nv // nk, 1)))
            qkv = lambda vr: ("linear_attn.in_proj_qkv.weight", np.concatenate([full(2 * kd), 2 * kd + vr]))  # noqa
            z = lambda vr: ("linear_attn.in_proj_z.weight", vr)                                               # noqa
            b = lambda hr: ("linear_attn.in_proj_b.weight", hr)                                               # noqa
            a = lambda hr: ("linear_attn.in_proj_a.weight", hr)                                               # noqa
            add("attn_qkv", "attn_in", [(v, [qkv(vr)], None) for v, vr, _ in lay])
            add("attn_gate", "attn_in", [(v, [z(vr)], None) for v, vr, _ in lay])
            add("attn_qkv_gate", "attn_in", [(v, [qkv(vr), z(vr)], None) for v, vr, _ in lay])
            add("ssm_beta", "attn_in", [(v, [b(hr)], None) for v, _, hr in lay])
            add("ssm_alpha", "attn_in", [(v, [a(hr)], None) for v, _, hr in lay])
            add("ssm_beta_alpha", "attn_in", [(v, [b(hr), a(hr)], None) for v, _, hr in lay])
            add("ssm_out", "attn_out", [(v, [("linear_attn.out_proj.weight", full(tc.hidden_size))], vr)
                                        for v, vr, _ in lay])
        else:
            hd = tc.head_dim
            for sfx, p, n in (("attn_q", "q_proj", tc.num_attention_heads * hd * 2),
                              ("attn_k", "k_proj", tc.num_key_value_heads * hd),
                              ("attn_v", "v_proj", tc.num_key_value_heads * hd)):
                add(sfx, "attn_in", [("plain", [(f"self_attn.{p}.weight", full(n))], None)])
            add("attn_output", "attn_out", [("plain", [("self_attn.o_proj.weight", full(tc.hidden_size))], None)])
        H = tc.hidden_size
        if self.moe:
            I, Is, E = tc.moe_intermediate_size, tc.shared_expert_intermediate_size, tc.num_experts
            add("ffn_gate_inp", "mlp_in", [("plain", [("mlp.gate.weight", full(E))], None)])
            add("ffn_gate_inp_shexp", "mlp_in", [("plain", [("mlp.shared_expert_gate.weight", full(1))], None)])
            add("ffn_gate_shexp", "mlp_in", [("plain", [("mlp.shared_expert.gate_proj.weight", full(Is))], None)])
            add("ffn_up_shexp", "mlp_in", [("plain", [("mlp.shared_expert.up_proj.weight", full(Is))], None)])
            add("ffn_down_shexp", "shexp_down", [("plain", [("mlp.shared_expert.down_proj.weight", full(H))], None)])
            gu = "mlp.experts.gate_up_proj"
            add("ffn_gate_exps", "exps_in", [("plain", [(gu, full(I))], None)], True)
            add("ffn_up_exps", "exps_in", [("plain", [(gu, I + full(I))], None)], True)
            add("ffn_gate_up_exps", "exps_in", [("plain", [(gu, full(2 * I))], None)], True)
            add("ffn_down_exps", "exps_down", [("plain", [("mlp.experts.down_proj", full(H))], None)], True)
        else:
            I = tc.intermediate_size
            add("ffn_gate", "mlp_in", [("plain", [("mlp.gate_proj.weight", full(I))], None)])
            add("ffn_up", "mlp_in", [("plain", [("mlp.up_proj.weight", full(I))], None)])
            add("ffn_down", "mlp_down", [("plain", [("mlp.down_proj.weight", full(H))], None)])
        return out

    # ------------------------------------------------------------------------------------------------ forward

    def layer_type(self, L):
        return self.tc.layer_types[L]

    def _mixer(self, layer, a, ctx):
        if layer.block_type == "linear_attention":
            return layer.linear_attn(a, cache=None, attention_mask=ctx.masks["linear_attention"])
        out, _ = layer.self_attn(a, position_embeddings=ctx.pe, attention_mask=ctx.masks["full_attention"],
                                 position_ids=ctx.text_pos, cache=None)
        return out

    def run_layer(self, eng, layer, ex, get, h, ctxs, active):
        """One decoder layer: GPTQ the active targets stage by stage, return the next hidden state (at home)."""
        plan, P, bs = eng.plan, eng.plan.primary, eng.args.batch_seqs
        S, T, Hd = h.shape
        st = {}
        for t in active:
            st.setdefault(t.stage, []).append(t)
        batches = list(zip(range(0, S, bs), ctxs))

        def hb(b):
            return h[b:b + bs].to(P)

        # attn_in: H of the normed hidden state
        if st.get("attn_in"):
            Hs = eng.hessian(Hd)
            for b, _ in batches:
                eng.add(Hs, layer.input_layernorm(hb(b)))
            Hs = eng.park(Hs)
            eng.dense(st["attn_in"], Hs, get)
            del Hs
        # attn_out: H of the out-projection input (forward stopped there)
        if st.get("attn_out"):
            out_mod = layer.linear_attn.out_proj if layer.block_type == "linear_attention" else layer.self_attn.o_proj
            Hs = eng.hessian(out_mod.in_features)

            def grab(_m, args):
                eng.add(Hs, args[0])
                raise _Stop
            hook = out_mod.register_forward_pre_hook(grab)
            try:
                for b, ctx in batches:
                    try:
                        self._mixer(layer, layer.input_layernorm(hb(b)), ctx)
                    except _Stop:
                        pass
            finally:
                hook.remove()
            Hs = eng.park(Hs)
            eng.dense(st["attn_out"], Hs, get)
            del Hs
        # attention with the quantized weights -> h_mid; MLP input
        h_mid = plan.empty_home(S, T, Hd)
        Hm = eng.hessian(Hd) if (st.get("mlp_in") and not self.moe) else None
        xs = []
        for b, ctx in batches:
            x0 = hb(b)
            hm = x0 + self._mixer(layer, layer.input_layernorm(x0), ctx)
            h_mid[b:b + bs] = hm
            m = layer.post_attention_layernorm(hm)
            if self.moe:
                xs.append(m.reshape(-1, Hd))
            elif Hm is not None:
                eng.add(Hm, m)
            del x0, hm, m
        del h
        if self.moe:
            return self._moe(eng, layer, ex, get, h_mid, torch.cat(xs), st, batches)
        return self._dense(eng, layer, get, h_mid, Hm, st, batches)

    def _dense(self, eng, layer, get, h_mid, Hm, st, batches):
        plan, P, bs = eng.plan, eng.plan.primary, eng.args.batch_seqs
        mlp = layer.mlp
        names = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
        orig = {k: get(k).to(plan.home, copy=True) for k in names} if eng.args.check_error else None
        if Hm is not None:
            Hm = eng.park(Hm)
            eng.dense(st["mlp_in"], Hm, get)
        del Hm
        norm = (lambda b: layer.post_attention_layernorm(h_mid[b:b + bs].to(P)))   # noqa: E731
        if st.get("mlp_down"):
            Hs = eng.hessian(mlp.intermediate_size)
            for b, _ in batches:
                m = norm(b)
                eng.add(Hs, mlp.act_fn(mlp.gate_proj(m)) * mlp.up_proj(m))
            Hs = eng.park(Hs)
            eng.dense(st["mlp_down"], Hs, get)
            del Hs
        err = [0.0, 0.0]
        for b, _ in batches:
            m = norm(b)
            y = mlp(m)
            if orig is not None:
                o = {k: v.to(P) for k, v in orig.items()}
                ref = torch.nn.functional.linear(mlp.act_fn(torch.nn.functional.linear(m, o["mlp.gate_proj.weight"]))
                                                 * torch.nn.functional.linear(m, o["mlp.up_proj.weight"]),
                                                 o["mlp.down_proj.weight"])
                err[0] += float(((y - ref) ** 2).sum())
                err[1] += float((ref ** 2).sum())
            h_mid[b:b + bs] = h_mid[b:b + bs].to(P) + y
        if orig is not None:
            eng.note("mlp_output_rel_error", (err[0] / max(err[1], 1e-30)) ** 0.5)
        return h_mid

    def _moe(self, eng, layer, ex, get, h_mid, x, st, batches):
        plan, P, bs = eng.plan, eng.plan.primary, eng.args.batch_seqs
        mlp = layer.mlp
        Hd = x.shape[-1]
        rows = bs * h_mid.shape[1]
        chunks = [x[i:i + rows] for i in range(0, x.shape[0], rows)]
        if st.get("mlp_in"):
            Hs = eng.hessian(Hd)
            for c in chunks:
                eng.add(Hs, c)
            Hs = eng.park(Hs)
            eng.dense(st["mlp_in"], Hs, get)
            del Hs
        _, topw, topi = mlp.gate(x)
        E = self.tc.num_experts
        I = self.tc.moe_intermediate_size
        act = mlp.experts.act_fn
        routing = moe.Routing(topi, topw, E)
        xo = moe.OnDevice(x)
        for d in plan.devices:
            xo.on(d)
            routing.rows(0, d)
        eng.expert_receipt(routing)
        wgu, wd = ex["mlp.experts.gate_up_proj"], ex["mlp.experts.down_proj"]
        wgu_q = wgu
        if st.get("exps_in"):
            wgu_q = eng.experts(st["exps_in"], wgu, lambda e, d: xo.on(d)[routing.rows(e, d)], routing, Hd)

        def down_in(e, d):
            gu = xo.on(d)[routing.rows(e, d)] @ wgu_q[e].to(d).t()
            return act(gu[:, :I]) * gu[:, I:]
        wd_q = wd
        if st.get("exps_down"):
            wd_q = eng.experts(st["exps_down"], wd, down_in, routing, I)
        sh = mlp.shared_expert
        if st.get("shexp_down"):
            Hs = eng.hessian(sh.intermediate_size)
            for c in chunks:
                eng.add(Hs, sh.act_fn(sh.gate_proj(c)) * sh.up_proj(c))
            Hs = eng.park(Hs)
            eng.dense(st["shexp_down"], Hs, get)
            del Hs
        out = moe.routed_output(plan, x, routing, wgu_q, wd_q, act)
        if eng.args.check_error and (st.get("exps_in") or st.get("exps_down")):
            ref = moe.routed_output(plan, x, routing, wgu, wd, act)
            eng.note("routed_output_rel_error", float((out - ref).norm() / ref.norm().clamp(min=1e-30)))
            del ref
        out += torch.sigmoid(mlp.shared_expert_gate(x)) * sh(x)
        del wgu_q, wd_q, xo, routing
        out = out.view(h_mid.shape[0], h_mid.shape[1], -1)
        for b, _ in batches:
            h_mid[b:b + bs] = h_mid[b:b + bs].to(P) + out[b:b + bs]
        return h_mid

    # ------------------------------------------------------------------------------------------------ memory

    def estimate_gib(self, args, stream):
        """Expected peak GPU memory (GiB) of the biggest layer (see the handoff for the terms)."""
        tc = self.tc
        T = max(1, args.calib_tokens // args.seq_len) * args.seq_len
        H = tc.hidden_size
        f = 4 / GIB
        heads = tc.num_attention_heads
        scores = args.batch_seqs * heads * args.seq_len ** 2 * f * 2          # eager attention scores + softmax
        attn = (tc.num_attention_heads * tc.head_dim * 3 + tc.num_key_value_heads * tc.head_dim * 2) * H * f
        gdn = ((2 * tc.linear_num_key_heads * tc.linear_key_head_dim + 2 * tc.linear_num_value_heads
                * tc.linear_value_head_dim) * H * 2) * f
        hidden = 2 * T * H * f                                                   # h and h_mid
        slab = args.batch_seqs * args.seq_len * H * f * 8                        # one sequence batch in flight
        if self.moe:
            E, I, B = tc.num_experts, tc.moe_intermediate_size, args.expert_batch
            Is = tc.shared_expert_intermediate_size
            x = T * H * f
            solve = B * (H * H * f * 3 + 2 * I * H * f * 3)
            experts = 2 * E * 3 * I * H * f
            base = max(attn, gdn) + 3 * Is * H * f + E * H * f + x + solve + scores + slab
            return round(base + (0 if stream else hidden + experts), 2)
        I = tc.intermediate_size
        mlp = 3 * I * H * f
        fwd = max(attn, gdn) + mlp + I * I * f + scores + slab               # forward + H(down) accumulation
        if stream:                      # solve with the rest of the layer offloaded: 2 fp64, W copies, down itself
            return round(max(fwd, I * I * f * 4 + I * H * f * 4), 2)
        solve = I * I * f * 5 + I * H * f * 3                                # H fp32 + 2 fp64, W / W1 / temp
        return round(max(attn, gdn) + mlp + solve + scores + slab + hidden, 2)
