import sys, torch
import vllm.utils.humming
import vllm.utils._lab_humming_cache as lc
lc.install()
from humming import dtypes
from humming.config.config import LayerConfig, ComputeConfig
from humming.config.enum import WeightScaleType
from humming.schema import HummingWeightSchema
from humming.testing import runner as R

KV = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.float32)
DEBUG = []

class LutRunner(R.KernelTestRunner):
    def prepare_weight(self):
        torch.manual_seed(self.test_case.seed + 123)
        cfg = self.layer_config
        n, k, gs = cfg.shape_n, cfg.shape_k, cfg.weight_scale_group_size
        shape = (cfg.num_experts, n, k) if cfg.num_experts else (n, k)
        w = R.generate_random_tensor(shape, dtype=cfg.param_dtype, std_scale=1.0, group_size=gs, device=self.device)
        schema = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=cfg.bs_dtype, weight_scale_group_size=gs,
                                     weight_scale_type=cfg.weight_scale_type)
        t = schema.quant_tensor(w, schema, cfg.param_dtype, allow_negative_scale=True)
        if not DEBUG:
            DEBUG.append(1); print({a: (tuple(b.shape), b.dtype) for a, b in t.items()}, flush=True)
        deq = schema.dequant_tensors(t).float()
        s = t["weight_scale"].float()
        s_full = s.repeat_interleave(gs, dim=-1)[..., :k]
        idx = torch.round(deq / torch.where(s_full == 0, torch.ones_like(s_full), s_full)) + 8
        idx = idx.clamp(0, 15).long()
        self.weight_ref = (KV.to(idx.device)[idx] * s_full).to(schema.dequant_tensors(t).dtype)
        self.layer_config, t = R.prepare_fp16_e8m0_scale(cfg, t)
        self.kernel_tensors = R.transform_humming_tensors(self.layer_config, t)

torch.cuda.set_device(0)
ok = True
for gs in (32, 128):
    for a, mode in (("int8", "dynamic_token"), ("bfloat16", None)):
        for experts in (0, 8):
            lcfg = LayerConfig(shape_n=512, shape_k=2048, num_experts=experts, b_dtype=dtypes.DataType.from_str("iq4nl"),
                               a_dtype=dtypes.DataType.from_str(a), c_dtype=dtypes.bfloat16, bs_dtype=dtypes.bfloat16,
                               weight_scale_group_size=gs, weight_scale_type=WeightScaleType.GROUP,
                               input_quant_mode=mode, sm_version=86)
            gt = "indexed" if experts else "dense"
            tc = R.KernelTestCase(name=f"overlay-iq4nl-g{gs}-{a}-{gt}", layer_config=lcfg, compute_config=ComputeConfig(gemm_type=gt),
                                  top_k=2 if experts else 1, rtol=0.02, atol=0.5)
            try:
                res = LutRunner(tc).run([1, 7, 64, 256])
                rel = max(float((x.outputs.float() - x.outputs_ref.float()).norm() / x.outputs_ref.float().norm()) for x in res)
                print(f"{tc.name}: PASS {len(res)} kernels, worst rel err {rel:.4f} int_scale={lcfg.use_int_weight_scale}", flush=True)
            except BaseException as e:
                ok = False
                print(f"{tc.name}: FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
print("ALL PASS" if ok else "SOME FAIL")
