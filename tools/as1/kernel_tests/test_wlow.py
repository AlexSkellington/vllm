import torch
import vllm.utils.humming
import vllm.utils._lab_humming_cache as lc
lc.install()
from humming import dtypes
from humming.config.config import LayerConfig, ComputeConfig
from humming.config.enum import WeightScaleType
from humming.schema import HummingWeightSchema
from humming.testing import runner as R

class Bin1Runner(R.KernelTestRunner):
    def prepare_weight(self):
        torch.manual_seed(self.test_case.seed + 123)
        cfg = self.layer_config
        n, k, gs = cfg.shape_n, cfg.shape_k, cfg.weight_scale_group_size
        shape = (cfg.num_experts, n, k) if cfg.num_experts else (n, k)
        w = R.generate_random_tensor(shape, dtype=cfg.param_dtype, std_scale=1.0, group_size=gs, device=self.device)
        schema = HummingWeightSchema(b_dtype=dtypes.uint1, bs_dtype=cfg.bs_dtype, weight_scale_group_size=gs,
                                     weight_scale_type=cfg.weight_scale_type)
        t = schema.quant_tensor(w, schema, cfg.param_dtype, allow_negative_scale=True)
        deq = schema.dequant_tensors(t)
        s = t["weight_scale"].float().repeat_interleave(gs, dim=-1)[..., :k]
        bit = (torch.round(deq.float() / torch.where(s == 0, torch.ones_like(s), s)) + 1).clamp(0, 1)
        self.weight_ref = ((2 * bit - 1) * s).to(deq.dtype)
        self.layer_config, t = R.prepare_fp16_e8m0_scale(cfg, t)
        self.kernel_tensors = R.transform_humming_tensors(self.layer_config, t)

torch.cuda.set_device(0)
ok = True
for bname, cls in (("alexct_bin1", Bin1Runner), ("uint2", R.KernelTestRunner), ("uint3", R.KernelTestRunner)):
    for a, mode in (("int8", "dynamic_token"), ("bfloat16", None)):
        for gs in (32, 128):
            for experts in (0, 8):
                gt = "indexed" if experts else "dense"
                name = f"{bname}-A{a}-g{gs}-{gt}"
                try:
                    lcfg = LayerConfig(shape_n=512, shape_k=2048, num_experts=experts, b_dtype=dtypes.DataType.from_str(bname),
                                       a_dtype=dtypes.DataType.from_str(a), c_dtype=dtypes.bfloat16, bs_dtype=dtypes.bfloat16,
                                       weight_scale_group_size=gs, weight_scale_type=WeightScaleType.GROUP,
                                       input_quant_mode=mode, sm_version=86)
                    tc = R.KernelTestCase(name=name, layer_config=lcfg, compute_config=ComputeConfig(gemm_type=gt), top_k=2 if experts else 1)
                    res = cls(tc).run([1, 7, 64, 256])
                    rel = max(float((x.outputs.float() - x.outputs_ref.float()).norm() / x.outputs_ref.float().norm()) for x in res)
                    print(f"{name}: PASS {len(res)} kernels rel {rel:.4f}", flush=True)
                except BaseException as e:
                    ok = False; print(f"{name}: FAIL {type(e).__name__}: {str(e)[:220]}", flush=True)
print("ALL PASS" if ok else "SOME FAIL")
