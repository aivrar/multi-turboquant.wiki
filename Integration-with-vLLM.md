# Integration with vLLM

### Runtime monkeypatch

```python
from multi_turboquant import CacheConfig, CacheMethod
from multi_turboquant.integration import patch_vllm

config = CacheConfig(k_method=CacheMethod.TURBO3_TCQ, v_method=CacheMethod.TURBO3_TCQ)
patch_vllm(config)  # Must be called BEFORE importing vLLM attention modules

# Then start vLLM normally
# python -m vllm.entrypoints.openai.api_server --model ... --kv-cache-dtype turboquant35
```

### vLLM dtype mapping

```python
from multi_turboquant.integration.vllm_patch import get_vllm_kv_cache_dtype

dtype = get_vllm_kv_cache_dtype(config)
# "turboquant35" for turbo3/turbo3_tcq
# "isoquant3" for iso3
# "auto" for FP16
```

### Known limitations

- vLLM integration requires Linux + CUDA
- The monkeypatch modifies vLLM internals and may break with vLLM updates
- TriAttention scheduler integration is EXPERIMENTAL (scoring works, scheduler hook is manual only)
- Asymmetric K/V methods are not supported through vLLM (would need a custom attention backend)

### LMCache and optional optimizations

Use [[Optional Optimization Integrations]] for the side-effect-free LMCache
launch planner and the compatibility catalog for Maru, MInference,
SageAttention, Speculative Prefill, FastDMS, and the research-only projects.
LMCache is not currently claimed compatible with custom Multi-TurboQuant cache
layouts unless a dedicated SERDE is implemented and validated.
