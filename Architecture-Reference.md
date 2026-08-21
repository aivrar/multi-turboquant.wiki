# Architecture Reference

### Package structure

```
multi_turboquant/
  __init__.py              Public API: compress, decompress, plan_agents, etc.
  config.py                CacheConfig, CacheMethod enums, constants
  registry.py              @register_method decorator, get_method()
  presets.py               19 named presets, recommend_preset()
  planner.py               Capacity planning for any GPU/model/agent config
  hardware.py              GPU auto-detection (NVIDIA, AMD, Metal)
  compatibility.py         Method/platform compatibility matrix
  _paths.py                Symlink-preserving executable path helpers
  tokenizer_backends.py    Bounded Gigatoken interpreter discovery

  optimizations/
    core.py                Plugin protocol, immutable manifests, probes
    catalog.py             Reviewed optional optimization descriptors
    planner.py             Dependency and conflict planning
    composition.py         Complete pairwise compatibility matrix
    profiles.py            Guarded executable profile contracts
    routing.py             Deterministic workload routing and fallback
    composition_cli.py     mtq-compose plan/route/simulate command
    cli.py                 mtq-optimizations command
    environments.py        Reviewed isolated dependency profiles and lifecycle
    env_cli.py             mtq-env plan/create/check/diagnose/run command

  methods/
    base.py                CompressionMethod ABC, CompressedKV, MethodInfo
    turboquant.py           WHT butterfly encode/decode (turbo2/3/4)
    tcq.py                 Viterbi trellis coding (turbo2_tcq/turbo3_tcq)
    isoquant.py            Quaternion 4D rotation (iso3/iso4)
    planarquant.py         Givens 2D rotation (planar3/planar4)
    triattention.py        DFT token eviction

  kernels/triton/
    attention_backend.py    Unified dispatch for all methods
    multi_tq_attention.py   MultiTQKVCacheManager for paged cache ops
    iso_encode_kernel.py    Vectorized iso encode/decode (no Python loops)
    planar_encode_kernel.py Vectorized planar encode/decode
    turboquant_decode.py    TurboQuant fused decode (PyTorch reference)
    turboquant_update.py    TurboQuant fused update (PyTorch reference)
    isoquant_ops.py         IsoQuant Triton kernel templates
    planarquant_ops.py      PlanarQuant Triton kernel templates
    triattention_evict.py   TriAttention scoring kernel

  calibration/
    generate_metadata.py    TurboQuant weight-norm calibration
    generate_stats.py       TriAttention frequency stats
    godzilla_triattention.py Official/domvox conversion and Godzilla v1 verification
    gigatoken_runner.py     Fail-closed official/domvox tokenizer wrapper
    auto_calibrate.py       Unified calibration dispatcher

  integration/
    llamacpp_args.py        Generate llama.cpp CLI flags
    vllm_patch.py           Monkeypatch vLLM for all methods
    lmcache.py              Side-effect-free LMCache/vLLM launch plans
    godzilla_gigatoken.py   Exact-profile combined runtime preparation/build
    godzilla_composition.py Exact-commit PFlash/KVFlash overlay and compatibility contract
    weight_share.py         Pinned CUDA preload source build and launch contract
    bridge_adapter.py       Adapter for Llama_TQ bridge apps
    example_app_integration.py  Usage examples

  benchmark/
    run_benchmark.py        Head-to-head method comparison
    composition.py          Provenance-safe benchmark contracts
    capacity.py             Analytical KV byte-capacity simulator
    perplexity.py           Quality evaluation via API
    vram_profile.py         Memory usage profiling
```

### Method registration

Methods self-register at import time via the `@register_method` decorator:

```python
@register_method(CacheMethod.ISO3)
class IsoQuant3(CompressionMethod):
    def encode(self, x, **kwargs): ...
    def decode(self, compressed, **kwargs): ...
    def packed_dim(self, head_dim): ...
    def info(self): ...
```

### Data flow

```
User config
  -> CacheConfig(k_method=..., v_method=...)
  -> get_llamacpp_command() or patch_vllm()
  -> llama-server or vLLM runs inference with compressed KV cache
  -> OpenAI-compatible API on configured port
```
