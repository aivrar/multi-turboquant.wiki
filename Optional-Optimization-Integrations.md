# Optional Optimization Integrations

External inference optimizations are separate from Multi-TurboQuant's cache
compression methods. They are disabled by default and are never imported,
installed, executed, or monkeypatched merely because Multi-TurboQuant is
installed.

## Isolated dependency environments

Installable third-party runtimes are managed separately by `mtq-env`. It plans
and creates a dedicated locked `uv` project instead of changing the active
Multi-TurboQuant environment:

```bash
mtq-env list
mtq-env plan fastdms
mtq-env plan minference
mtq-env create minference --yes
mtq-env check minference
```

Creation is always explicit, native builds are announced before they run, and
blocked research projects report the reviewed reason without changing files.
See [[Isolated Add-on Environments]] for the complete profile table and
validated runtime versions.

The dashboard's source picker can inspect a local folder for a blocked profile
without importing or executing it. This is a read-only compatibility check, not
an installation path; domvox TriAttention is similarly inspected as a separate
experimental calibration adapter rather than an optional runtime profile.

## Compatibility planner

The optimization planner checks the selected engine, operating system, compute
backend, KV format, Python version, required packages and executables, hardware
capabilities, architecture, dependencies, required artifacts, validation gates,
quality risk, and known conflicts before launch:

```bash
mtq-optimizations --engine vllm --kv-format fp16 --select lmcache
mtq-optimizations --engine vllm --select lmcache --select maru --json
mtq-optimizations --engine godzilla --select triattention --select gigatoken
mtq-optimizations --engine godzilla --active-feature kvarn --select triattention
mtq-optimizations --engine transformers --select jetlong --select resonance_jetlong
```

```python
from multi_turboquant.optimizations import (
    detect_optimization_context,
    plan_optimizations,
)

context = detect_optimization_context(engine="vllm", kv_format="fp16")
plan = plan_optimizations(["lmcache"], context)
for issue in plan.issues:
    print(issue.severity, issue.message)
```

Third-party plugins implement `OptimizationPlugin` and must be registered
explicitly. There is no automatic entry-point discovery.

## Guarded execution profiles

`mtq-compose` adds a complete pairwise compatibility matrix, 13 concrete
guarded profiles, deterministic workload routing, benchmark provenance, and an
analytical capacity simulator. Unsupported hosts, missing artifacts, forbidden
active features, and incompatible quality requirements fail closed. Routing
returns the baseline when no candidate qualifies.

```bash
mtq-compose profiles
mtq-compose plan vllm_lmcache
mtq-compose route --task long_context --prompt-tokens 65536
```

The two LuceBox routes remain a separate pinned native runtime. The narrower
Qwen 3.6 27B DFlash/DDTree + PFlash + KVFlash route requires its documented
target and drafter artifacts and supported hardware; it is not transplanted
into Godzilla. See [[Guarded Composition Lab]] for profile, routing, evidence,
and simulation boundaries.

## LMCache

LMCache is the first executable integration. Multi-TurboQuant generates the
documented vLLM connector arguments and optional multiprocess server command;
it does not launch either process or mutate the current environment.

```python
from multi_turboquant.integration import (
    LMCacheIntegrationConfig,
    build_lmcache_launch_plan,
)

plan = build_lmcache_launch_plan(LMCacheIntegrationConfig(
    mp_host="localhost",
    mp_port=5555,
    server_l1_size_gb=20,
))

server_command = plan.server_command
vllm_command = plan.extend_vllm_command([
    "vllm", "serve", "Qwen/Qwen3-8B", "--port", "8000",
])
```

Use `mode="in_process"` for `LMCacheConnectorV1`. Multiprocess mode uses
`LMCacheMPConnector`. The LMCache-shipped MP connector is version-gated to vLLM
0.20.0 or newer.

This integration validates FP16, BF16, and FP8 cache layouts. It does not claim
that LMCache can serialize TurboQuant, KVarN, IsoQuant, or PlanarQuant layouts;
those require a dedicated, tested LMCache SERDE.

## Reviewed projects

| Project | Current treatment |
|---|---|
| FlashAttention | Installable isolated CUDA profile |
| LMCache | Installable isolated profile plus experimental external vLLM launch-plan integration |
| Maru | Guided host setup; current Python-project layout is recognized, but Python 3.12, CXL `/dev/dax`, and host services remain external requirements |
| MInference | Installable isolated native-kernel profile; model-specific sparse configuration remains external |
| SageAttention | Installable isolated native-kernel profile; no maintained llama.cpp/vLLM connector |
| Speculative Prefill | Experimental old-vLLM monkeypatch requiring a draft model |
| FastDMS | Installable isolated standalone DMS engine; not a vLLM plugin |
| TriAttention | Experimental Godzilla calibration; conflicts with KVarN in both reviewed source profiles |
| Gigatoken | Optional TriAttention tokenizer requiring exact full-text token-ID parity |
| CUDA LLM Weight Share | Reviewed Linux/CUDA/x86-64 source and preload workflow; shares model weights, not KV cache |
| RocketKV | Research only; source license restricts derivatives to non-commercial research |
| Lexico | Research only; WIP and requires per-model dictionaries |
| AdaDecode | Blocked because the repository has no source license |
| Resonance YaRN | Native backend work required; its fine-tuning fork is not a llama.cpp plugin |
| JetSpec | Installable pinned isolated source profile; requires a matching draft head and separate runtime qualification |
| Lucebox | Guided separate CUDA/ROCm runtime; not installed into Godzilla or another llama.cpp tree |
| Proxima | Installable pinned vLLM 0.10.1.1 source profile; requires a separately calibrated STAR-KV checkpoint |
| Jet-Long | Installable reference profile for the exact Qwen3 research stack; fused SM90 path remains separately blocked |
| ChunkLlama | Guided DCA research reference with separate non-commercial data/weight terms |
| RaBitQCache | Blocked because no usable repository software license was found |
| ScoPE | Guided TorchTitan training system, not an existing-checkpoint serving add-on |
| DuoAttention | Guided model-specific research source requiring head patterns and native CUDA qualification |
| IceCache | Guided multi-source native build requiring M-DCI, OpenBLAS/OpenMP, and high CPU parallelism |
| PFlash/KVFlash llama.cpp | Guided separate HawgAuto runtime family; not an arbitrary Godzilla patch |
| Godzilla composition | Exact `09214b160` overlay; request-gated PFlash plus complete-idle-slot KVFlash residency |
| Resonance-JetLong | Planner-only research composition, limited to JetLong `yarn`/`jetlong_freq` with explicit evaluation gates |
| RestoreKV | Installable pinned KVPress profile; model-specific learned repair for aggressive KV eviction |
| NOVA-KV | Guarded separate SGLang research runtime with model-specific calibration artifacts |
| ARCHead | Installable pinned Transformers profile for dense output-head compression; not GGUF |
| DSpark | Guarded serving research pending exact vLLM parity and concurrency qualification |

See [[Recent Inference Research]] for the newest-first evidence, duplicate
analysis, recommended experiments, and the paper-only directions that are not
presented as implemented add-ons.

Each catalog entry declares the attention, KV-cache, position-encoding,
speculative-decoding, or runtime domains it changes. Overlapping selections are
rejected with `unvalidated_composition` unless both entries explicitly allow
the pairing. Installing two source trees or environments does not establish
that they are safe to run together. The only new allowlisted overlap is
Jet-Long with the guarded Resonance-JetLong profile, limited to JetLong's
YaRN/frequency path and still requiring the declared artifact, correctness,
quality, long-context, performance, memory, and fallback gates.

Token-eviction and cache-representation methods are otherwise treated as alternatives
unless a combination has a dedicated implementation and accuracy evaluation.
The planner does not insert conversion adapters automatically because conversion
can erase the expected speed and memory gains.
Gigatoken calibration depends on TriAttention. Godzilla KVarN and TriAttention
remain mutually exclusive. CUDA weight sharing requires Linux CUDA x86-64 and
a validated pinned source build. Add-ons targeting different engines are kept
in separate processes or environments instead of being patched together.

## References

- [Repository documentation](https://github.com/aivrar/multi-turboquant/blob/main/docs/optimizations.md)
- [LMCache quickstart](https://docs.lmcache.ai/getting_started/quickstart.html)
- [LMCache configuration](https://docs.lmcache.ai/api_reference/configurations.html)
- [Issue #13](https://github.com/aivrar/multi-turboquant/issues/13)
- [Issue #15](https://github.com/aivrar/multi-turboquant/issues/15)
- [Issue #32](https://github.com/aivrar/multi-turboquant/issues/32)
- [Issue #40](https://github.com/aivrar/multi-turboquant/issues/40)
- [Issue #43](https://github.com/aivrar/multi-turboquant/issues/43)
- [Issue #44](https://github.com/aivrar/multi-turboquant/issues/44)
- [Issue #46](https://github.com/aivrar/multi-turboquant/issues/46)
