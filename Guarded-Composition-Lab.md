# Guarded Composition Lab

Multi-TurboQuant provides a side-effect-free composition layer for the complete
reviewed optimization catalog. It answers four separate questions without
installing packages or starting a runtime:

- Which pairs are compatible, conditional, conflicting, or separate runtimes?
- Is a concrete execution profile eligible on this host with these artifacts?
- Which eligible profile best matches a workload, or should the baseline run?
- How does a proposed KV policy change analytical byte capacity?

## Command line

```bash
mtq-compose profiles
mtq-compose plan godzilla_guarded --os linux --compute cuda \
  --artifact godzilla_09214b160_source --artifact gguf_model
mtq-compose route --task rag --prompt-tokens 65536 --repeated-prefix
mtq-compose simulate-capacity --layers 32 --kv-heads 8 --head-dim 128 \
  --context-tokens 131072 --available-memory-gib 24 \
  --k-bits 4 --v-bits 4 --retained-fraction 0.5
```

The router is deterministic. It validates candidates first, ranks only eligible
profiles by explicit workload signals and stable priorities, and returns
`baseline` when no profile is safe. It never chooses the least-incompatible
option.

## Guarded profiles

Thirteen profiles cover concrete reviewed paths for FastDMS/FlashAttention,
LMCache, MInference, TriAttention, Proxima, JetSpec, Jet-Long, FlashAttention,
SageAttention, LuceBox, and Godzilla. Each declares engine, host support,
required source/model artifacts, model traits, forbidden active features,
version constraints, and quality risk. This is not permission to combine all
projects in one process; the full pairwise matrix keeps conflicting and
separate-runtime boundaries explicit.

LuceBox remains its own pinned native service. The general guarded route
requires a supported model. The narrower Qwen 3.6 27B route represents
LuceBox's documented DFlash/DDTree, PFlash, and KVFlash composition and requires
matching target/drafter artifacts plus a supported GPU. PFlash is lossy, and
model- or GPU-specific upstream measurements do not transfer to Godzilla or an
unsupported LuceBox route.

## Evidence and simulation

Capacity simulation reports baseline and candidate KV bytes per sequence and
maximum byte-budget concurrency. It does not predict throughput, latency,
kernel support, or output quality. Benchmark records separately label results
as measured, upstream-reported, or simulated and reject speedup comparisons
whose model, hardware, software, workload, or metric definitions do not match.

## Browser view

The **Composition Lab** view in `run_ui.py` exposes profile planning, workload
routing, and capacity simulation. Its Godzilla panel previews the exact pinned
`09214b160` build plan and reviewed SM86/SM89 targets. The browser endpoint is
read-only: it does not patch, compile, install, or launch anything.

This work was requested by `@jawadala` in
[issue #46](https://github.com/aivrar/multi-turboquant/issues/46).
