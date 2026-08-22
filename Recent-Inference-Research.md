# Recent Inference Research — August 2026

This page is a dated **2026-08-22** review of new inference work that is not
already represented by Multi-TurboQuant's catalog. Published results are
upstream evidence, not Multi-TurboQuant benchmarks, and must not be extrapolated
to another model, GPU, context length, or concurrency level.

## Newest distinct candidates

| Date | Candidate | Distinct contribution | Current treatment |
|---|---|---|---|
| 2026-08-08 | [OasisKV](https://arxiv.org/abs/2608.08097) | Full KV below HBM plus speculative-lookahead sparse prefetch | Track only; no public implementation was identified |
| 2026-08-07 | [CoinRAG](https://arxiv.org/abs/2608.07458) | Fine-grained semantic KV reuse for repeated RAG | Track only; no public runtime was identified |
| 2026-08-04 | [NOVA-KV](https://arxiv.org/abs/2608.04074) / [code](https://github.com/Amir-zsh/nova-kv) | Attention-aware transforms and two-bit KV vector quantization | Guarded separate SGLang research runtime; no automatic install |
| 2026-08-03 | [ARCHead](https://arxiv.org/abs/2608.02703) / [code](https://github.com/suayptalha/archead) | Compresses dense output heads left by block quantizers | Pinned isolated Transformers source profile |
| 2026-08-02 | [RestoreKV](https://arxiv.org/abs/2608.01247) / [code](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/restorekv_press.py) | Learned repair for aggressive query-agnostic KV eviction | Pinned isolated KVPress source profile with quality gates |
| 2026-07-06 | [DSpark](https://arxiv.org/abs/2607.05147) / [code](https://github.com/vllm-project/speculators) | Semi-autoregressive drafting with confidence/load-aware verification | Research-only until an exact vLLM release passes parity and concurrency gates |
| 2026-07-01 | [ELDR](https://arxiv.org/abs/2607.00466) | MoE decode routing by predicted expert locality | Distributed-serving research direction only |
| 2026-05-17 | [VeriCache](https://arxiv.org/abs/2605.17613) | Compressed-KV drafting plus full-KV verification | Design target only; no public implementation was identified |

Secondary directions also reviewed were
[RedKnot](https://arxiv.org/abs/2606.06256) for a head-aware unified KV
substrate, [PEEK](https://arxiv.org/abs/2607.02525) for queue-aware prefix
clustering and eviction protection, and
[Kernel Forge](https://arxiv.org/abs/2607.24762) / [code](https://github.com/TheJoshBrod/KernelForge)
for offline CUDA/Triton kernel search. None is treated as an installed add-on.
Generated kernels must remain isolated until differential correctness,
edge-shape, compiler, memory-safety, target-hardware performance, and fallback
gates pass.

## What was added

- `restorekv`: installable only in a pinned Linux/CUDA KVPress environment.
  It needs a released adapter matching the exact base model and KVzip variant.
- `archead`: installable only in a pinned Linux/CUDA Transformers environment.
  It needs representative hidden states and produces a Transformers artifact,
  not a GGUF patch.
- `novakv`: visible but blocked because it is a full SGLang 0.5.10 research
  fork with model-specific rotations and vector-quantizer codebooks.
- `dspark`: visible but blocked because training/speculator and serving code
  span moving projects and recent vLLM reports identify DSpark-specific
  proposer and hidden-state failures.

The dashboard can discover and inspect all four source trees. Only RestoreKV
and ARCHead have a **Use for profile** action. The blocked entries never produce
a build command.

## Recommended experiment order

1. Compare full cache, base KVzip eviction, and RestoreKV at identical budgets.
   Measure long-context retrieval, executable code, tool-call schema validity,
   memory, construction cost, and decode throughput. Perplexity alone is not
   enough.
2. Apply ARCHead to a supported Transformers model whose output head remains
   dense. Gate logits, perplexity, task accuracy, save/reload, tied embeddings,
   memory, and end-to-end latency.
3. Reproduce NOVA-KV against BF16 inside its own upstream fork before discussing
   a port. Do not combine its engine with another add-on environment.
4. If VeriCache source is released, prototype an authoritative off-GPU full KV
   plus compressed-draft/verification path. This is the most principled remedy
   for silent functional degradation from aggressive cache compression.
5. Evaluate CoinRAG, OasisKV, and ELDR only when source and the relevant RAG,
   tiered-memory, or distributed-serving infrastructure exist.

## Composition safeguards

- Methods that rewrite the same KV, attention, or speculative-decoding domain
  fail closed without a reviewed joint implementation.
- Lossy paths require task-level and long-generation checks plus a full-cache
  fallback.
- Report TTFT, time per output token, throughput, peak VRAM/RAM, quality, and
  speculative acceptance together.
- Calibration artifacts must match the model, tokenizer, head layout, and
  runtime and should be hash recorded.
- Hugging Face authentication remains optional for public artifacts and useful
  for higher limits. Gated content still requires authorization; the project
  does not bypass access controls or silently use untrusted mirrors.

## New build directions

Three promising designs remain roadmap items rather than claimed features:

- **Verified tiered context:** authoritative full KV in CPU/remote memory,
  compressed or sparse HBM drafting, and verification before output commit.
- **Reusable semantic cache with repair:** fine-grained RAG KV units with
  position metadata and selective boundary recomputation.
- **Metric-aware automatic routing:** choose only among already-qualified full,
  compressed, restored, or speculative paths using memory pressure, prefix
  reuse, exactness, concurrency, and measured acceptance.
- **Offline patch laboratory:** generate candidate kernels in a disposable
  environment, then require deterministic differential and target-device gates
  before promotion. Compiling successfully is not evidence of compatibility.

Thank you to [@jawadala](https://github.com/jawadala) for requesting the
newest-first review and for emphasizing memory, context reuse, speed, quality,
side-effect mitigation, and non-duplicate suggestions.

## Related pages

- [[Optional Optimization Integrations]]
- [[Isolated Add-on Environments]]
- [[Guarded Composition Lab]]
