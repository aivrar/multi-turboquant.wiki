# Attribution

Multi-TurboQuant reimplements selected algorithms and integrates reviewed
external workflows from these repositories. Upstream licensing varies; a
missing or restricted grant remains an explicit catalog block. Credit goes to
these authors for the mathematical ideas and research:

| Contribution | Author / Repo | License |
|-------------|---------------|---------|
| Walsh-Hadamard Transform KV compression | TheTom / llama-cpp-turboquant | MIT |
| Trellis Coded Quantization variant | spiritbuun / buun-llama-cpp | MIT |
| IsoQuant (quaternion rotation) | scrya-com / rotorquant (ParaMind2025) | MIT |
| PlanarQuant (Givens rotation) | scrya-com / rotorquant (ParaMind2025) | MIT |
| llama.cpp iso/planar CUDA+Metal kernels | johndpope / llama-cpp-turboquant | MIT |
| TriAttention (trigonometric token eviction) | WeianMao / triattention | Apache-2.0 |
| domvox TRIA v2 format and calibrator | domvox / triattention-ggml | See upstream |
| Godzilla llama.cpp profile, KVarN alias surface, DFlash flags | atomicmilkshake / godzilla-llama.cpp | MIT |
| BeeLlama / DFlash lineage | Anbeeld / beellama.cpp | MIT |
| KVarN research and reference implementation | huawei-csl / KVarN | See upstream |
| Context extension research notes: Position Interpolation, YaRN, Resonance RoPE, LongRoPE | ggml-org / llama.cpp, sheryc / resonance_rope, published papers | See upstream |
| Gigatoken Python tokenizer accelerator | marcelroed / gigatoken | MIT |
| Gigatoken llama.cpp runtime bridge lineage | chynggi / gigatoken-llama.cpp | MIT |
| Godzilla + KVarN integration request and issue context | jawadala / issue #9 | Community contribution |
| Context extension, Resonance RoPE review, UI scanner, and KVarN/TriAttention compatibility request | jawadala / issue #11 | Community contribution |
| Modular optimization catalog, LMCache/Maru investigation, attention alternatives, and compatibility planning | jawadala / issue #13 | Community contribution |
| Isolated dependency environments for FastDMS, FlashAttention, and other optional add-ons | jawadala / issue #15 | Community contribution |
| Explicit local source builds for projects that depend on FlashAttention | jawadala / issue #17 | Community contribution |
| Local UI workspace, persistent defaults, model/add-on discovery, and recent option exposure | jawadala / issue #19 | Community contribution |
| Side-by-side CUDA toolkit selection and clearer dependency/Godzilla calibration boundaries | jawadala / issue #23 | Community contribution |
| Local checkout dependency builds and Godzilla source/setup recognition | jawadala / issue #25 | Community contribution |
| Cancelled-request report and local-source/Godzilla workflow validation | jawadala / issue #27 | Community contribution |
| Official TriAttention calibration discovery, no-llama-cli workflow, and CUDA weight-share documentation | jawadala / issue #29 | Community contribution |
| domvox TRIA v2 calibration, 200k-token ceiling, local blocked-source inspection, and UI progressive disclosure | jawadala / issue #32 | Community contribution |
| TriAttention environment repair, memory reporting, offline starter text, and current Maru source recognition | jawadala / issue #35 | Community contribution |
| Linux managed-interpreter symlink regression report | jawadala / issue #37 | Community contribution |
| Gigatoken calibration, environment discovery, and llama.cpp integration proposal | jawadala / issue #38 | Community contribution |
| Direct Gigatoken tokenization for Godzilla runtime/inference | jawadala / issue #39 | Community contribution |
| Debian 12/13 hardening, exact Godzilla `09214b160` profile, domvox/Gigatoken support, diagnostics, and reviewed CUDA weight-share source workflow | jawadala / issue #40 | Community contribution |
| Compatible TriAttention interpreter discovery, fail-closed dependency checks, exact-environment domvox conversion, and detailed calibration failure reports | jawadala / issue #42 | Community contribution |
| JetSpec, Lucebox, Proxima, Jet-Long, ChunkLlama, RaBitQCache, ScoPE, DuoAttention, IceCache, PFlash/KVFlash, and Resonance-JetLong review; pinned profiles, source contracts, scanner coverage, and fail-closed composition | jawadala / issue #43 | Community contribution |
| Exact-commit Godzilla PFlash/KVFlash composition workflow and safe pairing boundaries | jawadala / issue #44 | Community contribution |
| Mythos-nano-heretic `IQ4_NL` TriAttention report plus model-link, offload, and bounded large-corpus feedback, prompting model safeguards, the local-GGUF backend, Hub resolver, current GPU-layer semantics, and independent-sequence statistics | jawadala / community testing report (August 2026) | Community contribution |
| Full guarded add-on composition, workload routing, simulation, LuceBox review, UI coverage, and SM86/SM89 Godzilla qualification | jawadala / issue #46 | Community contribution |

We reimplemented the Python-native algorithms in Python under a unified API.
Godzilla/KVarN support includes command generation, source inspection, bounded
preparation workflows, and the opt-in pinned Gigatoken runtime integration;
context-extension support is a llama.cpp command-generation and
capability-scanning integration only. The optional optimization catalog does not
vendor or automatically import the reviewed projects.

Thanks to [@jawadala](https://github.com/jawadala) for the sustained issue
reports and feature suggestions covering the Godzilla/KVarN integration in
issue #9, context-extension and UI scanner work in issue #11, the modular
optimization investigation in issue #13, and isolated dependency handling in
[issue #15](https://github.com/aivrar/multi-turboquant/issues/15), followed by
the FlashAttention source-build option in
[issue #17](https://github.com/aivrar/multi-turboquant/issues/17), and the
consolidated quick-run and setup workspace in
[issue #19](https://github.com/aivrar/multi-turboquant/issues/19), and the CUDA
toolkit/profile report in
[issue #23](https://github.com/aivrar/multi-turboquant/issues/23), and the local
source and Godzilla setup workflow in
[issue #25](https://github.com/aivrar/multi-turboquant/issues/25), followed by
the runtime and setup validation report in
[issue #27](https://github.com/aivrar/multi-turboquant/issues/27). These reports
and the official calibration and weight-sharing clarification in
[issue #29](https://github.com/aivrar/multi-turboquant/issues/29) provided
practical direction when defining the integrations, operator workflow,
diagnostics, and safety boundaries.

The follow-up Gigatoken requests in issues #38 through #40 led first to the
fail-closed calibration tokenizer, then to exact Godzilla native runtime
profiles, domvox parity support, Debian diagnostics/repair, and the reviewed
weight-share source workflow. Thank you to `@jawadala` for identifying the
practical runtime targets and continuing to test the integration boundary.

Thank you to [@jawadala](https://github.com/jawadala) for the sustained issue
reports and concrete suggestions that led to the experimental domvox adapter,
read-only blocked-source inspector, long-calibration guardrails, and the more
focused UI workflow. The follow-up in issue #35 identified the incomplete
dependency and stale Maru marker directly and informed the repair and resource
reporting improvements.
The reports in issues #37 and #38 identified the POSIX virtual-environment
symlink regression and prompted the bounded, parity-checked Gigatoken
calibration integration and explicit separation from the experimental llama.cpp
fork.

Issue #43 broadened the optimization catalog while keeping unsupported
combinations fail-closed. Thank you to
[@jawadala](https://github.com/jawadala) for identifying these projects and
for continuing to provide concrete runtime and integration feedback.

Issue #46 prompted the complete pairwise matrix, guarded execution profiles,
deterministic routing and simulation layer, deeper LuceBox boundary review,
Composition Lab, and explicit SM86/SM89 Godzilla qualification. Thank you to
[@jawadala](https://github.com/jawadala) for the detailed follow-up and for
continuing to test the repository's practical integration paths.

Jawadala's subsequent Mythos-nano-heretic `IQ4_NL` calibration report exposed
the need to distinguish GGUF inference encoding from the BF16 calibration load.
It directly prompted model-context enforcement, authoritative nested-RoPE
handling, a one-shot memory preflight, explicit multi-GPU selection, the
local-GGUF experiment, simpler Hub model resolution, and bounded independent-
sequence statistics for larger corpora.

Jawadala's newest-first inference research request prompted the RestoreKV and
ARCHead source profiles, guarded NOVA-KV and DSpark records, and the broader
memory, context-sharing, throughput, and quality-mitigation roadmap. Thank you
for continuing to supply concrete directions while asking that already-covered
ideas not be recycled.

---

*Multi-TurboQuant v0.1.0 -- MIT License*
