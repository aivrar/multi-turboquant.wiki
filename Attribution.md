# Attribution

Multi-TurboQuant reimplements algorithms from these repositories. All are MIT or Apache-2.0 licensed. Credit goes to these authors for the mathematical ideas and research:

| Contribution | Author / Repo | License |
|-------------|---------------|---------|
| Walsh-Hadamard Transform KV compression | TheTom / llama-cpp-turboquant | MIT |
| Trellis Coded Quantization variant | spiritbuun / buun-llama-cpp | MIT |
| IsoQuant (quaternion rotation) | scrya-com / rotorquant (ParaMind2025) | MIT |
| PlanarQuant (Givens rotation) | scrya-com / rotorquant (ParaMind2025) | MIT |
| llama.cpp iso/planar CUDA+Metal kernels | johndpope / llama-cpp-turboquant | MIT |
| TriAttention (trigonometric token eviction) | WeianMao / triattention | Apache-2.0 |
| Godzilla llama.cpp profile, KVarN alias surface, DFlash flags | atomicmilkshake / godzilla-llama.cpp | MIT |
| BeeLlama / DFlash lineage | Anbeeld / beellama.cpp | MIT |
| KVarN research and reference implementation | huawei-csl / KVarN | See upstream |
| Context extension research notes: Position Interpolation, YaRN, Resonance RoPE, LongRoPE | ggml-org / llama.cpp, sheryc / resonance_rope, published papers | See upstream |
| Godzilla + KVarN integration request and issue context | jawadala / issue #9 | Community contribution |
| Context extension, Resonance RoPE review, UI scanner, and KVarN/TriAttention compatibility request | jawadala / issue #11 | Community contribution |
| Modular optimization catalog, LMCache/Maru investigation, attention alternatives, and compatibility planning | jawadala / issue #13 | Community contribution |

We reimplemented the Python-native algorithms in Python under a unified API. Godzilla/KVarN support is a command-generation and compatibility integration only; context-extension support is a llama.cpp command-generation and capability-scanning integration only. The optional optimization catalog does not vendor or automatically import the reviewed projects. Credit goes to the upstream authors for the technical work and to @jawadala for identifying the Godzilla/KVarN integration target in issue #9, the context-extension/UI scanner work in issue #11, and the modular optimization investigation in issue #13.

---

*Multi-TurboQuant v0.1.0 -- MIT License*
