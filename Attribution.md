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

We reimplemented these algorithms in Python under a unified API. We did not fork or copy code from these repositories. This project is an original work that stands on the mathematical foundations they established.

---

*Multi-TurboQuant v0.1.0 -- MIT License*