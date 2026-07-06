# Platform Guide

### NVIDIA (CUDA)

Full support for Python-native methods, with Godzilla KVarN aliases available when using the Godzilla llama.cpp profile. If using llama.cpp for inference:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release -j$(nproc)
```

### AMD (ROCm)

IsoQuant and PlanarQuant only (TurboQuant requires CUDA flash attention kernels).

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_HIP=ON
cmake --build build --config Release -j$(nproc)
```

The planner and compatibility checker automatically filter to available methods:

```python
from multi_turboquant.compatibility import get_recommended_config

config = get_recommended_config(platform)
# Returns iso3 K-only for AMD (best available without CUDA)
```

### Apple Silicon (Metal)

IsoQuant and PlanarQuant only. PlanarQuant has Metal kernels in johndpope's llama.cpp fork.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j$(sysctl -n hw.ncpu)
```

### Compatibility check

```python
from multi_turboquant.compatibility import check_config
from multi_turboquant.hardware import detect_platform

platform = detect_platform()
issues = check_config(config, platform)
for issue in issues:
    print(f"[{issue.severity}] {issue.method}: {issue.message}")
    print(f"  Suggestion: {issue.suggestion}")
```
