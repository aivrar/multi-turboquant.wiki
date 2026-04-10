# Platform Guide

### NVIDIA (CUDA)

Full support. All 10 compression methods available. Build llama.cpp with:

```bash
bash scripts/build_llamacpp.sh
# Auto-detects CUDA, builds with flash attention and all quant types
```

### AMD (ROCm)

IsoQuant and PlanarQuant only (TurboQuant requires CUDA flash attention kernels).

```bash
bash scripts/build_llamacpp.sh
# Auto-detects ROCm, builds with -DGGML_HIP=ON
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
bash scripts/build_llamacpp.sh
# Auto-detects Metal, builds with -DGGML_METAL=ON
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