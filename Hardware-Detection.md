# Hardware Detection

### Auto-detection

```python
from multi_turboquant.hardware import detect_platform, detect_gpus

# Full platform info
platform = detect_platform()
print(platform.summary())
# Platform: windows x86_64
#   WSL: available
#   GPUs: 2 (36.0 GB total)
#     [0] NVIDIA GeForce RTX 3090 -- 24576 MB (nvidia/cuda)
#     [1] NVIDIA GeForce RTX 3060 -- 12288 MB (nvidia/cuda)
#   Compute: cuda
#   llama.cpp: yes

# Just GPUs
gpus = detect_gpus()
for g in gpus:
    print(f"{g.name}: {g.vram_gb:.0f} GB ({g.vendor}/{g.compute})")
```

### GPU ordering fix

```python
from multi_turboquant.hardware import get_cuda_visible_devices_for_primary, detect_gpus

gpus = detect_gpus()
cuda_order = get_cuda_visible_devices_for_primary(gpus)
if cuda_order:
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_order
    # Ensures the largest GPU is CUDA device 0
```

### Build instructions

```python
from multi_turboquant.hardware import detect_platform, get_build_instructions

platform = detect_platform()
print(get_build_instructions(platform))
# Outputs the correct git clone + cmake commands for your GPU vendor
```