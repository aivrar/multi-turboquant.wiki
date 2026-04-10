# Multi-GPU Setup

### How tensor splitting works

llama.cpp's `--tensor-split` distributes model layers across GPUs proportionally by VRAM. Each GPU holds the weights and KV cache for its assigned layers.

```
RTX 3090 (24 GB) + RTX 3060 (12 GB) = 36 GB total
  3090 gets 67% of layers (24/36)
  3060 gets 33% of layers (12/36)
  KV cache splits the same way
```

### Generating tensor-split flags

```python
from multi_turboquant import plan_agents

result = plan_agents(
    gpus=[{"name": "RTX 3090", "vram_gb": 24}, {"name": "RTX 3060", "vram_gb": 12}],
    model_params_b=32,
    model_quant="Q4_K_M",
    desired_agents=8,
    desired_context=16384,
)

print(result.tensor_split)  # "24,12"
# Use in: llama-server ... --tensor-split 24,12
```

### GPU ordering

nvidia-smi and CUDA sometimes enumerate GPUs in different orders. The hardware module detects this:

```python
from multi_turboquant.hardware import detect_platform

plat = detect_platform()
if plat.cuda_device_order_warning:
    print(plat.cuda_device_order_warning)
    # "GPU ordering mismatch: set CUDA_VISIBLE_DEVICES=1,0 to force largest GPU as primary"
```

### Any number of GPUs

The planner handles 1, 2, 3, or more GPUs:

```python
plan_agents(
    gpus=[
        {"name": "A100 #0", "vram_gb": 80},
        {"name": "A100 #1", "vram_gb": 80},
        {"name": "A100 #2", "vram_gb": 80},
        {"name": "A100 #3", "vram_gb": 80},
    ],
    model_params_b=70,
    desired_agents=32,
    desired_context=16384,
)
```