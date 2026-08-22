# Quick Start

### Compress and decompress KV vectors

```python
from multi_turboquant import CacheConfig, CacheMethod, compress, decompress

# Create a configuration
config = CacheConfig(k_method=CacheMethod.ISO3, v_method=CacheMethod.FP16)

# Compress key vectors
import torch
keys = torch.randn(32, 8, 128)  # [seq_len, num_heads, head_dim]
compressed = compress(keys, config, which="k")

# Decompress
reconstructed = decompress(compressed)
print(f"Shape: {reconstructed.shape}")  # [32, 8, 128]
```

### Use a named preset

```python
from multi_turboquant import get_preset

config = get_preset("balanced")       # turbo3_tcq symmetric, 5x compression
config = get_preset("k_only_iso")     # ISO3 K-only, zero speed cost
config = get_preset("extreme")        # TriAttention + turbo3_tcq, ~80x
config = get_preset("agents_8x16k")   # 8 agents at 16K context
```

### Generate a llama.cpp launch command

```python
from multi_turboquant import get_preset
from multi_turboquant.integration import get_llamacpp_command

config = get_preset("balanced")
cmd = get_llamacpp_command(
    config,
    model_path="/opt/models/Qwen2.5-32B-Q4_K_M.gguf",
    port=8080,
    tensor_split="24,12",  # dual GPU
    parallel_slots=8,      # 8 concurrent agents
)
print(" ".join(cmd))
# llama-server --model /opt/models/... --cache-type-k turbo3_tcq
#   --cache-type-v turbo3_tcq -fa on -c 131072 -ngl auto
#   --tensor-split 24,12 --parallel 8 --host 0.0.0.0 --port 8080
```

### Plan a multi-agent deployment

```python
from multi_turboquant import plan_agents

result = plan_agents(
    gpus=[{"name": "RTX 3090", "vram_gb": 24}, {"name": "RTX 3060", "vram_gb": 12}],
    model_params_b=32,
    model_quant="Q4_K_M",
    desired_agents=8,
    desired_context=16384,
)
result.print_report()
```

GPU layers default to `auto`. Use an exact non-negative count for a deliberate
partial CPU/GPU split or `all` for maximum GPU offload. Legacy `-1` is normalized
to `auto` for the reviewed current parser.
