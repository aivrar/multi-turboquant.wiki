# Capacity Planner

The planner calculates exactly what fits on your hardware for a given model and agent configuration.

### Basic usage

```python
from multi_turboquant import plan_agents

result = plan_agents(
    gpus=[{"name": "RTX 3090", "vram_gb": 24}],
    model_params_b=32,
    model_quant="Q4_K_M",
    desired_agents=4,
    desired_context=8192,
)
result.print_report()
```

### Multi-GPU

```python
result = plan_agents(
    gpus=[
        {"name": "RTX 3090", "vram_gb": 24},
        {"name": "RTX 3060", "vram_gb": 12},
    ],
    model_params_b=70,
    model_quant="Q3_K_M",
    desired_agents=4,
    desired_context=8192,
)
# Automatically calculates tensor-split ratio and per-GPU VRAM allocation
```

### Platform-aware planning

```python
result = plan_agents(
    gpus=[{"name": "RX 7900 XTX", "vram_gb": 24}],
    model_params_b=32,
    model_quant="Q4_K_M",
    desired_agents=8,
    desired_context=8192,
    compute="rocm",  # AMD GPU -- only iso/planar methods available
)
```

### Scenario comparison

```python
from multi_turboquant import plan_scenarios

results = plan_scenarios(
    gpus=[{"name": "RTX 3090", "vram_gb": 24}],
    model_params_b=32,
    model_quant="Q4_K_M",
)
# Returns plans for 1, 2, 4, 8, 16 agents at various context lengths
```

### CLI planner

```bash
python scripts/plan_and_launch.py \
    --model 32 --agents 8 --context 16384 \
    --gpus 24 12 \
    --model-path /opt/models/model.gguf

# Shows capacity report and prints the exact launch command
```

### Understanding the output

The planner reports:

- **Preset**: The least aggressive compression that fits your requirements
- **KV/agent**: Estimated KV cache memory per concurrent agent
- **Total KV**: Total KV cache across all agents
- **Headroom**: Free VRAM after model weights + KV cache
- **Tensor split**: How to distribute layers across GPUs
- **Launch command**: The exact llama-server command with all flags

Note: All VRAM estimates are approximate. Actual usage depends on model architecture, batch size, and runtime buffers. The planner adds a 0.5 GB overhead buffer for runtime allocations.