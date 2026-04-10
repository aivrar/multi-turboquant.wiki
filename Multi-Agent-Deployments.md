# Multi-Agent Deployments

### The concept

Multiple agents (or users) sharing a single model server, each with their own KV cache and context window. llama.cpp's `--parallel N` flag enables this.

### Planning

```python
from multi_turboquant import plan_agents

# "Can I run 8 agents on a 32B model with 16K context each?"
result = plan_agents(
    gpus=[{"name": "RTX 3090", "vram_gb": 24}, {"name": "RTX 3060", "vram_gb": 12}],
    model_params_b=32,
    model_quant="Q4_K_M",
    desired_agents=8,
    desired_context=16384,
)

if result.feasible:
    print(f"Yes! Using {result.preset_name}")
    print(f"KV per agent: {result.kv_per_agent_mb:.0f} MB")
    print(f"Headroom: {result.vram_headroom_mb:.0f} MB")
```

### What's achievable on consumer hardware

Real capacity plans for RTX 3090 (24 GB) + RTX 3060 (12 GB):

| Model | Agents | Context | Preset | KV Total |
|-------|--------|---------|--------|----------|
| 32B Q4 | 8 | 16K | turbo4 | 8.5 GB |
| 32B Q4 | 16 | 4K | turbo2_tcq | 2.8 GB |
| 70B Q3 | 4 | 8K | turbo4 | 2.7 GB |
| 70B Q3 | 8 | 8K | turbo2_tcq | 2.9 GB |