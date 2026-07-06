# Presets

Named configurations for common use cases:

### K-only presets (zero speed cost)

| Preset | Config | Use Case |
|--------|--------|----------|
| `k_only_iso` | K=iso3, V=f16 | Free 5x K compression, no calibration |
| `k_only_planar` | K=planar3, V=f16 | Simplest transform, Metal support |

### Symmetric presets (full K+V compression)

| Preset | Config | Use Case |
|--------|--------|----------|
| `balanced` | turbo3_tcq symmetric | Best quality at 5x compression |
| `speed` | turbo3 symmetric | Fastest symmetric on Ampere |
| `quality` | turbo4 symmetric | Near-lossless 3.8x |
| `max_compression` | turbo2_tcq symmetric | Maximum 7x savings |

### Combined presets (TriAttention + quantization)

| Preset | Config | Use Case |
|--------|--------|----------|
| `extreme` | turbo3_tcq + TriAttention (2K budget) | ~80x total, throughput-critical |
| `long_context` | iso3 K-only + TriAttention (4K budget) | Quality-preserving long context |

### Godzilla KVarN presets

| Preset | Config | Use Case |
|--------|--------|----------|
| `godzilla_kvarn4` | kvarn4 symmetric | First KVarN trial for Godzilla llama.cpp |
| `godzilla_kvarn2_max` | kvarn2 symmetric | Aggressive KVarN compression, validate quality |
| `godzilla_kvarn8_quality` | kvarn8 symmetric | Quality-focused KVarN cache |

### Agent presets (multi-slot)

| Preset | Config | Use Case |
|--------|--------|----------|
| `agents_8x16k` | turbo4 symmetric | 8 agents at 16K on 32B+dual GPU |
| `agents_4x8k_70b` | turbo4 symmetric | 4 agents at 8K on 70B+dual GPU |
| `agents_8x8k_70b` | turbo2_tcq symmetric | 8 agents at 8K on 70B+dual GPU |
| `agents_16x4k` | turbo2_tcq symmetric | 16 agents, maximum parallelism |

### Calibration-free presets

| Preset | Config | Use Case |
|--------|--------|----------|
| `no_calibration_symmetric` | iso3 symmetric | No setup required |
| `no_calibration_quality` | iso4 symmetric | Higher quality, no setup |

### Auto-recommendation

```python
from multi_turboquant import recommend_preset

# Recommends based on hardware constraints
preset = recommend_preset(
    vram_gb=24,
    model_size_b=32,
    context_length=16384,
    has_calibration=True,
    priority="balanced",   # or "speed" or "quality"
)
```
