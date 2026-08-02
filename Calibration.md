# Calibration

### Which methods need calibration

| Method Family | Calibration File | How to Generate |
|--------------|-----------------|-----------------|
| TurboQuant (turbo2/3/4) | `turboquant_kv.json` | Weight-norm analysis of safetensors |
| TCQ (turbo2_tcq/turbo3_tcq) | `turboquant_kv.json` | Same as TurboQuant |
| IsoQuant (iso3/iso4) | **None** | Parameters are baked into the algorithm |
| PlanarQuant (planar3/planar4) | **None** | Parameters are baked into the algorithm |
| TriAttention (Python/vLLM) | `triattention_stats.pt` | Multi-TurboQuant frequency analysis |
| TriAttention (Godzilla) | `.triattention` | Official WeianMao `.pt` calibration plus validated Godzilla v1 conversion, or experimental domvox TRIA v2 adaptation |

### Generating TurboQuant calibration

Requires the model's safetensors weights (not GGUF):

```bash
# CLI
mtq-calibrate /path/to/model-safetensors-dir --recipe turbo3

# Python
from multi_turboquant.calibration import generate_turboquant_metadata

metadata = generate_turboquant_metadata(
    "/path/to/model-safetensors-dir",
    recipe="turbo3",
)
# Saves turboquant_kv.json alongside the model
```

The calibration analyzes each layer's K/V projection weight matrices, computes per-dimension L2 norms, and selects the highest-variance dimensions for the high-precision group. This takes about 30 seconds for a 7B model.

### Auto-calibration

```python
from multi_turboquant import get_preset
from multi_turboquant.calibration import auto_calibrate

config = get_preset("balanced")
results = auto_calibrate(config, "/path/to/model")
# Detects which methods need calibration, generates all needed files
```

### Where calibration files are stored

By convention, calibration files are stored alongside the model:

```
/opt/models/Qwen2.5-7B-Instruct/
  config.json
  model-00001-of-00004.safetensors
  model-00002-of-00004.safetensors
  ...
  turboquant_kv.json           <-- generated calibration
```

For GGUF models, the calibration file goes in the same directory as the GGUF file.

Godzilla's format and Multi-TurboQuant's Python/vLLM stats schema are different.
See [[TriAttention Calibration]] for the official no-`llama-cli` workflow,
conversion command, domvox adapter, validation rules, long-calibration gate,
the optional exact-parity Gigatoken tokenizer backend,
and trust boundary. The domvox adapter is lossy by design and requires explicit
acknowledgement; it is not a drop-in format match.
