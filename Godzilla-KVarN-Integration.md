# Godzilla KVarN Integration

Multi-TurboQuant exposes KVarN as an explicit Godzilla llama.cpp backend profile. It does not vendor or reimplement Godzilla, BeeLlama, or KVarN runtime code.

## What Changed

Issue #9 requested a special integration with `atomicmilkshake/godzilla-llama.cpp`, especially its KVarN support. The implementation adds:

- `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and `kvarn8` cache methods in `CacheMethod`.
- A `LlamaCppProfile.GODZILLA` profile that must be selected before KVarN cache aliases are emitted.
- Godzilla-only command generation for `--cache-type-k kvarn*` and `--cache-type-v kvarn*`.
- `LlamaCppSpeculativeConfig` for canonical Godzilla `--spec-*` flags, including DFlash and `draft-mtp`.
- Compatibility checks for profile, CUDA, K/V pairing, head dimension, and TriAttention conflicts.
- Web dashboard/API support and three presets: `godzilla_kvarn4`, `godzilla_kvarn2_max`, and `godzilla_kvarn8_quality`.

## Why It Is a Profile

KVarN in Godzilla is a llama.cpp fork-specific target-cache alias surface, not an upstream llama.cpp cache type and not a Python-native Multi-TurboQuant compressor. Keeping it behind `fork_profile="godzilla"` prevents accidental commands that upstream llama.cpp cannot parse.

## Usage

```python
from multi_turboquant import get_preset
from multi_turboquant.integration import (
    LlamaCppProfile,
    LlamaCppSpeculativeConfig,
    get_llamacpp_command,
)

config = get_preset("godzilla_kvarn4")
cmd = get_llamacpp_command(
    config,
    model_path="/opt/models/model.gguf",
    fork_profile=LlamaCppProfile.GODZILLA,
    speculative=LlamaCppSpeculativeConfig(
        spec_type="dflash",
        draft_model="/opt/models/draft-dflash.gguf",
        draft_n_max=16,
        branch_budget=0,
        dflash_cross_ctx=512,
        draft_gpu_layers="all",
    ),
)
```

Generated shape:

```bash
llama-server --model /opt/models/model.gguf \
  --cache-type-k kvarn4 --cache-type-v kvarn4 \
  -fa on -c 4096 -ngl 99 \
  --spec-type dflash \
  --spec-draft-model /opt/models/draft-dflash.gguf \
  --spec-draft-ngl all \
  --spec-draft-n-max 16 \
  --spec-branch-budget 0 \
  --spec-dflash-cross-ctx 512
```

## Validation Rules

- KVarN requires `fork_profile="godzilla"`.
- K and V must both be KVarN methods. Mixed `kvarn4/f16` is rejected.
- KVarN cannot be combined with TriAttention.
- `head_dim` must be 128, 256, 384, or 512.
- Draft cache types cannot use KVarN aliases; Godzilla only accepts KVarN aliases for target cache types.

## Presets

| Preset | Config | Use |
|--------|--------|-----|
| `godzilla_kvarn4` | K=`kvarn4`, V=`kvarn4` | First KVarN trial |
| `godzilla_kvarn2_max` | K=`kvarn2`, V=`kvarn2` | Maximum KVarN compression, validate quality |
| `godzilla_kvarn8_quality` | K=`kvarn8`, V=`kvarn8` | Quality-focused KVarN cache |

## Testing Done

- `python -m compileall multi_turboquant run_ui.py tests`
- `pytest -q tests --ignore=tests/test_gpu.py`
- `pytest -q tests`
- Local UI/API smoke test for KVarN + DFlash command generation

The remaining runtime validation is to run the generated command against a real Godzilla llama.cpp binary with compatible target and DFlash draft GGUF files.

## Credits

- `@jawadala` suggested the Godzilla + KVarN integration in issue #9.
- `atomicmilkshake/godzilla-llama.cpp` provides the Godzilla llama.cpp profile surface, KVarN aliases, DFlash flags, and fork behavior this integration targets.
- `Anbeeld/beellama.cpp` is part of the BeeLlama/DFlash lineage behind the Godzilla fork.
- `huawei-csl/KVarN` provides the KVarN research and reference implementation.
