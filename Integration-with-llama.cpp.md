# Integration with llama.cpp

### Generating flags

```python
from multi_turboquant import CacheConfig, CacheMethod
from multi_turboquant.integration import get_llamacpp_args, get_llamacpp_command

config = CacheConfig(k_method=CacheMethod.TURBO4, v_method=CacheMethod.TURBO4)

# Just the cache-related flags
args = get_llamacpp_args(config)
# ['--cache-type-k', 'turbo4', '--cache-type-v', 'turbo4', '-fa', 'on']

# Full launch command
cmd = get_llamacpp_command(
    config,
    model_path="/opt/models/model.gguf",
    port=8080,
    context_size=8192,
    tensor_split="24,12",
    parallel_slots=4,
)
```

### Supported cache types per llama.cpp fork

The available cache types depend on which llama.cpp fork you built:

| Fork | Cache Types |
|------|------------|
| atomicmilkshake/godzilla-llama.cpp | turbo/TCQ, KVarN aliases, DFlash, draft-mtp, patched TriAttention flags |
| spiritbuun/buun-llama-cpp | turbo2, turbo3, turbo4, turbo2_tcq, turbo3_tcq |
| johndpope/llama-cpp-turboquant | turbo2, turbo3, turbo4, iso3, iso4, planar3, planar4 |
| ggml-org/llama.cpp (upstream) | f16, q8_0, q4_0, q5_0 (no TurboQuant) |

### Godzilla profile

Use `fork_profile="godzilla"` for `atomicmilkshake/godzilla-llama.cpp`. KVarN cache aliases are available only for target K/V cache types, and DFlash / `draft-mtp` speculative flags are generated through `LlamaCppSpeculativeConfig`.

See [[Godzilla KVarN Integration]] for the full usage example, validation rules, and credits.

For direct native Gigatoken tokenization during Godzilla inference, see
[[Godzilla Gigatoken Runtime]]. The confirmed workflow creates a new pinned
v0.3.7 source tree, builds `LLAMA_GIGATOKEN=ON`, and runs differential plus
legacy tokenizer suites; it does not patch an arbitrary checkout.

For the separate guarded PFlash/KVFlash overlay on exact Godzilla `09214b160`,
see [[Godzilla PFlash KVFlash Composition]]. That workflow keeps PFlash
startup- and request-gated and limits KVFlash to complete idle-slot residency.

Patched Godzilla TriAttention needs a model-specific `.triattention` artifact.
See [[TriAttention Calibration]] for the official Python calibration and
conversion commands. The current binary does not expose a native `llama-cli`
calibration command.

For Linux/CUDA multi-process model-weight sharing, see [[CUDA Weight Sharing]].
Multi-TurboQuant constructs the external helper's environment prefix; it does
not vendor the preload library or share KV caches.

### Context extension

Use `LlamaCppContextExtensionConfig` to generate llama.cpp startup flags for
RoPE and YaRN context scaling:

```python
from multi_turboquant.integration import (
    LlamaCppContextExtensionConfig,
    get_llamacpp_command,
)

cmd = get_llamacpp_command(
    config,
    model_path="/opt/models/model.gguf",
    context_size=32768,
    context_extension=LlamaCppContextExtensionConfig(
        rope_scaling="yarn",
        rope_scale=8,
        yarn_orig_ctx=4096,
    ),
)
```

These are launch-time flags, not runtime `/props` changes. See
[[Context Extension]] for the scanner behavior, validation rules, and
Resonance RoPE / LongRoPE research notes.

### Build flags

```python
from multi_turboquant.integration.llamacpp_args import get_cmake_flags

flags = get_cmake_flags(config)
# ['-DGGML_CUDA=ON', '-DGGML_CUDA_FA=ON', '-DGGML_CUDA_FA_ALL_QUANTS=ON',
#  '-DCMAKE_CUDA_ARCHITECTURES=native']
```
