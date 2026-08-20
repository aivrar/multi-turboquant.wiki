# Context Extension

Context extension is separate from KV-cache compression. Multi-TurboQuant can
generate llama.cpp startup flags for larger context windows and RoPE/YaRN
scaling, while still generating the normal cache-type flags for the selected
compression method.

## llama.cpp flags

Use `LlamaCppContextExtensionConfig` with `get_llamacpp_args()` or
`get_llamacpp_command()`:

```python
from multi_turboquant import get_preset
from multi_turboquant.integration import (
    LlamaCppContextExtensionConfig,
    get_llamacpp_command,
)

config = get_preset("balanced")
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

This emits flags like:

```bash
-c 32768 --rope-scaling yarn --rope-scale 8 --yarn-orig-ctx 4096
```

Supported fields map directly to llama.cpp startup flags:

| Field | llama.cpp flag |
|-------|----------------|
| `rope_scaling` | `--rope-scaling {none,linear,yarn}` |
| `rope_scale` | `--rope-scale` |
| `rope_freq_base` | `--rope-freq-base` |
| `rope_freq_scale` | `--rope-freq-scale` |
| `yarn_orig_ctx` | `--yarn-orig-ctx` |
| `yarn_ext_factor` | `--yarn-ext-factor` |
| `yarn_attn_factor` | `--yarn-attn-factor` |
| `yarn_beta_slow` | `--yarn-beta-slow` |
| `yarn_beta_fast` | `--yarn-beta-fast` |

## Guardrails

- YaRN fields require `rope_scaling="yarn"` or no explicit scaling value. If
  YaRN fields are provided and scaling is omitted, the wrapper selects YaRN.
- `rope_scale` and `rope_freq_scale` are mutually exclusive.
- `rope_scaling="none"` rejects explicit scale/frequency-scale overrides.
- Numeric scale/base/context values must be positive, except
  `yarn_ext_factor`, which may be zero.

These are launch-time `llama-server` flags. Current upstream `/props` does not
provide runtime RoPE/YaRN mutation options, so Multi-TurboQuant does not claim
runtime context extension.

## Web UI scanner

The web UI command generator includes a `llama-server` binary scanner. It runs
`--help` on the selected binary and reports whether that binary advertises:

- RoPE/YaRN context-extension flags
- KVarN cache aliases
- TriAttention flags
- speculative decoding flags
- DFlash flags
- PFlash and KVFlash flags
- DDTree and SpecLA flags
- `/props` support

The scanner also classifies recognized Godzilla, Lucebox, and PFlash/KVFlash
runtime families. It is advisory and does not install or patch llama.cpp.

## Research notes

- Position Interpolation extends context by interpolating position indices
  inside the original training range.
- YaRN improves RoPE extrapolation and is currently the best llama.cpp
  command-generator integration point because llama.cpp exposes YaRN flags.
- Resonance RoPE is useful research, but the public implementation is not a
  drop-in llama.cpp wrapper. Proper support would need backend RoPE changes or
  model conversion/training work.
- The catalog's narrower `resonance_jetlong` record is mutually allowlisted
  only with JetLong's `yarn`/`jetlong_freq` path. It remains a planner-only
  research composition requiring a separately generated artifact plus
  correctness, quality, long-context, performance, memory, and fallback gates;
  it does not claim arbitrary Qwen3 checkpoint compatibility.
- LongRoPE uses non-uniform positional interpolation and progressive
  fine-tuning. It is a model/runtime method, not a simple `llama-server` flag.

## KVarN and TriAttention

KVarN and TriAttention are still intentionally blocked together for Godzilla
llama.cpp. The Godzilla code path rejects that pair until KVarN-aware
TriAttention pruning is implemented (KVX-2). Multi-TurboQuant mirrors that
guardrail in command generation, compatibility checks, and UI warnings.

Godzilla calibration is a separate per-model offline step. Multi-TurboQuant can
run the official WeianMao Python calibrator against the matching Hugging Face
checkpoint, convert its `.pt` payload to Godzilla's binary `.triattention`
format, and validate the finished artifact. A GGUF alone cannot provide the
required pre-RoPE query statistics. The optional domvox adapter is separately
marked experimental and lossy. `mtq-triattention-stats` still emits Python/vLLM
`.pt` data and is not interchangeable with the Godzilla runtime file.

Gigatoken may be used as an opt-in tokenizer accelerator for the reviewed
official or domvox Python calibration step. Exact full-input token-ID parity
with Hugging Face is required before model loading. The native workflow ports
the reviewed tokenizer changes into either exact Godzilla v0.3.7 or
`09214b160` profile and runs differential plus legacy tests. Neither path
relaxes the KVarN/TriAttention guardrail.

The separate [[Godzilla PFlash KVFlash Composition]] workflow targets only
exact Godzilla `09214b160`. PFlash is startup- and request-gated and bypasses
chat, multimodal, embedding, rerank, and parallel-parent routes. KVFlash is
limited to LRU residency of complete idle slots; it does not claim
arbitrary-page restore or prefill skipping. This boundary avoids modifying
KVarN or TriAttention internals, while leaving their existing mutual conflict
unchanged.

## Sources

- llama.cpp server docs: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Position Interpolation: https://arxiv.org/abs/2306.15595
- YaRN: https://arxiv.org/abs/2309.00071
- Resonance RoPE: https://arxiv.org/abs/2403.00071
- Resonance RoPE repository: https://github.com/sheryc/resonance_rope
- LongRoPE: https://arxiv.org/abs/2402.13753
- Godzilla llama.cpp: https://github.com/atomicmilkshake/godzilla-llama.cpp
- KVarN: https://arxiv.org/abs/2606.03458
- TriAttention: https://arxiv.org/abs/2604.04921
- Gigatoken: https://github.com/marcelroed/gigatoken
- Gigatoken llama.cpp fork: https://github.com/chynggi/gigatoken-llama.cpp
