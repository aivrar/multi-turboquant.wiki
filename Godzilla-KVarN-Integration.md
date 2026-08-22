# Godzilla KVarN Integration

Multi-TurboQuant exposes KVarN as an explicit Godzilla llama.cpp backend profile. The repository does not bundle or reimplement Godzilla, BeeLlama, or KVarN runtime trees. The separate [[Godzilla Gigatoken Runtime]] workflow can clone exact upstream revisions into a new combined source destination. The [[Godzilla PFlash KVFlash Composition]] workflow provides a different exact-`09214b160` tree with guarded prompt thinning and bounded complete-idle-slot residency.

## What Changed

Issue #9 requested a special integration with `atomicmilkshake/godzilla-llama.cpp`, especially its KVarN support. The implementation adds:

- `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and `kvarn8` cache methods in `CacheMethod`.
- A `LlamaCppProfile.GODZILLA` profile that must be selected before KVarN cache aliases are emitted.
- Godzilla-only command generation for `--cache-type-k kvarn*` and `--cache-type-v kvarn*`.
- `LlamaCppSpeculativeConfig` for canonical Godzilla `--spec-*` flags, including DFlash and `draft-mtp`.
- Compatibility checks for profile, CUDA, K/V pairing, head dimension, and TriAttention conflicts.
- Web dashboard/API support and three presets: `godzilla_kvarn4`, `godzilla_kvarn2_max`, and `godzilla_kvarn8_quality`.
- Read-only checkout inspection for KVarN/TriAttention features, preparation
  scripts, and existing `llama-server` builds.
- A bounded, confirmed official TriAttention Python calibration, Godzilla v1
  conversion, and strict artifact-validation workflow.
- The older `ensure-triattention.ps1` workflow as an explicit fallback for
  compatible Godzilla checkouts.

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
        draft_gpu_layers="auto",
    ),
)
```

Generated shape:

```bash
llama-server --model /opt/models/model.gguf \
  --cache-type-k kvarn4 --cache-type-v kvarn4 \
  -fa on -c 4096 -ngl auto \
  --spec-type dflash \
  --spec-draft-model /opt/models/draft-dflash.gguf \
  --spec-draft-ngl auto \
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

The reviewed current Godzilla parser accepts `auto`, `all`, or an exact GPU-layer
count for both target and draft models. `auto` is the default and may leave layers
on CPU to fit memory; an exact count deliberately splits placement; `all` requests
maximum GPU offload. Legacy `-1` is normalized to `auto`.

## Source Setup and TriAttention

Add the parent of a `godzilla-llama.cpp` checkout to the dashboard's saved
add-on roots. The dashboard scans automatically at startup and after root
changes, reports its depth and directory count, and recognizes renamed
checkouts by `scripts/godzilla-paths.ps1`. A valid tree can populate the
Godzilla setup and, if found, the Quick Run binary path. Multi-TurboQuant
reports the fork's source markers and features but does not configure or build
an ordinary selected CMake project. Use `mtq-godzilla-gigatoken` only for a
separate exact v0.3.7 or `09214b160` combined runtime described in [[Godzilla Gigatoken Runtime]].

TriAttention is model-specific. The default **Generate stats + convert** plan
requires the official WeianMao `scripts/calibrate.py`, a coherent text file, the exact
Hugging Face source model, a GGUF from the saved model root, and a Python
environment with PyTorch, Transformers, Accelerate, and CUDA access. A recognized
official checkout selects its isolated `triattention` profile; after that
environment passes its import checks, the dashboard uses its Python
automatically. It runs the official calibrator, retains the `.pt` payload,
converts it to Godzilla v1, writes atomically, and reads the result back with
strict metadata, vector, index, and file-size checks.

Hugging Face tokenization is the default. Gigatoken 0.10.x can be selected as
an opt-in CPU tokenizer accelerator for reviewed official and domvox calibration. The wrapper
requires exact token-ID parity for the complete selected text before model
loading and fails closed on a mismatch. The dashboard searches only bounded
current, `PATH`, active virtual/Conda, managed `.mtq`, and conventional pyenv
interpreter locations. On POSIX it preserves the `.venv/bin/python` symlink path
so the virtual-environment prefix is not lost to a resolved base interpreter.

With no explicit Python, the planner checks no more than eight candidates in a
deterministic priority order and reports all missing imports for each attempt.
It never combines `site-packages` from multiple environments, and the exact
selected interpreter is checked again immediately before launch.

**Convert existing official .pt** skips another model forward pass when the
official payload already exists, while retaining model-configuration and output
validation. Calibration import failures are fail-closed and cannot be bypassed
by a manual dependency override.

The experimental **domvox TRIA v2** mode recognizes a local
`domvox/triattention-ggml` checkout and adapts its binary output to Godzilla v1
only after explicit lossy-conversion acknowledgement. The adapter checks model
dimensions, RoPE metadata, finite values, and exact file size; domvox layer
budget scales and attention scale cannot be represented by Godzilla v1 and are
reported as dropped. Lengths above 32,768 need explicit acknowledgement, while
200,000 is only the application's global ceiling rather than an upstream
recommendation. Model context may impose a lower limit. The dashboard validates
the source-model config before weight download, prefers authoritative nested
RoPE metadata, estimates the official one-shot memory floor, and exposes each
GPU as `cuda:N`. It also allows only one calibration job at a time, can preflight
and repair its pinned managed TriAttention environment, automatically rechecks
the plan after repair, and can create schema-marked, no-clobber offline starter
text. These guardrails do not make RAM interchangeable with VRAM or guarantee
that a sequence fitting the estimate will fit at peak usage.
The same exact-parity guard runs before domvox when Gigatoken is selected.
The domvox calibrator's sibling `triattention_common.py` is validated, and both
calibration and conversion execute under the same preflighted Python.

Any failed background job exposes a redacted diagnostic bundle and writes an
atomic JSON copy beside the requested artifact. It covers the process, paths,
interpreters and imports, discovery attempts, source revision, OS, CUDA/VRAM,
toolchain and disk state, log tails, and recovery guidance.

This path does not use `llama-cli`; the current Godzilla binary has no
implemented native calibration command. **Godzilla checkout script** retains
the older `scripts/ensure-triattention.ps1` workflow for compatible trees.
Preparation can download and load the checkpoint and the official script uses
`trust_remote_code=True`, so it runs only after explicit confirmation. Existing
output is reused only after the same strict Godzilla v1 validation.

KVarN is different: it is selected as the target K/V cache type at launch and
does not have a calibration artifact. Multi-TurboQuant cannot universally
calibrate an arbitrary GGUF because the needed pre-RoPE statistics, source
model mapping, and architecture-specific instrumentation are not guaranteed.
See [[TriAttention Calibration]] for commands and detailed setup.

The standalone `chynggi/gigatoken-llama.cpp` checkout remains a separate
informational source target. Multi-TurboQuant does not run a selected checkout
directly; `mtq-godzilla-gigatoken` performs the revision-specific port into a
new, exact Godzilla v0.3.7 or `09214b160` tree and runs differential qualification. See
[[Godzilla Gigatoken Runtime]].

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
- Current upstream Godzilla checkout scan, including missing-calibrator reporting
- Pinned v0.3.7 + Gigatoken CPU server build, 9/9 differential tokenizer tests, and 15/15 legacy tokenizer fixtures
- Exact `09214b160` + Gigatoken Linux CPU build and 9/9 differential tokenizer tests

KVarN/DFlash model-specific serving still requires compatible target and draft
GGUF files. The Gigatoken integration itself has a compiled server and tokenizer
validation record; see [[Godzilla Gigatoken Runtime]].

## Credits

- `@jawadala` suggested the Godzilla + KVarN integration in issue #9.
- `@jawadala` suggested the local source-folder and automatic Godzilla setup
  workflow in issue #25.
- `@jawadala` reported the cancelled-request traceback, scan failure, CUDA
  confusion, and missing Godzilla-bundled calibrator in issue #27.
- `@jawadala` identified the official TriAttention calibrator and requested the
  no-`llama-cli` workflow and CUDA weight-share explanations in issue #29.
- `@jawadala` requested bounded local builds, installed-environment validation,
  and the streamlined existing-stats path in issue #31.
- `@jawadala` requested domvox calibration, a 200k-token ceiling, local
  blocked-source selection, and a less-cluttered UI in issue #32.
- `@jawadala` reported the managed Linux interpreter symlink regression in
  issue #37 and proposed the Gigatoken calibration/runtime investigation in
  issue #38.
- `@jawadala` requested direct Gigatoken tokenization for Godzilla
  runtime/inference in issue #39.
- `@jawadala` requested Debian hardening, domvox/Gigatoken support, detailed
  diagnostics, reviewed weight-share source handling, and the exact
  `09214b160` Godzilla profile in issue #40.
- `atomicmilkshake/godzilla-llama.cpp` provides the Godzilla llama.cpp profile surface, KVarN aliases, DFlash flags, and fork behavior this integration targets.
- `Anbeeld/beellama.cpp` is part of the BeeLlama/DFlash lineage behind the Godzilla fork.
- `huawei-csl/KVarN` provides the KVarN research and reference implementation.
