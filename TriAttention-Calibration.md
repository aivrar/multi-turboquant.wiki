# TriAttention Calibration

Godzilla's patched llama.cpp runtime expects a binary `.triattention` file.
The official `WeianMao/triattention` project writes a PyTorch `.pt` payload
instead. Multi-TurboQuant now runs the official calibrator, converts that
payload to Godzilla v1, and validates the finished artifact.

The separate `domvox/triattention-ggml` project writes a TRIA v2 binary. It is
not directly interchangeable with either the official `.pt` payload or
Godzilla v1, so the domvox path below is an explicitly experimental adapter.

## Recommended command

```bash
mtq-godzilla-triattention calibrate \
  --calibrator /path/to/triattention/scripts/calibrate.py \
  --model organization/original-model \
  --input calibration.txt \
  --output model.triattention \
  --max-length 32768 \
  --device cuda:1 \
  --attn-implementation sdpa
```

Hugging Face remains the default tokenizer. Add
`--tokenizer-backend gigatoken` to opt into the reviewed Gigatoken 0.10.x
Python API. Before loading the model, Multi-TurboQuant tokenizes the complete
selected calibration text with both backends using the same truncation and
maximum length and requires exact token-ID parity. Any mismatch stops the run.
The same fail-closed wrapper is available for the reviewed official and domvox
Python calibrators. Existing-stat conversion does not tokenize.

Use coherent, non-repetitive plain text. The upstream guide recommends enough
text to approach its 32,768-token default; it does not establish 200,000 tokens
as optimal. Multi-TurboQuant retains 200,000 only as a global input ceiling.
The effective limit is also bounded by the matching model's declared context,
and values above 32,768 require explicit long-calibration acknowledgement. The
upstream script is treated as one sequence rather than silently chunked input.
Before downloading weights, the official path estimates retained Q tensors,
BF16 weights, and transient state and blocks a run when that lower-bound memory
estimate already exceeds the selected GPU's free VRAM. Use `cuda:N` to select a
specific GPU; the dashboard initially chooses the device with the most free
VRAM. One-job concurrency does not reduce a single sequence's peak memory.

The exact Hugging Face checkpoint is required. A GGUF alone does not contain
the pre-RoPE query statistics or a guaranteed source-model mapping. The
official script loads models with `trust_remote_code=True`; review and trust
the model source before running it.

GGUF labels such as `IQ4_NL` describe inference-weight encoding only; both
calibrators still load the source checkpoint through Transformers. Preflight
reads that checkpoint's config without executing remote model code, prefers
nested `rope_parameters.rope_theta` over a conflicting legacy fallback, checks
`max_position_embeddings`, and reports a recorded/runtime Transformers version
difference. The compatibility runner applies the reviewed nested RoPE value
during calibration.

The dashboard accepts an `owner/model` ID or full Hugging Face repository/file
link. **Resolve repository link** maps a GGUF repository to the base Transformers
model declared on its model card. Public repositories work anonymously; the Hub
warning only means lower anonymous rate limits. An optional token is session-only,
excluded from saved/exported settings, and redacted from plans and diagnostics.
Alternate Hub endpoints must be explicit HTTPS values; no mirror or access-control
bypass is selected automatically.

## Experimental local-GGUF route

For standard causal architectures exposing `model.layers[*].self_attn.q_proj`,
the local-GGUF experiment avoids downloading the original source weights:

```bash
mtq-triattention-gguf-stream \
  --gguf /models/Mythos-nano-heretic.i1-IQ4_NL.gguf \
  --input calibration.txt \
  --output model.streaming.pt \
  --godzilla-output model.triattention \
  --max-length 2048 \
  --device cpu \
  --confirm-fp32-dequantization
```

Transformers dequantizes GGUF weights to FP32, so this is a CPU/RAM fallback,
not native packed-IQ4 execution. The query-stat collector retains no full query
traces, while weights, activations, and attention still consume memory. Real
IQ4_NL qualification covers 128, 512, and 2,048 contiguous tokens with all 576
heads and a strictly validated Godzilla v1 artifact.

For an explicitly bounded larger statistics corpus, add
`--independent-chunk-tokens 8192` and use `--max-length` as a total budget up to
200,000. The artifact records independent position-reset sequences and their
count. This reduces per-pass attention memory but is not equivalent to one
uninterrupted long context, does not automatically change RoPE, and still needs
target-model quality evaluation.

## Isolated calibrator environment

The reviewed `triattention` dependency profile pins the official project and
its PyTorch, Transformers, Accelerate, SentencePiece, and Gigatoken 0.10.0
dependencies. To build
the environment from an official checkout:

```bash
mtq-env plan triattention --local-source /opt/addons/triattention --max-jobs 2
mtq-env create triattention --local-source /opt/addons/triattention --max-jobs 2 --yes
mtq-env check triattention

# Clean repair plus a redacted troubleshooting bundle
mtq-env create triattention --recreate --yes
mtq-env diagnose triattention --output triattention-diagnostics.json
```

Local-checkout builds use `MAX_JOBS=2` by default. `--max-jobs N` accepts a
bounded value from 1 through 64 when the host needs different build
parallelism.

When no calibration Python is selected, the dashboard probes at most eight
interpreters in order: the owned TriAttention environment, active virtual/Conda,
current Python, other managed environments, `PATH`, and conventional pyenv
locations. A candidate passes only after isolated imports of Torch,
Transformers, Accelerate, NumPy, Safetensors, Hugging Face Hub, Tokenizers, and
SentencePiece; Gigatoken and FlashAttention are conditional on the selected
options. It does not combine packages from different environments.

If no candidate passes, the dashboard offers **Repair TriAttention
dependencies** after checking the profile's host and tool requirements. After
confirmation it clears an incompatible custom selection without modifying that
environment, re-synchronizes the pinned owned environment with a conservative
two-job limit, validates it, and checks the preparation plan again. Missing
imports are fail-closed and cannot be bypassed by a dependency override. The
exact selected interpreter is checked again immediately before launch.

On Linux and macOS, the managed `.venv/bin/python` path is deliberately not
resolved through its final symlink. Invoking that symlink preserves the virtual
environment prefix; replacing it with the `uv` or system base executable loses
the environment's installed packages. The dashboard can also inspect a bounded
set of current, `PATH`, active virtual/Conda, managed `.mtq`, and conventional
pyenv interpreters for a compatible Gigatoken installation. It never scans an
entire drive.

Debian 12 and 13 are explicitly detected and covered by Linux CI. Clean repair
preserves the old owned `.venv`, creates and validates a replacement, and
restores the previous environment after a failed sync. Diagnostics include
distro, lexical/resolved interpreter paths, Python prefixes, import tracebacks,
Accelerate, Torch/CUDA, uv, Git, `nvidia-smi`, and `nvcc`, with secret-like
values redacted.

## Convert or inspect separately

```bash
mtq-godzilla-triattention convert official_stats.pt model.triattention \
  --model organization/original-model

mtq-godzilla-triattention inspect model.triattention
```

The converter validates model shape, GQA head divisibility, RoPE metadata,
sampled layer/head indices, vector dimensions, finite numeric values, and exact
file length. It writes atomically and reads the result back before success.

## domvox TRIA v2 (experimental)

Inspect a domvox checkout by selecting its local source folder in the dashboard,
or run the adapter directly:

```bash
mtq-godzilla-triattention domvox \
  --calibrator /path/to/triattention-ggml/triattention_calibrate.py \
  --python /path/to/calibration/python \
  --model organization/original-model \
  --input calibration.txt \
  --output model.triattention \
  --max-length 32768 \
  --device cuda \
  --tokenizer-backend gigatoken \
  --accept-lossy
```

The source inspector requires `triattention_calibrate.py`,
`triattention_common.py`, and `TRIA_FORMAT.md`. The adapter validates the TRIA
v2 header, dimensions, RoPE theta, finite vectors, and exact file size before
writing Godzilla v1. Conversion is intentionally lossy: Godzilla v1 has no
fields for domvox layer-budget scales or attention scale, and the report names
those dropped fields. Matching Hugging Face model metadata is required; a GGUF
alone is not enough.
When Gigatoken is selected, exact parity must pass before domvox receives its
supported calibration arguments. The forward pass and the Transformers-backed
Godzilla conversion both run under the exact preflighted Python; the dashboard's
host interpreter is not used as a fallback.

## Failure reports

A failed dashboard calibration displays a redacted diagnostic bundle and writes
an atomic `<output>.<job-id>.diagnostics.json` beside the requested artifact
when that directory is writable. The report includes the exact command and
working directory, return code and log tails, host and selected Python
paths/prefixes, every required-module import and traceback, discovery attempts,
source revisions, relevant file/path state, OS and disk details, CUDA/VRAM,
`uv`, Git, `nvidia-smi`, `nvcc`, and recovery steps. Credential assignments,
bearer and Hugging Face tokens, and authenticated URLs are redacted.

Use `--allow-long-calibration` only after reviewing the memory/runtime impact of
one sequence above 32,768 tokens. The UI shows the same acknowledgement, then
applies the model-context limit and memory preflight beneath the 200,000-token
application ceiling.

The Hardware card displays host RAM and GPU VRAM separately. Its optional
combined number is only capacity inventory: system RAM cannot replace discrete
VRAM for CUDA model loading or attention allocations. Apple unified memory is
not double-counted.

## Why there is no llama-cli mode

This workflow does not use `llama-cli`. The current Godzilla binary does not
expose an implemented native calibration command, so Multi-TurboQuant does not
present a nonfunctional option. The older **Godzilla checkout script** mode is
retained for compatible checkouts that provide `scripts/ensure-triattention.ps1`.

## Dashboard workflow

Add both the Godzilla checkout and official TriAttention checkout (or their
parents) to saved add-on roots. The scanner recognizes the official
`scripts/calibrate.py`, selects its dependency profile, and can automatically
use the validated `.mtq/environments/triattention` interpreter. Select:

- **Generate stats + convert** mode;
- a compatible Python environment, or leave the field empty for bounded discovery;
- the official calibrator;
- a non-empty calibration text file;
- the matching Hugging Face model and GGUF;
- output, token limit, device, and attention implementation.

The UI checks the complete calibration import stack, the Torch CUDA build, and
CUDA access before starting, then repeats that check at job launch. A known
missing import cannot be overridden. `flash_attention_2` is accepted only for
the official CUDA path and requires an importable FlashAttention package.
The planner also identifies when a domvox calibrator was selected in official
mode, or an official calibrator in domvox mode, and names the correct mode.

Choose **Convert existing official .pt** when the official calibrator has
already produced its payload. This skips the expensive model forward pass but
still loads the matching Hugging Face configuration and applies the full
Godzilla v1 validation. The background job requires explicit confirmation.
Existing artifacts are reused only after the same strict validation.

For an initial setup check, **Generate generic starter text** creates a
deterministic offline corpus under `<model-root>/.mtq/calibration/`, refuses to
overwrite unrelated files, and selects it automatically. The schema and
completion markers prevent partial-file reuse; concurrent requests cannot
clobber each other, including on filesystems without hard-link support. Exact
tokenization is model-dependent; representative domain text remains preferable
for final quality qualification.

For domvox, choose the `domvox TriAttention` source profile and then the
experimental calibration mode. The UI fills the calibrator path only after the
checkout markers pass; it never imports or executes an unreviewed source folder.

The separate `chynggi/gigatoken-llama.cpp` project remains an informational
source target. The explicit [[Godzilla Gigatoken Runtime]] workflow ports its
reviewed tokenizer changes into a new exact v0.3.7 or `09214b160` Godzilla tree
and runs differential plus legacy qualification. The Python calibration option
still makes no inference-runtime claim.

## Related

- [[Calibration]]
- [[Godzilla KVarN Integration]]
- [[Local UI Workspace|Web Dashboard]]
- [Calibration workflow request, issue #29](https://github.com/aivrar/multi-turboquant/issues/29)
- [Calibration and dependency follow-up, issue #31](https://github.com/aivrar/multi-turboquant/issues/31)
- [domvox calibrator, 200k-token, source-picker, and UI request, issue #32](https://github.com/aivrar/multi-turboquant/issues/32)
- [Calibration repair, memory reporting, text generation, and Maru follow-up, issue #35](https://github.com/aivrar/multi-turboquant/issues/35)
- [Linux managed-interpreter symlink report, issue #37](https://github.com/aivrar/multi-turboquant/issues/37)
- [Gigatoken calibration and runtime proposal, issue #38](https://github.com/aivrar/multi-turboquant/issues/38)
- [Debian, domvox/Gigatoken, diagnostics, and exact Godzilla profile request, issue #40](https://github.com/aivrar/multi-turboquant/issues/40)
- [Compatible calibration environment and detailed failure-report request, issue #42](https://github.com/aivrar/multi-turboquant/issues/42)
