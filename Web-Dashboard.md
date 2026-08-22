# Local UI Workspace

`run_ui.py` is a persistent localhost workspace for Multi-TurboQuant. Its
embedded frontend uses the Python standard-library HTTP server, so there is no
npm install or frontend build step.

## Start the UI

```bash
python run_ui.py
```

It opens `http://localhost:9092` automatically and binds the server to
`127.0.0.1`. Useful alternatives are:

```bash
python run_ui.py --port 8080
python run_ui.py --no-browser
python run_ui.py --settings-file ./private/ui-settings.json
python run_ui.py --read-only
```

`--read-only` retains planning, benchmarking, command generation, and discovery
while disabling settings writes, dependency creation, Godzilla preparation,
and model process controls.

## Quick Run

Quick Run groups together the controls changed during normal experimentation:

- detected hardware, compression methods, presets, capacity planning, and
  synthetic benchmarks;
- llama.cpp binary capability scanning;
- K/V cache quantization and Godzilla KVarN/DFlash options;
- CUDA weight-sharing and RoPE/YaRN context-extension options;
- model selection, command preview, and managed `llama-server` start/stop/logs.

Less-frequently changed context-extension, speculative-decoding, TriAttention,
and weight-sharing controls are grouped in collapsed advanced sections. Setup
sections use the same progressive disclosure so the common path stays compact.

Patched Godzilla TriAttention expects a model-specific binary
`.triattention` file. The default **Generate stats + convert** mode runs the
official WeianMao `scripts/calibrate.py`, retains its `.pt` output, converts it to
Godzilla v1, and reads the final artifact back before reporting success. A GGUF
alone does not contain the required pre-RoPE query statistics.

The plan requires a recognized Godzilla checkout, a GGUF inside the saved model
root, the official calibrator, a non-empty text file, the exact Hugging Face
model, and a compatible calibration Python. If the Python field is empty, the
planner probes at most eight bounded managed, active, current, `PATH`, and pyenv
candidates and displays every attempted environment and import failure. It does
not mix packages between environments. It does not use `llama-cli`; the
current Godzilla binary has no implemented native calibration command. The
older checkout-owned script mode remains available for compatible trees. The
official script can download model data and uses `trust_remote_code=True`, so
the job requires confirmation. Existing stats are reused only after strict v1
validation. See [[TriAttention Calibration]]. KVarN needs no calibration.

The matching-model control accepts repository IDs and full Hugging Face links.
Its resolver reads a GGUF model card's declared base model. Public repositories
remain anonymous; an optional token is held only for the current page/job,
excluded from settings exports, and redacted from plans and failure reports.
Alternate endpoints are explicit HTTPS settings, never automatic mirrors.

The **domvox TRIA v2 (experimental)** mode recognizes a local
`domvox/triattention-ggml` checkout and its `triattention_calibrate.py` script.
It validates dimensions, RoPE metadata, finite values, and exact file length,
then adapts the result to Godzilla v1 only after the explicit lossy-conversion
acknowledgement. Layer-budget scales and attention scale are not represented by
Godzilla v1 and are reported as dropped. Calibration above 32,768 tokens needs
the long-calibration acknowledgement and is treated as one high-memory
sequence; 200,000 is a global input ceiling, not a recommendation. The model's
declared context may impose a lower limit. Before downloading weights, the plan
checks source-model context and nested RoPE metadata and estimates the official
one-shot memory floor. The device picker exposes each GPU as `cuda:N` and
initially selects the one with the most free VRAM. The dashboard runs at most
one calibration job at a time without claiming that preflight guarantees peak
memory fit.

If the managed TriAttention Python is missing `accelerate` or another declared
dependency, the plan exposes a confirmed repair action only after its host/tool
preflight succeeds. Repair uses the pinned managed profile, ignores unrelated
manual overrides, clears an incompatible selection without modifying it,
validates the result, and automatically checks the plan again. Missing imports
cannot be overridden, and the exact interpreter is checked again immediately
before launch. The same panel can generate deterministic, schema-marked offline starter
text beneath the saved model root without clobbering concurrent or unrelated
files; representative domain text is still recommended for final qualification.

Hugging Face remains the default tokenizer. The opt-in **Gigatoken (parity
required)** choice supports the reviewed official and domvox Python modes and accepts the reviewed
0.10.x API. Before model loading it requires exact token-ID parity for the
complete selected text. The adjacent scanner checks a bounded set of current,
`PATH`, active virtual/Conda, managed `.mtq`, and conventional pyenv Python
locations. On POSIX, managed `.venv/bin/python` paths retain their symlink path
so the virtual-environment prefix is not replaced by `uv`'s base interpreter.
The planner explicitly diagnoses official/domvox script-mode mismatches.
domvox also requires `triattention_common.py`, and its calibration and
conversion both run under the selected interpreter.

If a calibration fails, the job card displays a detailed redacted bundle and
writes `<output>.<job-id>.diagnostics.json` beside the requested artifact. The
bundle includes commands, paths, interpreter prefixes and import tracebacks,
discovery attempts, source revision, OS/CUDA/VRAM/tool and disk state, log tails,
and recovery steps.

Managed Linux plans report Debian 12 and 13. Clean repair preserves the old
owned `.venv`, restores it after a failed sync, and keeps the incomplete
replacement for inspection. `mtq-env diagnose PROFILE` writes a redacted
distro, interpreter/prefix, import, Accelerate, Torch/CUDA, and toolchain report.

CUDA weight-share fields now include inline explanations for `LD_PRELOAD`,
allocation size/tolerance, IPC naming, worker wait time, suppression, and
tracing. See [[CUDA Weight Sharing]] for the safe discovery and launch sequence.
The source picker recognizes only the reviewed upstream origin and exact commit;
the dedicated CLI plans, builds, and validates the ELF helper outside the UI.

The model library recognizes `.gguf`, `.safetensors`, `.bin`, `.pt`, and `.pth`
files, plus Transformers directories with `config.json` and weights. It does
not load model data during discovery. Managed launching is intentionally
limited to an existing `.gguf` file inside the saved model root. It launches
the generated argument array without a shell and owns at most one
`llama-server` process.

## Setup & Add-ons

The setup view stores and scans:

- the default model folder;
- the isolated environment root;
- an optional side-by-side CUDA toolkit root or `nvcc` path for native builds;
- configured add-on/source roots;
- an optional FlashAttention source checkout.

Scans run at startup and shortly after the root list changes. They stay inside
configured roots, have depth and result limits, report the resolved roots and
directory count, do not follow directory symlinks, and never import or execute
discovered code. The UI recognizes ARCHead, FlashAttention, FastDMS, JetSpec,
Jet-Long, KVPress/RestoreKV, LMCache, MInference, Proxima, SageAttention,
official TriAttention, and
Godzilla/llama.cpp source folders. Renamed
Godzilla checkouts are recognized by `scripts/godzilla-paths.ps1`. Python
add-ons expose a local-source action only when the checkout matches the
reviewed profile markers. Godzilla inspection reports KVarN/TriAttention
features, preparation/resolver scripts, bundled-calibrator status, and known
`llama-server` build locations without executing the source. Official
TriAttention inspection validates and can select `scripts/calibrate.py`.

The source picker also offers read-only inspection for guided and blocked
profiles including Maru, Speculative Prefill, RocketKV, Lexico, AdaDecode,
Resonance YaRN, Lucebox, ChunkLlama, RaBitQCache, ScoPE, DuoAttention,
IceCache, and the PFlash/KVFlash llama.cpp fork, plus domvox and the reviewed
CUDA weight-share source. Blocked profiles remain
informational and do not receive a Create action simply because a local folder
was selected. Their inspection reports repository-specific host, license,
runtime, and artifact requirements. Current Maru source is recognized through
its Python project metadata and `maru_resource_manager`, `maru_server`, or
`maru`; a root `CMakeLists.txt` is no longer required. Maru remains guided-only
because upstream setup needs Linux host services and CXL DAX access or its
documented emulation.

The source picker also identifies `chynggi/gigatoken-llama.cpp` as a separate
experimental source fork. It does not compile that selected folder. The
explicit native workflow instead creates a new exact v0.3.7 or `09214b160`
Godzilla target and runs differential plus legacy tokenization validation.

Dependency profile status comes from the same reviewed profiles used by
`mtq-env`. Creation runs in a background job and requires the explicit
downloads/builds confirmation. A local source build is available only when the
selected profile declares a reviewed source-build path. Blocked profiles are
shown as informational entries without an automatic Create action.
A local checkout changes package origin only; it does not change the profile's
PyTorch/CUDA ABI, and the UI displays that constraint with any toolkit error.

Godzilla TriAttention preparation is a separate confirmed background job. The
checkout must be inside a saved add-on root, the model must be inside the saved
model root, and custom outputs are limited to the checkout or model folder.
Multi-TurboQuant does not automatically configure or compile Godzilla's CMake
project.

## Composition Lab

Composition Lab provides read-only profile planning, deterministic workload
routing with explicit baseline fallback, and analytical KV byte-capacity
simulation. It also renders the exact canonical Godzilla build plan for the
reviewed SM86/SM89 targets. These controls do not install add-ons, modify a
source tree, compile a binary, or launch a runtime. See
[[Guarded Composition Lab]].

The Hardware card reports host RAM and GPU VRAM independently and can show an
optional combined capacity inventory. RAM does not substitute for discrete
VRAM, and Apple unified memory is not double-counted.

## Remembered settings

The default settings document is:

```text
~/.multi-turboquant/ui-settings.json
```

It remembers workspace paths, normal form values, and the active view. Writes
use atomic replacement. Because the default file is outside the Git checkout,
normal pulls do not remove these settings. The setup view can export or import
the versioned JSON document and can reset UI defaults without deleting models,
source checkouts, or environments.

## Local security boundary

This is a local operator tool, not a remotely exposed service. It binds only to
`127.0.0.1`, rejects wildcard cross-origin access, caps request bodies, and
sends a restrictive content security policy. Do not place it behind a public
proxy without adding authentication and a production HTTP boundary.

## Related pages

- [[Installation]]
- [[Context Extension]]
- [[Godzilla KVarN Integration]]
- [[TriAttention Calibration]]
- [[CUDA Weight Sharing]]
- [[Isolated Add-on Environments]]
- [UI changes request, issue #19](https://github.com/aivrar/multi-turboquant/issues/19)
- [CUDA toolkit and profile-boundary report, issue #23](https://github.com/aivrar/multi-turboquant/issues/23)
- [Local source and Godzilla setup request, issue #25](https://github.com/aivrar/multi-turboquant/issues/25)
- [TriAttention calibration and weight-share request, issue #29](https://github.com/aivrar/multi-turboquant/issues/29)
- [domvox calibrator, 200k-token, source-picker, and UI request, issue #32](https://github.com/aivrar/multi-turboquant/issues/32)
- [Calibration and add-on setup follow-up, issue #35](https://github.com/aivrar/multi-turboquant/issues/35)
- [Linux managed-interpreter symlink report, issue #37](https://github.com/aivrar/multi-turboquant/issues/37)
- [Gigatoken calibration and runtime proposal, issue #38](https://github.com/aivrar/multi-turboquant/issues/38)
- [Optimization profiles and safe-composition request, issue #43](https://github.com/aivrar/multi-turboquant/issues/43)
