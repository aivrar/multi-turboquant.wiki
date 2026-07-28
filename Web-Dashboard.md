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

Patched Godzilla TriAttention expects a model-specific binary
`.triattention` file. The default **Official Python** mode runs the official
WeianMao `scripts/calibrate.py`, retains its `.pt` output, converts it to
Godzilla v1, and reads the final artifact back before reporting success. A GGUF
alone does not contain the required pre-RoPE query statistics.

The plan requires a recognized Godzilla checkout, a GGUF inside the saved model
root, the official calibrator, a non-empty text file, the exact Hugging Face
model, and a calibration Python executable. It does not use `llama-cli`; the
current Godzilla binary has no implemented native calibration command. The
older checkout-owned script mode remains available for compatible trees. The
official script can download model data and uses `trust_remote_code=True`, so
the job requires confirmation. Existing stats are reused only after strict v1
validation. See [[TriAttention Calibration]]. KVarN needs no calibration.

CUDA weight-share fields now include inline explanations for `LD_PRELOAD`,
allocation size/tolerance, IPC naming, worker wait time, suppression, and
tracing. See [[CUDA Weight Sharing]] for the safe discovery and launch sequence.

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
discovered code. The UI recognizes FlashAttention, FastDMS, LMCache,
MInference, SageAttention, official TriAttention, and Godzilla/llama.cpp source
folders. Renamed
Godzilla checkouts are recognized by `scripts/godzilla-paths.ps1`. Python
add-ons expose a local-source action only when the checkout matches the
reviewed profile markers. Godzilla inspection reports KVarN/TriAttention
features, preparation/resolver scripts, bundled-calibrator status, and known
`llama-server` build locations without executing the source. Official
TriAttention inspection validates and can select `scripts/calibrate.py`.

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
