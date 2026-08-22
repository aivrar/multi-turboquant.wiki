# Isolated Add-on Environments

Optional inference runtimes often require mutually incompatible Python,
PyTorch, CUDA, and native-build stacks. Multi-TurboQuant manages them with the
separate `mtq-env` command instead of installing them into the core environment.

## Safe workflow

Start with the read-only commands:

```bash
mtq-env list
mtq-env plan fastdms
mtq-env plan minference --json
```

`plan` checks the operating system, compute backend, required build tools,
Python request, and CUDA toolkit. It displays the exact top-level requirements
and warnings without writing files or installing packages.

Profiles that compile native extensions require an `nvcc` toolkit with the same
CUDA major as their PyTorch build. A newer NVIDIA driver can remain installed;
select a matching toolkit side by side by passing its root or compiler path:

```bash
mtq-env plan fastdms --cuda-toolkit /usr/local/cuda-12.6
mtq-env create fastdms --cuda-toolkit /usr/local/cuda-12.6 --yes
mtq-env check fastdms --cuda-toolkit /usr/local/cuda-12.6
```

The selected root is exported as `CUDA_HOME` and `CUDA_PATH`, and its `bin`
directory is placed first on `PATH` for creation, validation, and managed
commands. Driver backward compatibility does not make a CUDA 13 compiler
interchangeable with a CUDA 12 PyTorch native-extension build.

The **Setup & Add-ons** view in `run_ui.py` exposes the same profile planning
and status information. It can create a profile as a background job only after
the downloads/builds confirmation is checked; `--read-only` disables that
control entirely.

On a compatible Linux CUDA host, creation requires explicit confirmation:

```bash
mtq-env create minference --yes
mtq-env check minference
mtq-env run minference -- python -c "import minference; print(minference.__version__)"
```

Debian 12 and Debian 13 are explicitly identified and covered by the Linux CI
matrix with Python 3.11 and 3.13. For an incomplete owned environment:

```bash
mtq-env create triattention --recreate --yes
mtq-env diagnose triattention --output triattention-diagnostics.json
```

Clean recreation moves the old `.venv` to a timestamped backup. If `uv sync`
fails, the incomplete replacement is kept for inspection and the old
environment is restored. The diagnostic JSON redacts secret-like values and
records distro, lexical/resolved interpreter paths, prefixes, import failures,
Torch/CUDA, Accelerate, uv, Git, `nvidia-smi`, and `nvcc`.

### Force FlashAttention to build locally

The normal `flashattention` and `fastdms` profiles prefer a compatible wheel
and compile only when necessary. If a wheel is unavailable or unsuitable, use
the reviewed source-build option:

```bash
mtq-env plan flashattention --build-from-source
mtq-env create flashattention --build-from-source --yes

mtq-env plan fastdms --build-from-source
mtq-env create fastdms --build-from-source --yes
```

This mode is opt-in. It disables binary installation for `flash-attn`, enables
FlashAttention's own force-build setting, bypasses the shared package cache,
and reinstalls FlashAttention so an existing environment cannot skip the local
CUDA/C++ build. Profiles without a reviewed source-build path reject the flag.

### Build a reviewed package from an existing checkout

The nine installable profiles can instead use their primary package from a
local source folder you already have:

```bash
mtq-env plan fastdms --local-source /opt/addons/FastDMS
mtq-env create fastdms --local-source /opt/addons/FastDMS --yes

# Build the official TriAttention calibration environment
mtq-env plan triattention --local-source /opt/addons/triattention --max-jobs 2
mtq-env create triattention --local-source /opt/addons/triattention --max-jobs 2 --yes
```

This is separate from the FlashAttention force-build flag. Planning verifies
profile-specific markers, replaces only the matching package with a local
`[tool.uv.sources]` path, and keeps the profile's other pins, CUDA checks, and
validation imports. `uv` builds the checkout non-editably by default and
resolves its dependencies inside that isolated environment. Arbitrary folders
and blocked profiles are rejected before creation.

Local-checkout and forced-source builds use `MAX_JOBS=2` by default. Pass
`--max-jobs N` with a value from 1 through 64 to select another bounded build
concurrency. The value applies only to the child environment-sync process.

A local checkout changes package origin, not its Python, PyTorch, or CUDA ABI.
It therefore cannot resolve an incompatible `nvcc` major by itself. Both the
planner and dashboard display this explicitly and direct the operator to a
matching side-by-side toolkit.

The Setup view exposes the same flow. A recognized ARCHead, FlashAttention,
FastDMS, JetSpec, Jet-Long, KVPress/RestoreKV, LMCache, MInference, Proxima,
SageAttention, or official TriAttention checkout has an
action that fills the matching profile and source path; creation still requires
confirmation. Before suggesting Create or Repair, the UI validates an existing
environment by running its declared imports. A manual override is available for
a known false negative, but labels the environment as manually accepted and
warns that add-on execution can still fail at runtime.

Godzilla calibration plans provide a direct repair action when the automatically
selected TriAttention interpreter is incomplete and the profile's host/tool
preflight succeeds. The action clears an incompatible selection without
modifying that environment, reuses the pinned reviewed workflow with a
conservative two-job limit, validates the completed environment, and checks the
preparation plan again. Unlike the general add-on override above, calibration
imports are fail-closed and cannot be overridden.

The default target is `.mtq/environments/<profile>/`, containing a generated
`pyproject.toml`, `uv.lock`, and `.venv`. The manager refuses to overwrite a
project without its ownership marker. It never installs GPU drivers, changes
the system CUDA toolkit, or mutates the active Python environment.

## Installable profiles

| Profile | Locked runtime | Host requirement and validation |
|---|---|---|
| `flashattention` | PyTorch 2.7.1 CUDA 12.6 and FlashAttention 2 | Linux, CUDA 12.x, and `nvcc`; imports Torch and FlashAttention |
| `fastdms` | FastDMS 0.2.x and PyTorch 2.7.1 CUDA 12.6 | Linux, CUDA 12.x, and `nvcc`; imports and exercises FastDMS plus FlashAttention |
| `lmcache` | LMCache 0.5.2, PyTorch 2.11.0 CUDA 13.0, and OpenAI 2.46.0 | Linux CUDA; validates `lmcache.c_ops`, Torch CUDA, OpenAI, and the CLI |
| `minference` | Official v0.1.6 source commit, Transformers 4.x, and PyTorch 2.7.1 CUDA 12.6 | Linux, Git, CUDA 12.x, and `nvcc`; builds and imports the native extension |
| `sageattention` | Audited upstream commit and PyTorch 2.7.1 CUDA 12.6 | Linux, Git, CUDA 12.x, and `nvcc`; builds and imports SageAttention |
| `triattention` | Official commit `81552bb`, PyTorch 2.7.1 CUDA 12.6, Transformers, Accelerate, SentencePiece, and Gigatoken 0.10.0 | Linux CUDA and Git; imports the official calibration stack and supplies the UI's automatic calibration Python |
| `restorekv` | KVPress commit `161705a`, PyTorch 2.7.1 CUDA 12.6, Transformers 4.57.6, and PEFT 0.20.0 | Linux CUDA and Git; imports the pinned stack; a matching adapter and quality budget remain separate gates |
| `archead` | ARCHead commit `2900272`, PyTorch 2.7.1 CUDA 12.6, and Transformers 4.57.6 | Linux CUDA and Git; imports the base implementation without optional Triton/baseline packages |
| `jetspec` | Reviewed JetSpec commit, PyTorch 2.7.1 CUDA 12.6, and Transformers 4.57.1 | Linux CUDA and Git; validates the isolated JetSpec engine; a matching draft head remains required |
| `proxima` | Reviewed Proxima commit and source-pinned vLLM 0.10.1.1 baseline | Linux CUDA and Git; validates imports; serving requires a separately calibrated STAR-KV checkpoint |
| `jetlong` | Reviewed Jet-Long commit, Python 3.12, PyTorch 2.9.1 CUDA 13.0, Transformers 5.3, and FlashAttention 2.8.3 | Linux CUDA 13, Git, and `nvcc`; validates the reference path; fused SM90 remains separate |

Native builds can take several minutes. Parallelism is deliberately limited;
MInference uses one build worker because its Torch/CUDA compilation is
memory-intensive. Pinned Git profiles include static metadata so `uv` can
resolve their legacy build scripts reproducibly.

## Reviewed but blocked profiles

`maru`, `speculative_prefill`, `rocketkv`, `lexico`, `adadecode`,
`resonance_yarn`, `jetlong_fused`, `lucebox`, `chunkllama`, `rabitqcache`,
`scope_pe`, `duoattention`, `icecache`, `pflash_llamacpp`, `novakv`, `dspark`, and
`resonance_jetlong` remain visible in `mtq-env list`, but automatic installation is
blocked. Their reasons include dedicated CXL hardware, legacy runtime pins,
research-only licensing, missing model artifacts, absent source licensing, or
the lack of a native serving-backend implementation. Planning them reports the
reason and changes nothing. They are informational catalog entries, not failed
installations, and the UI intentionally does not offer a Create action.

The Setup source picker can nevertheless inspect a local folder for entries
that have a standalone reviewed checkout. The fused Jet-Long and
Resonance-JetLong composition records remain planner-only and have no separate
source action. Inspection is read-only: it checks reviewed marker files and
reports source metadata plus repository-specific host, licensing, runtime, and
artifact requirements without importing or executing the checkout. Selecting
one does not make the profile installable. Current Maru checkouts are recognized
through `pyproject.toml`/`setup.py` and `maru_resource_manager`, `maru_server`,
or `maru`; no root `CMakeLists.txt` is required. Automatic Maru setup stays
disabled because upstream requires CXL DAX configuration and host services. The
picker also recognizes `domvox/triattention-ggml` for the separate experimental TriAttention-to-Godzilla
adapter; domvox is not an isolated Python add-on profile.
The picker also recognizes `chynggi/gigatoken-llama.cpp` as an informational
experimental Windows x64 runtime fork. It is separate from Godzilla and receives
no automatic environment, build, patch, or execution action.
Lucebox and the HawgAuto PFlash/KVFlash fork are likewise separate runtime
families. Their source inspection and binary capability results are advisory;
they are not patched into a Godzilla checkout. The separate
[[Godzilla PFlash KVFlash Composition]] CLI creates a new exact-commit tree
with a narrower reviewed overlay; it does not turn the detected HawgAuto source
folder into a supported environment.

## Python and pyenv

`uv` creates and locks each environment. `pyenv` is not an environment manager
for these add-ons, but an interpreter installed by pyenv can be selected:

```bash
mtq-env plan minference --python /opt/pyenv/versions/3.11.9/bin/python
mtq-env create minference --python /opt/pyenv/versions/3.11.9/bin/python --yes
```

Passing a plain version such as `--python 3.11` lets `uv` select or provision a
matching interpreter.

Managed POSIX `.venv/bin/python` paths are kept lexical. They are commonly
symlinks to a base executable, but invoking the symlink is what preserves the
virtual environment's prefix and packages. The dashboard's Gigatoken selector
can inspect up to 64 candidates from current, `PATH`, active virtual/Conda,
managed `.mtq`, and conventional pyenv locations without recursively scanning
a drive. Gigatoken is an opt-in backend for reviewed official and domvox TriAttention calibration;
the complete selected text must have exact token-ID parity with Hugging Face.
Calibration itself probes at most eight of these candidates, requires the full
calibration import stack, and rechecks the selected interpreter at job launch.

## Native validation record

The installable profiles were validated under Ubuntu 24.04 in WSL2 on an RTX
3090. FastDMS completed a short generation with a DMS-trained checkpoint;
FlashAttention, SageAttention, and MInference executed real CUDA kernels;
LMCache imported its compiled operations and rendered its CLI. MInference's
compiled index operator ran successfully with MInference 0.1.6.0,
Transformers 4.57.6, PyTorch 2.7.1+cu126, and Triton 3.3.1.

These checks qualify the isolated packages and native operators. Model-specific
checkpoints, sparse-head configurations, serving connectors, and workload
accuracy still need validation for each deployment.

## Related pages

- [[Installation]]
- [[Local UI Workspace|Web Dashboard]]
- [[Optional Optimization Integrations]]
- [Repository validation notes](https://github.com/aivrar/multi-turboquant/blob/main/docs/optimizations.md)
- [Dependency-system request, issue #15](https://github.com/aivrar/multi-turboquant/issues/15)
- [FlashAttention source-build request, issue #17](https://github.com/aivrar/multi-turboquant/issues/17)
- [Local UI workspace request, issue #19](https://github.com/aivrar/multi-turboquant/issues/19)
- [CUDA toolkit and profile-boundary report, issue #23](https://github.com/aivrar/multi-turboquant/issues/23)
- [Local source and Godzilla setup request, issue #25](https://github.com/aivrar/multi-turboquant/issues/25)
- [Local-source and Godzilla follow-up, issue #27](https://github.com/aivrar/multi-turboquant/issues/27)
- [Bounded builds and dependency-state follow-up, issue #31](https://github.com/aivrar/multi-turboquant/issues/31)
- [domvox calibrator, 200k-token, source-picker, and UI request, issue #32](https://github.com/aivrar/multi-turboquant/issues/32)
- [Calibration repair and add-on setup follow-up, issue #35](https://github.com/aivrar/multi-turboquant/issues/35)
- [Linux managed-interpreter symlink report, issue #37](https://github.com/aivrar/multi-turboquant/issues/37)
- [Gigatoken environment-discovery proposal, issue #38](https://github.com/aivrar/multi-turboquant/issues/38)
- [Debian and diagnostics follow-up, issue #40](https://github.com/aivrar/multi-turboquant/issues/40)
- [Compatible calibration environment and detailed failure report, issue #42](https://github.com/aivrar/multi-turboquant/issues/42)
