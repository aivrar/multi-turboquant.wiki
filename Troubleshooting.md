# Troubleshooting

### "unknown cache type" error from llama-server

Your llama.cpp binary doesn't support the requested cache type. Check which fork you built:

```bash
llama-server --help 2>&1 | grep cache-type
```

TurboQuant types (turbo2/3/4, turbo2_tcq/turbo3_tcq) require the spiritbuun or TheTom fork.
IsoQuant/PlanarQuant types (iso3/4, planar3/4) require johndpope's fork.

### Model loads slowly on Windows

Models on Windows drives (`/mnt/c/`, `/mnt/e/`) load 10-20x slower than models on the WSL native filesystem (`/opt/models/`). Copy models to `/opt/models/` inside WSL for production use. See `MODELS.md` for details.

### GPU ordering mismatch

nvidia-smi and CUDA sometimes enumerate GPUs differently. If the wrong GPU is being used:

```bash
export CUDA_VISIBLE_DEVICES=1,0  # swap order
```

The hardware module detects this automatically and warns you.

### Calibration fails with "no safetensors found"

TurboQuant calibration requires the original safetensors model weights, not a GGUF file. Download the safetensors version from HuggingFace, run calibration, then use the generated `turboquant_kv.json` with your GGUF file.

### vLLM patch breaks after update

The vLLM monkeypatch modifies internal APIs that can change between versions. If vLLM updates break the patch:

1. Check if `setup_vllm.sh` has been updated for the new version
2. Try the runtime monkeypatch (`patch_vllm()`) which is more resilient
3. Pin your vLLM version until compatibility is verified

### Tests skip GPU tests

GPU tests require:

- NVIDIA GPU with nvidia-smi accessible
- WSL2 with a configured distro (linbox-Multi_TQ or linbox-Llama_TQ)
- llama-server built at `/opt/llama.cpp/build/bin/llama-server`
- Test model at `/opt/models/qwen2.5-1.5b-instruct-q4_k_m.gguf`

Run `pytest tests/test_gpu.py -v` to see which prerequisites are missing.

### TriAttention still reports missing Accelerate on Linux

First preserve the lexical `.venv/bin/python` path; do not replace it with the
resolved `uv` or system interpreter. Then collect a redacted report:

```bash
mtq-env diagnose triattention --output triattention-diagnostics.json
```

If the managed environment is incomplete, recreate it cleanly:

```bash
mtq-env create triattention --recreate --yes
```

The old owned `.venv` is preserved. A failed synchronization restores it and
keeps the incomplete replacement for inspection. Debian 12 and 13 are explicit
qualified Linux releases; the report includes `/etc/os-release`, interpreter
prefixes, module import tracebacks, Accelerate, Torch/CUDA, uv, Git,
`nvidia-smi`, and `nvcc` details.

For dashboard calibration, leave the Python field empty to run bounded
compatible-environment discovery. The planner checks the owned TriAttention
environment first, followed by active, current, other managed, `PATH`, and
conventional pyenv candidates. It reports every failed required import. Do not
copy `site-packages` or add another environment to `sys.path`; Torch and native
CUDA packages must remain in one ABI-compatible environment.

Calibration dependency failures cannot be manually overridden. The selected
Python is checked again immediately before launch. If a job fails later, attach
the redacted `<output>.<job-id>.diagnostics.json` created next to the requested
artifact; it includes process, path, import, source, OS, CUDA/VRAM, toolchain,
disk, and recovery details without common credentials.

### CUDA weight-share source is rejected

The source inspector requires the upstream `pontostroy/cuda-llm-weight-share`
origin at exact commit `15bcecaebdbcec479f13df1c4396d5318b5bb85d`.
Use `mtq-weight-share inspect SOURCE` before `plan` or `build`. Builds require
Linux x86-64, GCC, CUDA runtime headers, `file`, `nm`, and `ldd`; an existing
output is never overwritten.
