# Installation

### Requirements

- Python 3.10 or later
- PyTorch 2.1.0 or later
- An NVIDIA, AMD, or Apple Silicon GPU (for inference; the library itself runs on CPU)

### Install the library

```bash
# Clone the repository
git clone https://github.com/aivrar/multi-turboquant
cd multi-turboquant

# Core install (PyTorch only)
pip install -e .

# With calibration support (needed for TurboQuant/TCQ)
pip install -e ".[calibration]"

# Full install (all optional dependencies)
pip install -e ".[all]"
```

The core extras do not install the separately managed inference add-ons. Those
projects have conflicting Python, PyTorch, CUDA, and native-build requirements,
so they use isolated environments instead.

### Install an optional add-on

Install `uv`, then inspect a profile before creating anything:

```bash
python -m pip install uv
mtq-env list
mtq-env plan minference
```

`plan` is read-only. On a compatible Linux CUDA host, create and validate the
selected environment explicitly:

```bash
mtq-env create minference --yes
mtq-env check minference
```

Each profile gets a separate locked project and `.venv` under
`.mtq/environments/<profile>/`. `pyenv` is optional; pass one of its interpreter
paths with `--python /path/to/python` when desired. See
[[Isolated Add-on Environments]] for profiles, safety rules, and native
validation results.

The same reviewed profiles are available in the local UI under **Setup &
Add-ons**. Start it with `python run_ui.py`; dependency creation remains opt-in
and requires the UI's downloads/builds confirmation. See
[[Local UI Workspace|Web Dashboard]] for persistent paths, folder scanning,
and read-only mode.

### Build llama.cpp (GPU inference)

The library generates configuration for llama.cpp, but you need to build the binary separately:

If you want to use llama.cpp for inference (optional — the library works standalone), build it from the official repo or a TurboQuant-enabled fork:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON    # NVIDIA
cmake --build build --config Release -j$(nproc)
```

### Verify installation

```python
import multi_turboquant
print(f"Version: {multi_turboquant.__version__}")
print(f"Methods: {[m.value for m in multi_turboquant.registered_methods()]}")
print(f"Presets: {len(multi_turboquant.list_presets())}")
```
