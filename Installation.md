# Installation

### Requirements

- Python 3.10 or later
- PyTorch 2.1.0 or later
- An NVIDIA, AMD, or Apple Silicon GPU (for inference; the library itself runs on CPU)

### Install the library

```bash
# Clone the repository
git clone https://github.com/rookiemann/multi-turboquant
cd portable-turboquant-server

# Core install (PyTorch only)
pip install -e .

# With calibration support (needed for TurboQuant/TCQ)
pip install -e ".[calibration]"

# Full install (all optional dependencies)
pip install -e ".[all]"
```

### Build llama.cpp (GPU inference)

The library generates configuration for llama.cpp, but you need to build the binary separately:

```bash
# Auto-detects your GPU vendor and uses correct cmake flags
bash scripts/build_llamacpp.sh /opt/llama.cpp
```

This script detects NVIDIA (CUDA), AMD (ROCm), or Apple Silicon (Metal) and builds accordingly.

### Verify installation

```python
import multi_turboquant
print(f"Version: {multi_turboquant.__version__}")
print(f"Methods: {[m.value for m in multi_turboquant.registered_methods()]}")
print(f"Presets: {len(multi_turboquant.list_presets())}")
```