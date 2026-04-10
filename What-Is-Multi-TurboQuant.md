# What Is Multi-TurboQuant

Multi-TurboQuant is a unified KV cache compression toolkit for LLM inference. It combines five different compression method families under a single Python API, with a capacity planner, multi-GPU support, and cross-platform compatibility.

### The problem it solves

When a large language model generates text, it stores intermediate computations called the KV (Key-Value) cache. This cache grows linearly with context length and consumes enormous amounts of GPU memory. For a 32B parameter model at 32K context, the KV cache alone can require 8+ GB of VRAM -- often more than the model weights themselves.

This creates three practical bottlenecks:

- **VRAM limits**: You can't fit the model + context on your GPU
- **Throughput limits**: You can't serve multiple users simultaneously
- **Context limits**: You can't use the full context window the model supports

### What it does differently

Every existing KV cache compression method lives in its own repository with its own API, its own build system, and no interoperability. Multi-TurboQuant unifies them:

- **One config, any method**: Switch compression methods with a single line of code
- **Combined modes**: Apply token eviction AND quantization together for multiplicative savings (something nobody else ships)
- **Capacity planning**: Tell it your GPUs, model, and desired agents -- it calculates the optimal configuration
- **Platform-aware**: Auto-detects NVIDIA, AMD, and Apple Silicon GPUs and recommends compatible methods

### What it is NOT

- Not a fork of llama.cpp or vLLM. It is an original Python library that reimplements published compression algorithms.
- Not a model runner. It generates configuration and flags for inference engines (llama.cpp, vLLM) that do the actual GPU work.
- Not a training tool. It operates at inference time only.