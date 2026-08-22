# Multi-TurboQuant Wiki

**Unified KV cache compression toolkit for LLM inference.**

12 Python-native methods plus Godzilla KVarN backend aliases, 19 presets, GPU-validated, cross-platform. Compress KV cache 5-80x to run bigger models, longer context, and more agents on your GPU.

## Getting Started

- [[Installation]] — pip install and setup
- [[Quick Start]] — first compression in 4 lines
- [[Local UI Workspace|Web Dashboard]] — persistent quick-run and advanced setup UI
- [[Isolated Add-on Environments]] - safely plan nine installable profiles and inspect guided research sources
- [[TriAttention Calibration]] - official and experimental domvox-to-Godzilla calibration paths
- [[Godzilla Gigatoken Runtime]] - pinned native inference tokenizer build and qualification
- [[Godzilla PFlash KVFlash Composition]] - exact-commit guarded PFlash and whole-slot KV residency
- [[Guarded Composition Lab]] - full compatibility matrix, guarded routing, and analytical simulation

## Understanding the Methods

- [[What Is Multi-TurboQuant]] — what it does, what it doesn't
- [[How KV Cache Compression Works]] — the math explained simply
- [[Compression Methods]] - Python-native methods and backend aliases compared

## Configuration

- [[Configuration]] — CacheConfig, CacheMethod, all options
- [[Presets]] - 19 named presets for common use cases
- [[Calibration]] — which methods need it, how to generate

## Planning & Hardware

- [[Guarded Composition Lab]] - choose a reviewed add-on route or explicit baseline fallback

- [[Capacity Planner]] — what fits on your GPU
- [[Multi GPU Setup]] — tensor split, GPU ordering
- [[Multi Agent Deployments]] — run 4-16 agents simultaneously
- [[Hardware Detection]] — auto-detect NVIDIA, AMD, Metal
- [[Platform Guide]] — what works on each platform

## Integration

- [[Integration with llama.cpp]] — flags, forks, cmake
- [[Context Extension]] - RoPE/YaRN context scaling, scanner, research notes
- [[Godzilla KVarN Integration]] - KVarN profile, DFlash flags, validation rules
- [[Godzilla Gigatoken Runtime]] - direct Gigatoken tokenization for the pinned Godzilla runtime
- [[Godzilla PFlash KVFlash Composition]] - bounded composition workflow for Godzilla `09214b160`
- [[Integration with vLLM]] — monkeypatch, dtypes
- [[Optional Optimization Integrations]] - guarded composition planning, source profiles, separate runtimes, and LMCache
- [[Recent Inference Research]] - newest-first memory, context-reuse, speed, and quality research review
- [[Isolated Add-on Environments]] - reviewed, locked dependency profiles for optional runtimes
- [[Using as a Library]] — drop into your own app

## Reference

- [[Benchmarking]] — run your own benchmarks
- [[GPU Benchmark Results]] — real numbers from RTX 3090
- [[Architecture Reference]] — package structure
- [[API Reference]] — all public functions
- [[Troubleshooting]] — common issues and fixes

## Credits

- [[Attribution]] — upstream research we built on
