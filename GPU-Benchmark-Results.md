# GPU Benchmark Results

All results from real inference on RTX 3090 + RTX 3060, using llama-server with actual model outputs.

### Qwen2.5-1.5B Q4_K_M

| Config | Decode tok/s | vs FP16 |
|--------|-------------|---------|
| FP16 baseline | 162.7 | -- |
| turbo3 K-only | 152.8 | -6.1% |
| turbo4 symmetric | 135.9 | -16.5% |
| turbo2 symmetric | 157.6 | -3.1% |

### Qwen3.5-9B Q4_K_M

| Config | Decode tok/s | vs FP16 |
|--------|-------------|---------|
| FP16 baseline | 66.1 | -- |
| turbo3 K-only | 65.6 | -0.8% |
| turbo4 symmetric | 63.3 | -4.2% |
| turbo3 symmetric | 62.9 | -4.8% |

### Cross-architecture

| Model | Architecture | FP16 tok/s | Status |
|-------|-------------|-----------|--------|
| Qwen2.5-1.5B Q4 | qwen2.5 | 162.7 | Proven |
| Qwen3.5-4B Q4 | qwen3.5 | 88.0 | Proven |
| Qwen3.5-9B Q4 | qwen3.5 | 66.1 | Proven |
| Llama-2-7B Q4 | llama | 146.3 | Proven |

### Key findings

- turbo3 K-only costs less than 1% speed on the 9B model
- turbo4 symmetric costs 4-5% speed for 3.8x compression
- Tensor split across dual GPUs works with minimal overhead
- Multi-slot (parallel 4) works for concurrent agent serving
- Calibration generation from safetensors completes in ~30 seconds