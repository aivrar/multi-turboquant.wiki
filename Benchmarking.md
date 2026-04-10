# Benchmarking

### CPU benchmark (synthetic)

```bash
mtq-benchmark --head-dim 128 --seq-len 1024 --device cpu
```

### GPU benchmark

```bash
bash scripts/validate_gpu.sh /opt/models/model.gguf 4096
```

### Programmatic benchmarking

```python
from multi_turboquant.benchmark import run_benchmark

results = run_benchmark(
    head_dim=128,
    seq_len=1024,
    num_heads=8,
    num_runs=3,
    device="cpu",
)
for r in results:
    print(f"{r.method}: {r.encode_time_ms:.1f}ms enc, {r.decode_time_ms:.1f}ms dec, "
          f"MSE={r.mse:.6f}, cos={r.cosine_sim:.4f}")
```