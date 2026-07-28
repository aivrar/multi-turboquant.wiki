# CUDA Weight Sharing

Multi-TurboQuant can prefix a llama.cpp command for an external Linux/CUDA
`LD_PRELOAD` weight-sharing helper. It does not vendor or reimplement that
helper.

```python
from multi_turboquant.integration import CudaWeightShareConfig, get_llamacpp_command

cmd = get_llamacpp_command(
    config,
    model_path="/opt/models/model.gguf",
    cuda_weight_share=CudaWeightShareConfig(
        enabled=True,
        library_path="/opt/cuda-llm-weight-share.so",
        model_size_bytes=32060375552,
        ipc_name="/cuda_vram_ipc_qwen3_gpu0",
    ),
)
```

## Environment variables

| Variable | Meaning |
|----------|---------|
| `LD_PRELOAD` | Loads the external helper before llama.cpp so it can intercept CUDA allocations. Linux only. |
| `MODEL_SIZE` | Expected model-weight CUDA allocation in bytes. Use `0` for one discovery run, then reuse the reported value. This is not the GGUF file size. |
| `MODEL_SIZE_TOLERANCE` | Allowed byte difference when matching the weight allocation. Start at `0`; an overly broad value can match another allocation. |
| `CUDA_VRAM_IPC_NAME` | Shared namespace for one process group. Every member uses the same unique name; unrelated groups use different names. |
| `CUDA_VRAM_IPC_SHM_SIZE_WAIT_SEC` | Seconds a worker waits for the master to publish shared-memory metadata. |
| `CUDA_VRAM_IPC_SUPPRESS_MASTER_FREE` | Specialized lifetime override preventing the master from freeing the shared backing allocation. Leave off unless the helper workflow requires it. |
| `CUDA_VRAM_IPC_TRACE_CALLERS` | Enables diagnostic caller/backtrace tracing for intercepted allocations. |
| `CUDA_VRAM_IPC_TRACE_DEPTH` | Maximum call-stack depth for caller tracing. |
| `CUDA_VRAM_IPC_TRACE_NORMAL_ALLOCS` | Also traces allocations not classified as model weights. This increases log volume and overhead. |

## Safe setup sequence

1. Build and review the external helper for the target Linux/CUDA system.
2. Run one trusted process with `MODEL_SIZE=0` to discover the model-weight
   allocation.
3. Put the reported byte count into `MODEL_SIZE` for the master and workers.
4. Give every process in that sharing group the same model, build, CUDA device
   setup, size, and unique IPC name.
5. Leave tolerance, suppression, and tracing at defaults unless measured
   behavior or diagnostics require them.

Weight sharing shares model weights. It does not share KV cache entries or
contexts, reduce a single process's VRAM usage, or replace the external helper.
The helper owns the final variable semantics; Multi-TurboQuant validates values
and constructs the environment-prefixed command.

## Related

- [[Integration with llama.cpp]]
- [[Local UI Workspace|Web Dashboard]]
- [Clarification request, issue #29](https://github.com/aivrar/multi-turboquant/issues/29)
