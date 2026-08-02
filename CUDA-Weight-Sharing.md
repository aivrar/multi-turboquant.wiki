# CUDA Weight Sharing

Multi-TurboQuant can inspect, build, and validate the exact reviewed
`pontostroy/cuda-llm-weight-share` source on Linux/CUDA x86-64, then prefix a
llama.cpp command with its `LD_PRELOAD` environment. The source is not vendored.

## Reviewed source build

```bash
git clone https://github.com/pontostroy/cuda-llm-weight-share.git
git -C cuda-llm-weight-share checkout 15bcecaebdbcec479f13df1c4396d5318b5bb85d
mtq-weight-share inspect cuda-llm-weight-share
mtq-weight-share plan cuda-llm-weight-share --cuda-toolkit /usr/local/cuda
mtq-weight-share build cuda-llm-weight-share --cuda-toolkit /usr/local/cuda --yes
mtq-weight-share validate cuda-llm-weight-share/cuda-llm-weight-share.so
```

Planning is read-only. Compilation requires explicit confirmation and refuses
an existing output. The build requires GCC, CUDA runtime headers, and
`file`/`nm`/`ldd`. Validation requires an ELF shared object with exported
`cudaMalloc` and `cudaFree` hooks and no hard `libcudart` dependency.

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

1. Inspect, build, and validate the exact pinned source for the target system.
2. Run one trusted process with `MODEL_SIZE=0` to discover the model-weight
   allocation.
3. Put the reported byte count into `MODEL_SIZE` for the master and workers.
4. Give every process in that sharing group the same model, build, CUDA device
   setup, size, and unique IPC name.
5. Leave tolerance, suppression, and tracing at defaults unless measured
   behavior or diagnostics require them.

Weight sharing shares model weights. It does not share KV cache entries or
contexts or reduce a single process's VRAM usage. The upstream helper owns the
final variable semantics; Multi-TurboQuant validates values
and constructs the environment-prefixed command.

## Related

- [[Integration with llama.cpp]]
- [[Local UI Workspace|Web Dashboard]]
- [Clarification request, issue #29](https://github.com/aivrar/multi-turboquant/issues/29)
- [Reviewed source-build request, issue #40](https://github.com/aivrar/multi-turboquant/issues/40)
