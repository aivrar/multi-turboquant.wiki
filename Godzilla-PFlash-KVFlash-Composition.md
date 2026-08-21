# Godzilla PFlash/KVFlash Composition

Multi-TurboQuant provides a conservative composition overlay for exact
Godzilla commit `09214b160b402011359f0ef9d5fa8f8be1112e85`. This is separate
from both the HawgAuto fork and the [[Godzilla Gigatoken Runtime]]. It creates a
new hash-tracked source tree and never patches an arbitrary or existing
checkout.

## Prepare and verify

```bash
# Read-only inspection
mtq-godzilla-compose plan /opt/godzilla-composed

# Prepare, build llama-server, and verify its capability surface
mtq-godzilla-compose all /opt/godzilla-composed \
  --backend cpu --max-jobs 2 --yes

# Separate CUDA build with the matching toolkit
mtq-godzilla-compose build /opt/godzilla-composed \
  --backend cuda --cuda-toolkit /usr/local/cuda-12.6 \
  --cuda-architectures 86 89 --max-jobs 2 --yes

# Recheck an existing build
mtq-godzilla-compose verify /opt/godzilla-composed --backend cpu
```

The workflow is reviewed for Windows x64 and Linux x86-64. CPU is the default;
CUDA must be selected explicitly. The manifest pins the source revision and
stores SHA-256 hashes for every adapted runtime file.

SM86 and SM89 are the explicitly reviewed CUDA targets. Verification confirms
that CMake retained the requested architecture list and CUDA compiler. Windows
Visual Studio builds select the requested toolkit through CMake's CUDA toolset
option so another installed CUDA version is not silently substituted.

## PFlash boundary

PFlash is disabled by default. The server must start with `--pflash`, and each
eligible request must explicitly include `"pflash": true`.

```bash
llama-server -m model.gguf --pflash \
  --pflash-keep-ratio 0.75 --pflash-min-tokens 4096
```

The reviewed policy protects leading and trailing tokens and deterministically
thins only the eligible middle. It bypasses chat, multimodal, embedding,
rerank, short-prompt, and parallel-parent requests. Prompt thinning is lossy;
qualify retrieval, exact extraction, code, perplexity, and task quality before
enabling it for a production route.

## KVFlash boundary

```bash
llama-server -m model.gguf \
  --kvflash-pages 128 --kvflash-page-tokens 256
```

This KVFlash tier retains complete idle-slot KV states under a token-accounted
LRU budget. It does not implement or claim arbitrary KV-page restore, disk
restore, or prefill skipping. `/props` reports the exact profile and these
capability limits; PFlash applications and KVFlash evictions are written to the
server log.

## Composition rules

- DFlash and DDTree remain available.
- PFlash can run before either KVarN or TriAttention, subject to quality tests.
- Whole-slot KVFlash does not modify KVarN's representation or TriAttention's
  intra-sequence pruning.
- TriAttention plus KVarN remains rejected by the pinned Godzilla runtime.
- SpecLA is not included because it is a specialized linear-attention runtime,
  not a stackable Godzilla add-on.

The exact source/build workflow was requested by `@jawadala` in
[issue #44](https://github.com/aivrar/multi-turboquant/issues/44). The HawgAuto
source supplied useful design context, but incomplete arbitrary-page behavior
is not presented as production-ready functionality here.
