# Godzilla + Gigatoken Runtime

Multi-TurboQuant can prepare, build, and qualify a Godzilla llama.cpp server
that uses Gigatoken directly during inference. This is separate from the
Python Gigatoken option used for TriAttention calibration.

## Reviewed source boundary

The workflow deliberately targets one of two exact reviewed Godzilla profiles
rather than a moving branch:

- default `v0.3.7`: commit `ea1e79925b588bc4492b7a9e492e8fa97dce548f`
- compatibility `09214b160`: commit `09214b160b402011359f0ef9d5fa8f8be1112e85`
- Gigatoken llama.cpp review commit `b47a0fc5b5cc8ba13ab08895e99566001400e70b`
- Gigatoken 0.10.0 commit `34a1599f0c0ae7d7cd0d1c530e6522320158b360`
- Rust toolchain `nightly-2026-07-22`

The default stays on v0.3.7 because it includes later fixes. The older profile
exists for deployments that need the issue #40 source baseline. Both contain
KVarN and TriAttention, and both reject using them together until KVarN-aware
pruning is implemented.

Preparation downloads the pinned commit comparison, verifies its complete
SHA-256, selects only the reviewed tokenizer files, verifies the selected
SHA-256, applies exact Godzilla-layout adaptations, and normalizes the nested
C-ABI patch for Windows. It then records every source pin and an SHA-256 for
each adapted runtime file in `.mtq-gigatoken-runtime.json`.

The destination must not exist. An existing or arbitrary Godzilla checkout is
never patched. A failed preparation removes only the temporary directory that
the command created.

## Prepare, build, and test

```bash
# Read-only plan
mtq-godzilla-gigatoken plan /opt/godzilla-gigatoken

# Select the older compatibility baseline explicitly
mtq-godzilla-gigatoken plan /opt/godzilla-gigatoken \
  --godzilla-profile 09214b160

# Complete conservative CPU qualification
mtq-godzilla-gigatoken all /opt/godzilla-gigatoken \
  --backend cpu --max-jobs 2 --yes

# Separate CUDA build
mtq-godzilla-gigatoken plan /opt/godzilla-gigatoken \
  --for-action build --backend cuda --cuda-toolkit /usr/local/cuda-12.6
mtq-godzilla-gigatoken build /opt/godzilla-gigatoken \
  --backend cuda --cuda-toolkit /usr/local/cuda-12.6 --max-jobs 2 --yes

# Rerun qualification without rebuilding
mtq-godzilla-gigatoken verify /opt/godzilla-gigatoken --backend cpu
```

Windows x64 and Linux x86_64 are the reviewed platforms. CPU is the default.
CUDA requires `nvcc` on `PATH` or `--cuda-toolkit` pointing to a toolkit root
or compiler. Each backend uses a separate `build-gigatoken-<backend>` directory.
The default server build uses local GGUF model paths and disables curl; pass
`--with-curl` if server-side URL downloads are required.

Optional vocab-only GGUF fixtures for DeepSeek V3, GPT-OSS, and Kimi K2.7 can
be supplied with `--fixture-dir`. They are registered only when present, so
missing external files do not turn an otherwise complete test run red.

## Validation record

The public preparation/build workflow was run from a fresh destination on
Windows x64 with MSVC 19.43:

- the pinned Gigatoken Rust static library compiled;
- the full Godzilla library, KVarN/TriAttention sources, and Gigatoken bridge compiled;
- `llama-server` linked and reported `version: 1 (ea1e799)`;
- all 9 Gigatoken-versus-C++ differential cases passed;
- all 15 existing Godzilla tokenizer fixtures passed.

The differential suite covers GPT-2, Llama BPE, Llama SentencePiece, MPT,
Qwen2, Qwen3.5, Gemma 4, BERT fallback, long input, invalid UTF-8, concurrency,
and special-token behavior. The clean two-worker CPU build took about eight
minutes, mostly in the first Rust dependency build. The CUDA command is
available but must pass the same suite on the target CUDA/toolkit combination;
the published validation above is a CPU compile and runtime test.

The exact `09214b160` profile was also prepared through the same source
pipeline, built on Linux CPU, and passed the 9 differential tokenizer tests.

## Runtime behavior

For supported BPE and SentencePiece pre-tokenizers, the backend is created at
model load and normal `/completion` and `/v1/chat/completions` requests use it
transparently. llama.cpp retains special-token partitioning, BOS/EOS handling,
and detokenization. The reviewed families include GPT-2/MPT/OLMo/JAIS,
Llama 3/DBRX, Qwen2/Qwen3.5, DeepSeek 3, GPT-4o, Kimi K2, Gemma 4, and related
compatible pre-tokenizers.

Unsupported WPM, UGM, RWKV, and other unqualified vocabularies retain the
existing C++ tokenizer. A malformed supported vocabulary stops model loading,
and an unexpected runtime C-ABI failure aborts rather than returning a silently
different token sequence. Per-encode logging is debug-level to avoid flooding
normal server logs.

## Server path

The built executable is normally:

- Windows: `build-gigatoken-<backend>/bin/Release/llama-server.exe`
- Linux: `build-gigatoken-<backend>/bin/llama-server`

The default qualified build may not contain an embedded browser UI; the HTTP
and OpenAI-compatible API server remains available. Launch it with a local
GGUF model path and the same Godzilla cache/speculative options documented in
[[Godzilla KVarN Integration]].

## Credits and upstreams

- `chynggi/gigatoken-llama.cpp` provides the reviewed llama.cpp/Rust bridge lineage.
- `marcelroed/gigatoken` provides Gigatoken 0.10.0.
- `atomicmilkshake/godzilla-llama.cpp` provides the target inference runtime.
- `@jawadala` requested direct Gigatoken tokenization for Godzilla runtime/inference in issue #39.
- `@jawadala` requested the exact `09214b160` compatibility baseline in issue #40.
