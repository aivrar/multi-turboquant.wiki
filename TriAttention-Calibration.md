# TriAttention Calibration

Godzilla's patched llama.cpp runtime expects a binary `.triattention` file.
The official `WeianMao/triattention` project writes a PyTorch `.pt` payload
instead. Multi-TurboQuant now runs the official calibrator, converts that
payload to Godzilla v1, and validates the finished artifact.

## Recommended command

```bash
mtq-godzilla-triattention calibrate \
  --calibrator /path/to/triattention/scripts/calibrate.py \
  --model organization/original-model \
  --input calibration.txt \
  --output model.triattention \
  --max-length 32768 \
  --device cuda \
  --attn-implementation sdpa
```

Use coherent, non-repetitive plain text. Longer input, up to the selected token
limit, gives broader calibration coverage. The command retains the official
payload as `model.official.pt`.

The exact Hugging Face checkpoint is required. A GGUF alone does not contain
the pre-RoPE query statistics or a guaranteed source-model mapping. The
official script loads models with `trust_remote_code=True`; review and trust
the model source before running it.

## Convert or inspect separately

```bash
mtq-godzilla-triattention convert official_stats.pt model.triattention \
  --model organization/original-model

mtq-godzilla-triattention inspect model.triattention
```

The converter validates model shape, GQA head divisibility, RoPE metadata,
sampled layer/head indices, vector dimensions, finite numeric values, and exact
file length. It writes atomically and reads the result back before success.

## Why there is no llama-cli mode

This workflow does not use `llama-cli`. The current Godzilla binary does not
expose an implemented native calibration command, so Multi-TurboQuant does not
present a nonfunctional option. The older **Godzilla checkout script** mode is
retained for compatible checkouts that provide `scripts/ensure-triattention.ps1`.

## Dashboard workflow

Add both the Godzilla checkout and official TriAttention checkout (or their
parents) to saved add-on roots. The scanner recognizes the official
`scripts/calibrate.py` and can fill it into **Godzilla Source Setup**. Select:

- **Official Python** mode;
- a Python environment containing PyTorch and Transformers;
- the official calibrator;
- a non-empty calibration text file;
- the matching Hugging Face model and GGUF;
- output, token limit, device, and attention implementation.

The background job requires explicit confirmation. Existing artifacts are
reused only after strict Godzilla v1 validation.

## Related

- [[Calibration]]
- [[Godzilla KVarN Integration]]
- [[Local UI Workspace|Web Dashboard]]
- [Calibration workflow request, issue #29](https://github.com/aivrar/multi-turboquant/issues/29)
