# How KV Cache Compression Works

### The KV cache

During text generation, a transformer model computes attention over all previous tokens. The Key and Value projections for each token are cached so they don't need to be recomputed. This is the KV cache.

For each token, the KV cache stores:

```
K cache: [num_layers x num_kv_heads x head_dim] values (float16 = 2 bytes each)
V cache: [num_layers x num_kv_heads x head_dim] values (float16 = 2 bytes each)
```

For a typical 32B model (64 layers, 8 KV heads, 128 head_dim):

```
Per token: 2 x 64 x 8 x 128 x 2 bytes = 262 KB
At 8K context: 262 KB x 8192 = 2.0 GB
At 32K context: 262 KB x 32768 = 8.2 GB
With 8 agents at 8K each: 2.0 GB x 8 = 16.2 GB
```

### Two approaches to compression

**Quantization** (TurboQuant, TCQ, IsoQuant, PlanarQuant): Reduce the precision of each cached value. Instead of 16 bits per value, store 2-4 bits. Every token is kept, but at lower precision.

**Token eviction** (TriAttention): Keep fewer tokens in the cache. Instead of 32K tokens at full precision, keep only the 4K most important ones. The precision stays high, but unimportant tokens are discarded.

**Combined mode**: Apply both. Evict unimportant tokens, then compress the survivors. This multiplies the savings.

### The math behind each method

**Walsh-Hadamard Transform (TurboQuant)**: Rotates each head vector using a 128-dimensional butterfly network, separates high-variance dimensions from low-variance ones, and quantizes each group at different precision. O(d log d) complexity.

**Quaternion Rotation (IsoQuant)**: Applies 4D isoclinic rotations (from Clifford algebra) to groups of 4 dimensions, then uniform-quantizes. Simpler than WHT with O(d) complexity and no calibration needed.

**Givens Rotation (PlanarQuant)**: Applies 2D rotations to pairs of dimensions using golden-angle-spaced angles, then uniform-quantizes. The simplest method, with O(d) complexity.

**Trellis Coded Quantization (TCQ)**: Replaces TurboQuant's nearest-centroid assignment with Viterbi-optimal path selection through a trellis. Same compression ratio, better quality.

**Trigonometric Frequency Scoring (TriAttention)**: Scores token importance by analyzing the frequency spectrum of pre-RoPE key vectors via DFT. Low-scoring tokens are evicted from the cache entirely.