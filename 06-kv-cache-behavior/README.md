# Lab 06: KV Cache Behavior, Pressure & Preemption

Serving **Qwen3-4B-AWQ** with **vLLM (V1 engine)** on a free Colab **T4 (16 GB)**.
Measuring KV-cache memory scaling with context and concurrency, then pushing past the cache limit to observe preemption.

## The formula (Lesson 0002)

```
KV bytes = 2 × n_layers × n_kv_heads × head_dim × seq_len × batch × bytes_per_element
```

For Qwen3-4B (FP16):
- 2 × 36 layers × 8 KV heads × 128 head dim × 2 bytes = **144 KB per token**
- Each vLLM block (16 tokens) = **2.25 MB**

## Context vs. concurrency — the fundamental trade-off

On a T4 (16 GB):
- Model weights (Qwen3-4B-AWQ): ~2.5 GB
- CUDA runtime: ~1.5 GB
- Available for KV cache: ~11.0 GB ≈ **71,500 tokens** at FP16

| Context length | Max concurrent users | Why |
|---|---|---|
| 512 tokens (short chat) | ~140 | Small cache per sequence |
| 1,024 tokens (RAG chunk) | ~70 | 2× the cache per sequence |
| 4,096 tokens (long doc) | ~17 | 8× the cache per sequence |

**The same GPU serves 140 users at short context but only 17 at long context.**
This is the #1 interview question for inference engineering roles.

## Experiment design

Server launched with **`--gpu-memory-utilization 0.6`** (~9 GB total, ~6.5 GB for KV cache ≈ 45,000 tokens).
Phase 3 (24 × 2048 = 49,152 tokens) deliberately **exceeds** this capacity.

| Phase | Workload | Total KV demand | Expected state |
|---|---|---|---|
| **1. Low Pressure** | 8 × 256 tokens | 2,048 tokens (~5%) | Comfortable, smooth decode |
| **2. Knee Saturation** | 16 × 1024 tokens | 16,384 tokens (~47%) | High throughput, latency climbing |
| **3. Exhaustion** | 24 × 2048 tokens | 49,152 tokens (~136%) | **Preemption**: scheduler frees a victim's KV blocks and requeues it |

## Measured Results (Colab T4, Qwen3-4B-AWQ)

Server allocated: **34,656 tokens** (4.76 GiB available KV cache memory).

**Why 34.6k and not the ~45k predicted:** the 6.5 GB estimate only subtracted weights and CUDA context. vLLM also reserves peak activation memory from its profiling run and, by default since v0.21, CUDA graph memory. The engine log says it directly: `--gpu-memory-utilization=0.6` behaved like `0.5692`. What was left, 4.76 GiB ÷ 144 KB/token, is exactly the 34,656 tokens it reported.

| Phase | Concurrency | Context | Total Output | Mean Latency | P99 Latency | GPU KV Usage | APC Hit Rate |
|---|---|---|---|---|---|---|---|
| **1. Low Pressure** | 8 | 256 | **304.3 tok/s** | 1,673 ms | 1,682 ms | ~5.8% | 84.8% |
| **2. Knee Saturation** | 16 | 1,024 | **254.0 tok/s** | 4,009 ms | 4,031 ms | ~12.3% | 97.1% |
| **3. High Concurrency** | 24 | 2,048 | **165.0 tok/s** | 18,535 ms | 18,615 ms | 14.2% | **98.0%** |

### Key Discoveries from the Run:
1. **Static VRAM Pool (`GPU Δ = 0 MB`)**: `nvidia-smi` remained flat at 8,501 MiB because vLLM allocates all blocks upfront. External node monitoring will never see KV cache pressure; it must be pulled from internal engine metrics.
2. **Prefix Caching Masking**: Identical prompts across concurrent requests triggered a **98.0% APC hit rate**, collapsing 49,152 prompt tokens down to 2,048 shared tokens + 3,072 decode tokens = **5,120 total tokens (14.7% of cache)**. To observe preemption, prompts must be unique per request or prefix caching must be disabled.

## Interview soundbite

> "KV cache memory scales as O(context × concurrency). For Qwen3-4B at FP16, each token costs 144 KB. A T4 with 11 GB of KV budget can serve 140 users at 512-token context but only 17 at 4K. When the cache fills, vLLM's scheduler preempts: it frees the newest requests' KV blocks and puts them back in the queue, then recomputes their prefill when blocks free up (V1 uses recompute, not CPU swap). Latency spikes, but the server degrades gracefully instead of crashing."

## Reproduce ($0)

1. Open `kv_cache_pressure_t4.ipynb` on Colab or Kaggle (T4 GPU runtime)
2. Run cells in order (Cell 3 starts the server, takes 1-2 min to load model)
3. Record your numbers and compare to the predictions
4. Read `vllm_server.log` for preemption and cache state events

## Files

- `kv_cache_pressure_t4.ipynb` — full lab notebook (formula prediction, server setup, 3 workload phases, summary)
- `README.md` — this file
