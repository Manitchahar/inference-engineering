# Lab 06: KV cache sizing, and a preemption test that failed

Serving **Qwen3-4B-AWQ** with **vLLM (V1 engine)** on a free Colab **T4 (16 GB)**.
I predicted the KV cache size, compared it with what vLLM allocated, then tried to overfill it to force preemption. Preemption never happened: the prompts were identical, so the prefix cache shared their blocks and the highest sampled usage was 14.2%.

## The formula

```
KV bytes = 2 × n_layers × n_kv_heads × head_dim × seq_len × batch × bytes_per_element
```

For Qwen3-4B (FP16):
- 2 × 36 layers × 8 KV heads × 128 head dim × 2 bytes = **144 KiB per token**
- Each vLLM block (16 tokens) = **2.25 MiB**

## Context against concurrency

On a T4 (16 GB):
- Model weights (Qwen3-4B-AWQ): ~2.5 GiB
- Available for KV cache: 9.82 GiB = **71,504 tokens** at FP16, from the engine log in [Lab 03](../03-throughput-sweep/) at vLLM's default 0.92 memory utilization

| Context length | Max concurrent users | Why |
|---|---|---|
| 512 tokens (short chat) | ~140 | Small cache per sequence |
| 1,024 tokens (RAG chunk) | ~70 | 2× the cache per sequence |
| 4,096 tokens (long doc) | ~17 | 8× the cache per sequence |

By this arithmetic, the same GPU has room for 140 users at short context but only 17 at long context.

## Experiment design

Server launched with **`--gpu-memory-utilization 0.6`** (~9 GB total, ~6.5 GB for KV cache ≈ 45,000 tokens).
Phase 3 (24 × 2048 = 49,152 tokens) was meant to **exceed** this capacity. The plan below is what I expected, not what happened.

| Phase | Workload | Total KV demand | Expected state |
|---|---|---|---|
| **1. Low Pressure** | 8 × 256 tokens | 2,048 tokens (~5%) | Comfortable, smooth decode |
| **2. Knee Saturation** | 16 × 1024 tokens | 16,384 tokens (~36%) | High throughput, latency climbing |
| **3. Exhaustion** | 24 × 2048 tokens | 49,152 tokens (~109%) | **Preemption**: scheduler frees a victim's KV blocks and requeues it |

## Measured Results (Colab T4, Qwen3-4B-AWQ)

Server allocated: **34,656 tokens** (4.76 GiB available KV cache memory).

**Why 34.6k and not the ~45k predicted:** the 6.5 GB estimate only subtracted the weights. vLLM also reserves peak activation memory from its profiling run and, by default since v0.21, CUDA graph memory. The log shows the CUDA graph part: `--gpu-memory-utilization=0.6` behaved like `0.5692`, about 0.45 GiB on this card. The whole shortfall is about 1.42 GiB, and the log does not break down the rest. The allocation checks out. 34,656 tokens × 144 KiB/token is 4.76 GiB after rounding.

| Phase | Requests | Prompt tokens each | Output tokens each | Output | Mean latency | P99 latency |
|---|---|---|---|---|---|---|
| 1 | 8 | 198 | 64 | 304.3 tok/s | 1,673 ms | 1,682 ms |
| 2 | 16 | 788 | 64 | 254.0 tok/s | 4,009 ms | 4,031 ms |
| 3 | 24 | 1,576 | 128 | 165.0 tok/s | 18,535 ms | 18,615 ms |

The prompts came out shorter than planned because the load generator cut them by characters. The token counts here come from the usage vLLM returned. Latency is whole-request time from a Python client, one saved run per phase.

The highest KV usage in the server log was 14.2%, with 24 requests running. The log samples every 10 seconds and caught no running requests in phases 1 and 2. The prefix cache hit rate had reached 98.0% by the end. vLLM reports it over recent requests, not per phase. No preemption was logged.

An earlier version of this table listed KV usage for each phase. The Phase 1 value was my prediction, and the Phase 2 value came from a log line with 24 requests running.

### Two things I learned
1. **`nvidia-smi` cannot see cache pressure**: it stayed at 8,501 MiB in every phase, because vLLM reserves the whole pool at startup. Watch the engine's own KV usage metric instead.
2. **Identical prompts hid the pressure**: all 24 requests shared one 1,576-token prompt, so the cache held about 1,576 + 24 × 128 = 4,648 tokens, or 13.4% of the pool. To force preemption, make each prompt unique from the first token or turn prefix caching off.

## Run it

1. Open `kv_cache_pressure_t4.ipynb` on Colab or Kaggle (T4 GPU runtime)
2. Run cells in order (Cell 3 starts the server, takes 1-2 min to load model)
3. Record your numbers and compare to the predictions
4. Read `vllm_server.log` for preemption and cache state events

## Files

- `kv_cache_pressure_t4.ipynb`: the notebook as it ran. Its printed takeaway 3 is wrong: vLLM V1 frees a preempted request's blocks and recomputes them later. It does not move them to the CPU
