# KV-cache preemptions and FP8 KV cache (Qwen2.5-7B in FP8, vLLM 0.35.0, L4)

What happens when 32 active requests outgrow the KV cache mid-generation, and does compressing KV cache from BF16 to FP8 stop the evictions?

I pinned KV cache memory to **1.5 GiB** (`--kv-cache-memory-bytes 1610612736`), turned off prefix caching (`--no-enable-prefix-caching`), and ran the exact same 48-prompt benchmark (`512` input tokens, `1,024` output tokens, `--ignore-eos`, concurrency `32`) twice: once with default **BF16 KV (`auto`)** and once with **FP8 KV (`--kv-cache-dtype fp8`)**.

![Time to finish each of 48 requests. With BF16 KV cache, 14 took 52 to 78 seconds. With FP8 KV cache, none took more than 47 seconds.](kv_preemption_fp8_chart.png)

Each column is one request, sorted by time to finish (`latencies` in the raw JSON). With BF16 KV, 34 requests took 45–47 s and 14 took 52–78 s. With FP8 KV, all 48 took 39–47 s.

## Result

`vllm bench serve`, 48 prompts (`24,576` input tokens, `49,152` output tokens), `--max-concurrency 32`, `--request-rate inf`, `--seed 42`, `--temperature 0`:

| | A1: BF16 KV (`auto`) | B1: FP8 KV (`fp8`) |
|---|---|---|
| Attention backend | `FLASH_ATTN` (FA2) | `TRITON_ATTN` |
| KV cache capacity (1.5 GiB) | 28,032 tokens (`13.69×`) | 56,128 tokens (`27.41×`) |
| Preemptions (`vllm:num_preemptions_total`) | **15** | **0** |
| Requests slower than 50 s | **14 of 48** | **0 of 48** |
| Peak KV cache usage (10s log ticks) | **99.8%** | **76.7%** |
| Peak waiting requests (10s log ticks) | 15 | 0 |
| Benchmark duration | 92.99 s | 84.12 s |
| Output throughput | 528.6 tok/s | 584.3 tok/s (+10.5%) |
| Mean / P99 TTFT | 2,235 / 3,413 ms | 2,008 / 3,907 ms |
| Mean / P99 TPOT | 48.6 / 72.7 ms | 40.5 / 43.0 ms (-40.8% P99) |
| Mean / P99 ITL | **48.6 / 42.8 ms** | 40.5 / 42.8 ms |
| Median / P99 End-to-End (E2EL) | 45.9 / **77.3 s** | 45.1 / **46.7 s** (-39.6% P99) |

Raw outputs: [A1_bench.json](A1_bench.json), [B1_bench.json](B1_bench.json), [vllm_A1.log](vllm_A1.log), [vllm_B1.log](vllm_B1.log).

## Why

1. **Why A1 had to preempt:** At admission, `32 × 512 = 16,384` tokens fit inside the `28,032`-token BF16 KV cache (73.2% full at `t=10s`). As those 32 requests decoded toward `1,536` tokens each, peak demand reached `49,152` tokens — overflowing 1.5 GiB. In vLLM V1 (`0.35.0`), preemption is **recompute-only**: vLLM evicts the newest running requests, frees their KV blocks, prepends them to the front of the `waiting` queue, and recomputes their earlier tokens once older requests finish. During the storm (`22:00:44`–`22:01:14`), running requests dropped from `32 → 15` and generation throughput fell from `767.2 → 338.8 tok/s`.
2. **Why Mean ITL (48.6 ms) was higher than P99 ITL (42.8 ms) on A1:** vLLM counted 15 preemptions among `49,152` output tokens. If each one causes one long gap, that is about `0.03%` of the gaps, far below the 1% that P99 leaves out. So P99 ITL looked normal (`42.8 ms`), while Mean ITL (`48.6 ms`), P99 TPOT (`72.7 ms`), P99 E2EL (`77.3 s`) and `vllm:num_preemptions_total` (`15`) showed the problem. I did not save the individual token gaps, so this explanation is inferred from the summary numbers.
3. **Why 15 preemptions but only 14 slow requests:** The log shows 14 preemptions while the first 32 requests were running, and 14 of those 32 were slow. The 15th came during the second wave, where no request took longer than 47.0 s, so it cost little time. The log does not name the preempted requests, so the one-to-one match is inferred.
4. **Why B1 stopped every preemption:** `--kv-cache-dtype fp8` cuts each cached KV value from 2 bytes to 1 byte, doubling capacity in the same 1.5 GiB budget (`28,032 → 56,128` tokens). All 32 requests stayed in memory (`76.7%` peak KV, `0` waiting, `0` preemptions), cutting P99 E2EL from `77.3 s` to `46.7 s`.
5. **Why B1 P99 TTFT was higher (3,907 vs 3,413 ms):** `vllm_B1.log` recorded a one-time Triton JIT compile warning during inference (`kernel_unified_attention`) at `23:44:19`, adding latency to the opening wave.

## Limits

- **Single run per setting:** One run each for A1 and B1; no repeat runs or confidence intervals yet.
- **Two variables changed in B1:** On NVIDIA L4 (Ada, SM 8.9), FlashAttention 2 does not support FP8 KV cache, so B1 switched from `FLASH_ATTN` to `--attention-backend TRITON_ATTN`. Throughput and TTFT reflect both the larger KV budget and the attention backend switch; the `15 → 0` preemption drop is the clean signal.
- **Answer quality not scored:** B1 used uncalibrated FP8 KV (`scale=1.0`, logged as a warning in `vllm_B1.log`). Passing a speed benchmark does not prove accuracy held on long-context recall, math, or tool calling.
- **Artificial memory cap:** Real production runs would not cap KV cache to 1.5 GiB or disable prefix caching; both flags were set to force preemptions cleanly on a single L4.
- **Other knobs not yet run:** Capping `--max-num-seqs 16` (Run C) and testing `--max-num-batched-tokens 512` (Run D) were left as follow-up runs.

## Run it

1. Open [the notebook](kv_preemption_fp8_qwen2.5-7b_l4.ipynb) on Google Colab with an **NVIDIA L4** GPU and `vllm==0.35.0`.
2. Notice `VLLM_USE_FLASHINFER_SAMPLER=0` is set to avoid slow FlashInfer `ninja` JIT compilation on Colab L4.
3. Run A1 (BF16 KV) and B1 (FP8 KV) in order.

## Files

- `kv_preemption_fp8_qwen2.5-7b_l4.ipynb`: executed Colab notebook from 29–30 December 2026
- `A1_bench.json`: raw `vllm bench serve` JSON output for Baseline A1 (BF16 KV)
- `B1_bench.json`: raw `vllm bench serve` JSON output for Run B1 (FP8 KV)
- `vllm_A1.log`: full vLLM server log for A1 (KV capacity, 10s usage ticks, preemption storm)
- `vllm_B1.log`: full vLLM server log for B1 (FP8 warning, `TRITON_ATTN`, 56,128-token KV capacity, 0 preemptions)
- `kv_preemption_fp8_chart.png`: time to finish each request, drawn from `latencies` in the two raw JSONs
