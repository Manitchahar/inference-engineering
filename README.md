# Inference Engineering

Hands-on labs in LLM and speech inference: serving, caching, quantization, throughput.  
Follow live runs and notes on X: **[@manitchahar](https://x.com/manitchahar)**

Labs 01 to 08 run on one GPU, a T4 or an L4 on Colab or Kaggle. Lab 09 runs on a laptop CPU. Each lab links its code and raw output.
Labs 01 to 08 report one run per setting. Lab 09 uses three runs for its main comparison and eight rounds for the [CPU tuning follow-up](09-tinyasr-cpu/cpu-followup/).

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="05-kv-preemption-fp8/"><img src="05-kv-preemption-fp8/kv_preemption_fp8_chart.png" alt="Lab 05: 14 of 48 requests stalled with BF16 KV cache vs 0 with FP8 KV cache" /></a><br />
      <strong><a href="05-kv-preemption-fp8/">Lab 05 — KV-cache preemptions &amp; FP8 KV</a></strong>: BF16 hit 15 preemptions (77.3 s P99 E2EL); FP8 dropped evictions to 0 (46.7 s) while P99 ITL stayed flat at 42.8 ms in both.
    </td>
    <td width="50%" valign="top">
      <a href="09-tinyasr-cpu/"><img src="09-tinyasr-cpu/chart_threads.png" alt="Lab 09: TinyASR from 9x to 55x real time on a 2019 laptop CPU" /></a><br />
      <strong><a href="09-tinyasr-cpu/">Lab 09 — TinyASR on a 2019 laptop CPU</a></strong>: 73 short clips went from 9× to 55× real time by running 1 thread per file and skipping redundant pause checks (161 → 73 encoder runs).
    </td>
  </tr>
</table>

## Labs

| # | Lab | Result |
|---|---|---|
| 01 | [Prefix caching on vLLM (Qwen3-4B, T4)](01-prefix-cache-t4/) | Eight prompts with a shared ~600-token prefix: 1.56 s cold, 0.21 s warm |
| 02 | [Quantization: AWQ-4bit vs fp16 (Qwen3-4B, T4)](02-quantization-awq/) | Weights 7.56 to 2.5 GiB, 2.25× KV room, no speedup in eager mode |
| 03 | [Throughput sweep: steady load and a burst (Qwen3-4B-AWQ, T4)](03-throughput-sweep/) | Mean TTFT about 128 ms at 3.25 req/s, the highest steady rate tested; a burst of 64 ran at 513 tok/s with 3.6 s P99 TTFT |
| 04 | [Chunked prefill on an overloaded server (Qwen3-4B-AWQ, T4)](04-chunked-prefill/) | P99 ITL was 6.1 s off and 1.5 s on. The flag also changed the token budget per step. |
| 05 | [KV-cache preemptions and FP8 KV cache (Qwen2.5-7B, L4)](05-kv-preemption-fp8/) | Pinned 1.5 GiB KV cache: BF16 (28,032 tok) hit 99.8% with 15 preemptions, and 14 of 48 requests took 52–78 s (77.3 s P99 E2EL); FP8 KV (56,128 tok) dropped evictions to 0 and P99 E2EL to 46.7 s |
| 06 | [KV cache sizing (Qwen3-4B-AWQ, T4)](06-kv-cache-behavior/) | Predicted ~45,000 tokens of KV cache, got 34,656; identical prompts hit the prefix cache, so preemption never triggered |
| 07 | [Prompt order and the prefix cache (Qwen2.5-7B, L4)](07-prompt-order/) | Moving the timestamp and ticket ID below 50 shared rules raised the cache hit rate from 0 to 96.3%, and throughput from 1.18 to 3.02 req/s with concurrency capped at 8 |
| 08 | [Load sweep on an L4 (Qwen2.5-7B)](08-l4-load-sweep/) | 29 tok/s for one request at a time, 668 tok/s at 5.69 req/s; the token gap grew from 34 to 56 ms |
| 09 | [TinyASR on a laptop CPU (Ryzen 5 3550H)](09-tinyasr-cpu/) | 73 short clips went from 9x to 55x real time: one thread per file, then one encoder run per clip instead of 161 in total. Word errors 7.9% to 7.7% |

## Method

The notebooks record the original runs. Check each lab’s limits before comparing results.

- Labs 03, 04, 05, 07 and 08 include results from the vLLM CLI or GuideLLM.
- Labs 01, 02 and 06 include earlier client-side timings. Use these as observations about those experiments.
- Lab 04 documents a withdrawn claim and links the saved output behind the corrected table.
