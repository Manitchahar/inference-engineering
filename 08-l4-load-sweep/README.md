# Load sweep on an L4 (Qwen2.5-7B in FP8, vLLM)

How does serving more requests at once affect total output and the gap between tokens for each reader?

## Result

GuideLLM ran for 45 seconds per level. I requested 256 input tokens. GuideLLM reported a median of 285 input and 128 output tokens per completed request.

| Load | Requests finished per second | Requests in progress, mean | Output, all requests | Mean ITL | Mean TTFT | P95 TTFT |
|---|---|---|---|---|---|---|
| One at a time | 0.2 | 1.0 | 29 tok/s | 34 ms | 76 ms | 77 ms |
| 1.59 req/s | 1.4 | 7.4 | 193 tok/s | 37 ms | 135 ms | 152 ms |
| 2.96 req/s | 2.6 | 15.0 | 357 tok/s | 41 ms | 141 ms | 159 ms |
| 4.32 req/s | 3.7 | 24.7 | 516 tok/s | 47 ms | 146 ms | 166 ms |
| 5.69 req/s | 4.8 | 38.3 | 668 tok/s | 56 ms | 159 ms | 182 ms |
| Target concurrency 512 | 5.7 | 509.9 | 839 tok/s | 205 ms | 7,884 ms | 15,790 ms |

[Raw GuideLLM output](guidellm_output.txt). GuideLLM could not estimate confidence intervals for the first two P95 TTFT values because the samples were small.

From one request at a time to 5.69 per second, total output went from 29 to 668 tok/s, and mean ITL from 34 to 56 ms.

**How to read the overload run.** GuideLLM targeted 512 concurrent requests. Of 768 requests, 256 finished and 512 were incomplete at cutoff. The 205 ms mean ITL and 7.9 s mean TTFT describe only the 256 that finished. The 839 tok/s includes partial replies, calculated as (32,768 + 4,983) / 45. The run summary does not tell us how many requests the engine scheduled at once.

**Where is the steady load limit?** At 5.69 req/s, 214 of 257 requests finished in the window. The 43 left in flight are close to what the mean latency predicts (5.69 requests/s × 7.3 s ≈ 42). That is consistent with a stable queue, but a single 45-second window cannot establish it. I did not test a higher constant rate.

## Limits

- One run per level, one GPU, one model and one prompt length.
- The table groups the constant rates together. GuideLLM ran the overload test second, before those four rates.
- The notebook installed the latest available vLLM without recording its version.

I discarded a sweep from 9 December. An old server was still holding GPU memory, so the new one had 25,280 tokens of KV cache. A clean start gets 182,272.

## Run it

1. Open [the notebook](guidellm_sweep_qwen2.5-7b_l4.ipynb) in a fresh Colab L4 runtime. Setup changes installed packages and stops existing vLLM processes.
2. Check that `nvidia-smi` shows 0 MiB in use before you start the server
3. Run the cells in order

## Files

- `guidellm_sweep_qwen2.5-7b_l4.ipynb`: the sweep, run on 16 December 2026. I removed about 1 MB of progress bars from its output
- `guidellm_output.txt`: the GuideLLM command and tables
