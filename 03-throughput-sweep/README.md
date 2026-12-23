# Throughput sweep: steady load and a burst (Qwen3-4B-AWQ, vLLM, T4)

Same model (**Qwen3-4B-AWQ**), same **Colab T4 (15 GB)**, fixed shape
(128 tokens in, 64 out). Measured with `vllm bench` and GuideLLM.

## Result

| probe | throughput | latency price |
|---|---|---|
| Offline ceiling (`vllm bench throughput`) | 8.30 req/s, 531 out tok/s | n/a (no serving) |
| Flood, 64 concurrent (`vllm bench serve`) | 512.73 out tok/s (peak 960) | P99 TTFT **3.58 s**, P99 ITL 870 ms |
| Steady load (GuideLLM) | 0.9 to 3.25 req/s | mean TTFT 105 to 128 ms, mean ITL 16 to 26 ms |
| Unlimited load (GuideLLM `throughput`) | 213 requests finished in 60 s, 499 did not | mean TTFT **24 s** for the finished ones |

**I did not find the knee.** TTFT was still flat at 3.25 req/s, the highest steady rate
tested, and a burst of 64 finished at 8 req/s. The sweep stopped there because GuideLLM
spaces its steady rates below the request rate of the unlimited-load run, and that run
counted only requests that finished inside its 60 s window.

## Serving vs offline

With 64 requests at once, serving over HTTP reached 512.73 tok/s against 531.08 offline,
about 3.5% lower. At lower request rates, output follows the load I sent: 2.95 req/s x 64
tokens is about 190 tok/s. An earlier version of this page called that a 60% cost of
serving. That was wrong.

## Limits

- Single run per probe, warmed engine, one Colab T4
- Console TTFT/ITL from GuideLLM are means; p99s come from `bench serve`
  (P99 TTFT 3.58 s, P99 TPOT 113 ms at 64-way flood)
- Runs used the model default `max-model-len` 40960 (KV capacity 71,504 toks);
  at 192 toks/req this doesn't bind, but note it for reproduction
- HF requests were unauthenticated (rate limits didn't bite; model was cached)

## Run it

1. Open `throughput_sweep_qwen3-4b-awq_t4.ipynb` on Colab (T4 GPU runtime)
2. A Hugging Face token is optional. The saved run did not use one
3. Run top to bottom: offline ceiling → serve → GuideLLM sweep → bench cross-check
4. Kill leftover servers between runs: `!pkill -9 -f vllm` (one model per GPU)

## Files

- `throughput_sweep_qwen3-4b-awq_t4.ipynb`: the notebook with all outputs
- `benchmarks_guidellm_sweep.csv`: raw GuideLLM sweep (per-level TTFT/latency percentiles)
- `bench_serve_flood_64.csv`: flood cross-check as a readable table (raw `--save-result` JSON beside it)
