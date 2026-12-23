# Prefix caching on vLLM: 1.56 s cold, 0.21 s warm (Qwen3-4B, T4)

Serving **Qwen3-4B** with **vLLM (V1 engine)** on a free Colab **T4 (15 GB)**.
8 requests that share a ~600-token system prompt, each with its own question at the end. The engine's throughput line works out to 603 tokens per prompt.

## Result

| | Cold (prefix computed) | Warm (prefix reused) |
|---|---|---|
| Latency | 1.56 s | 0.21 s |
| Prompt tokens/s, cached tokens included | 3,402 | 32,377 |

The warm batch was 7.5x faster. This is one run of each. The warm prompts end in a different question, so only the shared prefix can be reused. I did not compare outputs.

## Method

- `max_tokens=1`: times prefill only, not the model's reasoning output
- Two short generations ran first. The log shows the one-time Triton JIT compile in the first one
- Same engine for both batches, with `temperature=0.0` and `enforce_eager=True`
- Timed with `time.perf_counter()` around `llm.generate`, not with `vllm bench`
- The 8 cold prompts also share the prefix with each other, so the cold batch may already reuse some blocks. I did not record the hit rate
- Prefix caching is **on by default** in vLLM V1 (`enable_prefix_caching=True`); disable only with `--no-enable-prefix-caching`

## What this means for prompts

Put shared instructions before details that change when the task allows it. vLLM can then reuse matching full blocks from the start of the prompt. [Lab 07](../07-prompt-order/) measures this under load.

## Run it

1. Open `prefix_cache_qwen3-4b_t4.ipynb` in Colab (T4 GPU runtime)
2. Run all cells (about 10 minutes in the saved run, mostly download and startup)
3. Compare your COLD vs WARM lines to the table above

## Files

- `prefix_cache_qwen3-4b_t4.ipynb`: full lab notebook (serve + benchmark)