# Prompt order and the prefix cache (Qwen2.5-7B in FP8, vLLM, L4)

Where should an agent put the current time and ticket ID? I sent 60 synthetic support requests twice. All shared 50 policy rules. For each request, I moved the line containing both the timestamp and ticket ID from one side of the rules to the other. The question stayed last.

```text
Ticket first                         Rules first
06:24:17 | Ticket #1017              50 shared rules
50 shared rules                      06:24:17 | Ticket #1017
Customer question                    Customer question
```

## Result

`vllm bench serve`, 60 requests per layout, concurrency capped at 8, about 2,550 tokens in and 64 out:

| | Ticket details first | Rules first |
|---|---|---|
| Prompt tokens reused from the cache | 0 of 152,990 | 147,264 of 152,990 (96.3%) |
| Requests per second | 1.18 | 3.02 |
| Time for all 60 | 50.6 s | 19.9 s |
| Mean TTFT | 1,702 ms | 206 ms |
| P99 TTFT | 3,897 ms | 573 ms |
| Mean ITL | 77 ms | 36 ms |
| P99 ITL | 446 ms | 38 ms |
| Output | 76 tok/s | 193 tok/s |

Raw output: [bench_serve_output.txt](bench_serve_output.txt). The reuse numbers come from vLLM's own counters, `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries`, read before and after each run.

## Why

vLLM caches the prompt in blocks. It identifies each block by its own tokens and everything before them ([design notes](https://docs.vllm.ai/en/latest/design/prefix_caching.html)). If the first block changes, no later block can match, even when its text is the same.

The total matches 59 × 2,496 tokens. That would be 156 blocks per repeat if each block held 16 tokens. I did not record the block size or per-request hits.

## Limits

- I ran the rules-first layout first, then the ticket-first layout on the same server. I did not repeat the runs in reverse order.
- The timestamp and ticket ID moved together. This test cannot separate their effects.
- I set `--max-concurrency 8`. The result describes that client limit. I did not measure maximum capacity.
- All prompts shared the same 50 rules and replies were only 64 tokens long. Less overlap or longer replies could change the benefit.
- The notebook installed the latest available vLLM without recording its version.

## Run it

1. In a fresh, disposable runtime, open [the notebook](prompt_order_qwen2.5-7b_l4.ipynb) on Colab with an L4. FP8 needs a newer GPU than the free T4.
2. Run the cells in order. Setup changes installed packages and stops existing vLLM processes. The second cell writes both prompt files.

## Files

- `prompt_order_qwen2.5-7b_l4.ipynb`: the notebook as it ran on 18 December 2026
- `bench_serve_output.txt`: the commands and results behind the table
