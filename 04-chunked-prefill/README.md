# Chunked prefill on an overloaded server (Qwen3-4B-AWQ, vLLM, T4)

Serving **Qwen3-4B-AWQ** with **vLLM (V1 engine)** on a free Colab **T4 (15 GB)**.
Comparing monolithic prefill (`--no-enable-chunked-prefill`) against chunked prefill (vLLM V1 default) under mixed prefill and decode traffic.

## Result

`vllm bench serve`, 32 requests at 2 per second, 1,024 tokens in and 64 out:

| | Chunked prefill off | On (default) |
|---|---|---|
| P99 ITL | 6,123 ms | 1,511 ms |
| Median ITL | 133 ms | 133 ms |
| Mean ITL | 287 ms | 290 ms |
| P99 TTFT | 15.9 s | 11.4 s |
| Output throughput | 55.0 tok/s | 59.4 tok/s |

P99 fell. Mean ITL changed by 3 ms. This is one run per setting, and
the server was overloaded: it finished about 0.9 requests per second. Raw output:
[bench_serve_output.txt](bench_serve_output.txt), copied from the
[notebook at commit 4e48c6e](https://github.com/Manitchahar/inference-engineering/blob/4e48c6e2d540f94b1e4ae15ca3f7e494555cb54e/04-chunked-prefill/chunked_prefill_qwen3_t4.ipynb).

## Correction, December 2026

This page used to claim a 31x shorter freeze, from 2,701 ms to 86 ms. I have withdrawn it. In
the saved output of that single-stream probe, the worst gap is 86.65 ms with chunking off and
85.99 ms with it on. The comparison cell hard-coded the baseline as `worst_no = 2700.96`. That cell
prints it, but no saved measurement shows it. The probe was also weak: it sent four identical long prompts with prefix caching on, so a
repeat run could skip the prefill.

## What probably caused the difference

The flag changes two things. It turns chunking off, and it raises the number of tokens vLLM
may process in one step. For `vllm serve` on a GPU this size, vLLM 0.28 to 0.30 defaults to
2,048 tokens per step with chunking on. With it off, the default rises to the model length,
which is 40,960 here ([source](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/engine/arg_utils.py)).

The benchmark prompts are 1,024 tokens. With chunking on, a step can hold about two of them.
With it off, every waiting prompt can go into one step, and replies already in progress wait
until that step ends. That fits shorter worst gaps with the same mean. I did not save the
server logs that would confirm it, and the notebook does not record the vLLM version.

To test chunking alone, both servers need the same `--max-model-len` and
`--max-num-batched-tokens`.

P99 TTFT was also lower with chunking on, 11.4 s against 15.9 s. I have not tested why.

## Run it

1. Open `chunked_prefill_qwen3_t4.ipynb` on Colab (T4 GPU runtime)
2. Run baseline server: `vllm serve Qwen/Qwen3-4B-AWQ --dtype float16 --no-enable-chunked-prefill`
3. Run the second server: `vllm serve Qwen/Qwen3-4B-AWQ --dtype float16`
4. Run this against each server: `vllm bench serve --model Qwen/Qwen3-4B-AWQ --dataset-name random --random-input-len 1024 --random-output-len 64 --num-prompts 32 --request-rate 2`

The notebook now starts its second server with different flags (`--max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-batched-tokens 512`). Those did not produce the table above.

## Files

- `bench_serve_output.txt`: raw `vllm bench serve` results behind the table
- `chunked_prefill_qwen3_t4.ipynb`: the notebook after later edits. Its last benchmark shows 32 failed requests because the server had been stopped, so use the file above for the results
