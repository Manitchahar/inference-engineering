# Quantization on vLLM: AWQ 4-bit vs fp16 (Qwen3-4B, T4)

Same model (**Qwen3-4B**), same **Kaggle T4 (15 GB)**, same 3 prompts: once in **fp16**, once as official **Qwen3-4B-AWQ** (4-bit, auto-detected).

## Result

| | fp16 | AWQ-4bit |
|---|---|---|
| Weights | 7.56 GiB | 2.5 GiB (3x smaller) |
| KV cache room | 4.0 GiB / 29k toks / 14x concurrency | 9.0 GiB / 65k toks / 32x concurrency |
| Output, 3 prompts at once | 70 tok/s | 64 tok/s |
| Quality | not measured | not measured |

AWQ left 2.25x the KV cache room on the same GPU. It did not make this run faster.

## Why there was no speedup

I don't know yet. I did not profile it. Both runs used `enforce_eager=True`, which turns off CUDA graphs, and a step took about 43 ms in fp16 and 47 ms with AWQ. Three prompts in eager mode cannot establish whether AWQ improves decoding speed under load.

**Correction:** an earlier version said real speedups need W8A8 on Ada or newer. That is true for FP8. vLLM lists INT8 W8A8 as supported on Turing GPUs such as the T4. I have tested neither.

## Limits

- One run per model (warmed engine, single timed pass each)
- Both runs hit the 200-token cap (600 tokens total per model)
- Raw prompts, no chat template, no quality score. Both models fall into repetition on at least one of the three prompts
- Timed with `time.time()` around `llm.generate`, so the rate includes prefill

## Run it

1. Open `awq_vs_fp16_qwen3-4b_t4.ipynb` on Kaggle (GPU T4 x2, Internet ON)
2. In a fresh runtime, remove `del llm` from the AWQ cell, or it stops with a NameError. The saved run did fp16 first, then AWQ
3. Read the weights and KV numbers from the engine log

## Files

- `awq_vs_fp16_qwen3-4b_t4.ipynb`: full lab notebook (both runs + outputs)