# One compiler flag beat my AVX2 patch in 7 of 8 rounds

I tried to speed up the [55× batch setup](../) on my Ryzen 5 3550H. I changed how the code does the maths, then tried a single Rust compiler setting. The setting usually won. The gains were small enough that I kept the original build.

![Median throughput gain over the original build. CPU flag 2.0%, both changes 1.2%, math patch 0.6%.](chart.png)

## What changed

- **CPU flag.** I set `RUSTFLAGS="-C target-cpu=znver1"` for the whole Rust build. The baseline already uses optimized kernels at runtime.
- **Math patch.** I rewrote the Swoosh activation to process eight values at a time with AVX2. [The patch](math.patch) also changes how several other loops use vector instructions. This test measures those changes together.
- **Both.** I built the patched code with the same flag.

The baseline is a fresh build with neither change. All four builds include the earlier [direct decode patch](../skip_checks.patch). The earlier 55× result came from another session. Every comparison below uses the baseline measured in the same round.

## Four builds, eight rounds

| Build | Median batch time | Median speed | Median gain vs. baseline | Wins vs. baseline | Median clip p95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 8.55 s | 56.31× | — | — | 2.04 s |
| CPU flag | 8.11 s | 59.30× | +2.00% | 7/8 | 2.05 s |
| Math patch | 8.49 s | 56.68× | +0.62% | 5/8 | 2.11 s |
| Both | 8.70 s | 55.28× | +1.16% | 6/8 | 2.11 s |

The headline compares **the flag directly with the math patch**. The flag lost round 1 and won rounds 2 through 8. Its median advantage was 2.05%. The chart compares each build with the baseline. The flag also beat the baseline 7 times, including one win of just 0.007%.

**Did combining them make things worse?** Both changes together beat the flag alone in 3 of 8 rounds. The median difference was −0.20%, with individual differences from −10.89% to +11.72%. These runs cannot tell us whether the changes interfere with each other. Subtracting the two chart bars would give a different answer because each bar is a separate median.

<details>
<summary>All 32 measurements, in multiples of real time</summary>

| Round | Baseline | CPU flag | Math patch | Both |
|---:|---:|---:|---:|---:|
| 1 | 54.40 | 54.40 | 58.40 | 54.88 |
| 2 | 58.18 | 59.22 | 58.77 | 59.01 |
| 3 | 57.44 | 59.39 | 52.33 | 53.37 |
| 4 | 53.68 | 61.37 | 54.96 | 54.69 |
| 5 | 59.84 | 61.17 | 59.98 | 61.72 |
| 6 | 60.16 | 55.19 | 53.82 | 55.16 |
| 7 | 55.18 | 60.79 | 59.85 | 55.40 |
| 8 | 54.79 | 55.41 | 54.27 | 61.91 |

The table rounds to two decimals. The script uses the four decimal places in the Rust output.

</details>

## Retest with just the flag and the baseline

I ran eight more pairs back to back. Each build went first four times. The flag won **5 of 8** with a median paired gain of **1.64%**. In the first pair the baseline dropped to 33.56× while the flag reached 54.86×. Both passed the CPU load check. I kept that pair. Excluding it leaves 4 wins in 7 pairs and a median gain of 0.89%.

The separate speed medians actually went the other way, 57.25× for baseline and 55.26× for the flag. A typical ratio within a pair can differ from the ratio of the two medians. The median clip p95 rose from 2.07 s to 2.18 s. I would not count on a repeatable speedup.

## Method and raw files

- Windows, Ryzen 5 3550H, 4 cores and 8 hardware threads, no GPU. Rust 1.101.0, x86_64-pc-windows-gnu, release, thin LTO, one codegen unit. [Pinned TinyASR source](https://github.com/dkaraush/tinyasr/tree/388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454).
- 73 pre-cut English [LibriSpeech](https://www.openslr.org/12) clips (CC BY 4.0), 481.035 seconds, one speaker. Eight workers share one en-ru-uk model, one thread per file, longest clips first, beam 4. Direct decoding bypasses voice and end-of-turn detection. No live audio or long recordings.
- The [Rust benchmark](../bench/src/main.rs) measures the batch after model load and one warmup clip. Speed is audio seconds divided by batch seconds. Clip p95 is the 70th fastest of 73 processing times, excluding queue time. The table takes its median across runs.
- Within each round, gain is `100 × (candidate speed / comparison speed − 1)`. Take the median of those eight changes. Each build ran twice in each position in the four-way test. We count any positive difference as a win. A win count alone does not establish statistical significance.
- All 48 attempts passed the 15% limit on CPU use by other processes. Every run matched the [earlier direct-mode transcript](../results/laptop_1_to_8_threads/files_skip_8_r1_a1.json) exactly, with 89 word errors over 1,150 reference words.

| Test | Settings and order | Every attempt | Raw files with text | Summary |
|---|---|---|---|---|
| Four builds | [Protocol](results/protocol.json) | [Log](results/attempts.jsonl) | [32 runs](results/) | [All pairings](results/summary.json) |
| Flag retest | [Protocol](confirmation/protocol.json) | [Log](confirmation/attempts.jsonl) | [16 runs](confirmation/) | [Both directions](confirmation/summary.json) |

## Check the numbers without running inference

From this directory, use Python 3.10 or newer. No dependencies or model downloads are needed. The commands read every run, verify run order, transcripts, word errors, timings and load records, and compare the recomputed summaries with the saved JSON.

```sh
python compare.py --report
python compare.py --confirm --report
```

## Repeat the experiment

Use Windows x86-64 on a CPU compatible with the Zen target, Rust with Cargo, Git, Python and uv. Start in **09-tinyasr-cpu**. Skip the clone if the existing TinyASR repo contains the pinned commit. The build script reads the pinned source into a temporary directory and applies both patches there as needed.

```powershell
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr.git tinyasr
uv run --no-project --with pyarrow --with soundfile prepare.py
cd cpu-followup
python build.py
python compare.py --out local/main
python compare.py --confirm --out local/retest
```

Repeat a measurement command to resume with the same binaries. Use a fresh output directory after rebuilding. Add `--report` to verify a completed run. The original protocols include file hashes. The input manifest contains absolute paths, so its hash is specific to the machine. No audio, weights or executables are bundled here.

To redraw [the chart](chart.png) from the saved data, install Node.js, Chrome and Playwright (`npm install --no-save playwright`). Run `node chart.mjs path/to/Inter.woff2` with an Inter variable font. It writes `recreated.png`.
