# TinyASR on a laptop CPU: 9x to 55x real time

[TinyASR](https://github.com/dkaraush/tinyasr) is a small speech recognizer in Rust. I ran it on a 2019 laptop with 73 short clips that were already cut, and looked for what the CPU was waiting for.

The model did not change. I gave each file its own thread, then skipped work these clips didn't need. 8 minutes of audio went from 52 seconds to 9.

**[Follow-up: one compiler flag vs. an AVX2 math patch](cpu-followup/)**. The flag beat the patch in 7 of 8 rounds. The follow-up includes the separate retest and all 48 runs.

![Speed at 1 to 8 threads: 9x by default, 17x with 4 threads on one file, 32x with one file per thread, 55x with the pause checks skipped](chart_threads.png)

## Result

Ryzen 5 3550H (4 cores, 8 threads), Windows 11. 73 LibriSpeech clips, 481 seconds of audio, beam 4. Median of 3 runs in random order. All setups use the same binary.

| Step | Speed | Range | Word errors |
|---|---|---|---|
| 1. Default: 1 thread | 9.3x | 8.9 to 9.3 | 91 of 1,150 (7.9%) |
| 2. 4 threads on one file | 17.2x | 17.0 to 18.2 | 91 of 1,150 (7.9%) |
| 3. 8 files at once, 1 thread each | 32.0x | 30.0 to 33.4 | 91 of 1,150 (7.9%) |
| 4. Step 3 with the pause checks skipped | 55.1x | 55.1 to 55.2 | 89 of 1,150 (7.7%) |

With one file, going past 4 threads gave almost nothing: the best was 17.9x at 5 threads. A run counted only if other programs used at most 15% of the CPU. That rule looks at load, never at speed, and every attempt is in [attempts.jsonl](results/laptop_1_to_8_threads/attempts.jsonl).

### Each change alone

An earlier test on the same laptop, in normal use, so a little slower:

![16x to 31x to 52x real time](chart.png)

| Setup | Speed | Range | Word errors |
|---|---|---|---|
| File mode, 1 file at a time, 4 threads | 15.9x | 14.8 to 17.2 | 91 of 1,150 (7.9%) |
| File mode, 8 files at once, 1 thread each | 29.8x | 29.1 to 30.7 | 91 of 1,150 (7.9%) |
| Checks skipped, 1 file at a time, 4 threads | 30.9x | 28.4 to 34.7 | 89 of 1,150 (7.7%) |
| Checks skipped, 8 files at once, 1 thread each | 52.4x | 50.2 to 56.6 | 89 of 1,150 (7.7%) |

## Why

**Repeated encoder runs.** File mode has to find where sentences end. At a pause it encodes the audio so far and asks an end-of-turn head whether the speaker has finished. If not, it encodes a longer piece later. A Linux build with call counters found 161 encoder runs for the 73 clips ([counts](results/encoder_run_counts.json)). [The patch](skip_checks.patch) adds one function that calls the existing full-context decoder once per clip, so 73 runs. It also skips voice detection.

**Threads waiting for each other.** The model runs as many small steps, and each step waits for its slowest thread. With one file per thread there is much less waiting. The text of the two file-mode setups is identical.

## Limits

- **This is for clips that are already cut.** Long recordings need the checks to find sentence ends. I did not test the patch on them.
- **The text changes.** 43 of 73 clips differ between the two modes, mostly in punctuation. With 73 clips, two fewer errors means "no worse", not "better".
- **More files at once means a longer wait for each file.** 55x is total speed.
- Three runs per setup, English only, one model. Model loading is not timed.

## What didn't work

I also tried guessing the next pieces of a recording and encoding them early on other threads. The text stayed identical, but on a Kaggle CPU it ran up to 17% slower: on a 9-minute recording, 67 of 183 encoder runs were thrown away. [Numbers](results/look_ahead/results.md) and [patch](results/look_ahead/lookahead.patch).

## All 45 setups

I first tried this on a Kaggle CPU (Xeon 2.2 GHz, 4 vCPUs): threads, beam width, build flags, core pinning, buffer pools and files at once. Each dot is one setup, median of 3 runs.

![45 setups: 39 stop at 27x, the five fastest reach 41x to 53x](all_45_setups.png)

Without skipping the checks, nothing passed 27.4x. At beam 4, the steps were 15.1x for one file at a time, 23.5x for 4 files at once, and 41.3x with the checks skipped too. The builds that skip checks also have a changed buffer pool, which gave no clear gain by itself.

Everything is in [results.json](results/kaggle_cpu/results.json). Its word error rates split text a little differently, so they are up to 0.2 points away from the laptop table.

## Run it

Needs Rust, Git, Python and [uv](https://docs.astral.sh/uv/).

```bash
git clone -c core.autocrlf=false https://github.com/dkaraush/tinyasr
git -C tinyasr checkout 388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454
git -C tinyasr apply ../skip_checks.patch
uv run --no-project --with pyarrow --with soundfile prepare.py
cargo build --release --features direct-api --manifest-path bench/Cargo.toml
python run.py out 3 8
```

The last number is how many files run at once. `python run.py --report results/laptop_73_clips` rebuilds the second table from the saved runs.

For the 1 to 8 thread chart (Windows only), run `python threads.py out_threads`. `python threads.py results/laptop_1_to_8_threads` recomputes its medians.

## Files

- `skip_checks.patch`: the change to TinyASR (Apache-2.0, same as the original)
- `bench/`: the Rust harness I used. It has extra modes from other experiments.
- `results/laptop_73_clips/`: every run, with the text of each clip
- `results/laptop_1_to_8_threads/`: every run behind the first chart
- `results/laptop_threads_vs_files/`: an earlier thread test on one 65-second clip
- `results/look_ahead/`: the experiment that was slower
- `results/kaggle_cpu/`: the Kaggle run

Audio and reference text come from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).
