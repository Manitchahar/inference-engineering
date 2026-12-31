"""Run the four setups in alternating order, then print speed and word errors.

python run.py OUT_DIR [ROUNDS] [FILES_AT_ONCE]     measure (defaults: 3 rounds, 8 files)
python run.py --report DIR                         recompute the table from saved results
Speed is wall_s from the Rust harness: all 73 clips, model already loaded, one warmup clip.
"""
import json, pathlib, statistics, subprocess, sys

here = pathlib.Path(__file__).parent


def words(s):
    for c in "-\u2013\u2014":
        s = s.replace(c, " ")
    w = ("".join(c for c in p if c.isalnum() or c == "'").strip("'").upper() for p in s.split())
    return [x for x in w if x]


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def report(d):
    groups = {}
    for f in sorted(pathlib.Path(d).glob("*_r*.json")):
        groups.setdefault(f.stem.rsplit("_r", 1)[0], []).append(json.loads(f.read_text(encoding="utf-8")))
    print(f"{'setup':<18}{'median':>8}{'min':>8}{'max':>8}  word errors")
    for name, runs in groups.items():
        x = [r["audio_s"] / r["wall_s"] for r in runs]
        text = {json.dumps([u["hyp"] for u in r["utterances"]]) for r in runs}
        pairs = [(words(u["ref"]), words(u["hyp"])) for u in runs[0]["utterances"]]
        n, e = sum(len(a) for a, _ in pairs), sum(edits(a, b) for a, b in pairs)
        print(f"{name:<18}{statistics.median(x):>8.1f}{min(x):>8.1f}{max(x):>8.1f}  {e} of {n} ({100 * e / n:.1f}%)"
              + ("" if len(text) == 1 else "  TEXT CHANGED BETWEEN RUNS"))


if sys.argv[1] == "--report":
    report(sys.argv[2])
    raise SystemExit
out = pathlib.Path(sys.argv[1])
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
files = sys.argv[3] if len(sys.argv) > 3 else "8"
out.mkdir(parents=True)
exe = next(p for p in (here / "bench/target/release").glob("tinyasr_bench*") if p.suffix in ("", ".exe"))
one, many = ["--mode", "sequential", "--threads", "4"], ["--mode", "multi_shared", "--threads", "1", "--workers", files, "--lpt"]
setups = {"1file_4t": one, f"{files}files_1t": many, f"{files}files_1t_direct": many + ["--direct"], "1file_4t_direct": one + ["--direct"]}
for r in range(1, rounds + 1):
    for name in list(setups)[:: 1 if r % 2 else -1]:
        subprocess.run([exe, *setups[name], "--beam", "4", "--tzf", here / "models/en-ru-uk.tzf", "--vad", here / "models/silero_vad.onnx",
                        "--manifest", here / "clips/manifest.tsv", "--out", out / f"{name}_r{r}.json"], check=True)
report(out)
