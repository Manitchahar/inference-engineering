"""Speed at 1 to 8 threads, three ways, on all 73 clips. Windows only, because of the load check.
python threads.py DIR [ROUNDS]     with a finished DIR it only recomputes the medians
Rule set before the run, load only, never speed: a run counts only if other programs used at most LIMIT % of the CPU.
Every attempt is saved in attempts.jsonl. Run it again with the same DIR to continue after a stop.
Speed is the harness's own wall_s (model loaded, one warmup clip)."""
import ctypes, json, os, pathlib, random, statistics, subprocess, sys, time
from ctypes import wintypes

here = pathlib.Path(__file__).parent
k32, FT = ctypes.WinDLL("kernel32", use_last_error=True), wintypes.FILETIME
k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FT)] * 4
sec = lambda f: ((f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7


def system_times():
    i, k, u = FT(), FT(), FT()
    if not k32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sec(i), sec(k) + sec(u)  # kernel time includes idle


LIMIT, TRIES, CLIPS = 15, 4, 73
EXE = here / "bench/target/release/tinyasr_bench.exe"
out, rounds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.makedirs(out, exist_ok=True)
log = os.path.join(out, "attempts.jsonl")
rows = [json.loads(l) for l in open(log, encoding="utf-8")] if os.path.exists(log) else []
one = lambda n: ["--mode", "sequential", "--threads", str(n)]
many = lambda n: ["--mode", "multi_shared", "--threads", "1", "--workers", str(n), "--lpt"]
cfg = {**{f"one_file_{n}": one(n) for n in range(1, 9)}, **{f"files_{n}": many(n) for n in range(2, 9)}, **{f"files_skip_{n}": many(n) + ["--direct"] for n in range(1, 9)}}
good = lambda: {(r["round"], r["setup"]): r for r in rows if r["other_load_pct"] <= LIMIT}


def go(name, r, k):
    f = os.path.join(out, f"{name}_r{r}_a{k}.json")
    i0, t0 = system_times()
    p = subprocess.Popen([EXE, *cfg[name], "--max-utts", str(CLIPS), "--beam", "4", "--tzf", here / "models/en-ru-uk.tzf", "--vad",
                          here / "models/silero_vad.onnx", "--manifest", here / "clips/manifest.tsv", "--out", f])
    if p.wait():
        raise SystemExit(f"{name} failed")
    i1, t1 = system_times()
    c, e, kt, u = FT(), FT(), FT(), FT()
    if not k32.GetProcessTimes(int(p._handle), *(ctypes.byref(x) for x in (c, e, kt, u))):
        raise ctypes.WinError(ctypes.get_last_error())
    total = t1 - t0
    d = json.load(open(f, encoding="utf-8"))
    assert len(d["utterances"]) == CLIPS
    rec = {"setup": name, "round": r, "attempt": k, "xrt": d["xrt"], "other_load_pct": round(100 * max(0, total - (i1 - i0) - sec(kt) - sec(u)) / total, 1), "file": os.path.basename(f)}
    rows.append(rec)
    with open(log, "a", encoding="utf-8") as h:
        h.write(json.dumps(rec) + "\n")
    print(r, name, round(rec["xrt"], 2), "other load", rec["other_load_pct"], flush=True)


if len(good()) < rounds * len(cfg):
    i0, t0 = system_times(); time.sleep(8); i1, t1 = system_times()
    busy = round(100 * (1 - (i1 - i0) / (t1 - t0)), 1)
    print("load before the test", busy, flush=True)
    if busy > LIMIT:
        raise SystemExit("laptop is busy: not started")
gave_up = 0
for r in range(1, rounds + 1):
    names = list(cfg)
    random.Random(100 + r).shuffle(names)
    for name in names:
        for _ in range(TRIES):
            if (r, name) in good():
                break
            go(name, r, 1 + sum(x["round"] == r and x["setup"] == name for x in rows))
        if (r, name) not in good():
            gave_up += 1
            if gave_up == 3:
                raise SystemExit("laptop got busy: stopped, run again to continue")
g = good()
missing = [(r, n) for r in range(1, rounds + 1) for n in cfg if (r, n) not in g]
if missing:
    raise SystemExit(f"not finished, run again: {missing}")
text = lambda x: json.dumps([u["hyp"] for u in json.load(open(os.path.join(out, x["file"]), encoding="utf-8"))["utterances"]])
s = {"clips": CLIPS, "beam": 4, "rounds": rounds, "other_load_limit_pct": LIMIT,
     "setups": {n: {"median": statistics.median([g[r, n]["xrt"] for r in range(1, rounds + 1)]), "runs": [g[r, n]["xrt"] for r in range(1, rounds + 1)]} for n in cfg},
     "same_text_file_mode": len({text(x) for x in rows if "skip" not in x["setup"]}) == 1, "same_text_skip": len({text(x) for x in rows if "skip" in x["setup"]}) == 1}
json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2)
print("DONE attempts", len(rows), s["same_text_file_mode"], s["same_text_skip"], {n: round(v["median"], 2) for n, v in s["setups"].items()})
