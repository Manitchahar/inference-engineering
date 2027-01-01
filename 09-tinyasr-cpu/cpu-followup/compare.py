"""Verify the published measurements, or repeat them with the Rust benchmark.

python compare.py --report [--confirm]        read only, standard library
python compare.py --out local/run [--confirm] Windows, run or resume
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from time import sleep

from build import BUILDS, HERE, LAB, OUT, PATCH, PIN, sha

# Balanced for position and immediate predecessor within each four-round block.
ORDERS = ["ABDC", "BCAD", "CDBA", "DACB", "CDBA", "ABDC", "DACB", "BCAD"]
CONFIRM = ["AB", "BA", "BA", "AB", "BA", "AB", "AB", "BA"]
LIMIT = 15
MODELS = LAB / "models"
MANIFEST = LAB / "clips/manifest.tsv"
REF = LAB / "results/laptop_1_to_8_threads/files_skip_8_r1_a1.json"
FLAGS = "--mode multi_shared --threads 1 --workers 8 --lpt --direct --max-utts 73 --beam 4 --warmup 1".split()


def norm_tokens(text: str) -> list[str]:
    """bench_s1.rs norm_tokens: split on whitespace and - en/em dashes; keep alnum + apostrophe; trim apostrophes."""
    for ch in ("-", "\u2014", "\u2013"):
        text = text.replace(ch, " ")
    out = []
    for part in text.split():
        w = "".join(c for c in part if c.isalnum() or c == "'").strip("'").upper()
        if w:
            out.append(w)
    return out


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer_pairs(pairs: list[tuple[str, str]]) -> dict:
    edits = ref_words = hyp_words = 0
    for ref, hyp in pairs:
        r, h = norm_tokens(ref), norm_tokens(hyp)
        edits += edit_distance(r, h)
        ref_words += len(r)
        hyp_words += len(h)
    pct = 100.0 * edits / ref_words if ref_words else float("inf")
    return {"wer_pct": round(pct, 3), "edits": edits, "ref_words": ref_words, "hyp_words": hyp_words}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def system_times():
    from ctypes.wintypes import FILETIME
    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError()
    return sec(idle), sec(kernel) + sec(user)


def sec(t):
    return ((t.dwHighDateTime << 32) | t.dwLowDateTime) / 1e7


def run_one(exe, dest):
    from ctypes.wintypes import FILETIME, HANDLE
    cmd = [exe, *FLAGS, "--tzf", MODELS / "en-ru-uk.tzf", "--vad", MODELS / "silero_vad.onnx",
           "--manifest", MANIFEST, "--out", dest]
    idle, total = system_times()
    proc = subprocess.Popen(cmd)
    if proc.wait():
        raise RuntimeError(f"{exe.name} failed, exit {proc.returncode}")
    idle1, total1 = system_times()
    times = [FILETIME() for _ in range(4)]
    if not ctypes.windll.kernel32.GetProcessTimes(HANDLE(proc._handle), *(ctypes.byref(x) for x in times)):
        raise ctypes.WinError()
    busy = total1 - total - (idle1 - idle) - sec(times[2]) - sec(times[3])
    return round(100 * max(0, busy) / (total1 - total), 1)


def check(data, ref):
    for key in ("mode", "threads", "workers", "beam", "lpt", "pin", "direct", "n_utts", "audio_s"):
        if data[key] != ref[key]:
            raise ValueError(key + " differs from the published setup")
    rows = data["utterances"]
    if [r["id"] for r in rows] != list(range(73)):
        raise ValueError("Missing or unordered clip IDs")
    if not math.isclose(data["audio_s"] / data["wall_s"], data["xrt"], abs_tol=0.0001):
        raise ValueError("Inconsistent speed in Rust output")
    diffs = []
    for u, v in zip(rows, ref["utterances"], strict=True):
        if (u["audio_s"], u["ref"]) != (v["audio_s"], v["ref"]):
            raise ValueError("Input changed")
        if u["hyp"] != v["hyp"]:
            diffs.append(u["id"])
    clip = sorted(r["wall_s"] for r in rows)
    return {"xrt": data["xrt"], "wall_s": data["wall_s"], "changed_ids": diffs,
            "clip_p50_s": median(clip), "clip_p95_s": clip[math.ceil(.95 * len(clip)) - 1],
            "wer": wer_pairs([(u["ref"], u["hyp"]) for u in rows])}


def summarize(rows, accepted, names, rounds):
    def series(name, key):
        return [accepted[i, name][key] for i in range(1, rounds + 1)]
    builds = {}
    for name in names:
        stats = {k: median(series(name, k)) for k in ("xrt", "wall_s", "clip_p50_s", "clip_p95_s", "other_load_pct")}
        stats["runs_xrt"] = series(name, "xrt")
        stats["wer"] = series(name, "wer")
        stats["paired"] = {}
        for other in names:
            if other == name:
                continue
            gains = [100 * (a / b - 1) for a, b in zip(series(name, "xrt"), series(other, "xrt"))]
            stats["paired"][other] = {"median_pct": median(gains), "wins": sum(x > 0 for x in gains), "gains_pct": gains}
        builds[name] = stats
    return {"rounds": rounds, "attempts": len(rows), "accepted": len(accepted),
            "all_transcripts_equal_to_published_direct": all(not r["changed_ids"] for r in rows),
            "setups": builds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--confirm", action="store_true", help="CPU flag retest")
    parser.add_argument("--report", action="store_true", help="Verify raw files without running inference")
    args = parser.parse_args()
    published = HERE / ("confirmation" if args.confirm else "results")
    if not args.report and (os.name != "nt" or not args.out):
        parser.error("New measurements require Windows and --out DIR")
    out = (args.out or published).resolve()
    if not args.report and any(out.is_relative_to(HERE / name) for name in ("results", "confirmation")):
        parser.error("Choose a new output directory outside the published results")
    orders = CONFIRM if args.confirm else ORDERS
    names = BUILDS[:2] if args.confirm else BUILDS
    log = out / "attempts.jsonl"
    ref = read(REF)
    config = out / "protocol.json"
    expected = {"orders": orders, "letters": dict(zip("ABCD", names)), "flags": FLAGS,
                "max_other_load_pct": LIMIT}
    if not args.report:
        info = read(OUT / "builds.json")
        for name in names:
            if sha(OUT / "bin" / (name + ".exe")) != info["builds"][name]["exe_sha256"]:
                raise ValueError("Binary changed: " + name)
        meta = {**expected, "build": info, "manifest_sha256": sha(MANIFEST),
                "model_sha256": sha(MODELS / "en-ru-uk.tzf"), "vad_sha256": sha(MODELS / "silero_vad.onnx"),
                "reference_sha256": sha(REF), "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
                "dispatch": {k: os.getenv(k) for k in ("TINYASR_X86", "TINYASR_INT_X86")}}
        out.mkdir(parents=True, exist_ok=True)
        if config.exists() and read(config) != meta:
            raise ValueError("Protocol changed. Choose a fresh output directory.")
        config.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    protocol = read(config)
    if any(protocol[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected run order or benchmark settings")
    if protocol["build"]["commit"] != PIN or protocol["build"]["patch_sha256"] != sha(PATCH):
        raise ValueError("Revision or math patch differs from the protocol")
    for name in names:
        build = protocol["build"]["builds"][name]
        flags = "-C target-cpu=znver1" if name in ("both", "znver1") else ""
        if build["rustflags"] != flags or build["math_patch"] != (name in ("math", "both")):
            raise ValueError("Build settings differ for " + name)
    rows = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    schedule = [(i, protocol["letters"][c]) for i, order in enumerate(orders, 1) for c in order]
    accepted = {}
    for row in rows:
        key = row["round"], row["setup"]
        if len(accepted) >= len(schedule) or key != schedule[len(accepted)]:
            raise ValueError("Unexpected run order")
        if any(row[k] != v for k, v in check(read(out / row["file"]), ref).items()):
            raise ValueError("Log disagrees with " + row["file"])
        if row["other_load_pct"] <= LIMIT:
            accepted[key] = row
    for i, order in enumerate(orders, 1):
        for letter in order:
            name = BUILDS[ord(letter) - ord("A")]
            if (i, name) in accepted:
                continue
            if args.report:
                raise SystemExit(f"Incomplete: {len(accepted)} accepted, {len(rows)} attempts")
            for retry in range(6):
                k = 1 + sum(r["round"] == i and r["setup"] == name for r in rows)
                dest = out / f"{name}_r{i}_a{k}.json"
                load = run_one(OUT / "bin" / (name + ".exe"), dest)
                row = {"round": i, "setup": name, "file": dest.name, "other_load_pct": load,
                       **check(read(dest), ref)}
                rows.append(row)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(i, name, row["xrt"], "load", load, "changed", len(row["changed_ids"]), flush=True)
                if load <= LIMIT:
                    accepted[i, name] = row
                    break
                if retry >= 2:
                    sleep(5)
            else:
                raise SystemExit("Busy machine. Re-run to resume.")
    files = {p.name for p in out.glob("*_r*_a*.json")}
    if len(files) != len(rows) or files != {r["file"] for r in rows}:
        raise ValueError("Unexpected or missing run file")
    s = summarize(rows, accepted, names, len(orders))
    if not args.report:
        (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    elif read(out / "summary.json") != s:
        raise ValueError("Stored summary differs from recomputed results")
    print("Attempts", len(rows), "accepted", len(accepted), "all match", s["all_transcripts_equal_to_published_direct"])
    for name, stats in s["setups"].items():
        print(f"{name:10} {stats['xrt']:6.2f}x  {stats['wall_s']:.2f}s   edits: {stats['wer'][0]['edits']}")
        for other, pair in stats["paired"].items():
            print(f"  vs {other:9} {pair['median_pct']:+.2f}%  {pair['wins']}/{len(orders)} wins")
    if args.confirm:
        g = s["setups"]["znver1"]["paired"]["baseline"]["gains_pct"]
        print(f"Excluding the first pair: {median(g[1:]):+.2f}%")
    if not s["all_transcripts_equal_to_published_direct"]:
        raise SystemExit("Transcripts differ from the original direct-mode run")


if __name__ == "__main__":
    main()
