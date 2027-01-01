"""Rebuild the four Windows binaries from the pinned Git tree in ../tinyasr."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
PATCH = HERE / "math.patch"
PIN = "388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454"
BUILDS = ("baseline", "znver1", "math", "both")
OUT = HERE / "local"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_source(src):
    # Export the src tree by its own object ID. Archiving the whole commit can
    # cause partial clones to fetch all model weights even with path filters.
    git = ["git", "-c", "core.autocrlf=false", "-C", LAB / "tinyasr"]
    archive = subprocess.check_output([*git, "archive", "--format=zip", PIN + ":src"])
    with ZipFile(io.BytesIO(archive)) as z:
        z.extractall(src / "src")
    for file in ("Cargo.toml", "README.md"):
        (src / file).write_bytes(subprocess.check_output([*git, "show", PIN + ":" + file]))


def main():
    if os.name != "nt":
        raise SystemExit("Building and collecting new runs requires Windows. Reporting works offline on any OS.")
    out = OUT / "bin"
    out.mkdir(parents=True, exist_ok=True)
    info = {"commit": PIN, "patch_sha256": sha(PATCH),
            "rustc": subprocess.check_output(["rustc", "-Vv"], text=True), "builds": {}}
    with TemporaryDirectory(dir=OUT) as tmp:
        work = Path(tmp)
        src = work / "tinyasr"
        extract_source(src)
        shutil.copytree(LAB / "bench/src", work / "src")
        cargo = (LAB / "bench/Cargo.toml").read_text(encoding="utf-8")
        (work / "Cargo.toml").write_text(cargo.replace("../tinyasr", "tinyasr"), encoding="utf-8")
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(work))
        env.pop("CARGO_ENCODED_RUSTFLAGS", None)
        env.pop("CARGO_TARGET_DIR", None)

        def apply(patch):
            subprocess.run(["git", "apply", patch], cwd=src, env=env, check=True)
            subprocess.run(["git", "apply", "--reverse", "--check", patch], cwd=src, env=env, check=True)

        apply(LAB / "skip_checks.patch")
        for name in BUILDS:
            if name == "math":
                apply(PATCH)
            flags = "-C target-cpu=znver1" if name in ("znver1", "both") else ""
            print("Building", name, flags, flush=True)
            subprocess.run(["cargo", "build", "--release", "--offline", "--features", "direct-api",
                            "--target-dir", name], cwd=work, env={**env, "RUSTFLAGS": flags}, check=True)
            dest = out / (name + ".exe")
            shutil.copy2(work / name / "release/tinyasr_bench.exe", dest)
            info["builds"][name] = {"rustflags": flags, "math_patch": name in ("math", "both"),
                                    "exe_sha256": sha(dest), "bytes": dest.stat().st_size}
    (OUT / "builds.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
