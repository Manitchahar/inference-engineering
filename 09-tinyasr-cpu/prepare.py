"""Download the models and the 73 test clips.  uv run --with pyarrow --with soundfile prepare.py"""
import gzip, io, pathlib, urllib.request

import pyarrow.parquet as pq
import soundfile as sf

HF = "https://huggingface.co/"
get = lambda url: urllib.request.urlopen(HF + url).read()
for d in ("models", "clips"):
    pathlib.Path(d).mkdir(exist_ok=True)
for f in ("en-ru-uk.tzf", "silero_vad.onnx"):
    pathlib.Path("models", f).write_bytes(gzip.decompress(get(f"TelegramMessenger/TinyASR/resolve/main/models/{f}.gz")))
data = get("datasets/hf-internal-testing/librispeech_asr_dummy/resolve/main/clean/validation-00000-of-00001.parquet")
rows = []
for i, r in enumerate(pq.read_table(io.BytesIO(data)).to_pylist()):
    pcm, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert rate == 16000
    path = pathlib.Path("clips", f"{r['id']}.f32").resolve()
    path.write_bytes(pcm.astype("<f4").tobytes())
    rows.append(f"{i}\t{path}\t{len(pcm) / rate}\t{r['text']}\n")
pathlib.Path("clips/manifest.tsv").write_text("".join(rows), encoding="utf-8", newline="\n")
print(len(rows), "clips")
