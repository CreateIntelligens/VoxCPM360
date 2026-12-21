"""POC-74：抽樣用官方推論版（CTranslate2，CPU）跑一次，確認 transformers 版沒有讓 Taiwan-Tongues 吃虧。

    /home/altos/ct2-venv/bin/python scripts/poc74/asr_ct2_check.py
"""
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/asr_cmp"
PER_SET = 25

rows = [json.loads(x) for x in (OUT / "set.jsonl").open(encoding="utf-8")]
by_set = defaultdict(list)
for i, row in enumerate(rows):
    by_set[row["set"]].append(i)
picked = [i for ids in by_set.values() for i in random.Random(0).sample(ids, min(PER_SET, len(ids)))]

model = WhisperModel(str(ROOT / "data/poc74/asr_models/tt-ct2"), device="cpu",
                     compute_type="float32", cpu_threads=8)
cache = OUT / "tt_ct2_sample.json"
hyps = {int(k): v for k, v in json.loads(cache.read_text()).items()} if cache.exists() else {}
start = time.time()
for i in (i for i in picked if i not in hyps):
    audio = decode_audio(str(ROOT / rows[i]["audio"]), sampling_rate=16000)
    segments, _ = model.transcribe(audio, language="zh", beam_size=1, temperature=0,
                                   condition_on_previous_text=False, without_timestamps=True)
    hyps[i] = "".join(s.text for s in segments).strip()
    cache.write_text(json.dumps(hyps, ensure_ascii=False))
print(f"{len(hyps)} 段 {time.time() - start:.0f}s")
