"""POC-74 台語組：藍鵲 v2 合成現有回轉評估的題目，輸出放進同一個評估目錄，讓 score_tailo_eval.py 一起評分。

讀 <eval-dir>/eval_set.jsonl（eval_roundtrip.py 產生），寫 <eval-dir>/<系統>/plain/<utterance_id>_s<seed>.wav。
文字加上 [台語] 前綴；參考音與正式模型那組相同（內建台語女聲），藍鵲只取音色。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

MAX_SECONDS = 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--system", default="bm2", choices=("bm2", "bm2_default"))
    ap.add_argument("--reference", default="/app/assets/default_reference/cosy-young-female-01.mp3")
    args = ap.parse_args()

    eval_dir = args.eval_dir.resolve()
    items = [json.loads(line) for line in (eval_dir / "eval_set.jsonl").open(encoding="utf-8")]
    out_dir = eval_dir / args.system / "plain"
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path("/app/data/poc74/repos/BlueMagpie-TTS-v2")
    sys.path.insert(0, str(root / "renderer-v5"))
    os.chdir(root)
    from engine import Engine

    eng = Engine(device="cuda:0")
    with open(out_dir / "meta.jsonl", "a") as meta:
        for seed in [int(s) for s in args.seeds.split(",")]:
            for item in items:
                wav_path = out_dir / f"{item['utterance_id']}_s{seed}.wav"
                if wav_path.exists():
                    continue
                text = "[台語]" + item["plain"]
                t0 = time.time()
                if args.system == "bm2":
                    y, _ = eng.synth(text, reference=args.reference, seed=seed)
                else:
                    y, _ = eng.synth(text, seed=seed)
                y = np.asarray(y, dtype=np.float32)
                gen = time.time() - t0
                sf.write(wav_path, y, 16000)
                dur = len(y) / 16000
                meta.write(json.dumps({
                    "id": item["utterance_id"], "seed": seed, "text": text,
                    "duration": round(dur, 3), "gen_seconds": round(gen, 3),
                    "rtf": round(gen / max(dur, 1e-6), 3), "runaway": dur >= MAX_SECONDS - 1,
                    "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
                }, ensure_ascii=False) + "\n")
                meta.flush()
                print(args.system, item["utterance_id"], seed, f"{dur:.1f}s", flush=True)


if __name__ == "__main__":
    main()
