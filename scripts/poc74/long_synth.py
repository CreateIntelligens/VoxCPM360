"""POC-74 長文字合成：正式模型（prod）與藍鵲 v2（bm2），用 long_set.py 的題組，單次整段送進模型。

prod：與服務一致，單次呼叫整段文字，最大生成長度 = min(2000, 字數 × 6 + 10)（VOXCPM_MAX_AUDIO_TEXT_RATIO 預設值）。
bm2：官方 Engine.synth，內部自己分段。兩者用同一個內建台語女聲、seed 1。
容器內：
    docker compose --profile training run --rm --name poc74_long_<系統> -w /app [環境] train <python> \
        .worktree/poc74/scripts/poc74/long_synth.py --system prod|bm2
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/app")
OUT = ROOT / "data/poc74/long"
REF = str(ROOT / "assets/default_reference/cosy-young-female-01.mp3")
REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
PROD = "/app/checkpoints/ft-mixed-lr2e5-avgE-e12run-0820"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=("prod", "bm2", "bm2_default"))
    args = ap.parse_args()
    items = json.loads((OUT / "set.json").read_text())
    out_dir = OUT / args.system
    out_dir.mkdir(exist_ok=True)

    if args.system == "prod":
        sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
        import torch
        from voxcpm import VoxCPM

        model = VoxCPM(voxcpm_model_path=PROD, enable_denoiser=False, optimize=False)
        sr = model.tts_model.sample_rate

        def synth(text):
            torch.manual_seed(1)
            return model.generate(
                text=text, prompt_wav_path=REF, prompt_text=REF_TEXT, reference_wav_path=REF,
                cfg_value=2.0, inference_timesteps=10, normalize=True,
                max_len=min(2000, int(len(text) * 6 + 10)),
            )
    else:
        root = ROOT / "data/poc74/repos/BlueMagpie-TTS-v2"
        sys.path.insert(0, str(root / "renderer-v5"))
        os.chdir(root)
        from engine import Engine

        eng = Engine(device="cuda:0")
        sr = 16000

        def synth(text):
            # bm2_default：不給參考音，用藍鵲自己的預設聲音（官方評測設定），看陌生聲音扣了多少分
            ref = {} if args.system == "bm2_default" else {"reference": REF}
            y, _ = eng.synth("[台語]" + text, seed=1, **ref)
            return np.asarray(y, dtype=np.float32)

    with open(out_dir / "meta.jsonl", "a") as meta:
        for item in items:
            target = out_dir / f"{item['id']}.wav"
            if target.exists():
                continue
            t0 = time.time()
            wav = synth(item["text"])
            gen = time.time() - t0
            sf.write(target, wav, sr)
            dur = len(wav) / sr
            meta.write(json.dumps({"id": item["id"], "kind": item["kind"], "chars": len(item["text"]),
                                   "real_seconds": item["real_seconds"], "seconds": round(dur, 2),
                                   "gen_seconds": round(gen, 2), "rtf": round(gen / dur, 3)}, ensure_ascii=False) + "\n")
            meta.flush()
            print(args.system, item["id"], f"{dur:.1f}s rtf {gen / dur:.2f}", flush=True)


if __name__ == "__main__":
    main()
