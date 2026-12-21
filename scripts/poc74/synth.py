"""POC-74 合成：一個系統、一個題組，輸出 <out>/<系統>/<題組>/<id>_s<seed>.wav 與 meta.jsonl。

系統：
  voxcpm_zh  打正式華語服務 API（app-zh，原版 VoxCPM2，內建華語聲音），跟線上設定完全一致
  qwen       Qwen3-TTS-12Hz-1.7B-Base 複製聲音（language=Chinese），在 poc74 venv 跑
  bm2        藍鵲 v2 複製聲音（官方 Engine.synth，16 kHz）
  bm2_default 藍鵲 v2 不給參考音，用引擎預設聲音（官方評測設定）
  breezy     BreezyVoice-300M 複製聲音（官方 single_inference：正規化 → G2PW 注音 → 合成，22.05 kHz）
題目與參考音：data/poc74/sets/<題組>.json、refs_zh.json（f／m 對應內建華語女聲／男聲）。
已存在的音檔會跳過，可中斷續跑。
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# 失控判定上限：正常一句不到 15 秒，超過 60 秒一律截斷並記為失控（文章看到 655 秒）
MAX_SECONDS = 60


def load_set(sets_dir, name):
    return json.loads((sets_dir / f"{name}.json").read_text())


def backend_voxcpm_zh(refs, api):
    def synth(row, seed, wav_path):
        cmd = [
            "curl", "-s", "-f", "-o", str(wav_path), "-X", "POST",
            f"{api}/api/v1/synthesize?lang=zh",
            "--form-string", "engine_id=voxcpm2",
            "--form-string", f"text={row['text']}",
            "--form-string", f"reference_preset_id={refs[row['ref']]['preset']}",
            "--form-string", f"seed={seed}",
            "--max-time", "600",
        ]
        subprocess.run(cmd, check=True)
        return None
    return synth, None


def backend_qwen(refs):
    import torch
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16
    )
    prompts = {
        k: model.create_voice_clone_prompt(ref_audio=v["wav"], ref_text=v["text"])
        for k, v in refs.items()
    }

    def synth(row, seed, wav_path):
        torch.manual_seed(seed)
        wavs, sr = model.generate_voice_clone(
            text=row["text"], language="Chinese",
            voice_clone_prompt=prompts[row["ref"]],
            max_new_tokens=12 * MAX_SECONDS,
        )
        sf.write(wav_path, np.asarray(wavs[0], dtype=np.float32), sr)
        return torch.cuda.max_memory_allocated() / 2**30
    return synth, "cuda"


def backend_bm2(refs, use_ref):
    import os
    import sys

    import torch

    root = Path("/app/data/poc74/repos/BlueMagpie-TTS-v2")
    sys.path.insert(0, str(root / "renderer-v5"))
    os.chdir(root)
    from engine import Engine

    eng = Engine(device="cuda:0")

    def synth(row, seed, wav_path):
        if use_ref:
            y, _ = eng.synth(row["text"], reference=refs[row["ref"]]["wav"], seed=seed)
        else:
            y, _ = eng.synth(row["text"], seed=seed)
        sf.write(wav_path, np.asarray(y, dtype=np.float32), 16000)
        return torch.cuda.max_memory_allocated() / 2**30
    return synth, "cuda"


def backend_breezy(refs):
    import os
    import random
    import sys
    import tempfile

    import torch

    import torchaudio

    # BreezyVoice 寫給 torchaudio 2.3，2.9 之後拿掉了 set_audio_backend；它只用來選後端，補一個空函式即可
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda *a, **k: None
    root = Path("/app/data/poc74/repos/BreezyVoice")
    sys.path[:0] = [str(root), str(root / "third_party/Matcha-TTS")]
    os.chdir(root)
    from g2pw import G2PWConverter
    from single_inference import CustomCosyVoice, single_inference

    cosy = CustomCosyVoice("MediaTek-Research/BreezyVoice-300M")
    conv = G2PWConverter()
    # 官方流程以 16 kHz wav 讀參考音；內建聲音是 mp3，先轉一次
    tmp = Path(tempfile.mkdtemp())
    wavs = {}
    for k, v in refs.items():
        wavs[k] = tmp / f"{k}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", v["wav"], "-ar", "16000", "-ac", "1", str(wavs[k])], check=True)

    def synth(row, seed, wav_path):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        single_inference(str(wavs[row["ref"]]), row["text"], str(wav_path), cosy, conv, refs[row["ref"]]["text"])
        return torch.cuda.max_memory_allocated() / 2**30
    return synth, "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--sets-dir", default="/app/data/poc74/sets")
    ap.add_argument("--out", default="/app/data/poc74/out")
    ap.add_argument("--api", default="http://localhost:8800")
    args = ap.parse_args()

    sets_dir = Path(args.sets_dir)
    refs = json.loads((sets_dir / "refs_zh.json").read_text())
    rows = load_set(sets_dir, args.set)
    # 藍鵲與 BreezyVoice 載入時會 chdir，先轉成絕對路徑
    out_dir = (Path(args.out) / args.system / args.set).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.system == "voxcpm_zh":
        refs = {k: {**v, "wav": v["wav"].replace("/app/", "/home/altos/VoxCPM360/")} for k, v in refs.items()}
        synth, _ = backend_voxcpm_zh(refs, args.api)
    elif args.system == "qwen":
        synth, _ = backend_qwen(refs)
    elif args.system in ("bm2", "bm2_default"):
        synth, _ = backend_bm2(refs, use_ref=args.system == "bm2")
    elif args.system == "breezy":
        synth, _ = backend_breezy(refs)
    else:
        raise SystemExit(f"unknown system {args.system}")

    with open(out_dir / "meta.jsonl", "a") as meta:
        for seed in [int(s) for s in args.seeds.split(",")]:
            for row in rows:
                wav_path = out_dir / f"{row['id']}_s{seed}.wav"
                if wav_path.exists():
                    continue
                t0 = time.time()
                vram = synth(row, seed, wav_path)
                gen = time.time() - t0
                dur = sf.info(str(wav_path)).duration
                rec = {"id": row["id"], "seed": seed, "text": row["text"], "ref": row["ref"],
                       "duration": round(dur, 3), "gen_seconds": round(gen, 3),
                       "rtf": round(gen / max(dur, 1e-6), 3),
                       "runaway": dur >= MAX_SECONDS - 1, "peak_vram_gib": vram}
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                meta.flush()
                print(args.system, args.set, row["id"], seed, f"{dur:.1f}s", f"rtf {rec['rtf']}", flush=True)


if __name__ == "__main__":
    main()
