"""POC-74 功能對照的合成：台羅指定讀音、語速、中英夾雜。評分用 score_features.py。

系統：prod（正式台語模型）、bm2（藍鵲 v2）在容器裡跑；voxcpm_zh 打正式華語 API，在主機跑。
台語組沿用 12/03 台羅實驗的 naer 40 句（data/tailo_exp/eval/eval_set.jsonl），兩個系統用同一個
內建台語女聲。語速：我們是把參考音加速（正式服務的做法），藍鵲用它的 rate 參數。
已存在的音檔會跳過。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
PROD = "/app/checkpoints/ft-mixed-lr2e5-avgE-e12run-0820"
SPEEDS = {"speed13": 1.3, "speed16": 1.6}
ZH_SPEED_SIZE = 40

# 只給人耳聽：ASR 分不出讀音對錯
ROOMS = [
    ("room1", "哺乳室在二樓的電梯旁邊。", "哺乳室"),
    ("room2", "請問飼奶室佇佗位？", "飼奶室"),
    ("room3", "你會使去飼奶室歇一下。", "飼奶室"),
]
ROOM_TAILO = "tshī-ling-sik"
BM2_ONLY = [
    ("pause", "我想一想，{2.0s}好吧，就這樣決定了。", {}),
    ("emphasis", "我沒有說他偷了我的[錢]{重重}。", {}),
    ("pinyin", "他[還]{hai2}沒[還]{huan2}錢，這個[行]{hang2}業不好做。", {}),
    ("duration3", "歡迎收聽今天的節目。", {"duration": 3.0}),
    ("duration6", "歡迎收聽今天的節目。", {"duration": 6.0}),
]


def tw_jobs(root: Path):
    """(條件, 檔名, 項目, seed, 語速)"""
    items = [json.loads(x) for x in (root / "data/tailo_exp/eval/eval_set.jsonl").open(encoding="utf-8")]
    for seed in (1, 2):
        for item in items:
            name = f"{item['utterance_id']}_s{seed}"
            yield "plain", name, item, seed, 1.0
            yield "tailo", name, item, seed, 1.0
            for cond, speed in SPEEDS.items():
                yield cond, name, item, seed, speed


def run_prod(root: Path, out: Path, ref: str) -> None:
    sys.path[:0] = [str(root / "src"), str(root)]
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    from gateway.reference_speed import speed_up_reference

    model = VoxCPM(voxcpm_model_path=PROD, enable_denoiser=False, optimize=False)

    def synth(text, seed, speed, target):
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        wav_ref = speed_up_reference(ref, speed)
        torch.manual_seed(seed)
        wav = model.generate(
            text=text, prompt_wav_path=wav_ref, prompt_text=REF_TEXT,
            reference_wav_path=wav_ref, cfg_value=2.0, inference_timesteps=10, normalize=True,
        )
        sf.write(target, wav, model.tts_model.sample_rate)

    for cond, name, item, seed, speed in tw_jobs(root):
        synth(item["tailo" if cond == "tailo" else "plain"], seed, speed, out / "tw/prod" / cond / f"{name}.wav")
    for key, text, word in ROOMS:
        synth(text, 1, 1.0, out / "listen/prod" / f"{key}_照原文.wav")
        synth(text.replace(word, ROOM_TAILO), 1, 1.0, out / "listen/prod" / f"{key}_指定台羅.wav")


def run_bm2(root: Path, out: Path, ref: str) -> None:
    import os

    import numpy as np
    import soundfile as sf

    repo = root / "data/poc74/repos/BlueMagpie-TTS-v2"
    sys.path.insert(0, str(repo / "renderer-v5"))
    os.chdir(repo)
    from engine import Engine

    eng = Engine(device="cuda:0")

    def synth(text, target, **kw):
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        y, _ = eng.synth(text, **kw)
        sf.write(target, np.asarray(y, dtype=np.float32), 16000)

    for cond, name, item, seed, speed in tw_jobs(root):
        if cond == "tailo":
            text = item["tailo"].replace(
                item["word_tailo"], f"[{item['word_hanlo']}]{{台:{item['word_tailo']}}}", 1
            )
        else:
            text = item["plain"]
        synth("[台語]" + text, out / "tw/bm2" / cond / f"{name}.wav", reference=ref, seed=seed, rate=speed)
    for key, text, word in ROOMS:
        synth("[台語]" + text, out / "listen/bm2" / f"{key}_照原文.wav", reference=ref, seed=1)
        synth("[台語]" + text.replace(word, f"[{word}]{{台:{ROOM_TAILO}}}"),
              out / "listen/bm2" / f"{key}_指定台羅.wav", reference=ref, seed=1)
    for key, text, kw in BM2_ONLY:
        synth(text, out / "listen/bm2" / f"{key}.wav", seed=1, **kw)

    refs = json.loads((root / "data/poc74/sets/refs_zh.json").read_text())
    for cond, row, speed in zh_jobs(root):
        synth(row["text"], out / "zh/bm2" / cond / f"{row['id']}.wav",
              reference=refs[row["ref"]]["wav"], seed=1, rate=speed)


def zh_jobs(root: Path):
    """(條件, 題目, 語速)。語速 1.0 直接用先前 zh300 的音檔。"""
    zh = json.loads((root / "data/poc74/sets/zh300.json").read_text())[:ZH_SPEED_SIZE]
    for cond, speed in SPEEDS.items():
        for row in zh:
            yield cond, row, speed
    cs = (root / "data/poc74/repos/BlueMagpie-TTS-v2/eval/cs_100.txt").read_text().split("\n")
    for i, text in enumerate(t for t in cs if t.strip()):
        yield "cs", {"id": f"cs{i + 1:03d}", "text": text.strip(), "ref": "f" if i % 2 == 0 else "m"}, 1.0


def run_voxcpm_zh(root: Path, out: Path, api: str) -> None:
    refs = json.loads((root / "data/poc74/sets/refs_zh.json").read_text())
    for cond, row, speed in zh_jobs(root):
        target = out / "zh/voxcpm_zh" / cond / f"{row['id']}.wav"
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-s", "-f", "--max-time", "600", "-o", str(target), "-X", "POST",
             f"{api}/api/v1/synthesize?lang=zh",
             "--form-string", "engine_id=voxcpm2",
             "--form-string", f"text={row['text']}",
             "--form-string", f"reference_preset_id={refs[row['ref']]['preset']}",
             "--form-string", f"speed={speed}",
             "--form-string", "seed=1"],
            check=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=("prod", "bm2", "voxcpm_zh"))
    ap.add_argument("--root", type=Path, default=Path("/app"))
    ap.add_argument("--api", default="http://localhost:8800")
    args = ap.parse_args()
    out = args.root / "data/poc74/features"
    ref = str(args.root / "assets/default_reference/cosy-young-female-01.mp3")
    if args.system == "prod":
        run_prod(args.root, out, ref)
    elif args.system == "bm2":
        run_bm2(args.root, out, ref)
    else:
        run_voxcpm_zh(args.root, out, args.api)


if __name__ == "__main__":
    main()
