"""POC-74 藍鵲 v2 官方標榜功能的台語試玩（第二批）與性能量測。

功能（只給人耳聽，記長度與模型實際收到的文字）：段落時長、段落倍率、重音、字幕時間點、
聲音描述、情緒、隨機新聲音、數字、華語句夾台語詞。
性能：串流首包時間、CPU 速度、重複使用聲紋（voice=）省下的時間。
容器內：
    docker compose --profile training run --rm --name poc74_twfeat2 -w /app [環境] train <bm2 venv python> \
        .worktree/poc74/scripts/poc74/features_tw_bm2_more.py
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/app")
OUT = ROOT / "data/poc74/features/listen_tw/bm2"
REF = str(ROOT / "assets/default_reference/cosy-young-female-01.mp3")
VOICE_DESC = "說話者聲音：音高偏高，音色明亮清晰，咬字清楚，語速適中。說話方式：播報式語調。"
EMO_TEXT = "[台語]你哪會到這馬才轉來？我等你規暗暝矣。"
NUM_TEXT = "[台語]我的電話是0912345678，今仔日是2025年12月17號，一斤賣350箍，打八折。"

CASES = [
    # (檔名, 文字, 參數, 用參考音)
    ("span2s", "[台語]今仔日[天氣真好]{2.0s}，咱來去行行咧。", {}, True),
    ("span_x1.5", "[台語]今仔日[天氣真好]{x1.5}，咱來去行行咧。", {}, True),
    ("span_plain", "[台語]今仔日天氣真好，咱來去行行咧。", {}, True),
    ("emphasis", "[台語]我無講伊偷提我的[錢]{重}。", {}, True),
    ("emphasis2", "[台語]我無講伊偷提我的[錢]{重重}。", {}, True),
    ("emphasis_none", "[台語]我無講伊偷提我的錢。", {}, True),
    ("cue", "[台語]{@0.0-2.0s}逐家好。{@3.0-5.0s}多謝逐家來參加。", {}, True),
    ("desc_voice", "[台語]歡迎收聽今仔日的新聞。", {"description": VOICE_DESC}, False),
    ("emo_愉快", EMO_TEXT, {"description": "情緒：愉快。"}, True),
    ("emo_生氣", EMO_TEXT, {"description": "情緒：生氣。"}, True),
    ("emo_悲傷", EMO_TEXT, {"description": "情緒：悲傷。"}, True),
    ("emo_none", EMO_TEXT, {}, True),
    ("prior_s1", "[台語]歡迎收聽今仔日的新聞。", {"no_reference": "prior"}, False),
    ("prior_s2", "[台語]歡迎收聽今仔日的新聞。", {"no_reference": "prior", "seed": 2}, False),
    ("prior_s3", "[台語]歡迎收聽今仔日的新聞。", {"no_reference": "prior", "seed": 3}, False),
    ("numbers", NUM_TEXT, {}, True),
    ("zh_with_tw_word", "這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。", {}, True),
]


def perf(eng, texts, ref):
    """串流首包、整句時間；同一聲音重複使用（voice=）與每次給參考音的時間差。"""
    rows = []
    _, info = eng.synth(texts[0], reference=ref, seed=1)
    voice = info["voice"]
    for text in texts:
        torch.cuda.synchronize()
        t0 = time.time()
        first, total_len = None, 0
        for block in eng.synth_stream(text, reference=ref, seed=1):
            if first is None:
                first = time.time() - t0
            total_len += len(block)
        stream_total = time.time() - t0
        t0 = time.time()
        y, _ = eng.synth(text, reference=ref, seed=1)
        t_ref = time.time() - t0
        t0 = time.time()
        eng.synth(text, voice=voice, seed=1)
        t_voice = time.time() - t0
        rows.append({"text": text, "audio_s": round(len(y) / 16000, 2), "stream_first_s": round(first, 3),
                     "stream_total_s": round(stream_total, 3), "synth_ref_s": round(t_ref, 3),
                     "synth_voice_s": round(t_voice, 3)})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    root = ROOT / "data/poc74/repos/BlueMagpie-TTS-v2"
    sys.path.insert(0, str(root / "renderer-v5"))
    os.chdir(root)
    from engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    eng = Engine(device="cuda:0")
    meta = []
    for name, text, kw, use_ref in CASES:
        kw = dict(kw)
        seed = kw.pop("seed", 1)
        ref = {"reference": REF} if use_ref else {}
        y, info = eng.synth(text, seed=seed, **ref, **kw)
        y = np.asarray(y, dtype=np.float32)
        sf.write(OUT / f"{name}.wav", y, 16000)
        meta.append({"name": name, "text": text, **kw, "seed": seed, "reference": use_ref,
                     "seconds": round(len(y) / 16000, 2), "tw_text": info.get("tw_text"),
                     "model_description": info.get("description")})
        print(meta[-1], flush=True)
    (OUT / "meta_more.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    naer = [json.loads(x)["plain"] for x in (ROOT / "data/poc74/tw/naer40/eval_set.jsonl").open(encoding="utf-8")][:8]
    longs = [x["text"] for x in json.loads((ROOT / "data/poc74/long/set.json").read_text())[:3]]
    texts = ["[台語]" + t for t in naer + longs]
    gpu = perf(eng, texts, REF)

    # CPU：官方說 CPU 即可；GB10 是 ARM Grace，執行緒數照容器可用核心
    del eng
    torch.cuda.empty_cache()
    torch.set_num_threads(min(12, os.cpu_count() or 12))
    cpu_eng = Engine(device="cpu")
    cpu = []
    for text in texts[:4] + texts[-2:]:
        t0 = time.time()
        y, _ = cpu_eng.synth(text, reference=REF, seed=1)
        gen = time.time() - t0
        cpu.append({"text": text, "audio_s": round(len(y) / 16000, 2), "gen_s": round(gen, 2),
                    "rtf": round(gen / (len(y) / 16000), 3)})
        print("cpu", cpu[-1], flush=True)
    summary = {
        "gpu": gpu, "cpu": cpu, "cpu_threads": torch.get_num_threads(),
        "gpu_stream_first_median_s": statistics.median(r["stream_first_s"] for r in gpu),
        "cpu_rtf_median": statistics.median(r["rtf"] for r in cpu),
    }
    (ROOT / "data/poc74/features/perf_bm2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
