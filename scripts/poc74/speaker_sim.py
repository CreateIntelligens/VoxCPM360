"""POC-74：聲紋相似度（WavLM-base-plus-sv，CPU）。正式模型與藍鵲各自與參考聲音比，並做逐句配對。

WavLM 與兩個系統都無關（藍鵲複製聲音時用 CAM++，用 CAM++ 評分會偏高）。
    /home/altos/ct2-venv/bin/python scripts/poc74/speaker_sim.py
相似度是餘弦相似度；「對照值」＝同一段參考音前後半互比，不是上限。
"""
import json
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from faster_whisper.audio import decode_audio
from transformers import AutoFeatureExtractor, WavLMForXVector

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/spk"
REF = ROOT / "assets/default_reference/cosy-young-female-01.mp3"
# SPK_PROD=api：VoxCPM360 改用線上 API 合成的版本（prod_api），結果寫 summary_api.md
ONLINE = os.environ.get("SPK_PROD") == "api"
LONG_PROD, TW_PROD = ("prod_api", "prod_api") if ONLINE else ("prod", "prod_0820")
torch.set_num_threads(8)
extractor = AutoFeatureExtractor.from_pretrained(ROOT / "data/poc74/asr_models/wavlm-sv")
model = WavLMForXVector.from_pretrained(ROOT / "data/poc74/asr_models/wavlm-sv").eval()


@torch.no_grad()
def embed(wave: np.ndarray) -> torch.Tensor:
    x = extractor(wave, sampling_rate=16000, return_tensors="pt")
    return torch.nn.functional.normalize(model(**x).embeddings, dim=-1)[0]


def emb_file(path: Path) -> torch.Tensor:
    return embed(decode_audio(str(path), sampling_rate=16000))


def boot(vals: list, n: int = 5000):
    rng = random.Random(0)
    s = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return statistics.fmean(vals), s[int(.025 * n)], s[int(.975 * n) - 1]


def fmt(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fmt_d(t) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def collect():
    """題組 → 系統 → {(句編號, seed): 檔案}"""
    sets = {}
    sets["長句（24 句）"] = {s: {(p.stem, "1"): p for p in sorted((ROOT / f"data/poc74/long/{folder}").glob("*.wav"))}
                          for s, folder in (("prod", LONG_PROD), ("bm2", "bm2"))}
    for name, d in (("naer 短句（40 句×2）", "naer40"), ("tai8 短句（120 句×2）", "tai8_120"), ("難句（14 句×8）", "hard")):
        sets[name] = {}
        for sysname, folder in (("prod", TW_PROD), ("bm2", "bm2")):
            files = {}
            for p in sorted((ROOT / f"data/poc74/tw/{d}/{folder}/plain").glob("*.wav")):
                uid, seed = p.stem.rsplit("_s", 1)
                files[(uid, seed)] = p
            sets[name][sysname] = files
    return sets


def main() -> None:
    ref = emb_file(REF)
    wave = decode_audio(str(REF), sampling_rate=16000)
    half = len(wave) // 2
    ceiling = float(embed(wave[:half]) @ embed(wave[half:]))
    cache_path = OUT / "emb.pt"
    cache = torch.load(cache_path, weights_only=True) if cache_path.exists() else {}
    lines = ["# 聲紋相似度（WavLM-base-plus-sv，參考聲音＝內建台語女聲 cosy-young-female-01）", "",
             f"對照值：同一段參考音（11.8 秒）前後半各約 5.9 秒互比 {ceiling:.3f}，只是同一位說話者的對照值，不是上限（音檔越長嵌入越穩，數字越高）。數字越高越像參考聲音。", "",
             "| 題組 | 系統 | 筆數 | 與參考音相似度［95% CI］ | 標準差 |", "|---|---|---:|---|---:|"]
    paired = ["", "## 逐句配對（藍鵲 − VoxCPM360）與兩系統輸出彼此的相似度", "",
              "| 題組 | 對參考音相似度差［95% CI］ | 同句兩系統輸出彼此相似度 | 同系統不同 seed 彼此相似度（VoxCPM360／藍鵲） |", "|---|---|---:|---|"]
    for name, systems in collect().items():
        per_utt, embs = {}, {}
        for system, files in systems.items():
            sims = defaultdict(list)
            for (uid, seed), path in files.items():
                key = str(path)
                if key not in cache:
                    cache[key] = emb_file(path)
                embs[system, uid, seed] = cache[key]
                sims[uid].append(float(cache[key] @ ref))
            per_utt[system] = {u: statistics.fmean(v) for u, v in sims.items()}
            vals = list(per_utt[system].values())
            lines.append(f"| {name} | {'VoxCPM360' if system == 'prod' else '藍鵲 v2'} | {len(vals)} | "
                         f"{fmt(boot(vals))} | {statistics.pstdev(vals):.3f} |")
        common = sorted(set(per_utt["prod"]) & set(per_utt["bm2"]))
        diff = [per_utt["bm2"][u] - per_utt["prod"][u] for u in common]
        cross = [float(embs["prod", u, s] @ embs["bm2", u, s]) for (u, s) in
                 [(u, s) for (sy, u, s) in embs if sy == "prod" and ("bm2", u, s) in embs]]
        intra = {}
        for system in ("prod", "bm2"):
            pairs = []
            seeds = defaultdict(list)
            for (sy, u, s), e in embs.items():
                if sy == system:
                    seeds[u].append(e)
            for es in seeds.values():
                pairs += [float(es[i] @ es[j]) for i in range(len(es)) for j in range(i + 1, len(es))]
            intra[system] = f"{statistics.fmean(pairs):.3f}" if pairs else "—（單一 seed）"
        paired.append(f"| {name} | {fmt_d(boot(diff))}（n={len(diff)}） | {statistics.fmean(cross):.3f} | {intra['prod']}／{intra['bm2']} |")
    torch.save(cache, cache_path)
    report = "\n".join(lines + paired) + "\n"
    (OUT / ("summary_api.md" if ONLINE else "summary.md")).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
