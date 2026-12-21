"""POC-74 藍鵲 v2 另有功能的台語版示範：停頓、整句總長、地區腔。只給人耳聽，並量停頓與總長。

先前的示範（features.py 的 pause／duration／emphasis／pinyin）用華語文字；這裡改用台語文字。
參考聲音與其他台語組相同（內建台語女聲）；地區腔只用 description，不給參考音（官方範例的用法）。
容器內：
    docker compose --profile training run --rm --name poc74_twfeat -w /app [環境] train <bm2 venv python> \
        .worktree/poc74/scripts/poc74/features_tw_bm2.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/app")
OUT = ROOT / "data/poc74/features/listen_tw/bm2"
REF = str(ROOT / "assets/default_reference/cosy-young-female-01.mp3")

CASES = [
    # (檔名, 文字, synth 參數, 是否用參考音)
    ("pause2s", "[台語]我想一下，{2.0s}好，就按呢決定。", {}, True),
    ("duration3", "[台語]歡迎收聽今仔日的節目。", {"duration": 3.0}, True),
    ("duration6", "[台語]歡迎收聽今仔日的節目。", {"duration": 6.0}, True),
    ("accent_臺北", "[台語]阮阿母逐日去菜市仔買雞肉。", {"description": "臺北腔"}, False),
    ("accent_臺南", "[台語]阮阿母逐日去菜市仔買雞肉。", {"description": "臺南腔"}, False),
    ("accent_鹿港", "[台語]阮阿母逐日去菜市仔買雞肉。", {"description": "鹿港腔"}, False),
]


def main() -> None:
    root = ROOT / "data/poc74/repos/BlueMagpie-TTS-v2"
    sys.path.insert(0, str(root / "renderer-v5"))
    os.chdir(root)
    from engine import Engine

    OUT.mkdir(parents=True, exist_ok=True)
    eng = Engine(device="cuda:0")
    meta = []
    for name, text, kw, use_ref in CASES:
        ref = {"reference": REF} if use_ref else {}
        y, info = eng.synth(text, seed=1, **ref, **kw)
        y = np.asarray(y, dtype=np.float32)
        sf.write(OUT / f"{name}.wav", y, 16000)
        meta.append({"name": name, "text": text, **kw, "seconds": round(len(y) / 16000, 2),
                     "tw_text": info.get("tw_text"), "model_description": info.get("description")})
        print(meta[-1], flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
