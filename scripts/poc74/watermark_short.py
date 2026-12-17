"""POC-74：浮水印要多長的音檔才偵測得到（取 A 法輸出的前 N 秒，與同長度的原檔當負樣本）。"""
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watermark_exp import BITS, DET, OUT, SR, SR16, load_models  # noqa: E402

_, det, _ = load_models()
files = sorted((OUT / "out/A").glob("*.wav"))
print("| 長度 | 加浮水印：偵測到／逐位正確率 | 原檔：誤判 |")
print("|---|---:|---:|")
for sec in (0.5, 1, 2, 3):
    hit = acc = fp = n = 0
    for wm in files:
        y, _sr = sf.read(str(wm), dtype="float32")
        g = "tw" if wm.name.startswith("tw_") else "zh"
        stem = wm.stem[3:]
        ref = Path("/app/data/poc74/features") / ("tw/prod/plain" if g == "tw" else "zh/voxcpm_zh/speed13") / f"{stem}.wav"
        x, _sr = sf.read(str(ref), dtype="float32")
        k = int(sec * SR)
        if len(y) < k:
            continue
        n += 1
        for sig, positive in ((y[:k], True), (x[:k], False)):
            with torch.no_grad():
                p, m = det.detect_watermark(AF.resample(torch.from_numpy(sig), SR, SR16).view(1, 1, -1), SR16)
            if positive:
                hit += p > 0.5
                acc += float((m.view(-1).int() == BITS.view(-1)).float().mean())
            else:
                fp += p > 0.5
    print(f"| {sec} 秒 | {hit}/{n}／{acc / n:.2f} | {fp}/{n} |")
