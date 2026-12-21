"""POC-74：變速後改用「16 位元訊息全對」或較低門檻判定，能救回多少。"""
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watermark_exp import BITS, OUT, SR, SR16, TMP, ffmpeg, load, load_models  # noqa: E402

_, det, _ = load_models()
files = sorted((OUT / "out/A").glob("*.wav"))
print("| 變速（保音高） | 機率 > 0.5 | 機率 > 0.1 | 16 位元全對 |")
print("|---|---:|---:|---:|")
for tempo in (1.05, 1.1, 1.25, 1.5, 0.8):
    a = b = c = 0
    for f in files:
        sf.write(str(TMP / "t_src.wav"), load(f).numpy(), SR, subtype="FLOAT")
        ffmpeg("-i", TMP / "t_src.wav", "-af", f"atempo={tempo}", "-ar", SR, "-c:a", "pcm_f32le", TMP / "t_dst.wav")
        with torch.no_grad():
            p, m = det.detect_watermark(AF.resample(load(TMP / "t_dst.wav"), SR, SR16).view(1, 1, -1), SR16)
        a += float(p) > 0.5
        b += float(p) > 0.1
        c += bool((m.view(-1).int() == BITS.view(-1)).all())
    print(f"| {tempo} | {a}/{len(files)} | {b}/{len(files)} | {c}/{len(files)} |")
