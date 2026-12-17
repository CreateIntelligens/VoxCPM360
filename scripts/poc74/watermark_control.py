"""POC-74 對照：加與浮水印同 SNR（約 23 dB）的白噪音，看 Breeze 轉寫改變的比例。容器內跑，主機再轉寫。"""
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watermark_exp import OUT, inputs, load  # noqa: E402

(OUT / "out/noise23").mkdir(parents=True, exist_ok=True)
g = torch.Generator().manual_seed(1)
for group, path in inputs():
    x = load(path)
    noise = torch.randn(len(x), generator=g)
    y = x + noise * (x.pow(2).mean() / 10 ** 2.3 / noise.pow(2).mean()).sqrt()
    sf.write(str(OUT / "out/noise23" / f"{group}_{path.stem}.wav"), y.clamp(-1, 1).numpy(), 48000, subtype="PCM_16")
