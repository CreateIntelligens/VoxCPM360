"""POC-74：AudioSeal 浮水印可行性實驗（我們的輸出是 48 kHz，AudioSeal 只吃 16 kHz）。

容器內、只用 CPU：
    docker compose --profile training run --rm --name poc74_wm_exp -w /app train \
        /app/data/poc74/venvs/bm2/bin/python .worktree/poc74/scripts/poc74/watermark_exp.py

A：16 kHz 算出浮水印殘差，升到 48 kHz 加回原檔（高頻不動）。B：整段降到 16 kHz 嵌入再升回 48 kHz。
訊息用我們自己的 0x5A17，不用藍鵲的 0xB202。結果寫進 data/poc74/watermark/。
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

ROOT = Path("/app")
OUT = ROOT / "data/poc74/watermark"
LONG = os.environ.get("WM_LONG") == "1"
RES = ROOT / "data/poc74/watermark_long" if LONG else OUT  # 結果與輸出音檔的位置
MESSAGE = 0x5A17
BITS = torch.tensor([[(MESSAGE >> (15 - i)) & 1 for i in range(16)]], dtype=torch.int32)
SR, SR16 = 48000, 16000
GEN = ROOT / "data/poc74/repos/BlueMagpie-TTS-v2/assets/BlueMagpie-TTS-v2/watermark/generator.pth"
DET = OUT / "detector_base.pth"
TMP = Path(tempfile.mkdtemp(prefix="wm_"))
torch.set_num_threads(8)


def inputs() -> list:
    if LONG:
        return [("long", p) for p in sorted((ROOT / "data/poc74/long/prod").glob("*.wav"))]
    tw = sorted((ROOT / "data/poc74/features/tw/prod/plain").glob("*_s1.wav"))[:20]
    zh = [ROOT / f"data/poc74/features/zh/voxcpm_zh/speed13/zh{i:03d}.wav" for i in range(1, 11)]
    return [("tw", p) for p in tw] + [("zh", p) for p in zh]


def load(path) -> torch.Tensor:
    y, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, (path, sr)
    return torch.from_numpy(y if y.ndim == 1 else y[:, 0])


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def via_codec(y: torch.Tensor, name: str, enc: list, ext: str) -> torch.Tensor:
    src, mid, dst = TMP / f"{name}_src.wav", TMP / f"{name}.{ext}", TMP / f"{name}_dec.wav"
    sf.write(str(src), y.numpy(), SR, subtype="FLOAT")
    ffmpeg("-i", src, *enc, mid)
    ffmpeg("-i", mid, "-ar", SR, "-ac", 1, "-c:a", "pcm_f32le", dst)
    out = load(dst)
    return out


def t_noise(y):
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(len(y), generator=g)
    scale = (y.pow(2).mean() / (10 ** 3.0) / noise.pow(2).mean()).sqrt()  # SNR 30 dB
    return y + noise * scale


TRANSFORMS = {
    "none": lambda y: y,
    "mp3_128k": lambda y: via_codec(y, "m128", ["-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
    "mp3_64k": lambda y: via_codec(y, "m64", ["-c:a", "libmp3lame", "-b:a", "64k"], "mp3"),
    "opus_32k": lambda y: via_codec(y, "o32", ["-c:a", "libopus", "-b:a", "32k"], "opus"),
    "resample_16k": lambda y: AF.resample(AF.resample(y, SR, 16000), 16000, SR),
    "resample_8k": lambda y: AF.resample(AF.resample(y, SR, 8000), 8000, SR),
    "mulaw_8k": lambda y: via_codec(y, "mu", ["-ar", 8000, "-c:a", "pcm_mulaw"], "wav"),
    "gain_-6dB": lambda y: y * 0.5,
    "noise_30dB": t_noise,
    "crop_0.5s": lambda y: y[int(0.5 * SR):],
}


def load_models():
    from audioseal import AudioSeal
    from audioseal.libs.moshi.utils.compile import no_compile

    gen = AudioSeal.load_generator(str(GEN), nbits=16).eval()
    det = AudioSeal.load_detector(str(DET), nbits=16).eval()
    return gen, det, no_compile


@torch.no_grad()
def residual16(gen, no_compile, x16: torch.Tensor) -> torch.Tensor:
    with no_compile():
        return gen.get_watermark(x16.view(1, 1, -1), SR16, message=BITS).view(-1)


def embed_a(gen, nc, x):
    r16 = residual16(gen, nc, AF.resample(x, SR, SR16))
    r48 = AF.resample(r16, SR16, SR)
    r48 = torch.nn.functional.pad(r48, (0, max(0, len(x) - len(r48))))[: len(x)]
    return (x + r48).clamp(-1, 1)


def embed_b(gen, nc, x):
    x16 = AF.resample(x, SR, SR16)
    y16 = (x16 + residual16(gen, nc, x16)).clamp(-1, 1)
    y = AF.resample(y16, SR16, SR)
    return torch.nn.functional.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def embed_stream(gen, nc, x, chunk=SR):
    return torch.cat([embed_a(gen, nc, x[i:i + chunk]) for i in range(0, len(x), chunk)])


@torch.no_grad()
def detect(det, y: torch.Tensor):
    prob, msg = det.detect_watermark(AF.resample(y, SR, SR16).view(1, 1, -1), SR16)
    bits = msg.view(-1).int()
    return float(prob), float((bits == BITS.view(-1)).float().mean())


def snr_db(x, y):
    n = min(len(x), len(y))
    return float(10 * torch.log10(x[:n].pow(2).sum() / (y[:n] - x[:n]).pow(2).sum().clamp_min(1e-12)))


def hf_loss_db(x, y):
    """8 kHz 以上能量，嵌入後相對原檔的變化（0＝沒動）。"""
    n = min(len(x), len(y))
    fx, fy = torch.fft.rfft(x[:n]).abs().pow(2), torch.fft.rfft(y[:n]).abs().pow(2)
    cut = int(8000 / (SR / 2) * len(fx))
    return float(10 * torch.log10(fy[cut:].sum() / fx[cut:].sum().clamp_min(1e-12)))


def main():
    gen, det, nc = load_models()
    files = inputs()
    RES.mkdir(parents=True, exist_ok=True)
    out_wav = RES / "out"
    for sub in ("A", "B", "stream"):
        (out_wav / sub).mkdir(parents=True, exist_ok=True)
    rows, timing = [], []
    for k, (group, path) in enumerate(files):
        x = load(path)
        t = time.time()
        ya = embed_a(gen, nc, x)
        t_a = time.time() - t
        t = time.time()
        yb = embed_b(gen, nc, x)
        t_b = time.time() - t
        yc = embed_stream(gen, nc, x)
        t = time.time()
        detect(det, ya)
        t_det = time.time() - t
        timing.append({"sec": len(x) / SR, "embed_a": t_a, "embed_b": t_b, "detect": t_det})
        for tag, y in (("A", ya), ("B", yb), ("stream", yc)):
            sf.write(str(out_wav / tag / f"{group}_{path.stem}.wav"), y.numpy(), SR, subtype="PCM_16")
        quality = {
            "A": {"snr": snr_db(x, ya), "hf": hf_loss_db(x, ya), "peak": float(ya.abs().max())},
            "B": {"snr": snr_db(x, yb), "hf": hf_loss_db(x, yb), "peak": float(yb.abs().max())},
        }
        # 串流接縫：接縫前後一階差分，相對原檔增加多少
        seams = range(SR, len(x), SR)  # i 是新區塊的第一點，接縫在 i-1 與 i 之間
        jump = max(float((yc[i] - yc[i - 1]).abs() - (x[i] - x[i - 1]).abs()) for i in seams) if seams else 0.0
        for tag, y in (("clean", x), ("A", ya), ("B", yb), ("stream", yc)):
            for name, fn in TRANSFORMS.items():
                prob, acc = detect(det, fn(y))
                rows.append({"file": path.stem, "group": group, "kind": tag, "transform": name, "prob": prob, "bit_acc": acc})
        rows.append({"file": path.stem, "group": group, "kind": "quality", "transform": "-", **{
            f"{m}_{k2}": v for m, d in quality.items() for k2, v in d.items()}, "seam_jump": jump})
        print(f"{k + 1}/{len(files)} {path.stem}", flush=True)
    (RES / "results.json").write_text(json.dumps({"rows": rows, "timing": timing}, ensure_ascii=False))
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
