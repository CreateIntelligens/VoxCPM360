"""POC-74：浮水印抗刻意破壞測試（A 法輸出，ffmpeg 濾鏡做常見的去浮水印手法；不含針對偵測器的梯度攻擊與神經編碼器重建）。"""
import json
import statistics
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watermark_exp import OUT, SR, TMP, detect, ffmpeg, load, load_models  # noqa: E402

P2, M2 = 2 ** (2 / 12), 2 ** (-2 / 12)
ATTACKS = {
    "變速 1.1 倍（保音高）": ["-af", "atempo=1.1"],
    "變速 0.9 倍（保音高）": ["-af", "atempo=0.9"],
    "升調 +2 半音": ["-af", f"asetrate={SR * P2},aresample={SR},atempo={1 / P2}"],
    "降調 −2 半音": ["-af", f"asetrate={SR * M2},aresample={SR},atempo={1 / M2}"],
    "快放 1.05（音高與速度一起變）": ["-af", f"asetrate={SR * 1.05},aresample={SR}"],
    "帶通 300–3400 Hz": ["-af", "highpass=f=300,lowpass=f=3400"],
    "低通 4 kHz": ["-af", "lowpass=f=4000"],
    "回音／殘響": ["-af", "aecho=0.8:0.88:60:0.4"],
    "FFT 降噪（afftdn nr=20）": ["-af", "afftdn=nr=20"],
    "非局部均值降噪（anlmdn）": ["-af", "anlmdn"],
    "動態壓縮": ["-af", "acompressor=threshold=0.05:ratio=8"],
    "加噪音 SNR 15 dB": None,
    "疊加：8 kHz → mp3 32k → 變速 1.05": "stack",
    "mp3 64k 連壓三次": "mp3x3",
}


def apply(y, name, spec):
    src, dst = TMP / "atk_src.wav", TMP / "atk_dst.wav"
    if spec is None:
        noise = torch.randn(len(y), generator=torch.Generator().manual_seed(0))
        return y + noise * (y.pow(2).mean() / 10 ** 1.5 / noise.pow(2).mean()).sqrt()
    sf.write(str(src), y.numpy(), SR, subtype="FLOAT")
    if spec == "stack":
        mid, mp3 = TMP / "atk_mid.wav", TMP / "atk_mid.mp3"
        ffmpeg("-i", src, "-ar", 8000, mid)
        ffmpeg("-i", mid, "-c:a", "libmp3lame", "-b:a", "32k", mp3)
        ffmpeg("-i", mp3, "-af", f"aresample={SR},asetrate={SR * 1.05},aresample={SR}", "-ar", SR, "-c:a", "pcm_f32le", dst)
    elif spec == "mp3x3":
        cur = src
        for i in range(3):
            mp3, nxt = TMP / f"atk_{i}.mp3", TMP / f"atk_{i}.wav"
            ffmpeg("-i", cur, "-c:a", "libmp3lame", "-b:a", "64k", mp3)
            ffmpeg("-i", mp3, "-ar", SR, "-c:a", "pcm_f32le", nxt)
            cur = nxt
        dst = cur
    else:
        ffmpeg("-i", src, *spec, "-ar", SR, "-c:a", "pcm_f32le", dst)
    return load(dst)


_, det, _ = load_models()
files = sorted((OUT / "out/A").glob("*.wav"))
rows = {name: [] for name in ATTACKS}
for f in files:
    y = load(f)
    for name, spec in ATTACKS.items():
        rows[name].append(detect(det, apply(y, name, spec)))
lines = ["| 攻擊 | 偵測到 | 平均偵測機率 | 逐位正確率 |", "|---|---:|---:|---:|"]
for name, r in rows.items():
    lines.append(f"| {name} | {sum(p > 0.5 for p, _ in r)}/{len(r)} | {statistics.fmean(p for p, _ in r):.2f} | "
                 f"{statistics.fmean(a for _, a in r):.2f} |")
(OUT / "attack.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
