"""彙整 watermark_exp.py 的結果並用 Breeze 比嵌入前後的轉寫。主機上跑（Breeze venv）。"""
import concurrent.futures as cf
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_zh import _S2T, edit_distance, normalize, transcribe_breeze  # noqa: E402

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/watermark"
data = json.loads((OUT / "results.json").read_text())
rows = data["rows"]
names = {"clean": "未加（負樣本）", "A": "A 殘差加回 48k", "B": "B 整段降 16k 再升回", "stream": "A 逐 1 秒嵌入（串流）"}

lines = ["# AudioSeal 浮水印實驗結果", "",
         "每格：偵測到的比例（偵測機率 > 0.5）／16 位元訊息逐位正確率。30 段（台語 20、華語 10）。", "",
         "| 處理 | " + " | ".join(names.values()) + " |", "|---|" + "---:|" * len(names)]
transforms = list(dict.fromkeys(r["transform"] for r in rows if r["kind"] == "clean"))
for tr in transforms:
    cells = []
    for kind in names:
        sel = [r for r in rows if r["kind"] == kind and r["transform"] == tr]
        rate = sum(r["prob"] > 0.5 for r in sel) / len(sel)
        acc = statistics.fmean(r["bit_acc"] for r in sel)
        cells.append(f"{rate:.0%}／{acc:.2f}")
    lines.append(f"| {tr} | " + " | ".join(cells) + " |")

q = [r for r in rows if r["kind"] == "quality"]
lines += ["", "## 音質（相對原檔）", "", "| 方法 | SNR（dB）中位數 | 8 kHz 以上能量變化（dB）中位數 | 最大峰值 |", "|---|---:|---:|---:|"]
for m in ("A", "B"):
    lines.append(f"| {m} | {statistics.median(r[f'{m}_snr'] for r in q):.1f} | "
                 f"{statistics.median(r[f'{m}_hf'] for r in q):+.2f} | {max(r[f'{m}_peak'] for r in q):.3f} |")
lines.append(f"\n串流接縫處一階差分比原檔多出的最大值：{max(r['seam_jump'] for r in q):.4f}（滿刻度 1.0）")

t = data["timing"]
secs = sum(x["sec"] for x in t)
lines += ["", "## 成本（CPU，8 執行緒，容器內）", "",
          f"- 嵌入 A：{sum(x['embed_a'] for x in t) / secs:.3f} 倍即時；嵌入 B：{sum(x['embed_b'] for x in t) / secs:.3f} 倍即時",
          f"- 偵測：{sum(x['detect'] for x in t) / secs:.3f} 倍即時；平均每段 {secs / len(t):.1f} 秒"]

# Breeze：嵌入前後的轉寫
orig = {}
for r in rows:
    if r["kind"] == "quality":
        orig[r["file"]] = r["group"]
src = {}
for f, g in orig.items():
    src[f] = (ROOT / "data/poc74/features/tw/prod/plain" / f"{f}.wav") if g == "tw" else \
        (ROOT / f"data/poc74/features/zh/voxcpm_zh/speed13/{f}.wav")
jobs = {("orig", f): p for f, p in src.items()}
for kind in ("A", "B", "stream"):
    for f, g in orig.items():
        jobs[kind, f] = OUT / "out" / kind / f"{g}_{f}.wav"
with cf.ThreadPoolExecutor(4) as pool:
    hyp = dict(zip(jobs, pool.map(transcribe_breeze, jobs.values())))
lines += ["", "## Breeze 轉寫：嵌入前後", "", "| 方法 | 轉寫完全相同 | 與原檔轉寫的字錯誤率 |", "|---|---:|---:|"]
for kind in ("A", "B", "stream"):
    same = errs = total = 0
    for f in orig:
        a, b = normalize(_S2T.convert(hyp["orig", f])), normalize(_S2T.convert(hyp[kind, f]))
        same += a == b
        errs += edit_distance(a, b)
        total += max(len(a), 1)
    lines.append(f"| {kind} | {same}/{len(orig)} | {errs / total:.2%} |")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
