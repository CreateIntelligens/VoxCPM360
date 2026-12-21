"""POC-74 長文字題組評分（主機、Breeze）。

參照＝真人逐句原音的 Breeze 轉寫串起來；合成音檔超過 28 秒就切段再轉寫（Breeze 服務單次上限 30 秒）。
指標：對真人重疊率（越高越好）、念壞（< 0.3）、前半／後半重疊率（看長句後段有沒有退化）、長度比、RTF。
    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/poc74/score_long.py
"""
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_zh import _S2T, transcribe_breeze  # noqa: E402

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/long"
SYSTEMS = ("prod", "prod_api", "bm2", "bm2_default")
NAMES = {"prod": "VoxCPM360（離線）", "prod_api": "VoxCPM360（線上 API）", "bm2": "藍鵲 v2", "bm2_default": "藍鵲 v2（預設聲音）"}
_CJK = re.compile(r"[\u3400-\u9fff]")
from collections import Counter  # noqa: E402


def overlap(hyp: str, ref: str):
    want = Counter(_CJK.findall(ref))
    if not want:
        return None
    return sum((want & Counter(_CJK.findall(hyp))).values()) / sum(want.values())


def seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout)


def transcribe_long(path: Path) -> str:
    total = seconds(path)
    if total <= 28:
        return transcribe_breeze(path)
    texts, tmp = [], Path(tempfile.mkdtemp())
    for i, start in enumerate(range(0, int(total) + 1, 20)):
        piece = tmp / f"{i}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", "20", "-i", str(path), str(piece)], check=True)
        texts.append(transcribe_breeze(piece))
    return "".join(texts)


def boot(diffs: dict, n: int = 5000) -> str:
    """diffs：{文字: [逐段差值]}。不同語者念同一段文字彼此不獨立，以文字為單位重抽。"""
    rng = random.Random(0)
    keys = list(diffs)
    flat = [x for v in diffs.values() for x in v]
    vals = sorted(statistics.fmean(x for k in rng.choices(keys, k=len(keys)) for x in diffs[k]) for _ in range(n))
    return f"{statistics.fmean(flat):+.3f} [{vals[int(.025 * n)]:+.3f}, {vals[int(.975 * n) - 1]:+.3f}]（{len(keys)} 種文字）"


def main() -> None:
    items = json.loads((OUT / "set.json").read_text())
    cache_path = OUT / "breeze.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def get(path: Path, long: bool = False) -> str:
        if str(path) not in cache:
            cache[str(path)] = transcribe_long(path) if long else transcribe_breeze(path)
        return _S2T.convert(cache[str(path)])

    scores = {}
    for system in SYSTEMS:
        meta = {}
        mp = OUT / system / "meta.jsonl"
        if mp.exists():
            meta = {r["id"]: r for r in map(json.loads, mp.open(encoding="utf-8"))}
        for item in items:
            wav = OUT / system / f"{item['id']}.wav"
            if not wav.exists():
                continue
            real = "".join(get(Path(p)) for p in item["segments"])
            hyp = get(wav, long=True)
            half = len(real) // 2
            hh = len(hyp) // 2
            m = meta.get(item["id"], {})
            scores[system, item["id"]] = {
                "score": overlap(hyp, real), "first": overlap(hyp[:hh], real[:half]), "last": overlap(hyp[hh:], real[half:]),
                "sec": m.get("seconds", seconds(wav)), "rtf": m.get("rtf", m.get("rtf_gpu")), "real_sec": item["real_seconds"],
                "chars": len(item["text"]),
            }
        cache_path.write_text(json.dumps(cache, ensure_ascii=False))

    lines = ["# POC-74 長文字題組（約 50 字 × 24，naer 連續句，同一個內建台語女聲）", "",
             "| 系統 | 筆數 | 對真人重疊率 | 前半 | 後半 | 念壞（<0.3） | 長度中位（秒） | RTF 中位 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for system in SYSTEMS:
        rows = [v for (s, _), v in scores.items() if s == system and v["score"] is not None]
        if not rows:
            continue
        lines.append(f"| {NAMES[system]} | {len(rows)} | {statistics.fmean(r['score'] for r in rows):.3f} | "
                     f"{statistics.fmean(r['first'] for r in rows if r['first'] is not None):.3f} | "
                     f"{statistics.fmean(r['last'] for r in rows if r['last'] is not None):.3f} | "
                     f"{sum(r['score'] < 0.3 for r in rows)}/{len(rows)} | {statistics.median(r['sec'] for r in rows):.1f} | "
                     f"{statistics.median([r['rtf'] for r in rows if r['rtf']] or [float('nan')]):.2f} |")
    lines.append("")
    text_of = {i["id"]: re.sub(r"[\s，。、：！？,.]", "", i["text"]) for i in items}
    for base, system in [(b, s) for b in ("prod", "prod_api") for s in SYSTEMS if s != b and not (b == "prod_api" and s == "prod")]:
        ids = [i["id"] for i in items if (base, i["id"]) in scores and (system, i["id"]) in scores]
        if not ids:
            continue
        for label, key in (("整段", "score"), ("前半", "first"), ("後半", "last")):
            d = {}
            for i in ids:
                a, b = scores[system, i][key], scores[base, i][key]
                if a is not None and b is not None:
                    d.setdefault(text_of[i], []).append(a - b)
            lines.append(f"{NAMES[system]} − {NAMES[base]}（{label}，n={sum(map(len, d.values()))}）：{boot(d)}")
        lines.append("")
    runaway = [(s, i) for (s, i), v in scores.items() if v["sec"] > 3.0 * v["real_sec"] or v["sec"] < 0.4 * v["real_sec"]]
    lines += [f"長度異常（超過真人 3 倍或不到 0.4 倍）：{runaway or '無'}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
