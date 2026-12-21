"""POC-74 華語組自動評分：合成 → ASR 聽寫 → 跟原文比字錯誤率（CER），附逐句 bootstrap 95% CI 與對照組配對差。

主機上跑（Breeze-ASR-360 的 venv 有 opencc）：
    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/poc74/score_zh.py

評審：
- breeze：主機上的 Breeze-ASR 服務（localhost:8801），轉寫快取在 data/poc74/asr/breeze/<系統>/<題組>.json。
- qwen3asr：asr_qwen3.py 在容器裡產生的快取，同樣格式；沒有就略過。
不用黑熊 ASR：它和藍鵲是同一個團隊做的。
ASR 會依上下文補字，所以這裡量到的是「機器聽不聽得懂」，念法對不對要靠人耳盲聽。
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import subprocess
import unicodedata
from pathlib import Path

import opencc

ROOT = Path("/home/altos/VoxCPM360")
SYSTEMS = ("voxcpm_zh", "bm2", "bm2_default", "qwen", "breezy")
BASELINE = "voxcpm_zh"
JUDGES = ("breeze", "qwen3asr")
BREEZE_URL = "http://localhost:8801/transcribe"
_S2T = opencc.OpenCC("s2twp")
_DIGITS = "零一二三四五六七八九"
_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def transcribe_breeze(path: Path) -> str:
    out = subprocess.run(
        ["curl", "-sS", "-f", "--max-time", "120", "-F", f"file=@{path}", BREEZE_URL],
        capture_output=True, text=True, check=False,
    )
    # 失敗不可當成空白轉寫：會被寫進快取、整句算錯，重跑也不會補
    if out.returncode != 0:
        raise RuntimeError(f"Breeze 失敗（curl {out.returncode}）：{path} {out.stderr.strip()}")
    return json.loads(out.stdout).get("text") or ""


def normalize(text: str) -> str:
    """全形轉半形、阿拉伯數字逐位轉國字、簡轉繁、去標點與空白、英文小寫。

    限制：數字只逐位轉（2025 → 二零二五），「一百零一」這類念法和逐位寫法會被算成錯；
    zh300、housing 的原文多半已寫成國字，影響小。
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\d", lambda m: _DIGITS[int(m.group())], text)
    text = _S2T.convert(text).lower()
    return _PUNCT.sub("", text)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def bootstrap(errs, lens, n=2000, seed=0):
    """逐句重抽：CER = 總錯字 / 總字數。"""
    rng = random.Random(seed)
    idx = range(len(errs))
    vals = []
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        vals.append(sum(errs[i] for i in pick) / max(sum(lens[i] for i in pick), 1))
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]


def paired(base, cand, n=2000, seed=0):
    """同一句兩系統的 CER 差（候選 − 對照），逐句重抽取 95% CI。"""
    keys = sorted(set(base) & set(cand))
    if not keys:
        return None
    rng = random.Random(seed)
    diffs = [cand[k][0] / cand[k][1] - base[k][0] / base[k][1] for k in keys]
    boots = []
    for _ in range(n):
        pick = [rng.choice(diffs) for _ in diffs]
        boots.append(sum(pick) / len(pick))
    boots.sort()
    return {"n": len(keys), "mean": round(sum(diffs) / len(diffs), 4),
            "ci95": [round(boots[int(0.025 * n)], 4), round(boots[int(0.975 * n) - 1], 4)]}


def load_meta(set_dir: Path) -> dict:
    meta = {}
    path = set_dir / "meta.jsonl"
    if path.exists():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            meta[f"{r['id']}_s{r['seed']}"] = r
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="zh300,housing,readings")
    ap.add_argument("--out-root", type=Path, default=ROOT / "data/poc74/out")
    ap.add_argument("--asr-root", type=Path, default=ROOT / "data/poc74/asr")
    ap.add_argument("--report", type=Path, default=ROOT / "data/poc74/score_zh")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    results = {}
    for set_name in args.sets.split(","):
        texts = {r["id"]: r["text"] for r in json.loads((ROOT / f"data/poc74/sets/{set_name}.json").read_text())}
        per_item = {}  # (judge, system) -> {wav_key: (錯字, 字數)}
        for system in SYSTEMS:
            set_dir = args.out_root / system / set_name
            wavs = sorted(set_dir.glob("*.wav"))
            if not wavs:
                continue
            meta = load_meta(set_dir)
            cache_path = args.asr_root / "breeze" / system / f"{set_name}.json"
            cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
            todo = [w for w in wavs if w.stem not in cache]
            with cf.ThreadPoolExecutor(args.workers) as pool:
                for w, text in zip(todo, pool.map(transcribe_breeze, todo)):
                    cache[w.stem] = text
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=0))

            for judge in JUDGES:
                jpath = args.asr_root / judge / system / f"{set_name}.json"
                if not jpath.exists():
                    continue
                hyps = json.loads(jpath.read_text())
                items, short = {}, 0
                for w in wavs:
                    if w.stem not in hyps:
                        continue
                    ref = normalize(texts[w.stem.rsplit("_s", 1)[0]])
                    hyp = normalize(hyps[w.stem])
                    items[w.stem] = (edit_distance(ref, hyp), max(len(ref), 1))
                    short += len(hyp) <= len(ref) - 2
                per_item[(judge, system)] = items
                errs, lens = zip(*items.values()) if items else ((), ())
                durations = [m["duration"] for m in meta.values()]
                results[f"{set_name}/{judge}/{system}"] = {
                    "n": len(items),
                    "cer": round(sum(errs) / max(sum(lens), 1), 4),
                    "ci95": bootstrap(list(errs), list(lens)) if items else None,
                    "short_by_2plus": short,
                    "runaway": sum(1 for m in meta.values() if m.get("runaway") or m["duration"] > 30),
                    "max_seconds": max(durations) if durations else None,
                    "rtf_median": sorted(m["rtf"] for m in meta.values())[len(meta) // 2] if meta else None,
                }
        for judge in JUDGES:
            base = per_item.get((judge, BASELINE))
            if not base:
                continue
            for system in SYSTEMS:
                if system != BASELINE and (judge, system) in per_item:
                    d = paired(base, per_item[(judge, system)])
                    if d:
                        results[f"{set_name}/{judge}/{system}"]["vs_" + BASELINE] = d

    args.report.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    lines = ["| 題組 | 評審 | 系統 | 句數 | CER | 95% CI | 對照差 [95% CI] | 少 2 字以上 | 失控 | 最長秒數 | RTF 中位數 |",
             "|---|---|---|---:|---:|---|---|---:|---:|---:|---:|"]
    for key, r in results.items():
        set_name, judge, system = key.split("/")
        d = r.get("vs_" + BASELINE)
        dtxt = f"{d['mean']:+.2%} [{d['ci95'][0]:+.2%}, {d['ci95'][1]:+.2%}]" if d else "—"
        ci = f"{r['ci95'][0]:.2%}～{r['ci95'][1]:.2%}" if r["ci95"] else "—"
        lines.append(f"| {set_name} | {judge} | {system} | {r['n']} | {r['cer']:.2%} | {ci} | {dtxt} | "
                     f"{r['short_by_2plus']} | {r['runaway']} | {r['max_seconds']} | {r['rtf_median']} |")
    args.report.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
