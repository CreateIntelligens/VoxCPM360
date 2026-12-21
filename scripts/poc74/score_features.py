"""POC-74 功能對照評分（只用 Breeze-ASR），主機上跑：

    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/poc74/score_features.py

台語：breeze_vs_real＝合成與真人原音兩邊的 Breeze 轉寫重疊率；關鍵詞＝指定讀音那個詞的漢字
在轉寫裡出現的比例（真人原音自己轉不出的詞不計）；念壞＝重疊率 < 0.3。
華語：字錯誤率；中英夾雜另算「中文算字、英文算詞」的錯誤率和英文詞正確率（跟藍鵲官方算法同類）。
語速：同一句加速後的長度比。
"""
import concurrent.futures as cf
import json
import random
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_zh import _S2T, edit_distance, normalize, transcribe_breeze  # noqa: E402

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/features"
_CJK = re.compile(r"[㐀-鿿]")
_TOKEN = re.compile(r"[㐀-鿿]|[a-z']+")


def cjk_overlap(hyp: str, ref: str):
    want = Counter(_CJK.findall(ref))
    if not want:
        return None
    return sum((want & Counter(_CJK.findall(hyp))).values()) / sum(want.values())


def mixed_tokens(text: str) -> list:
    text = re.sub(r"\d", lambda m: "零一二三四五六七八九"[int(m.group())], text)
    return _TOKEN.findall(_S2T.convert(text).lower())


def boot(diffs: dict, n: int = 5000):
    """diffs：句子 → 差值清單；以句子為單位重抽。"""
    rng = random.Random(0)
    keys = list(diffs)
    vals = sorted(
        statistics.fmean(x for k in rng.choices(keys, k=len(keys)) for x in diffs[k]) for _ in range(n)
    )
    mean = statistics.fmean(x for v in diffs.values() for x in v)
    return f"{mean:+.3f} [{vals[int(.025 * n)]:+.3f}, {vals[int(.975 * n) - 1]:+.3f}]"


def seconds(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout)


def transcribe_all(paths: list) -> dict:
    cache_path = OUT / "breeze.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [p for p in paths if str(p) not in cache]
    print(f"transcribe {len(todo)} files", file=sys.stderr, flush=True)
    with cf.ThreadPoolExecutor(4) as pool:
        for p, text in zip(todo, pool.map(transcribe_breeze, todo)):
            cache[str(p)] = text
    cache_path.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


def taiwanese() -> list:
    items = {
        x["utterance_id"]: x
        for x in map(json.loads, (ROOT / "data/tailo_exp/eval/eval_set.jsonl").open(encoding="utf-8"))
    }
    wavs = sorted((OUT / "tw").glob("*/*/*.wav"))
    hyp = transcribe_all([Path(x["audio"]) for x in items.values()] + wavs)
    rows = {}
    for w in wavs:
        system, cond = w.parent.parent.name, w.parent.name
        uid, seed = w.stem.rsplit("_s", 1)
        item = items[uid]
        real, got = _S2T.convert(hyp[item["audio"]]), _S2T.convert(hyp[str(w)])
        word = _CJK.findall(item["word_hanlo"])
        real_kw = sum(c in real for c in word) / len(word) if word else 0
        rows[system, cond, uid, seed] = {
            "score": cjk_overlap(got, real),
            "kw": (sum(c in got for c in word) / len(word)) / real_kw if real_kw else None,
            "sec": seconds(w),
        }
    lines = ["## 台語（naer 40 句 × 2 seed，同一個內建台語女聲）", "",
             "| 條件 | 系統 | 對真人重疊率 | 念壞率 | 指定詞命中 | 長度比（對 1.0 倍） |", "|---|---|---:|---:|---:|---:|"]
    conds = ("plain", "tailo", "speed13", "speed16")
    for cond in conds:
        for system in ("prod", "prod_api", "bm2"):
            group = {k: v for k, v in rows.items() if k[0] == system and k[1] == cond}
            if not group:
                continue
            scores = [v["score"] for v in group.values() if v["score"] is not None]
            kws = [v["kw"] for v in group.values() if v["kw"] is not None]
            ratio = [v["sec"] / rows[system, "plain", k[2], k[3]]["sec"] for k, v in group.items()
                     if (system, "plain", k[2], k[3]) in rows]
            length = f"{statistics.median(ratio):.2f}" if ratio else "—"
            bad = sum(s < 0.3 for s in scores)
            lines.append(
                f"| {cond} | {system} | {statistics.fmean(scores):.3f} | {bad}/{len(scores)} | "
                f"{statistics.fmean(kws):.3f}（n={len(kws)}） | {length} |"
            )
    lines += ["", "| 比較 | 指標 | 差值 [95% CI] |", "|---|---|---|"]

    def diff(label, a, b, metric):
        d = defaultdict(list)
        for (system, cond, uid, seed), v in rows.items():
            if (system, cond) != a:
                continue
            other = rows.get((b[0], b[1], uid, seed))
            if other and v[metric] is not None and other[metric] is not None:
                d[uid].append(v[metric] - other[metric])
        if d:
            lines.append(f"| {label} | {metric} | {boot(d)} |")

    for cond in conds:
        diff(f"{cond}：藍鵲 − 正式", ("bm2", cond), ("prod", cond), "score")
        diff(f"{cond}：藍鵲 − 正式", ("bm2", cond), ("prod", cond), "kw")
        diff(f"{cond}：藍鵲 − 線上", ("bm2", cond), ("prod_api", cond), "score")
        diff(f"{cond}：藍鵲 − 線上", ("bm2", cond), ("prod_api", cond), "kw")
    for system in ("prod", "prod_api", "bm2"):
        for cond in ("tailo", "speed13", "speed16"):
            diff(f"{system}：{cond} − plain", (system, cond), (system, "plain"), "score")
        diff(f"{system}：tailo − plain", (system, "tailo"), (system, "plain"), "kw")
    return lines


def chinese() -> list:
    texts = {r["id"]: r["text"] for r in json.loads((ROOT / "data/poc74/sets/zh300.json").read_text())}
    cs = [t.strip() for t in
          (ROOT / "data/poc74/repos/BlueMagpie-TTS-v2/eval/cs_100.txt").read_text().split("\n") if t.strip()]
    texts.update({f"cs{i + 1:03d}": t for i, t in enumerate(cs)})
    names = {"voxcpm_zh": "原版 VoxCPM2", "bm2": "藍鵲 v2"}
    wavs, base = {}, {}
    for system in names:
        for cond in ("speed13", "speed16", "cs"):
            for w in sorted((OUT / "zh" / system / cond).glob("*.wav")):
                wavs[system, cond, w.stem] = w
        # 1.0 倍直接用先前 zh300 的音檔（同樣的參考音與 seed 1）
        for i in range(1, 41):
            w = ROOT / f"data/poc74/out/{system}/zh300/zh{i:03d}_s1.wav"
            if w.exists():
                base[system, f"zh{i:03d}"] = w
                wavs[system, "speed10", f"zh{i:03d}"] = w
    hyp = transcribe_all(list(wavs.values()))
    lines = ["", "## 華語語速（zh300 前 40 句）", "",
             "| 倍率 | 系統 | 字錯誤率 | 長度比（對 1.0 倍） |", "|---|---|---:|---:|"]
    errs = defaultdict(dict)
    for (system, cond, uid), w in wavs.items():
        if cond == "cs":
            continue
        ref = normalize(texts[uid])
        errs[system, cond][uid] = (edit_distance(ref, normalize(hyp[str(w)])), len(ref))
    for cond, label in (("speed10", "1.0"), ("speed13", "1.3"), ("speed16", "1.6")):
        for system, name in names.items():
            e = errs[system, cond]
            if not e:
                continue
            pairs = [seconds(wavs[system, cond, u]) / seconds(base[system, u]) for u in e if (system, u) in base]
            ratio = f"{statistics.median(pairs):.2f}" if pairs else "—"
            lines.append(f"| {label} | {name} | {sum(a for a, _ in e.values()) / sum(b for _, b in e.values()):.2%} | {ratio} |")
    lines += ["", "## 中英夾雜（藍鵲官方 cs_100）", "",
              "| 系統 | 錯誤率（中文算字、英文算詞） | 英文詞正確率 |", "|---|---:|---:|"]
    per = defaultdict(dict)
    for system, name in names.items():
        total = errors = en_total = en_hit = 0
        for (s, cond, uid), w in wavs.items():
            if s != system or cond != "cs":
                continue
            ref, got = mixed_tokens(texts[uid]), mixed_tokens(hyp[str(w)])
            e = edit_distance(ref, got)
            per[system][uid] = [e / len(ref)]
            errors += e
            total += len(ref)
            want = Counter(t for t in ref if t[0].isascii())
            en_total += sum(want.values())
            en_hit += sum((want & Counter(got)).values())
        if total:
            lines.append(f"| {name} | {errors / total:.2%} | {en_hit / en_total:.1%} |")
    if per["bm2"] and per["voxcpm_zh"]:
        d = {u: [per["bm2"][u][0] - per["voxcpm_zh"][u][0]] for u in per["bm2"] if u in per["voxcpm_zh"]}
        lines += ["", f"藍鵲 − 原版（逐句錯誤率差）：{boot(d)}"]
    return lines


if __name__ == "__main__":
    report = "\n".join(["# POC-74 功能對照（Breeze 評分）", ""] + taiwanese() + chinese())
    (OUT / "summary.md").write_text(report + "\n")
    print(report)
