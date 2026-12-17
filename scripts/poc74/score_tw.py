"""POC-74 台語組彙整：讀 score_tailo_eval.py 產生的 scores.jsonl，算回轉分數與念壞率，並和正式模型逐句配對比較。

念壞：Breeze 與 R2T2 的轉寫跟真人原音轉寫的重疊率都 < 0.3（與 12/10 參考音評估同一判準）；
缺一個評審的分數時只看另一個。
    python3 scripts/poc74/score_tw.py data/poc74/tw/naer40 data/poc74/tw/tai8_120 data/poc74/tw/hard
"""
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

# 預設對照離線那次；BASELINE=prod_api 改對照線上 API 合成的結果
BASELINE = os.environ.get("BASELINE", "prod_0820")
BAD = 0.3


def is_bad(r: dict) -> bool:
    # 只看 Breeze：R2T2 服務 12/16 起停用，之後評的系統 R2T2 轉寫是空的（分數記成 0），
    # 兩個 ASR 都 < 0.3 的判準會讓新舊系統用不同標準比較。
    return r["breeze_vs_real"] is not None and r["breeze_vs_real"] < BAD


def boot_by_utt(diffs: dict, n: int = 2000, seed: int = 0) -> list:
    """以句子為單位重抽（同一句的多個 seed 一起抽），避免把 seed 當成獨立樣本。"""
    rng = random.Random(seed)
    utts = list(diffs)
    vals = []
    for _ in range(n):
        pick = [x for u in (rng.choice(utts) for _ in utts) for x in diffs[u]]
        vals.append(sum(pick) / len(pick))
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]


def main() -> None:
    lines = ["| 題組 | 系統 | 樣本 | Breeze 對真人 | 念壞率 | 對正式模型：分數差 [95% CI] | 念壞率差 [95% CI] |",
             "|---|---|---:|---:|---:|---|---|"]
    for d in map(Path, sys.argv[1:]):
        rows = [json.loads(line) for line in (d / "scores.jsonl").open(encoding="utf-8")]
        by = defaultdict(dict)
        for r in rows:
            by[r["model"]][(r["utterance_id"], r["seed"])] = r
        base = by.get(BASELINE, {})
        for model in sorted(by, key=lambda m: m != BASELINE):
            items = by[model]
            n = len(items)
            bad = sum(is_bad(r) for r in items.values())
            mean = sum(r["breeze_vs_real"] for r in items.values()) / n
            score_txt = bad_txt = "—"
            if model != BASELINE and base:
                sd, bd = defaultdict(list), defaultdict(list)
                for k, r in items.items():
                    if k in base:
                        sd[k[0]].append(r["breeze_vs_real"] - base[k]["breeze_vs_real"])
                        bd[k[0]].append(is_bad(r) - is_bad(base[k]))
                if sd:
                    m = sum(sum(v) for v in sd.values()) / sum(len(v) for v in sd.values())
                    lo, hi = boot_by_utt(sd)
                    score_txt = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    m = sum(sum(v) for v in bd.values()) / sum(len(v) for v in bd.values())
                    lo, hi = boot_by_utt(bd)
                    bad_txt = f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}]"
            lines.append(f"| {d.name} | {model} | {n} | {mean:.3f} | {bad}/{n}（{bad / n:.1%}） | {score_txt} | {bad_txt} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
