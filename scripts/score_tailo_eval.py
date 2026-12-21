"""台羅混排實驗的評分（主機上跑，用 Breeze-ASR-360 的 venv，要 opencc）。

每個合成檔與真人原音都送 Breeze 與 R2T2 轉寫，指標都拿「真人原音的轉寫」當參照，
繞過「ASR 寫華語、文字是台語漢字」對不上的問題：
- r2t2_vs_real / breeze_vs_real：合成轉寫與真人轉寫的字元重疊率（越高越接近真人）。
- keyword：被換成台羅的那個詞，其漢字在合成的 R2T2 轉寫裡出現的比例，除以真人
  原音的同一比例（真人自己都轉不出來的詞不計）。
- seed_agree：同一句兩個 seed 的 R2T2 轉寫互相重疊率（穩定度）。
- truncated：合成長度不到真人的一半或超過兩倍。

都量不到破音，最後仍要人耳聽。

    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/score_tailo_eval.py --eval-dir ...
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_naer_asr import BREEZE_URL, R2T2_URL, _S2T, cjk_chars, overlap, transcribe  # noqa: E402


def transcribe_both(path: Path) -> dict:
    # R2T2_URL 為空：只用 Breeze，R2T2 相關分數記成 None（不是 0）
    return {
        "breeze": transcribe(BREEZE_URL, path),
        "r2t2": _S2T.convert(transcribe(R2T2_URL, path)) if R2T2_URL else None,
    }


def keyword_rate(word: str, transcript: str) -> float:
    chars = cjk_chars(word)
    return sum(ch in transcript for ch in chars) / len(chars) if chars else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    items = {
        item["utterance_id"]: item
        for item in map(json.loads, (args.eval_dir / "eval_set.jsonl").open(encoding="utf-8"))
    }
    cache_path = args.eval_dir / "transcripts.json"
    cache: dict[str, dict] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    paths = [Path(item["audio"]) for item in items.values()]
    paths += sorted(args.eval_dir.glob("*/*/*.wav"))
    todo = [p for p in paths if str(p) not in cache]
    print(f"transcribe {len(todo)} files", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for path, result in zip(todo, pool.map(transcribe_both, todo)):
            cache[str(path)] = result
    cache_path.write_text(json.dumps(cache, ensure_ascii=False))

    rows = []
    for wav in sorted(args.eval_dir.glob("*/*/*.wav")):
        model, condition = wav.parent.parent.name, wav.parent.name
        uid, seed = wav.stem.rsplit("_s", 1)
        item = items[uid]
        real = cache[item["audio"]]
        synth = cache[str(wav)]
        has_r2t2 = real.get("r2t2") is not None and synth.get("r2t2") is not None
        # 只有台羅實驗的評估集有被替換的詞；eval_roundtrip.py 的沒有。
        word = item.get("word_hanlo")
        real_kw = keyword_rate(word, real["r2t2"]) if word and has_r2t2 else 0.0
        with wave.open(str(wav)) as handle:
            ratio = handle.getnframes() / handle.getframerate() / item["duration"]
        rows.append(
            {
                "model": model,
                "condition": condition,
                "utterance_id": uid,
                "seed": seed,
                "r2t2_vs_real": overlap(synth["r2t2"], real["r2t2"]) if has_r2t2 else None,
                "breeze_vs_real": overlap(synth["breeze"], real["breeze"]),
                "keyword": keyword_rate(word, synth["r2t2"]) / real_kw if real_kw > 0 else None,
                # tai8 字幕是華語，Breeze 也寫華語，可以直接比；naer 是台語漢字，這項偏低是正常的。
                "breeze_vs_text": overlap(synth["breeze"], item["plain"]),
                "duration_ratio": ratio,
                "truncated": ratio < 0.5 or ratio > 2.0,
                "r2t2": synth["r2t2"],
            }
        )
    (args.eval_dir / "scores.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_group[(row["model"], row["condition"])].append(row)

    def mean(values: list) -> float | None:
        values = [v for v in values if v is not None]
        return round(statistics.fmean(values), 4) if values else None

    summary = {}
    for (model, condition), group in sorted(by_group.items()):
        per_item: dict[str, list[str]] = defaultdict(list)
        for row in group:
            per_item[row["utterance_id"]].append(row["r2t2"])
        agree = [overlap(a[0], a[1]) for a in per_item.values() if len(a) >= 2 and None not in a[:2]]
        summary[f"{model}/{condition}"] = {
            "n": len(group),
            "r2t2_vs_real": mean([r["r2t2_vs_real"] for r in group]),
            "breeze_vs_real": mean([r["breeze_vs_real"] for r in group]),
            "breeze_vs_text": mean([r["breeze_vs_text"] for r in group]),
            "keyword": mean([r["keyword"] for r in group]),
            "seed_agree": mean(agree),
            "truncated": sum(r["truncated"] for r in group),
        }
    summary["paired"] = paired_differences(rows)
    (args.eval_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def paired_differences(rows: list[dict], resamples: int = 5000) -> dict:
    """同一句、同一寫法下兩個模型逐句相減（seed 先平均），bootstrap 95% 信賴區間。

    區間不含 0 才算有差；句子間差異很大，只看平均值會把噪音當成效果。
    """
    import random

    per_item: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        for metric in ("keyword", "r2t2_vs_real", "breeze_vs_real", "breeze_vs_text"):
            if row[metric] is not None:
                per_item[(row["model"], row["condition"], metric, row["utterance_id"])].append(row[metric])
    means = {key: statistics.fmean(values) for key, values in per_item.items()}
    models = sorted({key[0] for key in means})
    rng = random.Random(0)
    result = {}
    for condition in ("plain", "tailo"):
        for metric in ("keyword", "r2t2_vs_real", "breeze_vs_real", "breeze_vs_text"):
            for i, a in enumerate(models):
                for b in models[i + 1 :]:
                    diffs = [
                        means[(b, condition, metric, uid)] - means[(a, condition, metric, uid)]
                        for (m, c, met, uid) in means
                        if m == a and c == condition and met == metric
                        and (b, condition, metric, uid) in means
                    ]
                    if len(diffs) < 5:
                        continue
                    boots = sorted(
                        statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples)
                    )
                    result[f"{condition}/{metric}/{b}-{a}"] = {
                        "n": len(diffs),
                        "mean": round(statistics.fmean(diffs), 4),
                        "ci95": [round(boots[int(0.025 * resamples)], 4), round(boots[int(0.975 * resamples)], 4)],
                    }
    # 同一模型「換成台羅」減「照原文」：B 組要做的就是把這個落差縮小。
    for model in models:
        for metric in ("keyword", "r2t2_vs_real", "breeze_vs_real"):
            diffs = [
                means[(model, "tailo", metric, uid)] - value
                for (m, c, met, uid), value in means.items()
                if m == model and c == "plain" and met == metric
                and (model, "tailo", metric, uid) in means
            ]
            if len(diffs) < 5:
                continue
            boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
            result[f"gap/{metric}/{model}"] = {
                "n": len(diffs),
                "mean": round(statistics.fmean(diffs), 4),
                "ci95": [round(boots[int(0.025 * resamples)], 4), round(boots[int(0.975 * resamples)], 4)],
            }
    return result


if __name__ == "__main__":
    main()
