"""從回轉評估的候選音檔建 Diffusion-DPO 的（好, 壞）配對。

候選由 eval_roundtrip.py --split train 產生（同一句多個 seed），score_tailo_eval.py 打過分。
每句取 Breeze 對真人重疊率最高與最低的兩個 seed，差距 ≥ --min-gap 才收。
輸出兩份對齊的 manifest（chosen／rejected 同序同文字），audio 指向合成檔，ref_audio 沿用合成時的參考音。

    python3 scripts/build_dpo_pairs.py --candidates data/experiments/dpo/candidates --out data/experiments/dpo/pairs
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="prod_0820")
    parser.add_argument("--min-gap", type=float, default=0.2)
    parser.add_argument("--dataset-id", type=int, default=1, help="tai8=1、naer=0，同正式模型的 mixed 訓練")
    parser.add_argument("--host-root", type=Path, default=Path("/home/altos/VoxCPM360"), help="掛進訓練容器的主機目錄")
    parser.add_argument("--container-root", type=Path, default=Path("/app"), help="該目錄在容器裡的位置")
    args = parser.parse_args()

    def in_container(path: Path) -> str:
        path, container = path.resolve(), args.container_root
        if path.is_relative_to(container):
            return str(path)
        # 不在掛載目錄下就報錯，不要寫出訓練時讀不到的主機路徑
        return str(container / path.relative_to(args.host_root.resolve()))

    items = {i["utterance_id"]: i for i in map(json.loads, (args.candidates / "eval_set.jsonl").open(encoding="utf-8"))}
    by_uid: dict[str, list[dict]] = defaultdict(list)
    for row in map(json.loads, (args.candidates / "scores.jsonl").open(encoding="utf-8")):
        if row["model"] == args.model and row["breeze_vs_real"] is not None:
            by_uid[row["utterance_id"]].append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    chosen_rows, rejected_rows, gaps = [], [], []
    for uid, rows in sorted(by_uid.items()):
        if len(rows) < 2:
            continue
        best = max(rows, key=lambda r: r["breeze_vs_real"])
        worst = min(rows, key=lambda r: r["breeze_vs_real"])
        gap = best["breeze_vs_real"] - worst["breeze_vs_real"]
        if gap < args.min_gap:
            continue
        item = items[uid]
        for target, row in ((chosen_rows, best), (rejected_rows, worst)):
            wav = args.candidates / args.model / "plain" / f"{uid}_s{row['seed']}.wav"
            target.append(
                {
                    "utterance_id": uid,
                    "text": item["plain"],
                    "audio": in_container(wav),
                    "ref_audio": item["ref_audio"],
                    "dataset_id": args.dataset_id,
                    "breeze_vs_real": row["breeze_vs_real"],
                }
            )
        gaps.append(gap)

    for name, rows in (("chosen", chosen_rows), ("rejected", rejected_rows)):
        (args.out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    mean_gap = sum(gaps) / len(gaps) if gaps else 0.0
    print(f"sentences={len(by_uid)} pairs={len(chosen_rows)} mean_gap={mean_gap:.3f}")


if __name__ == "__main__":
    main()
