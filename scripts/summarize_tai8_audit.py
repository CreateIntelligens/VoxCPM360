"""彙整 tai8 ASR 稽核結果：逐句標記、找錯位區段、產出剔除清單與清理後的 manifest。

同一集的句子分散在 train／val／test 各 split，鄰句比對與區段偵測都要整集一起看，
所以四個 split 一起載入、一起判斷，最後再依 split 寫出。

逐句標記（flag，優先序由上而下）：
- misaligned_region：所在區段的字幕與聲音整段對不上。tai8 的錯位多是「一集進行到
  一半才開始整段平移數秒」（剪映校正），所以在每集內依行號開滑動視窗，視窗內
  重疊率中位數低於門檻就整段標記。2026-12 全量結果與 2026-09 互相關調查的
  10 集、錯位起點完全一致（見 docs/plans/2026-12-06-tai8-audit.md）。
- asr_error：Breeze 回錯或沒結果。
- no_chinese：字幕至少 4 個字，Breeze 卻沒有任何漢字，而且 R2T2 也對不上（靜音、音樂、
  切錯段）。Breeze 常把台語判成別的語言（土耳其文、瑞典文），單看它會錯殺：全量
  1,156 句裡有 35% R2T2 轉得出字幕內容，那些改標 ok_r2t2 保留。
  R2T2 結果來自 no_chinese_r2t2.jsonl（見 docs/plans/2026-12-06-tai8-audit.md）；沒有這個檔就只看 Breeze。
- ok_r2t2：Breeze 沒轉出中文，但 R2T2 重疊率 ≥ R2T2_KEEP，保留。
- shifted：零星錯位：自己的分數低，但 ASR 跟前後 1～2 句的字幕對得明顯更好。
- mismatch：對不上也不像錯位。台語劇的字幕本來就常意譯，只當待抽查，不剔除。
- ok

剔除：misaligned_region、no_chinese、shifted。

    python3 scripts/summarize_tai8_audit.py --audit-dir data/tai8_audit
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_tai8_asr import TAI8_ROOT, chars, overlap  # noqa: E402

SPLITS = ("train", "val_seen", "val_unseen", "test_unseen")
MIN_CHARS = 4
LOW = 0.25
SHIFT_MARGIN = 0.3
SHIFT_MIN = 0.5
# 區段偵測：視窗內至少 REGION_MIN_SCORED 句有分數才判斷；中位數低於 REGION_MEDIAN 即錯位。
REGION_WINDOW = 80
REGION_MIN_SCORED = 20
REGION_MEDIAN = 0.3
R2T2_KEEP = 0.25
DROP_FLAGS = ("misaligned_region", "no_chinese", "shifted")


def line_index(utterance_id: str) -> int:
    # drama1_041_016_041_016_000197_000001 → 000197 是該集的行號（時間順序）
    return int(utterance_id.split("_")[-2])


def episode_key(row: dict) -> str:
    return f"{row['utterance_id'].split('_')[0]}_ep{int(row['episode']):03d}"


def score(row: dict) -> float | None:
    if row.get("recall") is None:
        return None
    return max(row["recall"] or 0.0, row["precision"] or 0.0)


def misaligned_mask(episode_rows: list[dict]) -> list[bool]:
    scores = [score(row) for row in episode_rows]
    half = REGION_WINDOW // 2
    mask = []
    for index in range(len(episode_rows)):
        window = [s for s in scores[max(0, index - half) : index + half] if s is not None]
        mask.append(len(window) >= REGION_MIN_SCORED and statistics.median(window) < REGION_MEDIAN)
    return mask


def row_flag(row: dict, episode_rows: list[dict], index: int) -> str:
    if row.get("asr") is None or row.get("error"):
        return "asr_error"
    if sum(chars(row["text"]).values()) < MIN_CHARS:
        return "ok"  # 短句 ASR 不穩，不判
    if sum(chars(row["asr"]).values()) == 0:
        return "no_chinese"
    own = score(row) or 0.0
    if own >= LOW:
        return "ok"
    neighbours = [episode_rows[j] for j in (index - 2, index - 1, index + 1, index + 2) if 0 <= j < len(episode_rows)]
    best = max(
        (max(overlap(row["asr"], n["text"]) or 0.0, overlap(n["text"], row["asr"]) or 0.0) for n in neighbours),
        default=0.0,
    )
    row["neighbour_best"] = best
    return "shifted" if best >= SHIFT_MIN and best >= own + SHIFT_MARGIN else "mismatch"


def flag_all(rows: list[dict], r2t2: dict[str, float] | None = None) -> dict[str, list[dict]]:
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        row["episode_key"] = episode_key(row)
        by_episode[row["episode_key"]].append(row)
    for episode_rows in by_episode.values():
        episode_rows.sort(key=lambda r: line_index(r["utterance_id"]))
        mask = misaligned_mask(episode_rows)
        for index, row in enumerate(episode_rows):
            row["flag"] = "misaligned_region" if mask[index] else row_flag(row, episode_rows, index)
            if row["flag"] == "no_chinese" and r2t2 and r2t2.get(row["utterance_id"], 0.0) >= R2T2_KEEP:
                row["flag"] = "ok_r2t2"
    return by_episode


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict] = []
    for split in SPLITS:
        path = args.audit_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        for row in load(path):
            row["split"] = split
            rows.append(row)
    r2t2_path = args.audit_dir / "no_chinese_r2t2.jsonl"
    r2t2 = (
        {r["utterance_id"]: r["r2t2_overlap"] or 0.0 for r in load(r2t2_path)}
        if r2t2_path.exists()
        else None
    )
    by_episode = flag_all(rows, r2t2)

    report: dict = {"splits": {}, "episodes_with_misaligned_region": {}}
    clean_dir = args.audit_dir / "clean_manifests"
    clean_dir.mkdir(exist_ok=True)
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            continue
        counts = Counter(row["flag"] for row in split_rows)
        dropped = {row["utterance_id"] for row in split_rows if row["flag"] in DROP_FLAGS}
        report["splits"][split] = {
            "rows": len(split_rows),
            "flags": dict(counts),
            "dropped": len(dropped),
            "dropped_rate": round(len(dropped) / len(split_rows), 4),
        }
        with (args.audit_dir / f"{split}_flags.jsonl").open("w", encoding="utf-8") as handle:
            for row in split_rows:
                keys = ("utterance_id", "episode_key", "flag", "recall", "precision", "neighbour_best", "text", "asr")
                handle.write(json.dumps({k: row.get(k) for k in keys}, ensure_ascii=False) + "\n")
        # 清理後的 manifest：原樣保留欄位與相對路徑，放回原 manifest 旁邊也能用。
        source = TAI8_ROOT / "manifests/voxcpm2" / f"{split}.jsonl"
        with source.open(encoding="utf-8") as src, (clean_dir / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for line in src:
                if json.loads(line)["utterance_id"] not in dropped:
                    out.write(line)

    for key, episode_rows in sorted(by_episode.items()):
        bad = [i for i, row in enumerate(episode_rows) if row["flag"] == "misaligned_region"]
        if bad:
            report["episodes_with_misaligned_region"][key] = {
                "rows": len(episode_rows),
                "misaligned": len(bad),
                "misaligned_rate": round(len(bad) / len(episode_rows), 3),
                "starts_at": round(bad[0] / len(episode_rows), 3),
            }
    (args.audit_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
