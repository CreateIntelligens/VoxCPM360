"""tai8 稽核的第二意見：Breeze 轉不出中文的句子（no_chinese）再送 R2T2。

Breeze 常把台語判成別的語言（整句土耳其文、瑞典文），單看它會把好資料剔掉。
R2T2 照台語發音寫字（簡體），轉繁體後跟字幕比字元重疊率，寫出
no_chinese_r2t2.jsonl 給 summarize_tai8_audit.py 用。

要先跑過 summarize_tai8_audit.py 產生 *_flags.jsonl；需要 opencc，用 Breeze-ASR-360 的 venv：
    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/crosscheck_tai8_r2t2.py --audit-dir data/tai8_audit
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_naer_asr import R2T2_URL, _S2T, overlap, transcribe  # noqa: E402
from audit_tai8_asr import TAI8_ROOT  # noqa: E402

SPLITS = ("train", "val_seen", "val_unseen", "test_unseen")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    audio = {}
    for split in SPLITS:
        manifest = TAI8_ROOT / "manifests/voxcpm2" / f"{split}.jsonl"
        for line in manifest.open(encoding="utf-8"):
            row = json.loads(line)
            audio[row["utterance_id"]] = (manifest.parent / row["audio"]).resolve()

    rows = []
    for split in SPLITS:
        path = args.audit_dir / f"{split}_flags.jsonl"
        if path.exists():
            rows += [r for r in map(json.loads, path.open(encoding="utf-8")) if r["flag"] == "no_chinese"]

    def check(row: dict) -> dict:
        text = _S2T.convert(transcribe(R2T2_URL, audio[row["utterance_id"]]))
        return {**row, "r2t2": text, "r2t2_overlap": overlap(text, row["text"])}

    with cf.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(check, rows))
    out = args.audit_dir / "no_chinese_r2t2.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    kept = sum((r["r2t2_overlap"] or 0) >= 0.25 for r in results)
    print(f"rows={len(results)} r2t2_overlap>=0.25: {kept}")


if __name__ == "__main__":
    main()
