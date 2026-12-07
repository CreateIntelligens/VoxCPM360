"""tai8 全量 ASR 稽核：每句送 Breeze 批次轉寫，跟字幕文字比字元重疊率。

tai8 的文字是華語字幕，Breeze 也輸出華語，兩邊可以直接比（naer 是台語漢字才需要
R2T2 交叉）。每句記下：
- recall：字幕的漢字有多少出現在 ASR 轉寫裡。
- precision：ASR 轉寫的漢字有多少出現在字幕裡。
- Breeze 自己的 suspect／reasons／avg_logprob。

時間軸偏移（字幕整段錯位，tai8 已知的主要錯誤）留給 summarize_tai8_audit.py：
它拿低分句的 ASR 去比同一集前後句的字幕。

只用標準函式庫，主機 python3 即可：
    python3 scripts/audit_tai8_asr.py --out data/tai8_audit/train.jsonl --split train
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

TAI8_ROOT = Path("/mnt/nas/dataset202607_1/tai8")
BATCH_URL = "http://localhost:8801/transcribe/batch"
BATCH_SIZE = 16  # Breeze ASR_MAX_BATCH_SIZE
_CJK_RE = re.compile(r"[㐀-鿿\U00020000-\U0002ffff]")
# 數字兩邊寫法不一（664 vs 六百六十四），逐字換成國字只救得回一部分，但不會誤判。
_DIGITS = str.maketrans("0123456789", "〇一二三四五六七八九")


def chars(text: str) -> Counter:
    return Counter(_CJK_RE.findall((text or "").translate(_DIGITS)))


def overlap(hypothesis: str, reference: str) -> float | None:
    ref = chars(reference)
    if not ref:
        return None
    return sum((ref & chars(hypothesis)).values()) / sum(ref.values())


def transcribe_batch(paths: list[Path]) -> list[dict]:
    """Breeze 失敗就一直等到恢復，不寫錯誤結果。

    全量要跑一天以上，中途 Breeze 重啟或滿載很正常；把失敗記成 asr_error 會讓
    續跑時跳過那批，等於永久漏掉。個別檔的 error（例如音檔壞了）照實記下。
    """
    cmd = ["curl", "-s", "--max-time", "600", BATCH_URL]
    for path in paths:
        cmd += ["-F", f"files=@{path}"]
    delay = 10
    while True:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, list) and len(payload) == len(paths):
            return payload
        print(f"breeze unavailable, retry in {delay}s: {result.stdout[:120]!r}", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 300)


def audit_batch(manifest: Path, rows: list[dict]) -> list[dict]:
    paths = [(manifest.parent / row["audio"]).resolve() for row in rows]
    results = transcribe_batch(paths)
    out = []
    for row, result in zip(rows, results):
        asr = result.get("text")
        out.append(
            {
                "utterance_id": row["utterance_id"],
                "speaker_id": row["speaker_id"],
                "episode": row["episode"],
                "duration": row["duration"],
                "text": row["text"],
                "asr": asr,
                "error": result.get("error"),
                "suspect": result.get("suspect"),
                "reasons": result.get("reasons"),
                "avg_logprob": result.get("avg_logprob"),
                "recall": overlap(asr, row["text"]) if asr is not None else None,
                "precision": overlap(row["text"], asr) if asr is not None else None,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, help="train / val_seen / val_unseen / test_unseen")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    manifest = TAI8_ROOT / "manifests/voxcpm2" / f"{args.split}.jsonl"
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    done = set()
    if args.out.exists():
        for line in args.out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["utterance_id"])
            except json.JSONDecodeError:
                pass
    todo = [row for row in rows if row["utterance_id"] not in done]
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(f"split={args.split} total={len(rows)} done={len(done)} todo={len(todo)} batches={len(batches)}", flush=True)

    started = time.time()
    with args.out.open("a", encoding="utf-8") as handle, cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(audit_batch, manifest, batch) for batch in batches]
        for index, future in enumerate(cf.as_completed(futures), 1):
            for record in future.result():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 100 == 0:
                rate = index * BATCH_SIZE / (time.time() - started)
                eta = (len(batches) - index) * BATCH_SIZE / rate / 3600
                print(f"progress {index}/{len(batches)} batches, {rate:.1f} rows/s, eta {eta:.1f}h", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
