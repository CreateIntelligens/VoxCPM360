"""naer 訓練資料交叉稽核：官方台羅、Breeze、R2T2 三方比對。

每句記下：
- aligned：漢羅台文與官方台羅能否逐詞對齊（不能代表標註不一致）。
- rate：音節數 / 音檔秒數（抓截斷、整段靜音）。
- r2t2_overlap：R2T2 轉寫（照台語發音寫字，簡體 → 繁體）與漢羅台文的字元重疊率。
- breeze_overlap：Breeze 轉寫（翻成華語）與漢羅台文的字元重疊率。
- asr_agree：兩個 ASR 之間的字元重疊率。

字元重疊率只算漢字，不用 CER（同義改寫與完全錯的 CER 區間重疊）。

需要 opencc，用 Breeze-ASR-360 的 venv 執行：
    /home/altos/Breeze-ASR-360/.venv/bin/python scripts/audit_naer_asr.py ...
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import opencc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from naer_tailo import NAER_ROOT, align, load_annotation, syllable_count  # noqa: E402

BREEZE_URL = "http://localhost:8801/transcribe"
# 設成空字串（R2T2_URL=）就不呼叫 R2T2；服務停用時用這個，不要讓每筆請求失敗
R2T2_URL = os.environ.get("R2T2_URL", "http://localhost:8803/transcribe")
_CJK_RE = re.compile(r"[㐀-鿿\U00020000-\U0002ffff]")
_S2T = opencc.OpenCC("s2t")


def cjk_chars(text: str) -> list[str]:
    return _CJK_RE.findall(text or "")


def overlap(hypothesis: str, reference: str) -> float | None:
    ref = Counter(cjk_chars(reference))
    if not ref:
        return None
    hyp = Counter(cjk_chars(hypothesis))
    return sum((ref & hyp).values()) / sum(ref.values())


def transcribe(url: str, path: Path) -> str:
    # 服務連不上或回傳不是 JSON 就報錯：回空字串會被當成「轉寫不出任何字」，
    # 重疊率變 0，悄悄改變念壞率（12/17 R2T2 停用時就這樣混進評分）
    result = subprocess.run(
        ["curl", "-sS", "-f", "--max-time", "120", "-F", f"file=@{path}", url],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ASR 服務 {url} 失敗（curl {result.returncode}）：{result.stderr.strip()}")
    try:
        return json.loads(result.stdout).get("text") or ""
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ASR 服務 {url} 回傳的不是 JSON：{result.stdout[:200]!r}") from exc


def audio_path(manifest: Path, audio: str) -> Path:
    return (manifest.parent / audio).resolve()


def audit_row(manifest: Path, split_dir: str, row: dict) -> dict:
    annotation = load_annotation(row["audio"], split_dir) or {}
    hanlo = annotation.get("漢羅台文", "")
    tailo = annotation.get("台羅", "")
    path = audio_path(manifest, row["audio"])
    breeze = transcribe(BREEZE_URL, path)
    r2t2 = _S2T.convert(transcribe(R2T2_URL, path))
    return {
        "utterance_id": row["utterance_id"],
        "text": row["text"],
        "text_matches_annotation": hanlo == row["text"],
        "official_check": annotation.get("通過漢羅用字檢查"),
        "aligned": align(hanlo, tailo) is not None if hanlo and tailo else False,
        "rate": syllable_count(tailo) / row["duration"] if tailo else None,
        "breeze": breeze,
        "r2t2": r2t2,
        "breeze_overlap": overlap(breeze, row["text"]),
        "r2t2_overlap": overlap(r2t2, row["text"]),
        "asr_agree": overlap(breeze, r2t2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=NAER_ROOT / "manifests/voxcpm2/train.jsonl")
    parser.add_argument("--split-dir", default="TAT-MOE-train")
    parser.add_argument("--sample", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.open(encoding="utf-8")]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.sample]

    done = set()
    if args.out.exists():
        done = {json.loads(line)["utterance_id"] for line in args.out.open(encoding="utf-8")}
    todo = [row for row in rows if row["utterance_id"] not in done]
    print(f"total={len(rows)} done={len(done)} todo={len(todo)}", flush=True)

    with args.out.open("a", encoding="utf-8") as handle, cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(audit_row, args.manifest, args.split_dir, row) for row in todo]
        for index, future in enumerate(cf.as_completed(futures), 1):
            handle.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
            if index % 200 == 0:
                handle.flush()
                print(f"progress {index}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
