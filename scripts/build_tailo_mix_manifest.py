"""產生台羅混排實驗的訓練／驗證 manifest。

兩組用同一批句子（先經 audit_naer_asr.py 稽核過濾），只差文字：
- plain：漢羅台文原樣。
- tailo：mix_ratio 比例的句子，挑 1～max_words 個對得齊的多字漢字詞，換成
  官方台羅（調號、小寫），前後空白規則與線上 {詞} 展開相同。

naer 原本只在沒有標準漢字的詞寫台羅（18.4% 的句子）；這組要測的是「有漢字的詞
也換成台羅」來訓練，能不能讓推論時的 {詞} 念得更準。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from naer_tailo import NAER_ROOT, align, is_cjk_word, load_annotation  # noqa: E402


def pad(text: str, start: int, end: int, replacement: str) -> str:
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    prefix = " " if before and before.isalnum() else ""
    suffix = " " if after and after.isalnum() else ""
    return f"{prefix}{replacement}{suffix}"


def mix_tailo(text: str, tailo: str, rng: random.Random, max_words: int) -> tuple[str, list[dict]]:
    aligned = align(text, tailo)
    if not aligned:
        return text, []
    candidates = [w for w in aligned if is_cjk_word(w.hanlo) and len(w.hanlo) >= 2]
    if not candidates:
        return text, []
    chosen = sorted(
        rng.sample(candidates, k=min(len(candidates), rng.randint(1, max_words))),
        key=lambda w: w.start,
    )
    out, cursor = [], 0
    for word in chosen:
        out.append(text[cursor : word.start])
        out.append(pad(text, word.start, word.end, word.tailo.lower()))
        cursor = word.end
    out.append(text[cursor:])
    return "".join(out), [{"hanlo": w.hanlo, "tailo": w.tailo.lower()} for w in chosen]


def absolute(manifest: Path, row: dict) -> dict:
    row = dict(row)
    for key in ("audio", "ref_audio"):
        if row.get(key):
            row[key] = str((manifest.parent / row[key]).resolve())
    return row


def keep(audit: dict, args: argparse.Namespace) -> bool:
    if not audit["aligned"] or audit["official_check"] != "True":
        return False
    if audit["rate"] is None or not args.min_rate <= audit["rate"] <= args.max_rate:
        return False
    # 單看 ASR 跟文字的重疊率會誤判：R2T2 會判錯語言（整句英文、韓文），Breeze
    # 會意譯（逐項攢透透 → 每樣都準備好）。只有兩個 ASR 彼此一致、卻都跟文字
    # 對不上時，才當作文字可能有錯。短句 ASR 本來就不穩，不套這條。
    if len(audit["text"]) >= args.min_chars_for_asr:
        r2t2, breeze, agree = (audit[k] or 0.0 for k in ("r2t2_overlap", "breeze_overlap", "asr_agree"))
        if agree >= args.min_asr_agree and max(r2t2, breeze) < args.max_text_overlap:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=NAER_ROOT / "manifests/voxcpm2/train.jsonl")
    parser.add_argument("--val-manifest", type=Path, default=NAER_ROOT / "manifests/voxcpm2/val_unseen.jsonl")
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mix-ratio", type=float, default=0.6)
    parser.add_argument("--max-words", type=int, default=2)
    parser.add_argument("--min-rate", type=float, required=True)
    parser.add_argument("--max-rate", type=float, required=True)
    parser.add_argument("--max-text-overlap", type=float, default=0.3)
    parser.add_argument("--min-asr-agree", type=float, default=0.5)
    parser.add_argument("--min-chars-for-asr", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    audits = {}
    for line in args.audit.open(encoding="utf-8"):
        audit = json.loads(line)
        audits[audit["utterance_id"]] = audit
    rows = {
        row["utterance_id"]: row
        for row in map(json.loads, args.train_manifest.open(encoding="utf-8"))
        if row["utterance_id"] in audits
    }
    kept = sorted(uid for uid, audit in audits.items() if uid in rows and keep(audit, args))
    dropped = len(audits) - len(kept)

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mixed_count = 0
    with (args.out_dir / "train_plain.jsonl").open("w", encoding="utf-8") as plain, (
        args.out_dir / "train_tailo.jsonl"
    ).open("w", encoding="utf-8") as tailo_out, (args.out_dir / "tailo_substitutions.jsonl").open(
        "w", encoding="utf-8"
    ) as subs:
        for uid in kept:
            row = absolute(args.train_manifest, rows[uid])
            plain.write(json.dumps(row, ensure_ascii=False) + "\n")
            mixed = dict(row)
            if rng.random() < args.mix_ratio:
                annotation = load_annotation(rows[uid]["audio"], "TAT-MOE-train")
                text, chosen = mix_tailo(row["text"], annotation["台羅"], rng, args.max_words)
                if chosen:
                    mixed["text"] = text
                    mixed_count += 1
                    subs.write(json.dumps({"utterance_id": uid, "text": text, "words": chosen}, ensure_ascii=False) + "\n")
            tailo_out.write(json.dumps(mixed, ensure_ascii=False) + "\n")

    val_rows = [json.loads(line) for line in args.val_manifest.open(encoding="utf-8")]
    random.Random(args.seed).shuffle(val_rows)
    with (args.out_dir / "val_plain.jsonl").open("w", encoding="utf-8") as val:
        for row in val_rows[: args.val_size]:
            val.write(json.dumps(absolute(args.val_manifest, row), ensure_ascii=False) + "\n")

    summary = {
        "audited": len(audits),
        "kept": len(kept),
        "dropped": dropped,
        "tailo_mixed_rows": mixed_count,
        "val": min(args.val_size, len(val_rows)),
        "filters": {k: getattr(args, k) for k in ("min_rate", "max_rate", "max_text_overlap", "min_asr_agree", "min_chars_for_asr", "mix_ratio", "max_words")},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
