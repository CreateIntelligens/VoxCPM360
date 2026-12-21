"""POC-74 長文字題組：naer test_unseen 同一位語者、同一場的連續句子組成「長句」與「段落」。

句編號 A004-1.0、1.1…：連字號後第一個數字是段落、小數點後是句序。真人原音每句各一個檔，
參照文字用逐句 Breeze 轉寫（和先前回轉評估同一套）。
    python3 scripts/poc74/long_set.py   （主機）
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path("/home/altos/VoxCPM360")
NAS = Path("/mnt/nas/dataset202607_1/naer")
OUT = ROOT / "data/poc74/long/set.json"
sys_path = ROOT / "scripts"


def main() -> None:
    import sys
    sys.path.insert(0, str(sys_path))
    from naer_tailo import load_annotation

    manifest = NAS / "manifests/voxcpm2/test_unseen.jsonl"
    rows = [json.loads(x) for x in manifest.open(encoding="utf-8")]
    para = collections.defaultdict(list)
    for r in rows:
        m = re.match(r"(.+)_(A\d+)-(\d+)\.(\d+)$", r["utterance_id"])
        if m:
            para[(m.group(1), m.group(2), int(m.group(3)))].append((int(m.group(4)), r))

    def build(kind, key, items):
        items = sorted(items, key=lambda x: x[0])
        texts, audios, durs = [], [], 0.0
        for _, r in items:
            ann = load_annotation(r["audio"], "TAT-MOE-test")
            if not ann:
                return None
            texts.append(ann["漢羅台文"])
            audios.append(str((manifest.parent / r["audio"]).resolve()))
            durs += r["duration"]
        return {"id": f"{kind}_{key[0][-7:]}_{key[1]}_{key[2]}", "kind": kind, "text": "".join(texts),
                "segments": audios, "real_seconds": round(durs, 2), "n_sentences": len(items)}

    keys = sorted(para)
    out, used = [], set()
    # 約 50 字（45～60 字）：同一段落連續 2～5 句，段落至少 6 句，每位語者最多一組
    for key in keys:
        if len(para[key]) < 6 or key[0] in used:
            continue
        seq = sorted(para[key], key=lambda x: x[0])
        for start in range(0, len(seq) - 1):
            hit = None
            for n in range(2, 6):
                if start + n > len(seq):
                    break
                item = build("long50", key, seq[start:start + n])
                if item and 45 <= len(item["text"]) <= 60:
                    hit = item
                    break
            if hit:
                out.append(hit)
                used.add(key[0])
                break
        if len(out) >= 24:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for kind in ("long50",):
        sel = [x for x in out if x["kind"] == kind]
        print(kind, len(sel), "筆；真人秒數", round(sum(x["real_seconds"] for x in sel) / max(len(sel), 1), 1),
              "平均；字數", round(sum(len(x["text"]) for x in sel) / max(len(sel), 1)), "平均")


if __name__ == "__main__":
    main()
