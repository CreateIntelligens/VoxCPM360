"""POC-74 盲聽包：把各系統的音檔打亂、改成匿名題號，附評分表；答案另存，不放進包裡。

    python3 build_blind.py zh   # 華語：念法 20 題、整句 20 題，各 4 個系統
    python3 build_blind.py tw   # 台語：naer 10 句＋難句 10 句，正式模型與藍鵲 v2

所有音檔統一轉成 16 kHz 單聲道、響度 -20 LUFS：藍鵲只輸出 16 kHz，不統一的話一聽頻寬就知道是哪個系統。
openVman 的串流本來就是 16 kHz，所以這個條件也接近實際使用。
"""
import argparse
import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/altos/VoxCPM360")
SETS = ROOT / "data/poc74/sets"
ZH_SYSTEMS = ("voxcpm_zh", "bm2", "qwen", "breezy")
# VoxCPM360 用線上 API 合成的版本（prod_api），與使用者實際聽到的一致
TW_SYSTEMS = ("prod_api", "bm2")
LONG_SYSTEMS = ("prod_api", "bm2")
SHUFFLE_SEED = 74  # 只用來抽題


def convert(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-af", "loudnorm=I=-20:TP=-2:LRA=11", "-ar", "16000", "-ac", "1", str(dst)],
        check=True,
    )


def write_sheet(path: Path, header: list[str], rows: list[list[str]]) -> None:
    # utf-8-sig：Excel 直接開才不會亂碼
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build(pack_dir: Path, clips: list[dict], header: list[str], row_of) -> list[dict]:
    """clips: {src, system, item...}；打亂後依序編號，回傳答案。"""
    missing = [c for c in clips if not c["src"].exists()]
    for c in missing:
        print("缺檔，略過：", c["src"], file=sys.stderr)
    clips = [c for c in clips if c["src"].exists()]
    # 不可用固定種子：repo 是公開的，種子加上固定的系統順序就能還原每題是誰念的。對照只留在答案檔。
    random.SystemRandom().shuffle(clips)
    audio = pack_dir / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    key, rows = [], []
    for n, c in enumerate(clips, 1):
        qid = f"{n:03d}"
        convert(c["src"], audio / f"{qid}.wav")
        key.append({"q": qid, **{k: (str(v) if isinstance(v, Path) else v) for k, v in c.items()}})
        rows.append([qid, *row_of(c)])
    write_sheet(pack_dir / "評分表.csv", header, rows)
    return key


def zh(out_root: Path, pack_root: Path) -> dict:
    readings = json.loads((SETS / "readings.json").read_text())
    housing = json.loads((SETS / "housing.json").read_text())
    zh300 = json.loads((SETS / "zh300.json").read_text())
    quality = housing + random.Random(SHUFFLE_SEED).sample(zh300, 10)

    def clips_of(items, set_of):
        return [
            {"src": out_root / s / set_of(it) / f"{it['id']}_s1.wav", "system": s, "id": it["id"],
             "text": it["text"], "word": it.get("word", ""), "tw": it.get("tw", ""), "other": it.get("other", "")}
            for it in items for s in ZH_SYSTEMS
        ]

    keys = {}
    keys["念法"] = build(
        pack_root / "盲聽_華語" / "1_念法", clips_of(readings, lambda it: "readings"),
        ["題號", "句子", "關鍵詞", "台灣念法", "中國念法",
         "你聽到的（台／中／錯或聽不出）", "其他字有念錯嗎（有／沒有）", "備註"],
        lambda c: [c["text"], c["word"], c["tw"], c["other"], "", "", ""],
    )
    keys["整句"] = build(
        pack_root / "盲聽_華語" / "2_整句", clips_of(quality, lambda it: "housing" if it["id"].startswith("h") else "zh300"),
        ["題號", "句子", "念錯的字（沒有就空白）", "自然度（1～5）", "有雜音或碎音嗎（有／沒有）", "備註"],
        lambda c: [c["text"], "", "", "", ""],
    )
    return keys


def tw(tw_root: Path, pack_root: Path) -> dict:
    def items(dir_name, n):
        rows = [json.loads(line) for line in (tw_root / dir_name / "eval_set.jsonl").open(encoding="utf-8")]
        return random.Random(SHUFFLE_SEED).sample(rows, min(n, len(rows)))

    clips = [
        {"src": tw_root / d / s / "plain" / f"{it['utterance_id']}_s1.wav", "system": s, "set": d,
         "id": it["utterance_id"], "text": it["plain"]}
        for d, n in (("naer40", 10), ("hard", 10)) for it in items(d, n) for s in TW_SYSTEMS
    ]
    return {"台語": build(
        pack_root / "盲聽_台語", clips,
        ["題號", "句子（文字稿）", "意思對嗎（對／部分對／不對）", "念錯或怪怪的地方", "台語自然度（1～5）", "腔調像台灣人嗎（像／普通／不像）", "備註"],
        lambda c: [c["text"], "", "", "", "", ""],
    )}


def tw_long(long_root: Path, pack_root: Path) -> dict:
    # 24 段只有 13 種文字（不同語者念同一段），每種文字取第一段，避免同一句聽好幾次
    items, seen = [], set()
    for it in json.loads((long_root / "set.json").read_text()):
        key = re.sub(r"[\s，。、：！？,.]", "", it["text"])
        if key not in seen:
            seen.add(key)
            items.append(it)
    clips = [{"src": long_root / s / f"{it['id']}.wav", "system": s, "id": it["id"], "text": it["text"]}
             for it in items for s in LONG_SYSTEMS]
    return {"台語長句": build(
        pack_root / "盲聽_台語長句", clips,
        ["題號", "句子（文字稿）", "意思對嗎（對／部分對／不對）", "念錯或怪怪的地方", "台語自然度（1～5）",
         "語調自然嗎，後半有沒有變平（自然／普通／平板）", "腔調像台灣人嗎（像／普通／不像）", "備註"],
        lambda c: [c["text"], "", "", "", "", "", ""],
    )}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", choices=("zh", "tw", "tw_long"))
    ap.add_argument("--out-root", type=Path, default=ROOT / "data/poc74/out")
    ap.add_argument("--tw-root", type=Path, default=ROOT / "data/poc74/tw")
    ap.add_argument("--pack-root", type=Path, default=ROOT / "scratch/試聽/poc74")
    ap.add_argument("--key", type=Path, help="答案檔；預設 data/poc74/blind_key_<pack>.json")
    args = ap.parse_args()
    if args.pack == "zh":
        keys = zh(args.out_root, args.pack_root)
    elif args.pack == "tw":
        keys = tw(args.tw_root, args.pack_root)
    else:
        keys = tw_long(ROOT / "data/poc74/long", args.pack_root)
    key_path = args.key or ROOT / f"data/poc74/blind_key_{args.pack}.json"
    key_path.write_text(json.dumps(keys, ensure_ascii=False, indent=1))
    print({k: len(v) for k, v in keys.items()}, "答案：", key_path)


if __name__ == "__main__":
    main()
