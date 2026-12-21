"""POC-74：Taiwan-Tongues-ASR-CE 對 Breeze-ASR。

    sample  （主機）抽題目，寫 data/poc74/asr_cmp/set.jsonl
    tt      （容器）用 transformers 跑 Taiwan-Tongues（HF 格式權重）
    score   （主機）打正式 Breeze 服務、算兩邊分數
"""
import json
import random
import re
import sys
import time
from pathlib import Path

HOST_ROOT = Path("/home/altos/VoxCPM360")
ROOT = Path("/app") if Path("/app/data/poc74").exists() else HOST_ROOT
OUT = ROOT / "data/poc74/asr_cmp"
NAS = Path("/mnt/nas/dataset202607_1")
_CJK = re.compile(r"[㐀-鿿]")
SIZE = 400
LANGS = ("zh", "auto")


def sample() -> None:
    rows = []
    for name, manifest, base in (
        ("tai8（真人台語，華語字幕）", ROOT / "data/tai8_audit/clean_manifests/test_unseen.jsonl",
         NAS / "tai8/manifests/voxcpm2"),
        ("naer（真人台語，台語漢字）", NAS / "naer/manifests/voxcpm2/test_unseen.jsonl",
         NAS / "naer/manifests/voxcpm2"),
    ):
        pool = [json.loads(x) for x in manifest.open(encoding="utf-8")]
        random.Random(0).shuffle(pool)
        pool = [r for r in pool if 1.5 <= r["duration"] <= 15 and len(_CJK.findall(r["text"])) >= 4][:SIZE]
        rows += [{"set": name, "audio": str((base / r["audio"]).resolve()), "text": r["text"]} for r in pool]
    zh = {r["id"]: r["text"] for r in json.loads((ROOT / "data/poc74/sets/zh300.json").read_text())}
    for uid, text in zh.items():
        wav = ROOT / f"data/poc74/out/voxcpm_zh/zh300/{uid}_s1.wav"
        if wav.exists():
            rows.append({"set": "zh300（合成華語）", "audio": str(wav.relative_to(ROOT)), "text": text})
    cs = [t.strip() for t in
          (ROOT / "data/poc74/repos/BlueMagpie-TTS-v2/eval/cs_100.txt").read_text().split("\n") if t.strip()]
    for i, text in enumerate(cs):
        wav = ROOT / f"data/poc74/features/zh/voxcpm_zh/cs/cs{i + 1:03d}.wav"
        if wav.exists():
            rows.append({"set": "cs100（合成中英夾雜）", "audio": str(wav.relative_to(ROOT)), "text": text})
    OUT.mkdir(parents=True, exist_ok=True)
    target, new = OUT / "set.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if not target.exists() or target.read_text() != new:
        # 轉寫是照順序存的，題組一變舊轉寫就會配錯題
        for stale in [OUT / "breeze.json", *OUT.glob("tt_*.json")]:
            stale.unlink(missing_ok=True)
        target.write_text(new)
    print({s: sum(r["set"] == s for r in rows) for s in {r["set"] for r in rows}})


def tt() -> None:
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    path = str(ROOT / "data/poc74/asr_models/tt-hf")
    processor = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    rows = [json.loads(x) for x in (OUT / "set.jsonl").open(encoding="utf-8")]
    for lang in LANGS:
        hyps, start = [], time.time()
        for i in range(0, len(rows), 16):
            audio = [librosa.load(str(ROOT / r["audio"]), sr=16000)[0] for r in rows[i:i + 16]]
            feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                ids = model.generate(
                    feats.to("cuda", torch.bfloat16), task="transcribe",
                    language=None if lang == "auto" else lang, max_new_tokens=220,
                )
            hyps += processor.batch_decode(ids, skip_special_tokens=True)
        print(f"{lang}: {len(rows)} 段 {time.time() - start:.0f}s，"
              f"峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        (OUT / f"tt_{lang}.json").write_text(json.dumps(hyps, ensure_ascii=False))


def transcribe_tt(paths: list, model, processor) -> list:
    import librosa
    import torch

    hyps = []
    for i in range(0, len(paths), 16):
        audio = [librosa.load(str(p), sr=16000)[0] for p in paths[i:i + 16]]
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = model.generate(feats.to("cuda", torch.bfloat16), task="transcribe",
                                 language="zh", max_new_tokens=220)
        hyps += processor.batch_decode(ids, skip_special_tokens=True)
    return hyps


def ttcs() -> None:
    """（容器）中英夾雜改用 Taiwan-Tongues 當評審：Breeze-ASR-26 會把英文翻成中文。"""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    path = str(ROOT / "data/poc74/asr_models/tt-hf")
    processor = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    out = {}
    for system in ("voxcpm_zh", "bm2"):
        wavs = sorted((ROOT / f"data/poc74/features/zh/{system}/cs").glob("*.wav"))
        out[system] = dict(zip((w.stem for w in wavs), transcribe_tt(wavs, model, processor)))
    (OUT / "tt_cs.json").write_text(json.dumps(out, ensure_ascii=False))
    print({k: len(v) for k, v in out.items()})


def cs() -> None:
    from collections import Counter

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score_features import boot, mixed_tokens
    from score_zh import edit_distance

    texts = [t.strip() for t in
             (ROOT / "data/poc74/repos/BlueMagpie-TTS-v2/eval/cs_100.txt").read_text().split("\n") if t.strip()]
    hyps = json.loads((OUT / "tt_cs.json").read_text())
    per = {}
    lines = ["| 系統 | 錯誤率（中文算字、英文算詞） | 英文詞正確率 |", "|---|---:|---:|"]
    for system, got_by_id in hyps.items():
        errors = total = en_hit = en_total = 0
        per[system] = {}
        for uid, hyp in got_by_id.items():
            ref, got = mixed_tokens(texts[int(uid[2:]) - 1]), mixed_tokens(hyp)
            e = edit_distance(ref, got)
            per[system][uid] = e / len(ref)
            errors += e
            total += len(ref)
            want = Counter(t for t in ref if t[0].isascii())
            en_total += sum(want.values())
            en_hit += sum((want & Counter(got)).values())
        lines.append(f"| {system} | {errors / total:.2%} | {en_hit / en_total:.1%} |")
    lines += ["", "藍鵲 − 原版（逐句錯誤率差）：" + boot(
        {u: [per["bm2"][u] - per["voxcpm_zh"][u]] for u in per["bm2"]})]
    report = "\n".join(lines)
    (OUT / "summary_cs.md").write_text(report + "\n")
    print(report)


def score() -> None:
    import concurrent.futures as cf

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score_features import boot, cjk_overlap, mixed_tokens
    from score_zh import _S2T, edit_distance, normalize, transcribe_breeze

    rows = [json.loads(x) for x in (OUT / "set.jsonl").open(encoding="utf-8")]
    cache = OUT / "breeze.json"
    if cache.exists():
        breeze = json.loads(cache.read_text())
    else:
        with cf.ThreadPoolExecutor(4) as pool:
            breeze = list(pool.map(transcribe_breeze, [ROOT / r["audio"] for r in rows]))
        cache.write_text(json.dumps(breeze, ensure_ascii=False))
    systems = {"Breeze": breeze}
    for lang in LANGS:
        systems[f"TT（{lang}）"] = json.loads((OUT / f"tt_{lang}.json").read_text())
    lines = ["# Taiwan-Tongues-ASR-CE 對 Breeze-ASR", "",
             "| 題組 | 模型 | 錯誤率 | 字重疊率 | 空白輸出 |", "|---|---|---:|---:|---:|"]
    notes = []
    for name in dict.fromkeys(r["set"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["set"] == name]
        split = mixed_tokens if name.startswith("cs100") else normalize
        rates = {}
        for system, hyps in systems.items():
            errs = total = 0
            overlap, rates[system] = [], {}
            for i in idx:
                ref, got = split(rows[i]["text"]), split(hyps[i])
                e = edit_distance(ref, got)
                errs += e
                total += len(ref)
                rates[system][i] = e / max(len(ref), 1)
                o = cjk_overlap(_S2T.convert(hyps[i]), _S2T.convert(rows[i]["text"]))
                if o is not None:
                    overlap.append(o)
            empty = sum(not normalize(hyps[i]) for i in idx)
            lines.append(f"| {name} | {system} | {errs / total:.3f} | {sum(overlap) / len(overlap):.3f} | {empty} |")
        for system in list(systems)[1:]:
            notes.append(f"- {name}：{system} − Breeze 逐句錯誤率差 "
                         f"{boot({i: [rates[system][i] - rates['Breeze'][i]] for i in idx})}")
    report = "\n".join(lines + [""] + notes)
    (OUT / "summary.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    {"sample": sample, "tt": tt, "score": score, "ttcs": ttcs, "cs": cs}[sys.argv[1]]()
