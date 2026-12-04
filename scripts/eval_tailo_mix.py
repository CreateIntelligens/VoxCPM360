"""台羅混排實驗的合成步驟（在 train 容器裡用 GPU 跑）。

評估集：naer test_unseen（訓練沒看過的語者），挑能逐詞對齊、含多字漢字詞的句子。
每句兩種寫法：
- plain：漢羅台文原樣。
- tailo：其中一個多字漢字詞換成官方台羅（等同線上 {詞|台羅}）。
參考音用 manifest 的 ref_audio（同語者另一句），逐字稿取它的官方漢羅台文，
跟正式環境內建聲音一樣走 prompt_wav + prompt_text + reference_wav。

模型只載一次：base＝不啟用 LoRA；其他組載入各自的 LoRA 權重。
評分另由 score_tailo_eval.py 在主機上跑（要打 Breeze／R2T2）。

    docker compose --profile training run --rm train \
      python scripts/eval_tailo_mix.py --base ... --lora A=... --lora B=... --out ...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_tailo_mix_manifest import pad  # noqa: E402
from naer_tailo import NAER_ROOT, align, is_cjk_word, load_annotation  # noqa: E402


def build_eval_set(size: int, seed: int) -> list[dict]:
    manifest = NAER_ROOT / "manifests/voxcpm2/test_unseen.jsonl"
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    items: list[dict] = []
    seen_speakers: dict[str, int] = {}
    for row in rows:
        # 平均分散語者，每人最多 3 句。
        if seen_speakers.get(row["speaker_id"], 0) >= 3:
            continue
        if not 3.0 <= row["duration"] <= 10.0:
            continue
        annotation = load_annotation(row["audio"], "TAT-MOE-test")
        ref_annotation = load_annotation(row["ref_audio"], "TAT-MOE-test")
        if not annotation or not ref_annotation:
            continue
        text = annotation["漢羅台文"]
        aligned = align(text, annotation["台羅"])
        if not aligned:
            continue
        candidates = [w for w in aligned if is_cjk_word(w.hanlo) and len(w.hanlo) >= 2]
        if not candidates:
            continue
        word = rng.choice(candidates)
        items.append(
            {
                "utterance_id": row["utterance_id"],
                "audio": str((manifest.parent / row["audio"]).resolve()),
                "ref_audio": str((manifest.parent / row["ref_audio"]).resolve()),
                "ref_text": ref_annotation["漢羅台文"],
                "duration": row["duration"],
                "plain": text,
                "tailo": text[: word.start] + pad(text, word.start, word.end, word.tailo.lower()) + text[word.end :],
                "word_hanlo": word.hanlo,
                "word_tailo": word.tailo.lower(),
            }
        )
        seen_speakers[row["speaker_id"]] = seen_speakers.get(row["speaker_id"], 0) + 1
        if len(items) >= size:
            break
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--lora", action="append", default=[], help="名稱=LoRA 目錄")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=60)
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from voxcpm import VoxCPM

    args.out.mkdir(parents=True, exist_ok=True)
    items = build_eval_set(args.size, args.seed)
    (args.out / "eval_set.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8"
    )
    print(f"eval items: {len(items)}", flush=True)

    loras = [tuple(spec.split("=", 1)) for spec in args.lora]
    model = VoxCPM(
        voxcpm_model_path=args.base,
        enable_denoiser=False,
        optimize=False,
        lora_weights_path=loras[0][1] if loras else None,
    )
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = [("base", None)] + loras
    for name, lora_path in variants:
        if lora_path is None:
            model.tts_model.set_lora_enabled(False)
        else:
            model.tts_model.load_lora_weights(lora_path)
            model.tts_model.set_lora_enabled(True)
        for item in items:
            for condition in ("plain", "tailo"):
                for seed in seeds:
                    target = args.out / name / condition / f"{item['utterance_id']}_s{seed}.wav"
                    if target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    torch.manual_seed(seed)
                    wav = model.generate(
                        text=item[condition],
                        prompt_wav_path=item["ref_audio"],
                        prompt_text=item["ref_text"],
                        reference_wav_path=item["ref_audio"],
                        cfg_value=2.0,
                        inference_timesteps=10,
                        normalize=True,
                    )
                    sf.write(target, wav, model.tts_model.sample_rate)
            print(f"{name} {item['utterance_id']} done", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
