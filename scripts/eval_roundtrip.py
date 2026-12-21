"""通用回轉評估的合成步驟：同一份評估集、多個模型，在 train 容器裡用 GPU 跑。

評分另由 score_tailo_eval.py 在主機上跑（Breeze／R2T2 轉寫，拿真人原音的轉寫當參照）。

評估集：
- tai8：清理後的 test_unseen（data/tai8_audit/clean_manifests），字幕 ≥ 6 字、2～6 秒、
  每位語者最多 2 句。華語字幕，Breeze 轉寫可以直接比。
- naer：test_unseen，3～10 秒、每位語者最多 3 句（台語漢字）。
參考音用 manifest 的 ref_audio（同語者另一句），逐字稿查官方文字，走
prompt_wav + prompt_text + reference_wav，跟正式環境內建聲音一樣。

模型：--variant 名稱=底模目錄[:LoRA 目錄]，可重複。同一個底模只載一次，
沒有 LoRA 的變體用 set_lora_enabled(False)。已存在的 wav 會跳過，可中斷續跑。

    docker compose --profile training run --rm train python scripts/eval_roundtrip.py \
      --dataset tai8 --variant prod=/app/checkpoints/ft-mixed-lr2e5-avgE-e12run-0820 \
      --variant novel_e4=/app/checkpoints/ft-mixed-lr2e5-avgE-e12run-0820:/app/checkpoints/lora-novel-e4/best \
      --out /app/data/reeval/rt_tai8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from naer_tailo import NAER_ROOT, load_annotation  # noqa: E402

TAI8_ROOT = Path("/mnt/nas/dataset202607_1/tai8")
# data/ 不進 git；在 worktree 裡跑時要用 --tai8-clean-dir 指到主目錄的那份。
DEFAULT_CLEAN_TAI8 = Path(__file__).resolve().parent.parent / "data/tai8_audit/clean_manifests"


def _tai8_ref_id(ref_audio: str) -> str:
    # profiles/16k_mono/drama1_012/019/012_019_000001_000001.wav → drama1_012_019_012_019_000001_000001
    parts = Path(ref_audio).parts
    return f"{parts[-3]}_{parts[-2]}_{Path(parts[-1]).stem}"


def tai8_eval_set(
    size: int, seed: int, clean_dir: Path = DEFAULT_CLEAN_TAI8, split: str = "test_unseen"
) -> list[dict]:
    texts = {}
    for line in (TAI8_ROOT / "metadata.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        texts[row["utterance_id"]] = row["text"]
    # split=train 用來產生偏好訓練的候選音檔；評估一律用 test_unseen，兩者不重疊。
    manifest = TAI8_ROOT / "manifests/voxcpm2" / f"{split}.jsonl"
    rows = [json.loads(line) for line in (clean_dir / f"{split}.jsonl").open(encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    per_speaker: dict[str, int] = defaultdict(int)
    items = []
    for row in rows:
        ref_text = texts.get(_tai8_ref_id(row["ref_audio"]))
        if not ref_text or per_speaker[row["speaker_id"]] >= 2:
            continue
        if len(row["text"]) < 6 or not 2.0 <= row["duration"] <= 6.0:
            continue
        items.append(
            {
                "utterance_id": row["utterance_id"],
                "audio": str((manifest.parent / row["audio"]).resolve()),
                "ref_audio": str((manifest.parent / row["ref_audio"]).resolve()),
                "ref_text": ref_text,
                "duration": row["duration"],
                "plain": row["text"],
            }
        )
        per_speaker[row["speaker_id"]] += 1
        if len(items) >= size:
            break
    return items


def naer_eval_set(size: int, seed: int, clean_dir: Path | None = None, split: str = "test_unseen") -> list[dict]:
    manifest = NAER_ROOT / "manifests/voxcpm2/test_unseen.jsonl"
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    per_speaker: dict[str, int] = defaultdict(int)
    items = []
    for row in rows:
        if per_speaker[row["speaker_id"]] >= 3 or not 3.0 <= row["duration"] <= 10.0:
            continue
        annotation = load_annotation(row["audio"], "TAT-MOE-test")
        ref_annotation = load_annotation(row["ref_audio"], "TAT-MOE-test")
        if not annotation or not ref_annotation:
            continue
        items.append(
            {
                "utterance_id": row["utterance_id"],
                "audio": str((manifest.parent / row["audio"]).resolve()),
                "ref_audio": str((manifest.parent / row["ref_audio"]).resolve()),
                "ref_text": ref_annotation["漢羅台文"],
                "duration": row["duration"],
                "plain": annotation["漢羅台文"],
            }
        )
        per_speaker[row["speaker_id"]] += 1
        if len(items) >= size:
            break
    return items


def apply_ref_mode(items: list[dict], mode: str) -> list[dict]:
    """換參考音，用來測「參考音長短／正式內建聲音」對念壞率的影響。

    - manifest：沿用 manifest 的 ref_audio（同語者隨機一句，常只有 2～3 秒）。
    - long：同語者、逐字稿 ≥ 14 字、4～10 秒的句子（取最長的那句，tai8 才支援）。
    - preset:<音檔>|<逐字稿>：每句都用同一個固定參考音（例：正式環境的內建聲音）。
    """
    if mode == "manifest":
        return items
    if mode.startswith("preset:"):
        audio, _, text = mode[len("preset:"):].partition("|")
        return [{**item, "ref_audio": audio, "ref_text": text} for item in items]
    if mode != "long":
        raise ValueError(f"未知的 ref mode：{mode}")
    best: dict[str, tuple[float, str, str]] = {}
    for line in (TAI8_ROOT / "metadata.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if len(row["text"]) >= 14 and 4.0 <= row["duration"] <= 10.0:
            current = best.get(row["speaker_id"])
            if current is None or row["duration"] > current[0]:
                best[row["speaker_id"]] = (row["duration"], str(TAI8_ROOT / row["audio"]), row["text"])
    out = []
    for item in items:
        speaker = "_".join(item["utterance_id"].split("_")[:2])
        if speaker in best and best[speaker][1] != item["audio"]:
            out.append({**item, "ref_audio": best[speaker][1], "ref_text": best[speaker][2]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("tai8", "naer"), required=True)
    parser.add_argument("--variant", action="append", required=True, help="名稱=底模目錄[:LoRA 目錄]")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=60)
    parser.add_argument("--seeds", default="1,2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tai8-clean-dir", type=Path, default=DEFAULT_CLEAN_TAI8)
    parser.add_argument("--split", default="test_unseen", help="tai8 才有作用；train 用於產生偏好訓練候選")
    parser.add_argument("--ref-mode", default="manifest", help="manifest／long／preset:<音檔>|<逐字稿>，見 apply_ref_mode")
    parser.add_argument("--only-ids", type=Path, help="只評這些 utterance_id（一行一個），用來集中測容易念壞的句子")
    args = parser.parse_args()

    import torch
    from voxcpm import VoxCPM

    args.out.mkdir(parents=True, exist_ok=True)
    build = tai8_eval_set if args.dataset == "tai8" else naer_eval_set
    items = build(args.size, args.seed, args.tai8_clean_dir, args.split)
    if args.only_ids:
        wanted = {line.strip() for line in args.only_ids.open(encoding="utf-8") if line.strip()}
        items = [item for item in items if item["utterance_id"] in wanted]
    items = apply_ref_mode(items, args.ref_mode)
    (args.out / "eval_set.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8"
    )
    print(f"eval items: {len(items)}", flush=True)

    groups: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    for spec in args.variant:
        name, _, paths = spec.partition("=")
        base, _, lora = paths.partition(":")
        groups[base].append((name, lora or None))

    seeds = [int(s) for s in args.seeds.split(",")]
    for base, variants in groups.items():
        first_lora = next((lora for _, lora in variants if lora), None)
        model = VoxCPM(voxcpm_model_path=base, enable_denoiser=False, optimize=False, lora_weights_path=first_lora)
        for name, lora in variants:
            if lora is None:
                if first_lora:
                    model.tts_model.set_lora_enabled(False)
            else:
                model.tts_model.load_lora_weights(lora)
                model.tts_model.set_lora_enabled(True)
            for item in items:
                for seed in seeds:
                    target = args.out / name / "plain" / f"{item['utterance_id']}_s{seed}.wav"
                    if target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    torch.manual_seed(seed)
                    wav = model.generate(
                        text=item["plain"],
                        prompt_wav_path=item["ref_audio"],
                        prompt_text=item["ref_text"],
                        reference_wav_path=item["ref_audio"],
                        cfg_value=2.0,
                        inference_timesteps=10,
                        normalize=True,
                    )
                    sf.write(target, wav, model.tts_model.sample_rate)
            print(f"{name} done", flush=True)
        del model
        torch.cuda.empty_cache()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
