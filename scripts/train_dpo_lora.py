"""Diffusion-DPO 的 LoRA 訓練：讓模型偏好 Breeze 聽得懂的念法。

每組（好, 壞）是同一句話、同一個參考音的兩個合成檔（build_dpo_pairs.py）。
每句的 diffusion loss 由 batch=1 的 forward 取得（模型回傳的平均就是該句的 loss）；
policy＝LoRA 開、reference＝LoRA 關（就是底模），同一句的 policy／reference 用同一個種子，
noise、t、cfg dropout 都一樣，差值才有意義：

    L = −log σ(−β·[(Lw − Lw_ref) − (Ll − Ll_ref)]) ＋ sft_weight·Lw

風險：已知 diffusion loss 在 teacher forcing 下幾乎不看文字，偏好訊號可能很弱；原型就是要驗證這點。
存檔格式同一般 LoRA（lora_weights.safetensors＋lora_config.json），eval_roundtrip.py 可直接載入。

    docker compose --profile training run --rm --name tai8lora_dpo train \
      python scripts/train_dpo_lora.py --config <LoRA yaml> --pairs /app/data/experiments/dpo/pairs \
      --save-dir /app/checkpoints/dpo-...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from voxcpm.model import VoxCPM2Model  # noqa: E402
from voxcpm.model.voxcpm2 import LoRAConfig  # noqa: E402
from voxcpm.training import BatchProcessor, load_audio_text_datasets  # noqa: E402
from voxcpm.training.data import HFVoxCPMDataset  # noqa: E402


def load_side(manifest: Path, tokenizer, sample_rate: int) -> HFVoxCPMDataset:
    ds, _ = load_audio_text_datasets(str(manifest), sample_rate=sample_rate)
    ds = ds.map(lambda b: {"text_ids": [tokenizer(t) for t in b["text"]]}, batched=True, remove_columns=["text"])
    return HFVoxCPMDataset(ds)


_LORA_STATE = {"on": None}


def set_lora(model, on: bool) -> None:
    # set_enabled 會就地改寫 LoRA 的開關張量；它已存在計算圖裡，
    # 同一狀態重複呼叫也會讓前一次 forward 的圖失效（backward 報 inplace 錯），所以只在狀態改變時才切。
    if _LORA_STATE["on"] is not on:
        model.set_lora_enabled(on)
        _LORA_STATE["on"] = on


def diff_loss(model, processed, seed: int) -> torch.Tensor:
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                processed["text_tokens"],
                processed["text_mask"],
                processed["audio_feats"],
                processed["audio_mask"],
                processed["loss_mask"],
                processed["position_ids"],
                processed["labels"],
                progress=0.0,
            )
    return out["loss/diff"].float()


def save_lora(model, cfg: dict, folder: Path, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k}
    save_file(state, str(folder / "lora_weights.safetensors"))
    (folder / "lora_config.json").write_text(
        json.dumps({"base_model": cfg["pretrained_path"], "lora_config": cfg["lora"]}, indent=2), encoding="utf-8"
    )
    (folder / "dpo_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="一般 LoRA 訓練 yaml：取 pretrained_path、lora、learning_rate、sample_rate")
    parser.add_argument("--pairs", type=Path, required=True, help="含 chosen.jsonl／rejected.jsonl 的目錄")
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=2500.0)
    parser.add_argument("--sft-weight", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--save-per-epoch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    model = VoxCPM2Model.from_local(cfg["pretrained_path"], optimize=False, training=True, lora_config=LoRAConfig(**cfg["lora"]))
    tokenizer = model.text_tokenizer
    sample_rate = int(cfg.get("sample_rate", 16000))
    chosen = load_side(args.pairs / "chosen.jsonl", tokenizer, sample_rate)
    rejected = load_side(args.pairs / "rejected.jsonl", tokenizer, sample_rate)
    assert len(chosen) == len(rejected), "chosen／rejected 必須同序同長"

    # from_local(training=True) 留在 CPU；一般訓練靠 accelerator.prepare_model 搬上 GPU，這裡自己搬。
    device = torch.device("cuda")
    model.to(device)
    processor = BatchProcessor(config=model.config, audio_vae=model.audio_vae, dataset_cnt=2, device=device)
    del model.audio_vae
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 0.0001)), weight_decay=float(cfg.get("weight_decay", 0.01)))

    n = len(chosen)
    steps_per_epoch = max(1, n // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    save_every = max(1, steps_per_epoch // args.save_per_epoch)
    print(f"pairs={n} steps/epoch={steps_per_epoch} total={total_steps} beta={args.beta} sft={args.sft_weight}", flush=True)

    rng = random.Random(args.seed)
    order: list[int] = []
    step = 0
    window = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "w": 0.0, "l": 0.0, "n": 0}
    while step < total_steps:
        optimizer.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            if not order:
                order = list(range(n))
                rng.shuffle(order)
            i = order.pop()
            pw = processor(HFVoxCPMDataset.collate_fn([chosen[i]]))
            pl = processor(HFVoxCPMDataset.collate_fn([rejected[i]]))
            seed_w, seed_l = rng.randrange(2**31), rng.randrange(2**31)
            set_lora(model, False)
            with torch.no_grad():
                ref_w = diff_loss(model, pw, seed_w)
                ref_l = diff_loss(model, pl, seed_l)
            set_lora(model, True)
            pol_w = diff_loss(model, pw, seed_w)
            pol_l = diff_loss(model, pl, seed_l)
            # 好的那段 loss 相對 reference 降得比壞的多，logits 才會是正的
            logits = -args.beta * ((pol_w - ref_w) - (pol_l - ref_l))
            loss = -F.logsigmoid(logits) + args.sft_weight * pol_w
            (loss / args.grad_accum).backward()
            window["loss"] += loss.item()
            window["acc"] += float(logits.item() > 0)
            window["margin"] += logits.item()
            window["w"] += (pol_w - ref_w).item()
            window["l"] += (pol_l - ref_l).item()
            window["n"] += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        step += 1
        if step % 20 == 0 or step == total_steps:
            k = max(1, window["n"])
            print(
                f"[dpo] step {step}/{total_steps} epoch {step / steps_per_epoch:.2f} "
                f"loss {window['loss'] / k:.4f} acc {window['acc'] / k:.3f} margin {window['margin'] / k:.3f} "
                f"dW {window['w'] / k:.5f} dL {window['l'] / k:.5f}",
                flush=True,
            )
            window = {key: 0.0 for key in window} | {"n": 0}
        if step % save_every == 0 or step == total_steps:
            save_lora(model, cfg, args.save_dir / f"step_{step:07d}", {"step": step, "epoch": step / steps_per_epoch, "beta": args.beta, "sft_weight": args.sft_weight})
    set_lora(model, True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
