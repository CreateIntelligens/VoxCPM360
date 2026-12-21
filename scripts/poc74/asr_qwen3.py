"""POC-74 第二評審：Qwen3-ASR 1.7B 轉寫華語組音檔，寫成 score_zh.py 讀的快取格式。

跟 5 個 TTS 都無關（Qwen3-TTS 是同公司但不同模型），和 Breeze 一起看可以避免單一 ASR 的偏差。
容器內跑，venv：make_venv.sh qwenasr qwen-asr
    /app/data/poc74/venvs/qwenasr/bin/python scripts/poc74/asr_qwen3.py
輸出 data/poc74/asr/qwen3asr/<系統>/<題組>.json：{"<id>_s<seed>": "轉寫"}，已有的鍵跳過。
"""
import argparse
import json
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel

SYSTEMS = ("voxcpm_zh", "bm2", "bm2_default", "qwen", "breezy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="zh300,housing,readings")
    ap.add_argument("--out-root", type=Path, default=Path("/app/data/poc74/out"))
    ap.add_argument("--asr-root", type=Path, default=Path("/app/data/poc74/asr"))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=args.batch,
        # 失控的音檔長到 60 秒，256 token 會截斷轉寫，截斷後的錯字率就看不出失控
        max_new_tokens=512,
    )
    for set_name in args.sets.split(","):
        for system in SYSTEMS:
            wavs = sorted((args.out_root / system / set_name).glob("*.wav"))
            if not wavs:
                continue
            cache_path = args.asr_root / "qwen3asr" / system / f"{set_name}.json"
            cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
            todo = [w for w in wavs if w.stem not in cache]
            for i in range(0, len(todo), args.batch):
                chunk = todo[i:i + args.batch]
                # 指定中文，避免短句被判成別的語言
                results = model.transcribe(audio=[str(w) for w in chunk], language=["Chinese"] * len(chunk))
                for w, r in zip(chunk, results):
                    cache[w.stem] = r.text
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
            print(set_name, system, len(cache), flush=True)


if __name__ == "__main__":
    main()
