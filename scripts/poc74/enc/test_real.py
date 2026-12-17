"""用加密後的正式模型實際載入、合成，並和未加密版逐位比對（容器內，GPU）。

    docker compose --profile training run --rm --name poc74_enc_real -w /app \
        -e VXENC_MACHINE_ID=$(cat /etc/machine-id) train python .worktree/poc74/scripts/poc74/enc/test_real.py
"""
import glob
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secure_weights as sw

ROOT = Path("/app")
ENC = ROOT / "data/poc74/enc"
SRC = ROOT / "checkpoints/ft-mixed-lr2e5-avgE-e12run-0820"
REF = str(ROOT / "assets/default_reference/cosy-young-female-01.mp3")
REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
TEXT = json.loads((ROOT / "data/poc74/long/set.json").read_text())[0]["text"]


def shmem_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("Shmem:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def synth(path) -> np.ndarray:
    sys.path[:0] = [str(ROOT / "src")]
    from voxcpm import VoxCPM

    t = time.time()
    model = VoxCPM(voxcpm_model_path=str(path), enable_denoiser=False, optimize=False)
    load = time.time() - t
    torch.manual_seed(1)
    wav = model.generate(text=TEXT, prompt_wav_path=REF, prompt_text=REF_TEXT, reference_wav_path=REF,
                         cfg_value=2.0, inference_timesteps=10, normalize=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(wav), load


print(f"可用記憶體 {sum(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable')) / 2**20:.0f} GiB")
base, t_plain = synth(SRC)
print(f"未加密：載入 {t_plain:.1f} 秒，音檔 {len(base) / 48000:.1f} 秒")

s0 = shmem_gib()
t = time.time()
with sw.open_package(ENC / "pkg", ENC / "license.json", ENC / "pub.pem") as d:
    t_open = time.time() - t
    print(f"解密到記憶體：{t_open:.1f} 秒，共用記憶體增加 {shmem_gib() - s0:.1f} GiB")
    print("目錄內容：", sorted(p.name for p in d.iterdir()), "；權重是符號連結：", (d / "model.safetensors").is_symlink())

    # 1) 正式服務（nano-vLLM）載入程式的做法：glob("*.safetensors") + safe_open
    ok = True
    with safe_open(str(SRC / "model.safetensors"), "pt", "cpu") as a:
        keys = list(a.keys())[:: max(1, len(a.keys()) // 6)]
        for f in glob.glob(str(d / "*.safetensors")):
            with safe_open(f, "pt", "cpu") as b:
                for k in keys:
                    ok &= bool(torch.equal(a.get_tensor(k), b.get_tensor(k)))
    print(f"nano-vLLM 載入方式（glob + safe_open）取 {len(keys)} 個張量比對：{'完全相同' if ok else '不同'}")

    # 2) 同一個使用者的另一個行程，可以直接讀走解密後的內容
    fd_path = os.readlink(d / "model.safetensors")
    head = subprocess.run(["head", "-c", str(64 * 2**20), fd_path], capture_output=True).stdout
    orig = (SRC / "model.safetensors").open("rb").read(64 * 2**20)
    print(f"另一個行程讀 {fd_path} 前 64 MiB：{'與原檔相同（可被複製）' if head == orig else '讀不到'}")

    enc_out, t_enc = synth(d)
    print(f"加密版：載入 {t_enc:.1f} 秒（含解密後的載入）")
time.sleep(1)
print(f"離開後共用記憶體 {shmem_gib():.1f} GiB（開始前 {s0:.1f}）")
print("加密版與未加密版輸出逐位相同：", bool(np.array_equal(base, enc_out)), f"（{len(enc_out)} 取樣點）")
