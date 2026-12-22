"""用加密套件啟動完整的 nano-vLLM 引擎（正式服務用的引擎），輸出和未加密版逐位元比對。

涵蓋 spawn 子行程載入、LoRA 熱載入，以及「載入完就釋放解密檔」之後能否繼續合成。
引擎設定與 app.py 相同，另外強制可重現的 GPU 運算：引擎預設設定下，未加密版用同一個 seed
重跑也會差到約 4e-4，逐位元比對沒有意義。LoRA 的 Triton 核心用 atomic_add 累加，強制之後仍不可重現，
所以 LoRA 改比「引擎的載入程式讀出的張量」，輸出只確認有生效。先跑 pack_real.py，再在主目錄執行：

    docker compose --profile training run --rm --no-deps --name poc74_enc_engine \
        -l acg.memguard=true -l acg.memguard.min-gib=26 -e VXENC_MACHINE_ID=$(cat /etc/machine-id) \
        -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e PYTORCH_JIT=1 \
        train python .worktree/poc77-full/scripts/poc74/enc/test_engine.py
"""
import gc
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from nanovllm_voxcpm import VoxCPM
from nanovllm_voxcpm.models.voxcpm2.config import LoRAConfig
from nanovllm_voxcpm.models.voxcpm2.lora_loader import _load_collected_modules

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secure_weights as sw

# 放在模組層：引擎以 spawn 開子行程，子行程會重新匯入這支腳本，設定才會在真正做推論的行程生效
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

ROOT = Path("/app")
ENC = ROOT / "data/poc74/enc"
SRC = ROOT / "checkpoints/ft-mixed-lr2e5-avgE-e12run-0820"
LORA = ROOT / "checkpoints/lora-tai8clean20k-1207/best"
REF = ROOT / "assets/default_reference/cosy-young-female-01.mp3"
REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
TEXT = "今天的會議改到下午三點，請大家準時參加，謝謝。"
TARGETS = ["q_proj", "v_proj", "k_proj", "o_proj"]
GPU_BUDGET_GB = 10
MIN_AVAILABLE_GIB = 48   # 引擎約 10 GiB＋解密 8.9 GiB＋載入緩衝後，仍要高於 24 GiB
failed = []


def meminfo(key: str) -> float:
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError(f"讀不到 {key}")


def check(name: str, ok: bool, detail="") -> None:
    if not ok:
        failed.append(name)
    print(f"{'✓' if ok else '✗'} {name} {detail}", flush=True)


def same(name: str, a: np.ndarray, b: np.ndarray) -> None:
    n = min(a.size, b.size)
    detail = f"長度 {a.size}／{b.size}，最大差 {np.abs(a[:n] - b[:n]).max():.2e}"
    check(name, np.array_equal(a, b), detail)


def lora_tensors(path) -> dict:
    return {(name, side, target): tensor
            for name, module in _load_collected_modules(Path(path)).items()
            for side, group in (("a", module.lora_a_by_target), ("b", module.lora_b_by_target))
            for target, tensor in group.items()}


def start(path) -> VoxCPM:
    t = time.time()
    total = torch.cuda.get_device_properties(0).total_memory
    server = VoxCPM.from_pretrained(
        str(path), inference_timesteps=10, max_num_batched_tokens=8192, max_num_seqs=16, max_model_len=4096,
        gpu_memory_utilization=GPU_BUDGET_GB * 2**30 / total, enforce_eager=False, devices=[0],
        lora_config=LoRAConfig(enable_lm=True, enable_dit=True, enable_proj=True, max_loras=1, max_lora_rank=128,
                               target_modules_lm=TARGETS, target_modules_dit=TARGETS))
    print(f"引擎啟動 {time.time() - t:.1f} 秒；可用記憶體 {meminfo('MemAvailable'):.1f} GiB", flush=True)
    return server


def synth(server, lora=None) -> np.ndarray:
    latents = server.encode_latents(REF.read_bytes(), "mp3")
    return np.concatenate([np.asarray(c).ravel() for c in server.generate(
        TEXT, prompt_latents=latents, prompt_text=REF_TEXT, ref_audio_latents=latents, max_generate_length=200,
        cfg_value=2.0, lora_name=lora, seed=1)])


def main() -> None:
    avail = meminfo("MemAvailable")
    if avail < MIN_AVAILABLE_GIB:
        sys.exit(f"可用記憶體 {avail:.1f} GiB，低於 {MIN_AVAILABLE_GIB} GiB，不執行")

    server = start(SRC)
    plain, again = synth(server), synth(server)
    # 引擎本身若不可重現，後面的逐位元比對就沒有意義
    same("未加密版同一個 seed 兩次輸出相同（比對的前提）", plain, again)
    server.stop()
    del server
    gc.collect()
    time.sleep(5)

    shmem = meminfo("Shmem")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dek = os.urandom(32)
        sw.pack(LORA, tmp / "lora", dek, "lora-test")
        (tmp / "lora.json").write_text(sw.issue_license(
            ENC / "priv.pem", "lora-test", dek, sw.machine_fingerprint(), "測試", days=1,
            manifest=sw.manifest_hash(tmp / "lora")))
        t = time.time()
        with sw.open_package(ENC / "pkg", ENC / "license.json", ENC / "pub.pem") as d:
            print(f"解密到記憶體 {time.time() - t:.1f} 秒", flush=True)
            server = start(d)
            same("加密版輸出逐位元相同", plain, synth(server))
        time.sleep(2)
        left = meminfo("Shmem") - shmem
        same("載入後釋放解密檔，仍可合成且逐位元相同", plain, synth(server))
        check("解密檔佔的記憶體已歸還", left < 1, f"剩 {left:.2f} GiB")
        with sw.open_package(tmp / "lora", tmp / "lora.json", ENC / "pub.pem") as d:
            want, got = lora_tensors(LORA), lora_tensors(d)
            check("加密 LoRA 載入的張量逐位元相同", bool(want) and want.keys() == got.keys()
                  and all(torch.equal(want[k], got[k]) for k in want), f"{len(got)} 個張量")
            server.register_lora("enc", str(d))
        with_lora = synth(server, "enc")
        check("加密 LoRA 在引擎裡有生效（輸出和底模不同）", with_lora.size > 0 and np.isfinite(with_lora).all()
              and not np.array_equal(plain, with_lora), f"{with_lora.size / 48000:.1f} 秒")
        same("LoRA 之後底模輸出不變", plain, synth(server))
        server.stop()

    print("全部通過" if not failed else f"失敗 {len(failed)} 項：{failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
