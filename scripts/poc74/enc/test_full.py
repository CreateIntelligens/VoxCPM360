"""整包（8.9 GiB）驗證：逐位元比對、spawn 子行程讀取、清單簽章擋下的情境（主機，不需要 GPU）。

先跑 pack_real.py 產生 data/poc74/enc/pkg，再跑這支。
"""
import hashlib
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secure_weights as sw
from cryptography.exceptions import InvalidTag

ENC = Path("/home/altos/VoxCPM360/data/poc74/enc")
SRC = Path("/home/altos/VoxCPM360/checkpoints/ft-mixed-lr2e5-avgE-e12run-0820")
PKG, LIC, PUB = ENC / "pkg", ENC / "license.json", ENC / "pub.pem"
MIN_AVAILABLE_GIB = 35   # 解密佔 8.9 GiB，之後仍要高於正式 TTS 重載需要的 24 GiB


def digest(p) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("讀不到 MemAvailable")


def child_digest(path: str, q) -> None:
    try:
        q.put(digest(path))
    except Exception as e:
        q.put(f"{type(e).__name__}: {e}")


def rejected(pkg: Path, errors) -> str:
    try:
        with sw.open_package(pkg, LIC, PUB):
            return ""
    except errors as e:
        return f"{type(e).__name__}: {e}"


def linked_copy(tmp: str, name: str) -> Path:
    dst = Path(tmp) / name
    dst.mkdir()
    for f in PKG.iterdir():
        (dst / f.name).symlink_to(f)
    return dst


def main() -> None:
    failed = []

    def check(name, ok, detail=""):
        failed.append(name) if not ok else None
        print(f"{'✓' if ok else '✗'} {name} {detail}", flush=True)

    avail = available_gib()
    if avail < MIN_AVAILABLE_GIB:
        sys.exit(f"可用記憶體 {avail:.1f} GiB，低於 {MIN_AVAILABLE_GIB} GiB，不執行")

    names = sorted(f.name for f in SRC.iterdir() if f.is_file())
    t = time.time()
    with sw.open_package(PKG, LIC, PUB) as d:
        print(f"解密到記憶體 {time.time() - t:.1f} 秒；可用記憶體 {avail:.1f} → {available_gib():.1f} GiB", flush=True)
        check("檔案清單與原檔相同", sorted(p.name for p in d.iterdir()) == names)
        for n in names:
            check(f"逐位元相同：{n}", digest(d / n) == digest(SRC / n))
        # nano-vLLM 在 spawn 子行程載入權重；符號連結指向父行程的 fd，子行程要讀得到
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=child_digest, args=(str(d / "audiovae.pth"), q))
        p.start()
        got = q.get(timeout=60)
        p.join()
        check("spawn 子行程讀到相同內容", got == digest(SRC / "audiovae.pth"), got[:80])
        left = d
    check("離開後暫存目錄已刪除", not left.exists())

    with tempfile.TemporaryDirectory(dir=ENC) as tmp:
        plain = linked_copy(tmp, "plain")
        (plain / "model.safetensors.enc").unlink()
        (plain / "model.safetensors").symlink_to(SRC / "model.safetensors")
        why = rejected(plain, sw.LicenseError)
        check("加密權重換成明文權重 → 拒絕", why, why[:90])

        edited = linked_copy(tmp, "edited")
        (edited / "package.json").unlink()
        (edited / "package.json").write_bytes((PKG / "package.json").read_bytes() + b" ")
        why = rejected(edited, sw.LicenseError)
        check("清單被改 → 拒絕", why, why[:90])

        config = linked_copy(tmp, "config")
        (config / "config.json").unlink()
        (config / "config.json").write_bytes((PKG / "config.json").read_bytes() + b" ")
        why = rejected(config, sw.LicenseError)
        check("明文設定檔被改 → 拒絕", why, why[:90])

    print("全部通過" if not failed else f"失敗 {len(failed)} 項：{failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
