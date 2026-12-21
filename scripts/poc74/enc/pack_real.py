"""把正式台語模型打包加密並簽發一份測試授權（主機）。金鑰與授權只放在 data/poc74/enc/，僅供測試。"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secure_weights as sw

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/enc"
SRC = ROOT / "checkpoints/ft-mixed-lr2e5-avgE-e12run-0820"
OUT.mkdir(parents=True, exist_ok=True)
if not (OUT / "priv.pem").exists():
    sw.keygen(OUT / "priv.pem", OUT / "pub.pem")
dek = os.urandom(32)
t = time.time()
sw.pack(SRC, OUT / "pkg", dek, "vox-tw-prod_0820-test")
took = time.time() - t
total = sum(f.stat().st_size for f in SRC.iterdir() if f.suffix in sw.SECRET_SUFFIXES)
print(f"加密 {total / 2**30:.1f} GiB，{took:.1f} 秒（{total / 2**30 / took:.2f} GiB/s）")
(OUT / "license.json").write_text(sw.issue_license(
    OUT / "priv.pem", "vox-tw-prod_0820-test", dek, sw.machine_fingerprint(), "測試客戶", days=30,
    manifest=sw.manifest_hash(OUT / "pkg")))
enc = sum(f.stat().st_size for f in (OUT / "pkg").iterdir())
print(f"套件 {enc / 2**30:.2f} GiB（原 {sum(f.stat().st_size for f in SRC.iterdir()) / 2**30:.2f} GiB）")
