"""用小檔案驗證加解密與授權規則（主機即可跑，不需要 GPU）。"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secure_weights as sw
from cryptography.exceptions import InvalidTag

tmp = Path(tempfile.mkdtemp())
src, pkg = tmp / "src", tmp / "pkg"
src.mkdir()
(src / "model.safetensors").write_bytes(os.urandom(150 * 2**20 + 12345))   # 跨 3 個區塊且不整除
(src / "audiovae.pth").write_bytes(os.urandom(1000))
(src / "tiny.bin").write_bytes(b"")
(src / "config.json").write_text('{"a": 1}')
sw.keygen(tmp / "priv.pem", tmp / "pub.pem")
dek = os.urandom(32)
sw.pack(src, pkg, dek, "pkg-test")
fp = sw.machine_fingerprint()
lic = tmp / "lic.json"
lic.write_text(sw.issue_license(tmp / "priv.pem", "pkg-test", dek, fp, "客戶A", days=30, manifest=sw.manifest_hash(pkg)))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


failures = []


def case(name, fn, expect_ok):
    try:
        fn()
        ok, why = True, ""
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    failures.append(name) if ok != expect_ok else None
    print(f"{'✓' if ok == expect_ok else '✗ 非預期'} {name} → {'通過' if ok else '拒絕'} {why}")


def roundtrip(**kw):
    with sw.open_package(pkg, kw.pop("lic", lic), tmp / "pub.pem", **kw) as d:
        for name in ("model.safetensors", "audiovae.pth", "tiny.bin", "config.json"):
            assert digest(d / name) == digest(src / name), name


case("正常開啟，四個檔案雜湊與原檔一致（含空檔）", roundtrip, True)
def no_plaintext():
    head = (src / "model.safetensors").read_bytes()[:2**20]
    assert not (pkg / "model.safetensors").exists(), "套件裡還有未加密的權重檔"
    assert head not in (pkg / "model.safetensors.enc").read_bytes(), "加密檔含有明文"


case("套件裡沒有明文權重（檔案不存在、加密檔內也找不到原始內容）", no_plaintext, True)
case("授權過期（時鐘撥到 31 天後）", lambda: roundtrip(now=time.time() + 31 * 86400), False)
os.environ["VXENC_MACHINE_ID"] = "another-machine"
case("換一台機器（機器指紋不同）", roundtrip, False)
os.environ.pop("VXENC_MACHINE_ID")
bad = tmp / "bad.json"
forged = json.loads(lic.read_text())
forged["body"]["customer"] = "客戶B"
forged["body"]["not_after"] += 10 * 365 * 86400      # 順便把到期日延長十年
bad.write_text(json.dumps(forged))
case("授權檔被改動（簽章不符）", lambda: roundtrip(lic=bad), False)
other = tmp / "other"
sw.keygen(tmp / "p2.pem", tmp / "p2pub.pem")
lic2 = tmp / "lic2.json"
lic2.write_text(sw.issue_license(tmp / "p2.pem", "pkg-test", dek, fp, "偽造", days=30, manifest=sw.manifest_hash(pkg)))
case("別人自己簽的授權（簽章金鑰不同）", lambda: roundtrip(lic=lic2), False)
enc = pkg / "model.safetensors.enc"
good = enc.read_bytes()
enc.unlink()
case("缺少加密權重", roundtrip, False)
(pkg / "model.safetensors").write_bytes(b"replacement")
case("加密權重被換成明文權重", roundtrip, False)
enc.write_bytes(good)
case("多放一個明文權重", roundtrip, False)
(pkg / "model.safetensors").unlink()
cfg = (pkg / "config.json").read_bytes()
(pkg / "config.json").write_text('{"a": 2}')
case("明文設定檔被改", roundtrip, False)
(pkg / "config.json").write_bytes(cfg)
vae = pkg / "audiovae.pth.enc"
vae_good, tiny = vae.read_bytes(), pkg / "tiny.bin.enc"
tiny_good = tiny.read_bytes()
vae.write_bytes(tiny_good), tiny.write_bytes(vae_good)
case("兩個加密檔對調", roundtrip, False)
vae.write_bytes(vae_good), tiny.write_bytes(tiny_good)
pj = pkg / "package.json"
pj_good = pj.read_text()
pj.write_text(pj_good.replace('"encrypted"', '"note": 1, "encrypted"'))
case("套件清單被改", roundtrip, False)
pj.write_text(pj_good)
case("全部還原後可以再開啟", roundtrip, True)
raw = bytearray(good)
raw[200 * 1000] ^= 1
enc.write_bytes(raw)
case("權重檔被竄改一個位元", roundtrip, False)
enc.write_bytes(bytes(raw[:-100000]))
case("權重檔被截斷", roundtrip, False)
sys.exit(1 if failures else 0)
