"""POC-74 權重加密與授權原型（只驗證可行性，不是正式實作）。

- 權重檔（*.safetensors、*.pth、*.bin）以分塊 AES-256-GCM 加密成 *.enc；設定與 tokenizer 維持明文。
- 資料金鑰（DEK）不放在套件裡，放在授權檔：授權檔用 Ed25519 簽章，內含到期日、機器指紋，
  以及用「機器指紋導出的金鑰」包起來的 DEK。
- 授權檔同時簽了套件清單（package.json）的雜湊；清單列出全部檔案與明文檔的雜湊，缺檔、多檔、
  明文權重、明文設定被改都會拒絕。
- 開啟時解密到 memfd（只在記憶體、不落地），用符號連結拼成目錄交給既有載入程式。
已知限制見 data/poc74/enc/REPORT.md：機器指紋非祕密、系統時間可調、同使用者可讀 /proc/<pid>/fd。
"""
import contextlib
import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC = b"VXENC1\n"
CHUNK = 64 * 2**20
SECRET_SUFFIXES = (".safetensors", ".pth", ".bin")


class LicenseError(Exception):
    pass


def machine_fingerprint() -> bytes:
    """機器指紋：VXENC_MACHINE_ID（測試／容器用）或 /etc/machine-id。這不是祕密。"""
    mid = os.environ.get("VXENC_MACHINE_ID") or Path("/etc/machine-id").read_text().strip()
    return hashlib.sha256(b"vxenc-machine|" + mid.encode()).digest()


def _nonce(prefix: bytes, i: int) -> bytes:
    return prefix + i.to_bytes(4, "big")


def _aad(header: bytes, i: int, last: bool) -> bytes:
    return header + i.to_bytes(8, "big") + (b"\x01" if last else b"\x00")


def encrypt_file(src: Path, dst: Path, dek: bytes) -> None:
    size = src.stat().st_size
    prefix = os.urandom(8)
    header = json.dumps({"name": src.name, "size": size, "chunk": CHUNK, "nonce": prefix.hex()}).encode()
    aes, n = AESGCM(dek), max(1, -(-size // CHUNK))
    with src.open("rb") as r, dst.open("wb") as w:
        w.write(MAGIC + struct.pack(">I", len(header)) + header)
        for i in range(n):
            w.write(aes.encrypt(_nonce(prefix, i), r.read(CHUNK), _aad(header, i, i == n - 1)))


def decrypt_to_fd(src: Path, dek: bytes) -> int:
    """解密到 memfd，回傳 fd；任何竄改、截斷、金鑰錯誤、檔名對調都丟 InvalidTag。"""
    fd = os.memfd_create(src.name, 0)
    try:
        with src.open("rb") as r:
            if r.read(len(MAGIC)) != MAGIC:
                raise InvalidTag("不是加密檔")
            header = r.read(struct.unpack(">I", r.read(4))[0])
            meta = json.loads(header)
            if meta["name"] + ".enc" != src.name:
                raise InvalidTag("加密檔的檔名與內容不符")
            prefix, size, chunk = bytes.fromhex(meta["nonce"]), meta["size"], meta["chunk"]
            aes, n = AESGCM(dek), max(1, -(-size // chunk))
            for i in range(n):
                plain_len = min(chunk, size - i * chunk) if size else 0
                os.write(fd, aes.decrypt(_nonce(prefix, i), r.read(plain_len + 16), _aad(header, i, i == n - 1)))
            if r.read(1):
                raise InvalidTag("檔尾多出資料")
        return fd
    except BaseException:
        os.close(fd)
        raise


def pack(src_dir: Path, dst_dir: Path, dek: bytes, package_id: str) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files, plain = [], {}
    for f in sorted(src_dir.iterdir()):
        if f.is_dir():
            continue
        if f.suffix in SECRET_SUFFIXES:
            encrypt_file(f, dst_dir / (f.name + ".enc"), dek)
            files.append(f.name + ".enc")
        else:
            data = f.read_bytes()
            (dst_dir / f.name).write_bytes(data)
            plain[f.name] = hashlib.sha256(data).hexdigest()
    meta = {"package_id": package_id, "encrypted": files, "plain": plain}
    (dst_dir / "package.json").write_text(json.dumps(meta, indent=1))
    return meta


def keygen(priv_path: Path, pub_path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    priv_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                            serialization.NoEncryption()))
    pub_path.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                       serialization.PublicFormat.SubjectPublicKeyInfo))


def _kek(fingerprint: bytes, license_id: str) -> bytes:
    return HKDF(hashes.SHA256(), 32, license_id.encode(), b"vxenc-kek").derive(fingerprint)


def manifest_hash(pkg_dir: Path) -> str:
    return hashlib.sha256((pkg_dir / "package.json").read_bytes()).hexdigest()


def issue_license(priv_path: Path, package_id: str, dek: bytes, fingerprint: bytes, customer: str,
                  days: float, manifest: str, license_id: str = None) -> str:
    license_id = license_id or os.urandom(6).hex()
    nonce = os.urandom(12)
    wrapped = nonce + AESGCM(_kek(fingerprint, license_id)).encrypt(nonce, dek, f"{package_id}|{license_id}".encode())
    body = {"license_id": license_id, "customer": customer, "package_id": package_id, "manifest": manifest,
            "machine": hashlib.sha256(fingerprint).hexdigest(), "not_after": time.time() + days * 86400,
            "wrapped_dek": wrapped.hex()}
    payload = json.dumps(body, sort_keys=True).encode()
    key = serialization.load_pem_private_key(priv_path.read_bytes(), None)
    return json.dumps({"body": body, "sig": key.sign(payload).hex()})


def unwrap_dek(license_text: str, pub_path: Path, package_id: str, manifest: str, now: float = None) -> bytes:
    lic = json.loads(license_text)
    body = lic["body"]
    try:
        serialization.load_pem_public_key(pub_path.read_bytes()).verify(
            bytes.fromhex(lic["sig"]), json.dumps(body, sort_keys=True).encode())
    except InvalidSignature:
        raise LicenseError("授權檔簽章不符")
    if body["package_id"] != package_id:
        raise LicenseError("授權不屬於這個套件")
    if body.get("manifest") != manifest:
        raise LicenseError("套件清單與授權簽署的不符")
    if (now or time.time()) > body["not_after"]:
        raise LicenseError("授權已過期")
    fp = machine_fingerprint()
    if hashlib.sha256(fp).hexdigest() != body["machine"]:
        raise LicenseError("授權綁定的機器與目前不符")
    raw = bytes.fromhex(body["wrapped_dek"])
    try:
        return AESGCM(_kek(fp, body["license_id"])).decrypt(raw[:12], raw[12:], f"{package_id}|{body['license_id']}".encode())
    except InvalidTag:
        raise LicenseError("無法解開資料金鑰")


@contextlib.contextmanager
def open_package(pkg_dir: Path, license_path: Path, pub_path: Path, now: float = None):
    """產生一個目錄：權重是指向記憶體檔案的符號連結，其餘檔案是明文複本。離開時關閉全部 fd。"""
    raw = (pkg_dir / "package.json").read_bytes()
    meta = json.loads(raw)
    dek = unwrap_dek(license_path.read_text(), pub_path, meta["package_id"], hashlib.sha256(raw).hexdigest(), now)
    expected = {"package.json", *meta["encrypted"], *meta["plain"]}
    actual = {f.name for f in pkg_dir.iterdir()}
    if actual != expected:
        raise LicenseError(f"套件檔案與清單不符：缺 {sorted(expected - actual)}，多 {sorted(actual - expected)}")
    tmp, fds = Path(tempfile.mkdtemp(prefix="vxenc_")), []
    try:
        for name in meta["encrypted"]:
            fd = decrypt_to_fd(pkg_dir / name, dek)
            fds.append(fd)
            (tmp / name[:-4]).symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        for name, digest in meta["plain"].items():
            data = (pkg_dir / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise LicenseError(f"明文檔被改動：{name}")
            (tmp / name).write_bytes(data)
        yield tmp
    finally:
        for fd in fds:
            os.close(fd)
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()
