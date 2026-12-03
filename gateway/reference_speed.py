"""語速：把參考音先加速再送進模型。

VoxCPM／Barbet 沒有語速控制，語速隱含繼承自參考音；實測參考音加速 1.3 倍，
輸出快 1.27 倍；1.6 倍輸出快 1.61 倍，帶不帶逐字稿都一樣。比合成後再用相位
聲碼器 time-stretch 自然（後製的金屬感超過 1.25 倍就很明顯）。

加速後的檔案以「原檔內容＋倍率」的雜湊命名、放在快取目錄，內建參考音只在
第一次請求時跑 ffmpeg。快取只保留最新的 _CACHE_KEEP 個檔，上傳的參考音也會
在這裡留一陣子才被淘汰。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

SPEED_EPSILON = 1e-3
_CACHE_KEEP = 128
_FFMPEG_TIMEOUT_SECONDS = 30


def is_default_speed(speed: float) -> bool:
    return abs(float(speed) - 1.0) < SPEED_EPSILON


def _cache_dir() -> Path:
    configured = os.environ.get("VOXCPM_REFERENCE_SPEED_CACHE", "").strip()
    path = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / "voxcpm-reference-speed"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prune(cache_dir: Path) -> None:
    entries = []
    for entry in cache_dir.glob("*.wav"):
        try:
            entries.append((entry.stat().st_mtime, entry))
        except FileNotFoundError:
            continue
    entries.sort(reverse=True)
    for _, entry in entries[_CACHE_KEEP:]:
        try:
            entry.unlink()
        except FileNotFoundError:
            pass


def speed_up_reference(reference_path: str, speed: float) -> str:
    """回傳加速後的參考音路徑；speed 為 1 時原樣回傳。

    atempo 單一濾鏡接受 0.5～2.0，與 API 的語速範圍相同。
    """
    if is_default_speed(speed):
        return reference_path
    source = Path(reference_path)
    digest = hashlib.sha256(source.read_bytes())
    digest.update(f"|atempo={float(speed):.3f}".encode())
    cache_dir = _cache_dir()
    target = cache_dir / f"{digest.hexdigest()}.wav"
    if target.is_file():
        # 更新 mtime，常用的內建參考音才不會被淘汰。
        try:
            os.utime(target)
            return str(target)
        except FileNotFoundError:
            pass

    with tempfile.NamedTemporaryFile(
        dir=cache_dir, suffix=".tmp", delete=False
    ) as handle:
        partial = Path(handle.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-filter:a",
                f"atempo={float(speed):.3f}",
                "-f",
                "wav",
                str(partial),
            ],
            check=True,
            capture_output=True,
            timeout=_FFMPEG_TIMEOUT_SECONDS,
        )
        # 同名檔由並行請求寫出時內容相同，後寫者覆蓋無妨。
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    _prune(cache_dir)
    return str(target)
