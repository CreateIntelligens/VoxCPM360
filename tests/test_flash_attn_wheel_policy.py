"""找不到預編 flash-attn wheel 時，映像建置要直接失敗，不可靜默改成編譯。

2026-12-22 在 GB10 上，靜默編譯把可用記憶體壓到 7 GiB。這裡取出 Dockerfile 裡
找 wheel 的那段 shell 實際執行，用假的 curl 模擬下載結果。
"""

import os
import subprocess
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile"


def _wheel_lookup_script(wheel_dir: Path) -> str:
    lines = DOCKERFILE.read_text(encoding="utf-8").splitlines()
    start = next(i for i, x in enumerate(lines) if x.strip().startswith("PYTAG="))
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == "fi && \\")
    script = "\n".join(lines[start:end + 1]) + "\n    echo LOOKUP_DONE"
    return script.replace("/tmp/wheels", str(wheel_dir))


def _run(tmp_path, *, download_ok: bool, build_from_source: str | None):
    wheels, bin_dir = tmp_path / "wheels", tmp_path / "bin"
    wheels.mkdir()
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    body = 'while [ "$1" != "-o" ]; do shift; done; echo x > "$2"' if download_ok else "exit 22"
    curl.write_text(f"#!/bin/sh\n{body}\n")
    curl.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FLASH_ATTN_VERSION": "2.8.3",
        "TORCH_CUDA_VARIANT": "cu130",
    }
    if build_from_source is not None:
        env["FLASH_ATTN_BUILD_FROM_SOURCE"] = build_from_source
    result = subprocess.run(
        ["sh", "-c", _wheel_lookup_script(wheels)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    return result, list(wheels.iterdir())


def _declared_default() -> str | None:
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("ARG FLASH_ATTN_BUILD_FROM_SOURCE="):
            return line.split("=", 1)[1]
    return None


def test_missing_wheel_fails_the_build(tmp_path):
    result, _ = _run(
        tmp_path, download_ok=False, build_from_source=_declared_default()
    )
    assert result.returncode != 0
    assert "LOOKUP_DONE" not in result.stdout
    assert "FLASH_ATTN_BUILD_FROM_SOURCE=true" in result.stdout


def test_compiling_needs_an_explicit_opt_in(tmp_path):
    result, wheels = _run(tmp_path, download_ok=False, build_from_source="true")
    assert result.returncode == 0, result.stderr
    assert "LOOKUP_DONE" in result.stdout
    assert wheels == []


def test_downloaded_wheel_is_used(tmp_path):
    result, wheels = _run(tmp_path, download_ok=True, build_from_source="false")
    assert result.returncode == 0, result.stderr
    assert len(wheels) == 1
