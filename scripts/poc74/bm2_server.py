"""藍鵲 v2.1 試用 API（POC-74）：一個請求送文字，直接回 WAV。

程式、權重與 venv 在 data/poc74/（不進版控，準備方式見 docs/plans/2026-12-11-poc74-tts-comparison.md），
所以只有準備過的機器跑得起來。用 compose 的 bluemagpie profile 啟動，對外走 nginx 的 /bluemagpie/。
"""
import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

# 引擎看到 ZH2TW_URL 會把台語句子送去那台伺服器改寫；試用只跑本機
os.environ.pop("ZH2TW_URL", None)

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
)

ROOT = Path("/app")
# v2.1（12/24 發布）；資料夾名稱沿用下載時取的 v21，模型庫名稱仍是 BlueMagpie-TTS-v2
SOURCE = ROOT / "data/poc74/repos/BlueMagpie-TTS-v21"
VOICES = {p.stem: p for p in sorted((ROOT / "assets/default_reference").glob("*"))
          if p.suffix in (".mp3", ".wav")}
DEFAULT_VOICE = "cosy-young-female-01"
OFFICIAL_VOICE = "official"
TW_TAG = "[台語]"
SAMPLE_RATE = 16000
MAX_CHARS = 300
MAX_WAITING = 8
GPU_BUDGET_GB = 8
MAX_UPLOAD_BYTES = 20 * 2**20
MIN_REFERENCE_SECONDS = 1
MAX_REFERENCE_SECONDS = 30

log = logging.getLogger("uvicorn.error")
engine = None
gpu_lock = threading.Lock()
slots = threading.BoundedSemaphore(MAX_WAITING + 1)


def load_engine():
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(GPU_BUDGET_GB * 2**30 / total)
    sys.path.insert(0, str(SOURCE / "renderer-v5"))
    os.chdir(SOURCE)
    from engine import Engine

    loaded = Engine(device="cuda:0")
    # 第一次合成要編譯 kernel，先跑掉，別讓第一個試用的人等
    for text in (TW_TAG + "歡迎使用。", "歡迎使用。"):
        loaded.synth(text, reference=str(VOICES[DEFAULT_VOICE]), seed=0)
    return loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = load_engine()
    yield


app = FastAPI(title="BlueMagpie-TTS v2.1 trial", lifespan=lifespan,
              docs_url="/bluemagpie/docs", openapi_url="/bluemagpie/openapi.json")


def fix_mojibake(text: str) -> str:
    """curl -d 直接送中文時沒有 percent-encode，表單解析會當成 latin-1；還原成 UTF-8。"""
    try:
        return text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text


def save_reference(data: bytes, folder: str) -> str:
    """把上傳的參考音轉成單聲道 WAV；看不懂或太短就回 422。"""
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "參考音最大 20 MB")
    source, target = Path(folder) / "upload", Path(folder) / "reference.wav"
    source.write_bytes(data)
    # 只開放讀本機檔案：上傳內容若是播放清單，不讓 ffmpeg 去抓別的網址
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-i", str(source), "-vn", "-ac", "1", "-ar", "24000",
         "-t", str(MAX_REFERENCE_SECONDS), "-c:a", "pcm_s16le", str(target)],
        capture_output=True, timeout=30,
    )
    if result.returncode != 0 or not target.exists():
        raise HTTPException(422, "參考音讀不出來，請用 wav、mp3 或 m4a")
    if sf.info(str(target)).duration < MIN_REFERENCE_SECONDS:
        raise HTTPException(422, "參考音太短，建議 3～10 秒")
    return str(target)


@app.get("/bluemagpie/health")
def health() -> dict:
    return {"status": "ok", "model": "OpenFormosa/BlueMagpie-TTS-v2",
            "version": "2.1"}


@app.get("/bluemagpie/voices")
def voices() -> dict:
    return {"default": DEFAULT_VOICE, "voices": [*VOICES, OFFICIAL_VOICE]}


@app.post("/bluemagpie/synthesize")
def synthesize(
    text: str = Form(),
    lang: Literal["tw", "zh"] = Form("tw"),
    voice: str = Form(DEFAULT_VOICE),
    description: str = Form("", max_length=80),
    speed: float = Form(1.0, ge=0.75, le=1.6),
    seed: int = Form(1, ge=0, le=2**31 - 1),
    reference_audio: UploadFile | None = File(
        None, description="自己的參考音，建議 3～10 秒；有給就不看 voice"),
) -> Response:
    text = fix_mojibake(text).strip()
    description = fix_mojibake(description).strip()
    if not text:
        raise HTTPException(422, "text 不可空白")
    if len(text) > MAX_CHARS:
        raise HTTPException(422, f"text 最多 {MAX_CHARS} 字")
    if voice != OFFICIAL_VOICE and voice not in VOICES:
        raise HTTPException(422, "沒有這個 voice，可用的見 /bluemagpie/voices")
    if lang == "tw" and not text.startswith(TW_TAG):
        text = TW_TAG + text
    if reference_audio is not None:
        with tempfile.TemporaryDirectory() as folder:
            data = reference_audio.file.read(MAX_UPLOAD_BYTES + 1)
            reference = save_reference(data, folder)
            return render(text, lang, "upload", description, speed, seed, reference)
    reference = None if voice == OFFICIAL_VOICE else str(VOICES[voice])
    return render(text, lang, voice, description, speed, seed, reference)


def render(text: str, lang: str, voice: str, description: str, speed: float,
           seed: int, reference: str | None) -> Response:
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "排隊已滿，請稍後再試", headers={"Retry-After": "10"})
    try:
        with gpu_lock:
            started = time.monotonic()
            audio, _ = engine.synth(text, description=description or None,
                                    reference=reference, rate=speed, seed=seed)
            took = time.monotonic() - started
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise HTTPException(503, "GPU 記憶體不足，請稍後再試")
    except (AssertionError, ValueError, KeyError) as exc:
        # 引擎用 assert／ValueError 回報看不懂的標記或台羅
        log.warning("rejected: %s: %s", type(exc).__name__, exc)
        raise HTTPException(422, f"文字無法合成：{exc}")
    finally:
        slots.release()

    audio = np.asarray(audio, dtype=np.float32)
    seconds = len(audio) / SAMPLE_RATE
    log.info("synthesized chars=%d lang=%s voice=%s audio=%.2fs took=%.2fs",
             len(text), lang, voice, seconds, took)
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return Response(buffer.getvalue(), media_type="audio/wav", headers={
        "X-Audio-Seconds": f"{seconds:.2f}", "X-Generation-Seconds": f"{took:.2f}"})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
