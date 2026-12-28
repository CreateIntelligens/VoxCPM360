from __future__ import annotations

import argparse
import hashlib
import asyncio
import io
import json
import logging
import os
import secrets
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from anyio import CancelScope
import librosa
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from app import VoxCPMDemo
from voxcpm.barbet_registry import BarbetModelRegistry
from voxcpm.barbet_runtime import BarbetRuntime
from voxcpm.full_model_registry import FULL_MODEL_PREFIX, FullModelRegistry
from voxcpm.lora_registry import BASE_MODEL_KEY

logger = logging.getLogger(__name__)

from gateway.presets import _VOXCPM2_DEFAULT_TIMESTEPS
from gateway.constants import BASE_MODEL_PREFIX, LORA_MODEL_PREFIX, PUBLIC_BASE_MODEL_ID
from gateway.taigi_convert import TaigiDomain
from gateway.streaming import _STREAMING_END, _StreamingReady, _PreparedSynthesisRequest, _NativeSynthesisStream, _ManagedStreamingResponse
from gateway.concurrency import _SessionWaiter, _GPUSessionGate, _NativeCoalescedItem, _NativeCoalescer
from gateway.gateway import TTSGateway

# 選填的合成參數一律預設 None＝「不指定」，由呼叫端沿用 castvoice 既有
# 預設值（cfg 2.0、normalize True、denoise False）。外部合約向後相容是
# 硬約束：沒帶這些欄位的舊客戶端行為必須與加欄位前完全一致。
# CastVoice 維持既有外部合約；步數由引擎預設決定，不新增請求欄位。
class CastVoiceSynthesizeRequest(BaseModel):
    text: str
    voice_id: str
    format: str = "mp3"
    speed: float = 1.0
    # 選填：覆寫該 voice_id 預設綁定的模型/checkpoint，沿用同一個
    # 參考音／語者身份，只換底層權重。留空則用 voice_id 的預設模型。
    model_id: str | None = None
    seed: int | None = None
    cfg_value: float | None = None
    normalize: bool | None = None
    denoise: bool | None = None
    # 選填：wait＝滿載時排隊（預設，舊行為）；reject＝沒有空的 GPU slot
    # 就立刻回 429 + Retry-After，讓呼叫端改走備援而不是白等。
    queue: Literal["wait", "reject"] = "wait"
    # 選語言要放網址 ?lang=；這裡只檢查跟本服務一致，見 gateway.service_lang。
    lang: str | None = None
    # 選填：合成前把華語詞換成台語漢字（預設關），只在台語服務有效。
    taigi_convert: bool = False
    # 選填：taigi_convert 打開時的用語範圍，"hospital"＝醫院用語。
    taigi_domain: TaigiDomain = ""


class CastVoiceBatchItemRequest(BaseModel):
    text: str
    voice_id: str
    speed: float = 1.0
    model_id: str | None = None
    seed: int | None = None
    cfg_value: float | None = None
    normalize: bool | None = None
    denoise: bool | None = None
    lang: str | None = None
    taigi_convert: bool = False
    # 選填：taigi_convert 打開時的用語範圍，"hospital"＝醫院用語。
    taigi_domain: TaigiDomain = ""


class CastVoiceBatchRequest(BaseModel):
    items: list[CastVoiceBatchItemRequest]
    lang: str | None = None


class _CastVoiceError(Exception):
    """單句合成失敗的統一錯誤形狀，帶著要回給呼叫端的 HTTP 狀態碼與訊息。"""

    def __init__(self, status_code: int, error: str, message: str, **headers: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error = error
        self.message = message
        self.headers = headers


@dataclass
class _CastVoiceBatchItem:
    index: int
    text: str
    voice_id: str
    speed: float
    model_id: str | None = None
    seed: int | None = None
    cfg_value: float | None = None
    normalize: bool | None = None
    denoise: bool | None = None
    status: str = "pending"  # pending | processing | done | failed
    error: str | None = None
    # 打開 taigi_convert 時的結果欄位，給狀態端點查錯用。
    taigi_fields: dict[str, str] | None = None


@dataclass
class _CastVoiceBatch:
    items: list[_CastVoiceBatchItem]


class DynamicBatchSizer:
    """Choose a safe nano-vLLM chunk size from live GPU/container headroom.

    CUDA memory works for ordinary discrete GPUs and unified-memory devices
    whose nvidia-smi memory fields may be unavailable. Linux cgroup v1/v2
    headroom is a second ceiling; non-container hosts simply skip that check.
    """

    _GIB = 1024**3

    def __init__(self, max_concurrency: int, device: str = "cuda") -> None:
        self._max_concurrency = min(max_concurrency, 16)
        self._device = device if device.startswith("cuda") else None
        self._reserve_bytes = int(
            float(os.environ.get("VOXCPM_BATCH_MEMORY_RESERVE_GIB", "2.0"))
            * self._GIB
        )
        self._bytes_per_item = int(
            float(os.environ.get("VOXCPM_BATCH_MEMORY_PER_ITEM_GIB", "1.5"))
            * self._GIB
        )
        self._minimum_bytes_per_item = int(
            float(os.environ.get("VOXCPM_BATCH_MEMORY_MIN_PER_ITEM_GIB", "0.5"))
            * self._GIB
        )
        if self._bytes_per_item <= 0:
            raise ValueError("VOXCPM_BATCH_MEMORY_PER_ITEM_GIB must be > 0")
        if self._minimum_bytes_per_item <= 0:
            raise ValueError("VOXCPM_BATCH_MEMORY_MIN_PER_ITEM_GIB must be > 0")
        self._last_available_bytes: int | None = None
        self._best_size = 1
        self._best_work_rate = 0.0
        self._performance_cap = self._max_concurrency

    @staticmethod
    def _cgroup_headroom() -> int | None:
        paths = (
            (
                Path("/sys/fs/cgroup/memory.max"),
                Path("/sys/fs/cgroup/memory.current"),
            ),
            (
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            ),
        )
        for limit_path, current_path in paths:
            try:
                limit_raw = limit_path.read_text().strip()
                if limit_raw == "max":
                    continue
                limit = int(limit_raw)
                # cgroup v1 represents "unlimited" with a huge sentinel.
                if limit >= 1 << 60:
                    continue
                current = int(current_path.read_text().strip())
                return max(0, limit - current)
            except (OSError, ValueError):
                continue
        return None

    def _cuda_headroom(self) -> int | None:
        try:
            import torch

            if self._device is None or not torch.cuda.is_available():
                return None
            free_bytes, _total_bytes = torch.cuda.mem_get_info(self._device)
            return int(free_bytes)
        except (ImportError, RuntimeError):
            return None

    def _available_bytes(self) -> int | None:
        headrooms = [
            value
            for value in (self._cuda_headroom(), self._cgroup_headroom())
            if value is not None
        ]
        return min(headrooms) if headrooms else None

    def _batchable_bytes(self) -> int | None:
        """Headroom that scales with chunk size: container RAM, not VRAM.

        nano-vLLM allocates its KV cache once at startup, so a larger chunk
        packs more sequences into that fixed block instead of claiming more
        VRAM. Dividing CUDA free bytes per item would peg small cards at
        chunk size 1 — and since the per-item estimate only improves after a
        successful multi-item chunk, that floor never lifts.
        """
        cgroup = self._cgroup_headroom()
        if cgroup is not None:
            return cgroup
        return self._cuda_headroom()

    def _cuda_guard_size(self) -> int | None:
        """Clamp chunks to 1 while VRAM is scarce, else leave sizing alone.

        Guards against co-tenants on the same card (a second container, a
        training job) that the cgroup ceiling cannot see.
        """
        cuda_free = self._cuda_headroom()
        if cuda_free is None:
            return None
        if cuda_free > self._reserve_bytes:
            return None
        return 1

    def recommend(self, pending_items: int) -> int:
        available = self._batchable_bytes()
        # Sizing reads container RAM; the learning baseline keeps both ceilings
        # so observe_success still notices VRAM the chunk actually consumed.
        self._last_available_bytes = self._available_bytes()
        if available is None:
            size = 1
            available_bytes = 0
        else:
            available_bytes = available
            usable_bytes = max(0, available_bytes - self._reserve_bytes)
            size = max(1, usable_bytes // self._bytes_per_item)
        cuda_guard = self._cuda_guard_size()
        if cuda_guard is not None:
            size = min(size, cuda_guard)
        selected = min(
            pending_items,
            self._max_concurrency,
            self._performance_cap,
            int(size),
        )
        logger.info(
            "castvoice.batch stage=sized pending=%d selected=%d "
            "available_gib=%.2f reserve_gib=%.2f estimated_item_gib=%.2f "
            "performance_cap=%d max=%d cuda_guard=%s",
            pending_items,
            selected,
            available_bytes / self._GIB,
            self._reserve_bytes / self._GIB,
            self._bytes_per_item / self._GIB,
            self._performance_cap,
            self._max_concurrency,
            cuda_guard if cuda_guard is not None else "off",
        )
        return selected

    def observe_success(self, size: int, elapsed: float, work_units: int) -> None:
        """Learn marginal memory use and retain the best observed throughput."""
        available_after = self._available_bytes()
        if self._last_available_bytes is not None and available_after is not None:
            consumed = max(0, self._last_available_bytes - available_after)
            observed_per_item = consumed // max(1, size)
            self._bytes_per_item = max(
                self._minimum_bytes_per_item,
                int(self._bytes_per_item * 0.75 + observed_per_item * 0.25),
            )

        work_rate = work_units / elapsed if elapsed > 0 else 0.0
        if work_rate > self._best_work_rate * 1.05:
            self._best_work_rate = work_rate
            self._best_size = size
        elif (
            size > self._best_size
            and self._best_work_rate > 0
            and work_rate < self._best_work_rate * 0.85
        ):
            self._performance_cap = self._best_size
        logger.info(
            "castvoice.batch stage=learned size=%d work_rate=%.3f "
            "best_size=%d estimated_item_gib=%.2f performance_cap=%d",
            size,
            work_rate,
            self._best_size,
            self._bytes_per_item / self._GIB,
            self._performance_cap,
        )

    def observe_oom(self, size: int) -> None:
        """Shrink future chunks after an OOM; callers may retry smaller halves."""
        safe_size = max(1, size // 2)
        self._performance_cap = min(self._performance_cap, safe_size)
        self._bytes_per_item *= 2
        logger.warning(
            "castvoice.batch stage=oom size=%d new_cap=%d estimated_item_gib=%.2f",
            size,
            self._performance_cap,
            self._bytes_per_item / self._GIB,
        )


class CastVoiceBatchManager:
    """batch 合成的 in-process job queue。

    只有一個背景 worker，但同一 VoxCPM2 模型會以小批次送入 nano-vLLM
    做 continuous batching。這不會放寬全局 GPU gate：整個 chunk 仍只算一個
    GPU job，不同模型和 Barbet 也不會與它同時執行。
    取捨：process 重啟會遺失還沒跑完的 job（in-memory），但已完成的 mp3
    在完成當下就落地到磁碟，重啟後仍可透過 batch_id 查到已完成的部分
    （除非連 _batches 這個索引本身也重建 —— 目前沒做跨重啟的索引還原，
    這是刻意先求簡單，之後真的需要多機/不掉件再上 Redis）。
    """

    def __init__(
        self,
        *,
        synthesize_many: Callable[
            [list[_CastVoiceBatchItem]],
            Awaitable[list[tuple[bytes, str] | _CastVoiceError]],
        ],
        storage_dir: Path,
        chunk_size: Callable[[int], int],
    ) -> None:
        self._synthesize_many = synthesize_many
        self._storage_dir = storage_dir
        self._chunk_size = chunk_size
        self._batches: dict[str, _CastVoiceBatch] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None

    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._run_worker())

    async def stop(self) -> None:
        if self._worker_task is None:
            return
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass
        self._worker_task = None

    async def submit(
        self,
        requests: list[CastVoiceBatchItemRequest],
        taigi_fields: list[dict[str, str]] | None = None,
    ) -> str:
        batch_id = uuid.uuid4().hex
        taigi_fields = taigi_fields or [{}] * len(requests)
        items = [
            _CastVoiceBatchItem(
                index=i,
                text=req.text,
                voice_id=req.voice_id,
                speed=req.speed,
                model_id=req.model_id,
                seed=req.seed,
                cfg_value=req.cfg_value,
                normalize=req.normalize,
                denoise=req.denoise,
                taigi_fields=taigi_fields[i],
            )
            for i, req in enumerate(requests)
        ]
        self._batches[batch_id] = _CastVoiceBatch(items=items)
        await asyncio.to_thread(
            (self._storage_dir / batch_id).mkdir, parents=True, exist_ok=True
        )
        self._queue.put_nowait(batch_id)
        return batch_id

    def get(self, batch_id: str) -> _CastVoiceBatch | None:
        return self._batches.get(batch_id)

    @property
    def storage_dir(self) -> Path:
        return self._storage_dir

    def audio_path(self, batch_id: str, index: int) -> Path:
        return self._storage_dir / batch_id / f"{index}.mp3"

    async def _run_worker(self) -> None:
        while True:
            batch_id = await self._queue.get()
            try:
                await self._process_batch(batch_id)
            except Exception:
                logger.exception(
                    "castvoice.batch stage=worker_failed batch_id=%s",
                    batch_id,
                )
            finally:
                self._queue.task_done()

    async def _process_batch(self, batch_id: str) -> None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        offset = 0
        while offset < len(batch.items):
            selected_size = self._chunk_size(len(batch.items) - offset)
            chunk = batch.items[offset : offset + selected_size]
            for item in chunk:
                item.status = "processing"
            started_at = time.perf_counter()
            results = await self._synthesize_many(chunk)
            if len(results) != len(chunk):
                raise RuntimeError("batch synthesizer returned an unexpected result count")
            for item, result in zip(chunk, results, strict=True):
                if isinstance(result, _CastVoiceError):
                    item.status = "failed"
                    item.error = result.message
                    continue
                mp3_bytes, _ = result
                await asyncio.to_thread(
                    self.audio_path(batch_id, item.index).write_bytes, mp3_bytes
                )
                item.status = "done"
            elapsed = time.perf_counter() - started_at
            logger.info(
                "castvoice.batch stage=chunk_completed batch_id=%s offset=%d "
                "size=%d elapsed_seconds=%.3f items_per_second=%.3f",
                batch_id,
                offset,
                len(chunk),
                elapsed,
                len(chunk) / elapsed if elapsed else 0.0,
            )
            offset += len(chunk)




# ── castvoice 端點常數（2a 自 api.py 移入）──
from gateway.presets import _LANG_NAN_TW, _LANG_ZH_TW, _DEFAULT_REFERENCE_PRESET_ID, _REFERENCE_AUDIO_PRESETS

# CastAgent 自建 TTS API 規格採用固定的「演員聲音」清單，而不是把
# engine/model/speaker 的排列組合整個攤平給外部服務。這裡手動選一小批
# 品質確認過的聲音出來，voice_id 是外部合約的一部分、不可隨便改名。
_CASTVOICE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "voice_id": "voxcpm2-cosy-child-female-01",
        "label": "孩童女聲 01（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 340 Hz，音色高亢，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-child-female-01",
    },
    {
        "voice_id": "voxcpm2-cosy-teen-female-01",
        "label": "少女聲 01（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 320 Hz，音色清亮，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-teen-female-01",
    },
    {
        "voice_id": "voxcpm2-cosy-teen-female-02",
        "label": "少女聲 02（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 320 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-teen-female-02",
    },
    {
        "voice_id": "voxcpm2-cosy-teen-female-03",
        "label": "少女聲 03（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 314 Hz，音色清亮，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-teen-female-03",
    },
    {
        "voice_id": "voxcpm2-cosy-young-female-01",
        "label": "青年女聲 01（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 256 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-young-female-01",
    },
    {
        "voice_id": "voxcpm2-cosy-young-female-02",
        "label": "青年女聲 02（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "與 CosyVoice young-female-02 同一聲線，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-young-female-02",
    },
    {
        "voice_id": "voxcpm2-cosy-senior-female-01",
        "label": "年長女聲 01（臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 216 Hz，音色偏低沉，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-senior-female-01",
    },
    {
        "voice_id": "voxcpm2-cosy-child-male-01",
        "label": "孩童男聲 01（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 276 Hz，音色高亢，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-child-male-01",
    },
    {
        "voice_id": "voxcpm2-cosy-child-male-02",
        "label": "孩童男聲 02（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 278 Hz，音色高亢，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-child-male-02",
    },
    {
        "voice_id": "voxcpm2-cosy-teen-male-01",
        "label": "少年聲 01（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 246 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-teen-male-01",
    },
    {
        "voice_id": "voxcpm2-cosy-teen-male-02",
        "label": "少年聲 02（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 262 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-teen-male-02",
    },
    {
        "voice_id": "voxcpm2-cosy-young-male-01",
        "label": "青年男聲 01（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 160 Hz，音域約 107–282 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-young-male-01",
    },
    {
        "voice_id": "voxcpm2-cosy-young-male-02",
        "label": "青年男聲 02（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 162 Hz，音域較集中、語調平穩，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-young-male-02",
    },
    {
        "voice_id": "voxcpm2-cosy-young-male-03",
        "label": "青年男聲 03（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 113 Hz，音色低沉，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-young-male-03",
    },
    {
        "voice_id": "voxcpm2-cosy-senior-male-01",
        "label": "年長男聲 01（臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "基頻約 118 Hz，音域約 91–158 Hz，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "cosy-senior-male-01",
    },
    {
        "voice_id": "voxcpm2-gemini-fenrir",
        "label": "Fenrir（青年男聲・臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "圓潤、極乾淨、柔和自然，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-fenrir",
    },
    {
        "voice_id": "voxcpm2-gemini-alnilam",
        "label": "Alnilam（青年男聲・臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "音質極為清亮乾淨，共鳴適中，無任何雜訊，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-alnilam",
    },
    {
        "voice_id": "voxcpm2-gemini-sadaltager",
        "label": "Sadaltager（青年男聲・臺灣台語）",
        "gender": "male",
        "language": _LANG_NAN_TW,
        "desc": "聲音飽滿清亮，質地非常流暢自然且圓潤，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-sadaltager",
    },
    {
        "voice_id": "voxcpm2-gemini-autonoe",
        "label": "Autonoe（青年女聲・臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "亮麗清爽、結實清亮，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-autonoe",
    },
    {
        "voice_id": "voxcpm2-gemini-despina",
        "label": "Despina（青年女聲・臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "潤澤溫和、聲線純淨透亮，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-despina",
    },
    {
        "voice_id": "voxcpm2-gemini-erinome",
        "label": "Erinome（青年女聲・臺灣台語）",
        "gender": "female",
        "language": _LANG_NAN_TW,
        "desc": "清亮高亢、透光度高，VoxCPM2 zero-shot 聲音克隆",
        "engine_id": "voxcpm2",
        "reference_preset_id": "gemini-erinome",
    },
)
_CASTVOICE_DEFINITIONS_BY_ID = {
    definition["voice_id"]: definition for definition in _CASTVOICE_DEFINITIONS
}
# castvoice 端點未指定合成參數時沿用的預設值（單一真相來源）。
# native 沿用部署步數。_CASTVOICE_DEFAULT_TIMESTEPS 是 Barbet 聲音移除前的值，
# 沒有引擎再用，留著是為了不讓 model_version 變動、害 CastAgent 快取失效。
# 這些值改變會讓相同輸入產生不同輸出，故納入 model_version 指紋。
_CASTVOICE_DEFAULT_CFG_VALUE = 2.0
_CASTVOICE_DEFAULT_TIMESTEPS = 30
_CASTVOICE_DEFAULT_NORMALIZE = True
_CASTVOICE_DEFAULT_DENOISE = False
_CASTVOICE_DEFAULT_TARGET_PEAK = 0.35


def _compute_castvoice_model_version() -> str:
    """組出能反映「本節點實際合成行為」的版本字串。

    CastAgent 以此值作為快取 key 的一部分（客戶端自動吃，無需手動同步）。
    納入三個維度，任一改變都應使既有快取失效：
      1. 程式碼版本（git 短 hash）——合成路徑的邏輯變更
      2. 影響輸出的預設值——cfg／timesteps／normalize／denoise／目標峰值
      3. 執行環境——torch 版本與 CUDA 棧、GPU 架構、flash-attn 版本
    第 3 點特別重要：同一份程式碼在 cu128 與 cu130 節點上的數值路徑不同
    （2026-08-31 GB10 遷移實證），版本字串必須能區分，否則跨節點的
    快取判斷會失去依據。
    """
    override = os.environ.get("VOXCPM_CASTVOICE_MODEL_VERSION", "").strip()
    if override:
        return override

    def _git_hash() -> str:
        try:
            out = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent.parent),
                 "rev-parse", "--short=8", "HEAD"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return out.stdout.strip() or "nogit"
        except Exception:
            return "nogit"

    def _runtime_fingerprint() -> str:
        parts: list[str] = []
        try:
            import torch

            parts.append(torch.__version__)  # 含 +cu128／+cu130
            if torch.cuda.is_available():
                # 明確指定 device index：多卡節點若行程綁到非 0 號卡，
                # 預設值會回報錯的架構。分隔 major/minor 是必要的——
                # 連寫在 minor 破 10 時會碰撞（(12,10) 與 (1,210) 同字串）。
                major, minor = torch.cuda.get_device_capability(
                    torch.cuda.current_device()
                )
                parts.append(f"sm{major}.{minor}")
        except Exception:
            parts.append("notorch")
        try:
            import flash_attn

            parts.append("fa" + flash_attn.__version__)
        except Exception:
            parts.append("nofa")
        return "|".join(parts)

    # 預設值指紋：這些值變動會改變相同輸入的輸出，必須進版本號。
    defaults = "|".join(
        str(value)
        for value in (
            _CASTVOICE_DEFAULT_CFG_VALUE,
            _CASTVOICE_DEFAULT_TIMESTEPS,
            _VOXCPM2_DEFAULT_TIMESTEPS,
            _CASTVOICE_DEFAULT_NORMALIZE,
            _CASTVOICE_DEFAULT_DENOISE,
            _CASTVOICE_DEFAULT_TARGET_PEAK,
        )
    )
    digest = hashlib.sha256(
        (defaults + "||" + _runtime_fingerprint()).encode("utf-8")
    ).hexdigest()[:8]
    return f"voxcpm360-castvoice-{_git_hash()}-{digest}"


_CASTVOICE_MODEL_VERSION = _compute_castvoice_model_version()
# 原始字串；逗號分隔可放多把（輪替期間新舊並存），用 parse_api_keys／api_key_matches 解讀。
_TTS_API_KEY = os.environ.get("TTS_API_KEY", "").strip()


def parse_api_keys(value: str) -> tuple[str, ...]:
    """TTS_API_KEY 以逗號分隔多把金鑰：去頭尾空白、忽略空字串。"""
    return tuple(key.strip() for key in value.split(",") if key.strip())


def api_key_matches(token: str, configured: str) -> bool:
    """token 是否等於任一把設定的金鑰。

    每把都比完才回傳、不提早結束，比對時間就不會透露是哪一把、對了多少。
    設了值卻解析不出任何金鑰（例如只有逗號）時一律不通過，不會變成不驗證。
    """
    token_bytes = token.encode("utf-8")
    matched = False
    for key in parse_api_keys(configured):
        matched |= secrets.compare_digest(token_bytes, key.encode("utf-8"))
    return matched
_CASTVOICE_BATCH_DIR = Path(
    os.environ.get(
        "VOXCPM_CASTVOICE_BATCH_DIR",
        Path(__file__).resolve().parent.parent / "data" / "castvoice_batches",
    )
)
_CASTVOICE_BATCH_MAX_ITEMS = int(os.environ.get("VOXCPM_CASTVOICE_BATCH_MAX_ITEMS", "500"))

# 訓練資料的文字全是華語漢字（例：「我跟他的感情真的很好」而非台語漢字
# 「我佮伊的感情真正好」），模型學到的是「華語漢字 -> 台語發音」。但底模
# VoxCPM2 在大量華語上預訓練，同一批漢字有很強的「唸成華語」先驗，微調
# 兩個 epoch 蓋不過去 —— 實聽就是「全都講中文」。
# 這裡於使用者未填 control_instruction 時自動帶入語言指令，把台語這個
# 條件明確給模型。空字串可停用。
# ⚠️ 僅 voxcpm2 有效：barbet 的 capabilities.control_instruction 為 False，
# api.py 的 barbet 呼叫端根本不傳這個參數。
