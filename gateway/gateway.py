from __future__ import annotations

import argparse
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
from typing import Any, Awaitable, Callable

from anyio import CancelScope
import librosa
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from app import VoxCPMDemo
from runtime_config import require_per_request_timesteps
from voxcpm.barbet_registry import BarbetModelRegistry
from voxcpm.barbet_runtime import BarbetRuntime
from voxcpm.full_model_registry import FULL_MODEL_PREFIX, FullModelRegistry
from voxcpm.lora_registry import BASE_MODEL_KEY

logger = logging.getLogger(__name__)

from gateway.constants import BASE_MODEL_PREFIX, LORA_MODEL_PREFIX, PUBLIC_BASE_MODEL_ID
from gateway.constants import QUEUE_POLICY_REJECT, QUEUE_POLICY_WAIT, QUEUE_REJECT_RETRY_AFTER_SECONDS
from gateway.presets import _VOXCPM2_DEFAULT_TIMESTEPS
from gateway.streaming import _STREAMING_END, _StreamingReady, _PreparedSynthesisRequest, _NativeSynthesisStream, _ManagedStreamingResponse
from gateway.concurrency import _SessionWaiter, _GPUSessionGate, _NativeCoalescedItem, _NativeCoalescer
from gateway.reference_speed import is_default_speed, speed_up_reference
from gateway.service_lang import service_lang
from gateway import taigi_convert
from gateway.text_preprocess import preprocess_taiwanese

class TTSGateway:
    def __init__(
        self,
        demo: VoxCPMDemo,
        barbet_runtime: BarbetRuntime | None = None,
    ) -> None:
        # Catalog capabilities require a patched engine even with preload off.
        require_per_request_timesteps(getattr(demo, "voxcpm_server", None))
        self.demo = demo
        self._base_demo = demo
        self._native_demo = demo
        full_roots_setting = os.environ.get(
            "VOXCPM_FULL_MODEL_ROOTS",
            "/app/models/native:/app/checkpoints",
        )
        self.full_model_registry = FullModelRegistry(
            Path(value) for value in full_roots_setting.split(os.pathsep) if value.strip()
        )
        initial_model_str = str(getattr(demo, "_model_id", getattr(demo, "model_id", "")))
        matched_checkpoint = None
        if initial_model_str:
            self.full_model_registry.refresh()
            for cp in self.full_model_registry.checkpoints:
                if (
                    cp.id == initial_model_str
                    or str(cp.path) == initial_model_str
                    or cp.path.name == Path(initial_model_str).name
                ):
                    matched_checkpoint = cp
                    break

        if matched_checkpoint is not None:
            self._native_runtime_id = matched_checkpoint.id
            self._active_native_selection = matched_checkpoint.id
        else:
            self._native_runtime_id = BASE_MODEL_KEY
            self._active_native_selection = PUBLIC_BASE_MODEL_ID
        if barbet_runtime is None:
            barbet_roots_setting = os.environ.get(
                "VOXCPM_BARBET_MODEL_ROOTS",
                "/app/models/barbet",
            )
            barbet_registry = BarbetModelRegistry(
                Path(value) for value in barbet_roots_setting.split(os.pathsep) if value.strip()
            )
            barbet_runtime = BarbetRuntime(
                barbet_registry,
                device=os.environ.get("VOXCPM_DEVICE", "auto"),
            )
        self.barbet_runtime = barbet_runtime
        # VoxCPM2 and Barbet share the same physical GPU.  Separate per-engine
        # locks allow both runtimes to enter CUDA concurrently, so all model
        # loading and inference must pass through one process-wide gate.
        self._engine_concurrency = self._read_int_setting(
            "VOXCPM_ENGINE_CONCURRENCY",
            default=4,
            minimum=1,
        )
        self.worker_watchdog = None
        self._runtime_lock = threading.RLock()
        self._session_gate = _GPUSessionGate(
            concurrency=self._engine_concurrency,
        )
        self._gpu_lock = self._session_gate
        self._admission_lock = asyncio.Lock()
        self._inflight_jobs = 0
        self._max_pending_jobs = self._read_int_setting(
            "VOXCPM_MAX_PENDING_SYNTHESIS",
            default=2,
            minimum=0,
        )
        self._queue_timeout_seconds = self._read_float_setting(
            "VOXCPM_QUEUE_TIMEOUT_SECONDS",
            default=120.0,
            minimum=0.001,
        )
        self._interactive_batch_max = min(
            self._read_int_setting(
                "VOXCPM_INTERACTIVE_BATCH_MAX",
                default=4,
                minimum=1,
            ),
            16,
        )
        self._native_coalescer = _NativeCoalescer(
            self,
            batch_max=self._interactive_batch_max,
        )

    @staticmethod
    def _read_int_setting(name: str, *, default: int, minimum: int) -> int:
        raw_value = os.environ.get(name, str(default))
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

    @staticmethod
    def _read_float_setting(name: str, *, default: float, minimum: float) -> float:
        raw_value = os.environ.get(name, str(default))
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number") from exc
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

    async def _admit_gpu_job(
        self,
        *,
        request_id: str,
        engine_id: str,
        model_id: str,
    ) -> float:
        queued_at = time.perf_counter()
        async with self._admission_lock:
            self._reject_if_admission_full(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
            )
            self._inflight_jobs += 1
            queue_position = self._inflight_jobs - 1

        logger.info(
            "synthesis.request request_id=%s stage=queued engine=%s model=%s queue_position=%d inflight=%d",
            request_id,
            engine_id,
            model_id,
            queue_position,
            self._inflight_jobs,
        )
        return queued_at

    def _reject_if_admission_full(
        self,
        *,
        request_id: str,
        engine_id: str,
        model_id: str,
    ) -> None:
        """呼叫端須持有 _admission_lock。"""
        capacity = self._max_pending_jobs + 1
        if self._inflight_jobs >= capacity:
            logger.warning(
                "synthesis.request request_id=%s stage=rejected reason=queue_full "
                "engine=%s model=%s inflight=%d capacity=%d",
                request_id,
                engine_id,
                model_id,
                self._inflight_jobs,
                capacity,
            )
            raise HTTPException(
                status_code=429,
                detail="語音生成佇列已滿，請稍後再試",
                headers={"Retry-After": "30", "X-Request-ID": request_id},
            )

    async def _admit_gpu_job_without_queue(
        self,
        *,
        request_id: str,
        engine_id: str,
        model_id: str,
        gate_model_id: str,
        units: int,
    ) -> tuple[float, int]:
        """queue=reject：GPU slot 現在就有空才收件，並在同一步占住 slot。

        回傳 (queued_at, session_concurrency)，呼叫端已持有 gate、不可再
        acquire。需要排隊時直接 429，不占 pending 名額，也不進 gate 的
        waiter 佇列。整段在 _admission_lock 內且 try_acquire 之後沒有
        await，兩筆 reject 不可能同時看到同一個空位。
        """
        queued_at = time.perf_counter()
        async with self._admission_lock:
            self._reject_if_admission_full(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
            )
            session_concurrency: int | None = None
            # 互動合成已收件、還沒進 gate 的請求也算排隊者，不可插隊。
            if not self._native_coalescer.has_pending():
                session_concurrency = self._session_gate.try_acquire(
                    engine_id=engine_id,
                    model_id=gate_model_id,
                    units=units,
                )
            if session_concurrency is None:
                logger.warning(
                    "synthesis.request request_id=%s stage=rejected reason=busy_no_queue "
                    "engine=%s model=%s active_units=%d capacity=%d waiters=%d",
                    request_id,
                    engine_id,
                    model_id,
                    self._session_gate.active_units,
                    self._session_gate._effective_capacity(engine_id),
                    len(self._session_gate._waiters),
                )
                raise HTTPException(
                    status_code=429,
                    detail="語音生成資源忙碌中，此請求選擇不排隊（queue=reject），請稍後再試",
                    headers={
                        "Retry-After": str(QUEUE_REJECT_RETRY_AFTER_SECONDS),
                        "X-Request-ID": request_id,
                    },
                )
            self._inflight_jobs += 1

        logger.info(
            "synthesis.request request_id=%s stage=queued engine=%s model=%s "
            "queue_position=0 inflight=%d queue_policy=reject",
            request_id,
            engine_id,
            model_id,
            self._inflight_jobs,
        )
        return queued_at, session_concurrency

    async def _finish_gpu_jobs(self, count: int = 1) -> None:
        async with self._admission_lock:
            self._inflight_jobs -= count

    async def _run_gpu_job(
        self,
        *,
        request_id: str,
        engine_id: str,
        model_id: str,
        units: int = 1,
        work: Callable[[], Any],
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> tuple[Any, float, float, int]:
        """Run one non-cancellable CUDA job behind the shared bounded gate.

        A thread already executing CUDA cannot be safely stopped by cancelling
        its asyncio waiter.  If the HTTP task is cancelled, keep the gate held
        until the worker thread exits so another model is never started on top
        of the abandoned job.
        """
        acquired = False
        started_at: float | None = None
        session_concurrency = 1
        if queue_policy == QUEUE_POLICY_REJECT:
            # gate 以正式 id 判斷能否同 session 並發，所以要在占位前解析。
            canonical_id = (
                self.resolve_native_model_id(model_id)
                if engine_id == "voxcpm2"
                else model_id
            )
            # 必須在 try 之外：被拒時沒有占 pending 名額，finally 不可扣回。
            queued_at, session_concurrency = await self._admit_gpu_job_without_queue(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
                gate_model_id=canonical_id,
                units=units,
            )
            acquired = True
        else:
            queued_at = await self._admit_gpu_job(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
            )

            canonical_id = (
                self.resolve_native_model_id(model_id)
                if engine_id == "voxcpm2"
                else model_id
            )

        try:
            try:
                if not acquired:
                    session_concurrency = await self._session_gate.acquire(
                        engine_id=engine_id,
                        model_id=canonical_id,
                        units=units,
                        timeout=self._queue_timeout_seconds,
                    )
                    acquired = True
            except asyncio.TimeoutError as exc:
                queue_wait = time.perf_counter() - queued_at
                logger.warning(
                    "synthesis.request request_id=%s stage=rejected reason=queue_timeout "
                    "engine=%s model=%s queue_wait_seconds=%.3f",
                    request_id,
                    engine_id,
                    model_id,
                    queue_wait,
                )
                raise HTTPException(
                    status_code=503,
                    detail="等待語音生成資源逾時，請稍後再試",
                    headers={"Retry-After": "30", "X-Request-ID": request_id},
                ) from exc

            started_at = time.perf_counter()
            queue_wait = started_at - queued_at
            logger.info(
                "synthesis.request request_id=%s stage=session_join engine=%s model=%s "
                "refcount=%d capacity=%d",
                request_id,
                engine_id,
                canonical_id,
                session_concurrency,
                self._session_gate._effective_capacity(engine_id),
            )
            logger.info(
                "synthesis.request request_id=%s stage=started engine=%s model=%s "
                "queue_wait_seconds=%.3f",
                request_id,
                engine_id,
                model_id,
                queue_wait,
            )

            worker_task = asyncio.create_task(asyncio.to_thread(work))
            try:
                result = await asyncio.shield(worker_task)
            except asyncio.CancelledError:
                logger.warning(
                    "synthesis.request request_id=%s stage=client_cancelled "
                    "engine=%s model=%s action=wait_for_worker",
                    request_id,
                    engine_id,
                    model_id,
                )
                try:
                    await worker_task
                except Exception:
                    logger.exception(
                        "synthesis.request request_id=%s stage=failed_after_cancel "
                        "engine=%s model=%s",
                        request_id,
                        engine_id,
                        model_id,
                    )
                raise

            execution_time = time.perf_counter() - started_at
            logger.info(
                "synthesis.request request_id=%s stage=completed engine=%s model=%s "
                "queue_wait_seconds=%.3f execution_seconds=%.3f",
                request_id,
                engine_id,
                model_id,
                queue_wait,
                execution_time,
            )
            return result, queue_wait, execution_time, session_concurrency
        except (HTTPException, asyncio.CancelledError):
            raise
        except Exception:
            execution_time = (
                time.perf_counter() - started_at if started_at is not None else 0.0
            )
            logger.exception(
                "synthesis.request request_id=%s stage=failed engine=%s model=%s "
                "execution_seconds=%.3f",
                request_id,
                engine_id,
                model_id,
                execution_time,
            )
            raise
        finally:
            if acquired:
                self._session_gate.release(units=units)
                logger.info(
                    "synthesis.request request_id=%s stage=session_leave engine=%s model=%s "
                    "refcount=%d",
                    request_id,
                    engine_id,
                    canonical_id,
                    self._session_gate.active_units,
                )
            await self._finish_gpu_jobs(units)

    async def _run_gpu_job_streaming(
        self,
        *,
        request_id: str,
        model_id: str,
        work: Callable[
            [asyncio.Queue[Any], threading.Event, asyncio.AbstractEventLoop],
            None,
        ],
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> _NativeSynthesisStream:
        """建立已取得 GPU gate 的 streaming session。

        Admission、排隊逾時與 worker 初始化都在回傳前完成，因此 429、503
        與首段生成前的錯誤仍能成為正式 HTTP status，而非已送出 200 後才截斷。
        """
        engine_id = "voxcpm2"
        acquired = False
        cleanup_owns_resources = False
        session_concurrency = 1
        if queue_policy == QUEUE_POLICY_REJECT:
            canonical_id = self.resolve_native_model_id(model_id)
            # 必須在 try 之外：被拒時沒有占 pending 名額，except 不可扣回。
            queued_at, session_concurrency = await self._admit_gpu_job_without_queue(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
                gate_model_id=canonical_id,
                units=1,
            )
            acquired = True
        else:
            queued_at = await self._admit_gpu_job(
                request_id=request_id,
                engine_id=engine_id,
                model_id=model_id,
            )
            canonical_id = self.resolve_native_model_id(model_id)
        try:
            try:
                if not acquired:
                    session_concurrency = await self._session_gate.acquire(
                        engine_id=engine_id,
                        model_id=canonical_id,
                        units=1,
                        timeout=self._queue_timeout_seconds,
                    )
                    acquired = True
            except asyncio.TimeoutError as exc:
                queue_wait = time.perf_counter() - queued_at
                logger.warning(
                    "synthesis.request request_id=%s stage=rejected "
                    "reason=queue_timeout engine=%s model=%s "
                    "queue_wait_seconds=%.3f",
                    request_id,
                    engine_id,
                    model_id,
                    queue_wait,
                )
                raise HTTPException(
                    status_code=503,
                    detail="等待語音生成資源逾時，請稍後再試",
                    headers={"Retry-After": "30", "X-Request-ID": request_id},
                ) from exc

            started_at = time.perf_counter()
            queue_wait = started_at - queued_at
            logger.info(
                "synthesis.request request_id=%s stage=session_join engine=voxcpm2 model=%s "
                "refcount=%d capacity=%d",
                request_id,
                canonical_id,
                session_concurrency,
                self._session_gate.concurrency,
            )
            logger.info(
                "synthesis.request request_id=%s stage=started engine=%s model=%s "
                "queue_wait_seconds=%.3f",
                request_id,
                engine_id,
                model_id,
                queue_wait,
            )

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=8)
            stop_event = threading.Event()
            cleanup_done = asyncio.Event()
            worker_task = asyncio.create_task(
                asyncio.to_thread(work, queue, stop_event, loop)
            )
            cleanup_owns_resources = True

            async def cleanup() -> None:
                execution_time = time.perf_counter() - started_at
                if acquired:
                    self._session_gate.release(units=1)
                    logger.info(
                        "synthesis.request request_id=%s stage=session_leave engine=voxcpm2 model=%s "
                        "refcount=%d",
                        request_id,
                        canonical_id,
                        self._session_gate.active_units,
                    )
                await self._finish_gpu_jobs()
                logger.info(
                    "synthesis.request request_id=%s stage=worker_finished "
                    "engine=%s model=%s queue_wait_seconds=%.3f "
                    "execution_seconds=%.3f",
                    request_id,
                    engine_id,
                    model_id,
                    queue_wait,
                    execution_time,
                )
                cleanup_done.set()

            def schedule_cleanup(_: asyncio.Task[None]) -> None:
                loop.create_task(cleanup())

            worker_task.add_done_callback(schedule_cleanup)

            try:
                ready = await queue.get()
            except asyncio.CancelledError:
                stop_event.set()
                await asyncio.shield(worker_task)
                await cleanup_done.wait()
                raise
            if isinstance(ready, BaseException):
                stop_event.set()
                await worker_task
                await cleanup_done.wait()
                raise ready
            if not isinstance(ready, _StreamingReady):
                stop_event.set()
                await worker_task
                await cleanup_done.wait()
                raise RuntimeError("串流 worker 未回報取樣率")
            return _NativeSynthesisStream(
                queue=queue,
                stop_event=stop_event,
                worker_task=worker_task,
                cleanup_done=cleanup_done,
                sample_rate=ready.sample_rate,
                session_concurrency=session_concurrency,
            )
        except BaseException:
            if not cleanup_owns_resources and acquired:
                self._session_gate.release(units=1)
                logger.info(
                    "synthesis.request request_id=%s stage=session_leave engine=voxcpm2 model=%s "
                    "refcount=%d",
                    request_id,
                    canonical_id,
                    self._session_gate.active_units,
                )
            if not cleanup_owns_resources:
                await self._finish_gpu_jobs()
            raise

    def _native_models(self) -> list[dict[str, Any]]:
        self.demo.lora_registry.refresh()
        self.full_model_registry.refresh()
        # 不列官方原版 —— 它跟自訓 checkpoint 是不同權重，切過去會觸發
        # 重新載入與 torch 重編譯（實測 120s vs 7s），且切換時舊 worker
        # 不會被回收，GPU 記憶體只進不出。這裡只提供自訓的模型。
        models: list[dict[str, Any]] = []
        # 華語服務跑的就是官方原版、沒有自訓模型可選，不列出來前端就沒有
        # 模型可用；那裡也不會有「切過去要重載」的問題。
        if os.environ.get("VOXCPM_LIST_BASE_MODEL", "").lower() == "true":
            models.append(
                {
                    "id": PUBLIC_BASE_MODEL_ID,
                    "label": "VoxCPM2 官方原版",
                    "kind": "base",
                    "description": "openbmb/VoxCPM2，未經台語微調。",
                    "online": True,
                    "loaded": self._active_native_selection == PUBLIC_BASE_MODEL_ID,
                }
            )
        for checkpoint in self.full_model_registry.checkpoints:
            models.append(
                {
                    "id": checkpoint.id,
                    "label": checkpoint.label,
                    "kind": "full",
                    "description": checkpoint.description,
                    "online": checkpoint.valid,
                    "loaded": self._active_native_selection == checkpoint.id,
                }
            )
        for checkpoint in self.demo.lora_registry.checkpoints:
            models.append(
                {
                    "id": f"{LORA_MODEL_PREFIX}{checkpoint.run_name}",
                    "label": checkpoint.label,
                    "kind": "lora",
                    "description": self.demo.lora_registry.describe(checkpoint.run_name),
                    "loaded": self._active_native_selection
                    == f"{LORA_MODEL_PREFIX}{checkpoint.run_name}",
                }
            )
        return models

    def resolve_native_model_id(self, model_id: str) -> str:
        """Return the canonical public id for a native VoxCPM2 model.

        Catalog ids are always namespaced (``base::``, ``full::``, ``lora::``).
        Legacy base/LoRA ids and bare full-checkpoint directory names remain
        accepted as unambiguous input aliases.
        """
        requested_id = model_id.strip()
        # 未指定模型 → 沿用當前已載入的模型，絕不觸發引擎切換（full↔base
        # 切換實測 ~80 秒，期間所有請求陪等）。尚未載入任何模型時落到
        # base。實際使用的模型由回應的 X-Model-Version 回報。
        # 但 LoRA 不沿用：它掛在同一個 runtime 上、不需重載，沿用的話試聽台
        # 上試過一次 LoRA，之後所有未指定模型的正式流量都會跑在那顆 LoRA 上。
        if not requested_id:
            active = self._active_native_selection or PUBLIC_BASE_MODEL_ID
            if active.startswith(LORA_MODEL_PREFIX):
                return self.resolve_native_model_id(BASE_MODEL_KEY)
            return active
        self.demo.lora_registry.refresh()
        self.full_model_registry.refresh()

        if requested_id in {BASE_MODEL_KEY, PUBLIC_BASE_MODEL_ID}:
            # 「基礎模型」的路徑跟著 MODEL_ID 走（見 _switch_native_runtime），
            # 所以當它指向已註冊的 full checkpoint 時，這裡直接正規化成該
            # checkpoint 的身分。否則同一份權重會以 base::__base__ 名義觸發
            # 整段卸載重載（數 GB），與 full:: 請求交錯時服務反覆重載，
            # 在 16GB 共享卡上會因舊顯存未及釋放而 OOM。
            base_model_path = os.environ.get(
                "VOXCPM_BASE_MODEL_PATH",
                os.environ.get("MODEL_ID", "openbmb/VoxCPM2"),
            )
            for checkpoint in self.full_model_registry.checkpoints:
                if checkpoint.valid and (
                    checkpoint.id == base_model_path
                    or str(checkpoint.path) == base_model_path
                    or checkpoint.path.name == Path(base_model_path).name
                ):
                    return checkpoint.id
            return PUBLIC_BASE_MODEL_ID

        full_checkpoints = {
            checkpoint.id: checkpoint
            for checkpoint in self.full_model_registry.checkpoints
            if checkpoint.valid
        }
        lora_names = {
            checkpoint.run_name for checkpoint in self.demo.lora_registry.checkpoints
        }

        if requested_id.startswith(FULL_MODEL_PREFIX):
            if requested_id in full_checkpoints:
                return requested_id
            raise ValueError(f"找不到模型 {requested_id}")

        if requested_id.startswith(LORA_MODEL_PREFIX):
            lora_name = requested_id.removeprefix(LORA_MODEL_PREFIX)
            if lora_name in lora_names:
                return requested_id
            raise ValueError(f"找不到模型 {requested_id}")

        full_id = f"{FULL_MODEL_PREFIX}{requested_id}"
        matches_full = full_id in full_checkpoints
        matches_lora = requested_id in lora_names
        if matches_full and matches_lora:
            raise ValueError(
                f"模型名稱 {requested_id} 同時存在 full 與 LoRA，請使用完整前綴"
            )
        if matches_full:
            return full_id
        if matches_lora:
            return f"{LORA_MODEL_PREFIX}{requested_id}"
        raise ValueError(f"找不到模型 {requested_id}")

    def _switch_native_runtime(self, model_id: str) -> tuple[VoxCPMDemo, str, str]:
        canonical_id = self.resolve_native_model_id(model_id)
        is_full_model = canonical_id.startswith(FULL_MODEL_PREFIX)
        is_lora = canonical_id.startswith(LORA_MODEL_PREFIX)
        desired_runtime_id = canonical_id if is_full_model else BASE_MODEL_KEY
        runtime_selection = (
            canonical_id.removeprefix(LORA_MODEL_PREFIX)
            if is_lora
            else BASE_MODEL_KEY
        )
        checkpoint = (
            self.full_model_registry.get(canonical_id) if is_full_model else None
        )
        if is_lora:
            # LoRA 一律掛在 MODEL_ID 的 base 權重上。MODEL_ID 指向已註冊的
            # full checkpoint 時，那個 runtime 就是 LoRA 的 base，直接沿用；
            # 否則每次選 LoRA 都會以 __base__ 名義重載同一份權重（實測 30–40
            # 秒，期間所有請求陪等）。
            base_runtime_id = self.resolve_native_model_id(BASE_MODEL_KEY)
            if base_runtime_id.startswith(FULL_MODEL_PREFIX):
                desired_runtime_id = base_runtime_id
                checkpoint = self.full_model_registry.get(base_runtime_id)
        if desired_runtime_id == self._native_runtime_id:
            return self._native_demo, runtime_selection, canonical_id

        # 跟 watchdog 重載排隊：切換中舊 demo 已卸載，watchdog 若同時把它載回來，
        # 就會跟新模型各佔一份引擎。
        with self._runtime_lock:
            if desired_runtime_id == self._native_runtime_id:
                return self._native_demo, runtime_selection, canonical_id
            return self._switch_runtime_locked(
                checkpoint, desired_runtime_id, runtime_selection, canonical_id
            )

    def _switch_runtime_locked(
        self,
        checkpoint: Any,
        desired_runtime_id: str,
        runtime_selection: str,
        canonical_id: str,
    ) -> tuple[VoxCPMDemo, str, str]:
        previous_demo = self._native_demo
        previous_runtime_id = self._native_runtime_id
        previous_demo.stop_voxcpm()

        # 未指定 model 的請求會走到這裡。預設值跟著 MODEL_ID 走，而不是
        # 寫死 openbmb/VoxCPM2 —— 否則批次呼叫方每次都會把服務切回官方
        # 原版，等於自訓 checkpoint 從沒被用到，切換還會白白重載數 GB。
        base_model_path = os.environ.get(
            "VOXCPM_BASE_MODEL_PATH",
            os.environ.get("MODEL_ID", "openbmb/VoxCPM2"),
        )
        initial_is_base = (
            getattr(self._base_demo, "_model_id", getattr(self._base_demo, "model_id", ""))
            in {BASE_MODEL_KEY, PUBLIC_BASE_MODEL_ID, "openbmb/VoxCPM2"}
        )
        if checkpoint is not None:
            next_demo = VoxCPMDemo(model_id=str(checkpoint.path), device=self._base_demo.device)
        elif initial_is_base:
            next_demo = self._base_demo
        else:
            next_demo = VoxCPMDemo(model_id=base_model_path, device=self._base_demo.device)
        try:
            next_demo.get_or_load_voxcpm()
        except Exception:
            logger.exception("Failed to switch native runtime to %s", canonical_id)
            self._native_demo = previous_demo
            self._native_runtime_id = previous_runtime_id
            raise

        self._native_demo = next_demo
        self._native_runtime_id = desired_runtime_id
        logger.info("Native runtime switched to %s", desired_runtime_id)
        return next_demo, runtime_selection, canonical_id

    def worker_status(self) -> dict[str, Any]:
        """推論子程序存活狀態，給 /api/v1/health 用。

        alive=False 代表 worker 已死（典型是被 OOM killer 殺掉）但 gateway
        還在；呼叫端應視為服務不可用，不要等每個請求逾時才退備援。
        """
        demo = self._native_demo
        probe = getattr(demo, "worker_alive", None)
        alive = probe() if callable(probe) else None
        watchdog = self.worker_watchdog
        reloading = watchdog is not None and watchdog.reloading
        return {
            "loaded": getattr(demo, "voxcpm_server", None) is not None,
            # 重載與熱機做完才算活著，呼叫端才不會太早回來、撞上最慢的第一筆。
            "alive": False if reloading else alive,
            "reloading": reloading,
            "model": self._native_runtime_id,
        }

    def close(self) -> None:
        stop = getattr(self._native_demo, "stop_voxcpm", None)
        if callable(stop):
            stop()
        self.barbet_runtime.close()

    async def close_coalescer(self) -> None:
        await self._native_coalescer.close()

    def _barbet_models(self) -> list[dict[str, Any]]:
        checkpoints = self.barbet_runtime.registry.refresh()
        return [
            {
                "id": checkpoint.id,
                "label": checkpoint.label,
                "kind": "checkpoint",
                "description": checkpoint.description,
                "online": checkpoint.valid,
                "loaded": checkpoint.id == self.barbet_runtime.loaded_model_id,
                "speakers": self.barbet_runtime.speakers(checkpoint),
            }
            for checkpoint in checkpoints
        ]

    def catalog(self) -> dict[str, Any]:
        barbet_models = self._barbet_models()

        taigi_reason = taigi_convert.unavailable_reason()
        taigi_capability = {
            "taigi_convert": taigi_reason is None,
            "taigi_convert_unavailable_reason": taigi_reason,
        }
        engines = [
            {
                "id": "voxcpm2",
                "label": "VoxCPM2",
                "family": "minicpm",
                "description": "原生 VoxCPM2 與訓練版本",
                "online": True,
                "capabilities": {
                    "control_instruction": True,
                    "prompt_transcript": True,
                    "reference_audio": True,
                    "speaker_selection": False,
                    "seed": True,  # nano-vLLM per-request seed（z_noise 派生；併發下為盡力重現）
                    "streaming": True,
                    "inference_timesteps": True,
                    **taigi_capability,
                    # 部署預設步數。前端據此初始化滑桿 —— 硬編碼會讓
                    # VOXCPM_INFERENCE_TIMESTEPS 設非 10 的機器上，使用者
                    # 拿到與部署值不符的步數並因此退出 CUDA graph。
                    "default_inference_timesteps": _VOXCPM2_DEFAULT_TIMESTEPS,
                },
                "models": self._native_models(),
            }
        ]
        if barbet_models:
            engines.append(
                {
                    "id": "barbet",
                    "label": "Barbet",
                    "family": "barbet",
                    "description": "Barbet TSLM + VoxCPM2 聲學模型",
                    "online": any(model["online"] for model in barbet_models),
                    "capabilities": {
                        "control_instruction": False,
                        "prompt_transcript": True,
                        "reference_audio": True,
                        "speaker_selection": True,
                        "seed": True,
                        "streaming": False,
                        # Barbet 路徑每次請求真的會套用 inference_timesteps。
                        "inference_timesteps": True,
                        **taigi_capability,
                    },
                    "models": barbet_models,
                }
            )
        return {"engines": engines}

    @staticmethod
    def _prepare_generation_request(request: dict[str, Any]) -> dict[str, Any]:
        """進 GPU gate 前的準備：台語文字前處理、語速改由加速參考音達成。

        回傳的 "speed" 是合成後還要做的 time-stretch 倍率：有參考音時參考音
        已經加速，這裡歸 1；沒有參考音（只用 Barbet speaker centroid 或關閉
        預設參考音）才退回後製變速。會跑 ffmpeg，呼叫端要放進 thread。
        """
        prepared = dict(request)
        if service_lang() == "tw":
            text, unresolved = preprocess_taiwanese(str(prepared.get("text", "")))
            prepared["text"] = text
            if unresolved:
                logger.info(
                    "synthesis.text_preprocess unresolved_markup_count=%d",
                    len(unresolved),
                )
        speed = float(prepared.get("speed", 1.0))
        reference = prepared.get("reference_path")
        if reference and not is_default_speed(speed):
            try:
                prepared["reference_path"] = speed_up_reference(reference, speed)
            except subprocess.CalledProcessError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="參考音無法調整語速，請確認是可播放的音檔",
                ) from exc
            prepared["speed"] = 1.0
        return prepared

    @classmethod
    async def _prepare_generation_requests(
        cls,
        requests: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        def prepare_all() -> list[dict[str, Any]]:
            return [cls._prepare_generation_request(r) for r in requests]

        needs_ffmpeg = any(
            r.get("reference_path") and not is_default_speed(r.get("speed", 1.0))
            for r in requests
        )
        # 文字前處理只是正規表示式，直接跑；多一次 thread 往返會打亂
        # 合流器「已經在等的請求」的時序。只有要跑 ffmpeg 才進 thread。
        if needs_ffmpeg:
            return await asyncio.to_thread(prepare_all)
        return prepare_all()

    @staticmethod
    def _apply_speed(audio: np.ndarray, speed: float) -> np.ndarray:
        """後製變速，只在沒有參考音可加速時使用（見 _prepare_generation_request）。

        模型本身沒有語速控制 —— VoxCPM / Barbet 都是 AR + flow matching，
        沒有 duration predictor，語速隱含繼承自參考音。相位聲碼器超過 1.25 倍
        金屬感就很明顯。
        """
        if abs(speed - 1.0) < 1e-3:
            return audio
        return librosa.effects.time_stretch(
            np.asarray(audio, dtype=np.float32), rate=speed
        )

    @staticmethod
    def _peak_normalize(audio: np.ndarray, target_peak: float = 0.35) -> np.ndarray:
        """把輸出峰值壓到 target_peak，避免音量爆掉。

        Barbet 實測 peak 0.672（參考音僅 0.259），聽感是「音量過大像吼叫」。
        注意 API 的 `normalize` 參數是**文字**正規化（TextNormalizer，處理數字
        符號），與音量無關 —— 兩者別搞混。

        只縮不放：本來就小聲的輸出不動它，以免把底噪一起放大。
        """
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > target_peak:
            audio = audio * (target_peak / peak)
        return audio

    @classmethod
    def _wav_response(cls, sample_rate: int, audio: np.ndarray, speed: float = 1.0) -> bytes:
        audio = cls._apply_speed(np.asarray(audio, dtype=np.float32), speed)
        audio = cls._peak_normalize(audio)
        buffer = io.BytesIO()
        sf.write(buffer, np.asarray(audio, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    @staticmethod
    def _streaming_wav_header(sample_rate: int) -> bytes:
        """建立 unknown-length PCM16 mono WAV header。"""
        return struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            0xFFFFFFFF,
            b"WAVE",
            b"fmt ",
            16,
            1,
            1,
            sample_rate,
            sample_rate * 2,
            2,
            16,
            b"data",
            0xFFFFFFFF,
        )

    @staticmethod
    def _job_timing_headers(
        queue_wait: float,
        execution_time: float,
        concurrency: int | None = None,
    ) -> dict[str, str]:
        headers = {
            "X-Queue-Wait": f"{queue_wait:.3f}s",
            "X-GPU-Job-Time": f"{execution_time:.3f}s",
        }
        if concurrency is not None:
            headers["X-Engine-Concurrency"] = str(concurrency)
        return headers

    def _render_native_single_result(
        self,
        sample_rate: int,
        audio: np.ndarray,
        request: dict[str, Any],
    ) -> bytes:
        return self._wav_response(
            sample_rate,
            audio,
            speed=float(request.get("speed", 1.0)),
        )

    async def _generate_native_item_audio(
        self,
        model_id: str,
        request: dict[str, Any],
    ) -> tuple[int, np.ndarray]:
        """單一請求走 demo 公開批次 API（單元素批）。

        prep（reference encode／denoise／暫存檔生命週期）由 demo 層自理；
        多個 item 併發呼叫時，引擎以 continuous batching 自然合流。
        不得直呼 demo 私有方法——測試替身只保證公開介面。
        """
        # 切換（含載入）必須在乾淨執行緒執行：nano-vLLM from_pretrained
        # 偵測到呼叫端有運轉中的 event loop 就回傳「裸 async pool」
        # （llm.py 以 asyncio.get_running_loop() 分歧），整套同步橋接隨之
        # 崩潰——這是 full checkpoint 切換五連炸的結構性根因。
        # to_thread 同時讓 60–80 秒的切換不再凍結 event loop。
        selected_demo, runtime_selection, canonical_id = await asyncio.to_thread(
            self._switch_native_runtime, model_id
        )

        def run_single() -> tuple[int, np.ndarray]:
            if hasattr(selected_demo, "generate_tts_audio_batch"):
                results = selected_demo.generate_tts_audio_batch(
                    [
                        {
                            "text_input": request.get("text", ""),
                            "control_instruction": request.get("control_instruction", ""),
                            "reference_wav_path_input": request.get("reference_path"),
                            "prompt_text": request.get("prompt_text", ""),
                            "cfg_value_input": float(request.get("cfg_value", 2.0)),
                            "do_normalize": bool(request.get("normalize", True)),
                            "denoise": bool(request.get("denoise", False)),
                            "inference_timesteps": int(request.get("inference_timesteps", 10)),
                            "model_selection": runtime_selection,
                            "seed": request.get("seed"),
                        }
                    ]
                )
                sample_rate, audio = results[0]
                return int(sample_rate), audio

            if hasattr(selected_demo, "generate_tts_audio"):
                sample_rate, audio = selected_demo.generate_tts_audio(
                    text_input=request.get("text", ""),
                    control_instruction=request.get("control_instruction", ""),
                    reference_wav_path_input=request.get("reference_path"),
                    prompt_text=request.get("prompt_text", ""),
                    cfg_value_input=float(request.get("cfg_value", 2.0)),
                    inference_timesteps=int(request.get("inference_timesteps", 10)),
                    model_selection=runtime_selection,
                    seed=request.get("seed"),
                    speed=float(request.get("speed", 1.0)),
                )
                return int(sample_rate), audio

            raise NotImplementedError("Demo has no generate_tts_audio_batch or generate_tts_audio")

        result = await asyncio.to_thread(run_single)
        self._active_native_selection = canonical_id
        return result

    async def synthesize_native(
        self,
        *,
        request_id: str,
        model_id: str,
        text: str,
        control_instruction: str,
        reference_path: str | None,
        prompt_text: str,
        cfg_value: float,
        normalize: bool,
        denoise: bool,
        inference_timesteps: int,
        speed: float = 1.0,
        seed: int | None = None,
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> tuple[bytes, dict[str, str]]:
        wavs, headers = await self.synthesize_native_batch(
            request_id=request_id,
            model_id=model_id,
            queue_policy=queue_policy,
            requests=[
                {
                    "text": text,
                    "control_instruction": control_instruction,
                    "reference_path": reference_path,
                    "prompt_text": prompt_text,
                    "cfg_value": cfg_value,
                    "normalize": normalize,
                    "denoise": denoise,
                    "inference_timesteps": inference_timesteps,
                    "speed": speed,
                    "seed": seed,
                }
            ],
        )
        return wavs[0], headers

    async def synthesize_native_coalesced(
        self,
        *,
        request_id: str,
        model_id: str,
        text: str,
        control_instruction: str,
        reference_path: str | None,
        prompt_text: str,
        cfg_value: float,
        normalize: bool,
        denoise: bool,
        inference_timesteps: int,
        speed: float = 1.0,
        seed: int | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        [request] = await self._prepare_generation_requests(
            [
                {
                    "text": text,
                    "control_instruction": control_instruction,
                    "reference_path": reference_path,
                    "prompt_text": prompt_text,
                    "cfg_value": cfg_value,
                    "normalize": normalize,
                    "denoise": denoise,
                    "inference_timesteps": inference_timesteps,
                    "speed": speed,
                    "seed": seed,
                }
            ]
        )
        return await self._native_coalescer.submit(
            request_id=request_id,
            model_id=model_id,
            request=request,
        )

    async def synthesize_native_stream(
        self,
        *,
        request_id: str,
        model_id: str,
        text: str,
        control_instruction: str,
        reference_path: str | None,
        prompt_text: str,
        cfg_value: float,
        normalize: bool,
        denoise: bool,
        inference_timesteps: int,
        speed: float = 1.0,
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> _NativeSynthesisStream:
        [prepared] = await self._prepare_generation_requests(
            [{"text": text, "reference_path": reference_path, "speed": speed}]
        )
        if not is_default_speed(prepared["speed"]):
            # 串流沒有完整音訊可做後製變速，只能靠加速參考音。
            raise HTTPException(
                status_code=422,
                detail="串流調整語速需要參考音",
            )
        generation_request = {
            "text_input": prepared["text"],
            "control_instruction": control_instruction,
            "reference_wav_path_input": prepared["reference_path"],
            "prompt_text": prompt_text,
            "cfg_value_input": cfg_value,
            "do_normalize": normalize,
            "denoise": denoise,
            "inference_timesteps": inference_timesteps,
        }

        def work(
            queue: asyncio.Queue[Any],
            stop_event: threading.Event,
            loop: asyncio.AbstractEventLoop,
        ) -> None:
            generator: Any = None

            def put(item: Any) -> bool:
                future = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
                while True:
                    try:
                        future.result(timeout=0.1)
                        return True
                    except FutureTimeoutError:
                        if stop_event.is_set():
                            future.cancel()
                            return False

            try:
                selected_demo, runtime_selection, canonical_id = self._switch_native_runtime(model_id)
                server = selected_demo.get_or_load_voxcpm()
                if hasattr(selected_demo, "_call_engine_sync"):
                    info = selected_demo._call_engine_sync(server, "get_model_info")
                else:
                    info = server.get_model_info()
                sample_rate = int(info["sample_rate"])
                generator = selected_demo.generate_tts_audio_stream(
                    {**generation_request, "model_selection": runtime_selection}
                )
                # Python generator 的準備工作要到第一次 next() 才執行。先取首段，
                # 可讓 reference encode／denoise／空串流等前置失敗在 200 headers
                # 送出前被回報；TTFB 仍等同首段音訊實際可用的時間。
                first_chunk = next(generator)
                if not put(_StreamingReady(sample_rate=sample_rate)):
                    return
                if not put(first_chunk):
                    return
                for chunk in generator:
                    if stop_event.is_set() or not put(chunk):
                        break
                else:
                    self._active_native_selection = canonical_id
                    put(_STREAMING_END)
            except BaseException as exc:
                if not stop_event.is_set():
                    put(exc)
            finally:
                close = getattr(generator, "close", None)
                if callable(close):
                    close()

        return await self._run_gpu_job_streaming(
            request_id=request_id,
            model_id=model_id,
            work=work,
            queue_policy=queue_policy,
        )

    async def synthesize_native_batch(
        self,
        *,
        request_id: str,
        model_id: str,
        requests: list[dict[str, Any]],
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> tuple[list[bytes], dict[str, str]]:
        """Generate a same-model chunk within one GPU admission slot.

        ``VoxCPMDemo`` submits all requests to nano-vLLM's async server pool,
        which can continuously batch their text/audio tokens. Model switching
        and the shared VoxCPM2/Barbet GPU exclusion still happen exactly once
        around the whole chunk.
        """
        if not requests:
            return [], self._job_timing_headers(0.0, 0.0)
        requests = await self._prepare_generation_requests(requests)

        def generate() -> list[tuple[int, np.ndarray]]:
            results = self._generate_native_batch_results(
                model_id,
                requests,
                isolate_errors=False,
            )
            for result in results:
                if isinstance(result, Exception):
                    raise result
            return [result for result in results if not isinstance(result, Exception)]

        results, queue_wait, execution_time, session_concurrency = await self._run_gpu_job(
            request_id=request_id,
            engine_id="voxcpm2",
            model_id=model_id,
            units=len(requests),
            work=generate,
            queue_policy=queue_policy,
        )
        wavs = [
            self._wav_response(
                sample_rate,
                audio,
                float(request.get("speed", 1.0)),
            )
            for (sample_rate, audio), request in zip(results, requests, strict=True)
        ]
        return wavs, self._job_timing_headers(
            queue_wait,
            execution_time,
            concurrency=session_concurrency,
        )

    def _generate_native_batch_results(
        self,
        model_id: str,
        requests: list[dict[str, Any]],
        *,
        isolate_errors: bool,
    ) -> list[tuple[int, np.ndarray] | Exception]:
        selected_demo, runtime_selection, canonical_id = self._switch_native_runtime(model_id)
        generation_requests = [
            {
                "text_input": request["text"],
                "control_instruction": request.get("control_instruction", ""),
                "reference_wav_path_input": request.get("reference_path"),
                "prompt_text": request.get("prompt_text", ""),
                "cfg_value_input": request.get("cfg_value", 2.0),
                "do_normalize": request.get("normalize", True),
                "denoise": request.get("denoise", True),
                "inference_timesteps": request.get("inference_timesteps", 10),
                "seed": request.get("seed"),
                "model_selection": runtime_selection,
            }
            for request in requests
        ]
        batch_generate = getattr(selected_demo, "generate_tts_audio_batch", None)
        if callable(batch_generate):
            if isolate_errors:
                results = batch_generate(
                    generation_requests,
                    return_exceptions=True,
                )
            else:
                results = batch_generate(generation_requests)
        elif isolate_errors:
            results = []
            for generation_request in generation_requests:
                try:
                    results.append(selected_demo.generate_tts_audio(**generation_request))
                except Exception as exc:  # noqa: BLE001 - isolate this request from its batch
                    results.append(exc)
        else:
            results = [
                selected_demo.generate_tts_audio(**generation_request) for generation_request in generation_requests
            ]
        self._active_native_selection = canonical_id
        return results

    def _render_native_batch_results(
        self,
        results: list[tuple[int, np.ndarray] | Exception],
        requests: list[dict[str, Any]],
    ) -> list[bytes | Exception]:
        rendered: list[bytes | Exception] = []
        for result, request in zip(results, requests, strict=True):
            if isinstance(result, Exception):
                rendered.append(result)
                continue
            try:
                sample_rate, audio = result
                rendered.append(
                    self._wav_response(
                        sample_rate,
                        audio,
                        float(request.get("speed", 1.0)),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - isolate WAV post-processing failures
                rendered.append(exc)
        return rendered

    async def synthesize_barbet(
        self,
        *,
        request_id: str,
        model_id: str,
        text: str,
        reference_path: str | None,
        prompt_text: str,
        speaker_id: str,
        cfg_value: float,
        inference_timesteps: int,
        seed: int | None,
        speed: float = 1.0,
        queue_policy: str = QUEUE_POLICY_WAIT,
    ) -> tuple[bytes, dict[str, str]]:
        try:
            self.barbet_runtime.registry.get(model_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        actual_seed = seed if seed is not None else secrets.randbelow(2**31)
        [prepared] = await self._prepare_generation_requests(
            [{"text": text, "reference_path": reference_path, "speed": speed}]
        )
        text = prepared["text"]
        reference_path = prepared["reference_path"]
        speed = prepared["speed"]

        def generate() -> tuple[int, np.ndarray, float]:
            return self.barbet_runtime.synthesize(
                model_id=model_id,
                text=text,
                reference_path=reference_path,
                prompt_text=prompt_text,
                speaker_id=speaker_id,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
                seed=actual_seed,
            )

        result, queue_wait, execution_time, session_concurrency = await self._run_gpu_job(
            request_id=request_id,
            engine_id="barbet",
            model_id=model_id,
            units=1,
            work=generate,
            queue_policy=queue_policy,
        )
        sample_rate, audio, elapsed = result
        headers = {
            "X-Synthesis-Time": f"{elapsed:.2f}s",
            "X-Random-Seed": str(actual_seed),
            **self._job_timing_headers(
                queue_wait,
                execution_time,
                concurrency=session_concurrency,
            ),
        }
        return self._wav_response(sample_rate, audio, speed), headers

    def find_barbet_model_for_speaker(self, speaker_id: str) -> str | None:
        """回傳第一個含有此 speaker_id centroid、且可用的 checkpoint id。"""
        for checkpoint in self.barbet_runtime.registry.refresh():
            if not checkpoint.valid:
                continue
            if any(
                speaker["id"] == speaker_id
                for speaker in self.barbet_runtime.speakers(checkpoint)
            ):
                return checkpoint.id
        return None


