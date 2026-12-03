import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import api
from gateway import reference_speed
from tests.test_api_gateway import (
    FakeBarbetRuntime,
    FakeDemo,
    FakeStreamingDemo,
)

SAMPLE_RATE = 16_000


def _write_tone(path: Path, seconds: float = 1.0) -> Path:
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    sf.write(path, 0.2 * np.sin(2 * np.pi * 220 * t), SAMPLE_RATE)
    return path


def _duration(path: str | Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


@pytest.fixture(autouse=True)
def speed_cache(monkeypatch, tmp_path):
    cache = tmp_path / "speed-cache"
    monkeypatch.setenv("VOXCPM_REFERENCE_SPEED_CACHE", str(cache))
    return cache


def test_speed_up_reference_shortens_audio_and_caches(tmp_path, speed_cache):
    source = _write_tone(tmp_path / "ref.wav")

    fast = reference_speed.speed_up_reference(str(source), 1.5)
    again = reference_speed.speed_up_reference(str(source), 1.5)

    assert Path(fast).parent == speed_cache
    assert fast == again
    assert _duration(fast) == pytest.approx(1.0 / 1.5, abs=0.02)
    assert len(list(speed_cache.glob("*.wav"))) == 1


def test_speed_one_returns_original_path(tmp_path, speed_cache):
    source = _write_tone(tmp_path / "ref.wav")
    assert reference_speed.speed_up_reference(str(source), 1.0) == str(source)
    assert not any(speed_cache.glob("*.wav"))


def test_cache_keeps_only_newest_files(tmp_path, speed_cache, monkeypatch):
    monkeypatch.setattr(reference_speed, "_CACHE_KEEP", 2)
    source = _write_tone(tmp_path / "ref.wav", seconds=0.2)
    for speed in (1.1, 1.2, 1.3):
        reference_speed.speed_up_reference(str(source), speed)
    assert len(list(speed_cache.glob("*.wav"))) == 2


def _upload(tmp_path: Path) -> tuple[str, bytes, str]:
    return ("custom.wav", _write_tone(tmp_path / "up.wav").read_bytes(), "audio/wav")


def test_synthesis_speeds_up_reference_instead_of_output(
    monkeypatch, tmp_path, speed_cache
):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    demo = FakeDemo()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize",
            data={"engine_id": "voxcpm2", "text": "台語測試", "speed": "1.5"},
            files={"reference_audio": _upload(tmp_path)},
        )

    assert response.status_code == 200
    reference = demo.calls[0]["reference_wav_path_input"]
    assert Path(reference).parent == speed_cache
    assert _duration(reference) == pytest.approx(1.0 / 1.5, abs=0.02)
    # 參考音已加速，輸出不再後製變速：FakeDemo 回 320 個取樣點。
    output = sf.read(io.BytesIO(response.content))[0]
    assert len(output) == 320


def test_synthesis_without_reference_falls_back_to_time_stretch(monkeypatch):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    monkeypatch.setenv("VOXCPM_DEFAULT_REFERENCE", "")
    demo = FakeDemo()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize",
            data={"engine_id": "voxcpm2", "text": "台語測試", "speed": "2.0"},
        )

    assert response.status_code == 200
    assert demo.calls[0]["reference_wav_path_input"] is None
    output = sf.read(io.BytesIO(response.content))[0]
    assert len(output) == 160


def test_streaming_accepts_speed_with_reference(monkeypatch, tmp_path, speed_cache):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    demo = FakeStreamingDemo()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize/stream",
            data={"engine_id": "voxcpm2", "text": "台語串流", "speed": "1.3"},
            files={"reference_audio": _upload(tmp_path)},
        )
        history = client.get("/api/v1/history?limit=1").json()["items"]

    assert response.status_code == 200
    reference = demo.stream_calls[0]["reference_wav_path_input"]
    assert Path(reference).parent == speed_cache
    assert history[0]["speed"] == 1.3


def test_unreadable_reference_with_speed_is_a_client_error(monkeypatch):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    app = api.create_app(FakeDemo(), barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize",
            data={"engine_id": "voxcpm2", "text": "台語測試", "speed": "1.5"},
            files={"reference_audio": ("bad.wav", b"RIFF", "audio/wav")},
        )

    assert response.status_code == 422
    assert "語速" in response.json()["detail"]


def test_taiwanese_service_preprocesses_text_but_keeps_history_original(
    monkeypatch,
):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    monkeypatch.delenv("VOXCPM_LANG", raising=False)
    demo = FakeDemo()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize",
            data={"engine_id": "voxcpm2", "text": "請到{哺乳室}，打0912345678"},
        )
        history = client.get("/api/v1/history?limit=1").json()["items"]

    assert response.status_code == 200
    assert demo.calls[0]["text_input"] == "請到 tshī-ling-sik，打零九一二，三四五，六七八"
    assert history[0]["text"] == "請到{哺乳室}，打0912345678"


def test_mandarin_service_leaves_text_alone(monkeypatch):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    monkeypatch.setenv("VOXCPM_LANG", "zh")
    demo = FakeDemo()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/synthesize?lang=zh",
            data={"engine_id": "voxcpm2", "text": "請到{哺乳室}"},
        )

    assert response.status_code == 200
    assert demo.calls[0]["text_input"] == "請到{哺乳室}"
