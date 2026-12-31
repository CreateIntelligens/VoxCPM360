"""Tests for fine-tuning dataset metadata preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset

from voxcpm.training.data import compute_sample_lengths, load_audio_text_datasets


def _write_wav(path: Path, duration: float, sample_rate: int = 16_000) -> None:
    sf.write(path, np.zeros(int(duration * sample_rate), dtype=np.float32), sample_rate)


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_load_mixed_duration_manifest_and_fill_missing_metadata(tmp_path):
    first_audio = tmp_path / "first.wav"
    second_audio = tmp_path / "second.wav"
    _write_wav(first_audio, 0.5)
    _write_wav(second_audio, 0.75)

    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [
            {"audio": str(first_audio), "text": "first", "duration": 0.5, "speaker": "a"},
            {"audio": str(second_audio), "text": "second", "speaker": "b"},
        ],
    )

    train_ds, _ = load_audio_text_datasets(
        train_manifest=str(manifest),
        prepare_durations=True,
        num_proc=2,
    )

    assert train_ds["duration"] == pytest.approx([0.5, 0.75])
    assert train_ds["dataset_id"] == [0, 0]
    assert train_ds["speaker"] == ["a", "b"]
    assert "ref_audio" not in train_ds.column_names


def test_existing_duration_does_not_read_audio_file(tmp_path):
    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [{"audio": str(tmp_path / "missing.wav"), "text": "text", "duration": 1.25}],
    )

    train_ds, _ = load_audio_text_datasets(
        train_manifest=str(manifest),
        prepare_durations=True,
    )

    assert train_ds["duration"] == [1.25]


def test_reference_duration_is_filled_and_used_for_length(tmp_path):
    audio = tmp_path / "audio.wav"
    ref_audio = tmp_path / "ref.wav"
    _write_wav(audio, 1.0)
    _write_wav(ref_audio, 0.5)

    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [{"audio": str(audio), "ref_audio": str(ref_audio), "text": "text"}],
    )

    train_ds, _ = load_audio_text_datasets(
        train_manifest=str(manifest),
        prepare_durations=True,
    )
    train_ds = train_ds.add_column("text_ids", [[1, 2, 3]])

    lengths = compute_sample_lengths(train_ds, audio_vae_fps=25, patch_size=1)

    assert train_ds["ref_duration"] == pytest.approx([0.5])
    assert lengths == [3 + 25 + 13 + 4]


def test_compute_lengths_rejects_missing_duration():
    ds = Dataset.from_dict(
        {
            "audio": ["unused.wav"],
            "text_ids": [[1, 2]],
            "duration": [None],
        }
    )

    with pytest.raises(ValueError, match="without duration metadata"):
        compute_sample_lengths(ds)


def test_relative_audio_paths_are_resolved_from_manifest_directory(tmp_path, monkeypatch):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    audio = audio_dir / "sample.wav"
    _write_wav(audio, 0.25)

    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, [{"audio": "audio/sample.wav", "text": "text"}])
    monkeypatch.chdir(tmp_path.parent)

    train_ds, _ = load_audio_text_datasets(
        train_manifest=str(manifest),
        prepare_durations=True,
    )

    assert train_ds["duration"] == pytest.approx([0.25])
    assert train_ds.data.column("audio")[0].as_py()["path"] == str(audio)


def test_rejects_non_positive_worker_count(tmp_path):
    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, [{"audio": "unused.wav", "text": "text"}])

    with pytest.raises(ValueError, match="num_proc must be at least 1"):
        load_audio_text_datasets(str(manifest), num_proc=0)


def test_columns_with_mixed_types_or_late_columns_load(tmp_path):
    """混合清單：同一欄前面是整數、後面是文字，或後面的資料才多出欄位。"""
    base = {"audio": "unused.wav", "text": "text", "duration": 1.0}
    manifest = tmp_path / "train.jsonl"
    _write_manifest(
        manifest,
        [
            {**base, "episode": 85, "score": 1},
            {**base, "episode": "A025-2", "score": 0.5, "emotion": "sad"},
        ],
    )

    train_ds, _ = load_audio_text_datasets(train_manifest=str(manifest))

    # datasets 會把混合型別欄位的文字連引號一起存；訓練不用這一欄，能載入即可
    assert [value.strip('"') for value in train_ds["episode"]] == ["85", "A025-2"]
    assert train_ds["score"] == [1.0, 0.5]
    assert train_ds["emotion"] == [None, "sad"]


def test_absolute_audio_paths_are_kept_as_written(tmp_path):
    """網路磁碟上逐檔查詢路徑會讓大型清單多花將近一小時。"""
    link = tmp_path / "link.wav"
    link.symlink_to(tmp_path / "real.wav")
    manifest = tmp_path / "train.jsonl"
    _write_manifest(manifest, [{"audio": str(link), "text": "t", "duration": 1.0}])

    train_ds, _ = load_audio_text_datasets(train_manifest=str(manifest))

    assert train_ds.data.column("audio")[0].as_py()["path"] == str(link)


def test_relative_audio_paths_prefer_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "data" / "audio").mkdir(parents=True)
    _write_wav(tmp_path / "data" / "audio" / "a.wav", 0.25)
    manifest = tmp_path / "data" / "train.jsonl"
    _write_manifest(manifest, [{"audio": "data/audio/a.wav", "text": "text"}])
    monkeypatch.chdir(tmp_path)

    train_ds, _ = load_audio_text_datasets(
        train_manifest=str(manifest), prepare_durations=True
    )

    assert train_ds["duration"] == pytest.approx([0.25])
