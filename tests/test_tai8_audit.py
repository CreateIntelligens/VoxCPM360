import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from audit_tai8_asr import overlap  # noqa: E402
from summarize_tai8_audit import flag_all, misaligned_mask  # noqa: E402


def _row(index: int, text: str, asr: str, episode: int = 1) -> dict:
    recall = overlap(asr, text)
    return {
        "utterance_id": f"drama1_001_{episode:03d}_001_{episode:03d}_{index:06d}_000001",
        "episode": episode,
        "text": text,
        "asr": asr,
        "recall": recall,
        "precision": overlap(text, asr),
    }


def test_overlap_normalises_digits():
    assert overlap("來賓664號", "來賓六六四號") == 1.0


def test_misaligned_region_starts_mid_episode():
    # 前 100 句對得上，後 100 句整段平移：ASR 是完全不同的內容
    good = [_row(i, "今天天氣很好我們出去走走", "今天天氣很好我們出去走走") for i in range(100)]
    bad = [_row(100 + i, "你為什麼不說實話呢", "明天要記得帶雨傘出門") for i in range(100)]
    rows = good + bad
    mask = misaligned_mask(rows)
    assert not any(mask[:50])
    assert all(mask[150:])


def test_isolated_shift_is_flagged_without_region():
    texts = [f"第{n}句台詞內容不同的對白" for n in "一二三四五六七八九十"]
    rows = [_row(i, t, t) for i, t in enumerate(texts * 3)]
    # 第 5 句的字幕錯了，聲音其實是下一句的內容
    rows[5] = _row(5, "完全無關的另一段字幕喔", texts[6])
    flag_all(rows)
    assert rows[5]["flag"] == "shifted"
    assert all(r["flag"] == "ok" for i, r in enumerate(rows) if i != 5)


def test_breeze_language_confusion_is_rescued_by_r2t2():
    rows = [_row(i, "今天天氣很好我們出去走走", "今天天氣很好我們出去走走") for i in range(30)]
    rows[3]["asr"] = "Vem är"
    rows[3]["recall"] = rows[3]["precision"] = 0.0
    flag_all(rows, r2t2={rows[3]["utterance_id"]: 0.6})
    assert rows[3]["flag"] == "ok_r2t2"
    rows[3]["flag"] = None
    flag_all(rows, r2t2={rows[3]["utterance_id"]: 0.1})
    assert rows[3]["flag"] == "no_chinese"
