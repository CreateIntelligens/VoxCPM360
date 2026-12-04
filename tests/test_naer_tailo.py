import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from build_tailo_mix_manifest import mix_tailo  # noqa: E402
from naer_tailo import align, syllable_count  # noqa: E402


def test_align_maps_hanzi_words_to_tailo_words():
    words = align(
        "紲落來看新竹市明仔載二十六號的天氣",
        "suà-lo̍h lâi-khuànn Sin-tik-tshī bîn-á-tsài gī-tsa̍p-la̍k hō ê thinn-khì",
    )
    assert [(w.hanlo, w.tailo) for w in words[:4]] == [
        ("紲落", "suà-lo̍h"),
        ("來看", "lâi-khuànn"),
        ("新竹市", "Sin-tik-tshī"),
        ("明仔載", "bîn-á-tsài"),
    ]


def test_align_treats_inline_roman_as_one_unit():
    words = align("溫度二十九至三十三度，落雨機率六十pha", "un-tōo gī-tsa̍p-káu tsì sann-tsa̍p-sann tōo,lo̍h-hōo ki-lu̍t la̍k-tsa̍p pha")
    assert words[-1].hanlo == "pha"
    assert words[-1].tailo == "pha"


def test_align_rejects_mismatched_unit_counts():
    # 華語引號裡的詞沒有台羅，兩邊單位數對不上
    assert align("阮阿母實在是『杞人憂天』。", "guán a-bú si̍t-tsāi sī‘杞人憂天’.") is None


def test_syllable_count_handles_neutral_tone_hyphens():
    assert syllable_count("tsiūnn--khì") == 2


def test_mix_tailo_replaces_multi_char_words_with_padding():
    text, chosen = mix_tailo(
        "身體恢復了真好，",
        "sin-thé hue-ho̍k liáu tsin hó,",
        random.Random(0),
        max_words=1,
    )
    assert chosen[0]["hanlo"] in {"身體", "恢復"}
    assert chosen[0]["tailo"] in text
    assert "  " not in text
