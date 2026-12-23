import pytest

from gateway import text_preprocess as tp


@pytest.mark.parametrize(
    ("numeric", "marked"),
    [
        ("the3-hui7", "thè-huī"),
        ("khang1-pak4", "khang-pak"),
        ("tshi7-ling5-sik4", "tshī-lîng-sik"),
        ("tsiunn7--khi3", "tsiūnn--khì"),
        ("oo5", "ôo"),
        ("ui7", "uī"),
        ("iu5", "iû"),
        ("ng5", "n̂g"),
        ("hng7", "hn̄g"),
        ("hm7", "hm̄"),
        ("sio2", "sió"),
        ("tsit8", "tsi̍t"),
        ("ue9", "ue̋"),
        ("Tiong1-Bi2", "Tiong-Bí"),
        ("e5", "ê"),
    ],
)
def test_numeric_tones_become_diacritics(numeric, marked):
    assert tp.convert_numeric_tones(numeric) == marked


@pytest.mark.parametrize(
    "text",
    ["A4 紙", "A5 室", "mp3 檔", "COVID-19", "B2 停車場", "第 3 診", "hello world"],
)
def test_non_tailo_alphanumerics_are_untouched(text):
    assert tp.convert_numeric_tones(text) == text


def test_numeric_tailo_inside_hanzi_sentence():
    assert tp.convert_numeric_tones("請你去 the3-hui7 窗口") == "請你去 thè-huī 窗口"


def test_markup_looks_up_lexicon_and_pads_spaces():
    text, unresolved = tp.apply_markup("早起{空腹}來抽血")
    assert text == "早起 khang-pak 來抽血"
    assert unresolved == []


def test_markup_explicit_reading_overrides_lexicon():
    # 詞典的「安心」是 an1，明確給的讀音要蓋過它。
    assert tp.lookup_reading("安心") == "an"
    text, _ = tp.apply_markup("{安心|an1-sim1}，請到{哺乳室|tshī-ling-sik}。")
    assert text == "an-sim，請到 tshī-ling-sik。"


@pytest.mark.parametrize(
    ("word", "reading"),
    [("有", "ū"), ("人", "lâng"), ("講", "kóng"), ("就", "tiō"), ("無仝", "bô-kâng")],
)
def test_lexicon_uses_the_common_reading(word, reading):
    text, unresolved = tp.apply_markup(f"{{{word}}}")
    assert (text, unresolved) == (reading, [])


def test_markup_accepts_fullwidth_brackets_and_bar():
    text, _ = tp.apply_markup("｛哺乳室｜tshi7-ling5-sik4｝")
    assert text == "tshī-lîng-sik"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("{人}{就是}", "lâng tiō-sī"),
        ("{毋|m7}{有}", "m̄ ū"),
        ("{人}{不存在的詞}", "lâng 不存在的詞"),
        ("{不存在的詞}{人}", "不存在的詞 lâng"),
        ("{人}，{就是}", "lâng，tiō-sī"),
        ("{人} {就是}", "lâng tiō-sī"),
        ("看{人}的", "看 lâng 的"),
    ],
)
def test_markup_spacing(text, expected):
    assert tp.apply_markup(text)[0] == expected


def test_unknown_markup_keeps_hanzi_and_reports_it():
    text, unresolved = tp.apply_markup("請到{不存在的詞}等候")
    assert text == "請到不存在的詞等候"
    assert unresolved == ["不存在的詞"]


def test_pronunciation_dictionary_covers_mandarin_and_v6_spellings():
    for word in ("哺乳室", "飼奶室"):
        assert tp.apply_pronunciations(f"院內設有{word}，") == "院內設有 tshī-ling-sik，"


def test_markup_wins_over_pronunciation_dictionary():
    text, _ = tp.preprocess_taiwanese("{哺乳室|pōo-jú-sik}")
    assert text == "pōo-jú-sik"


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("請打0912345678。", "請打零九一二，三四五，六七八。"),
        ("請打0912-345-678", "請打零九一二，三四五，六七八"),
        ("電話(02)2345-6789", "電話零二，二三四五，六七八九"),
        ("04 2345 6789", "零四，二三四五，六七八九"),
        ("0223456789", "零二，二三四五，六七八九"),
        ("037123456", "零三七，一二三，四五六"),
    ],
)
def test_phone_numbers_become_grouped_hanzi_digits(raw, spoken):
    assert tp.normalize_phone_numbers(raw) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "2026年12月3日",
        "掛號費150元",
        "身分證A123456789",
        "訂單09123456789012",
        "10000",
    ],
)
def test_other_numbers_are_left_alone(text):
    assert tp.normalize_phone_numbers(text) == text


def test_full_pipeline():
    text, unresolved = tp.preprocess_taiwanese(
        "有，院內設有哺乳室，{空腹}免掛號，請打0912345678，the3-hui7。"
    )
    assert text == (
        "有，院內設有 tshī-ling-sik，khang-pak 免掛號，"
        "請打零九一二，三四五，六七八，thè-huī。"
    )
    assert unresolved == []


def test_lexicon_snapshot_is_loadable():
    lexicon = tp.load_lexicon()
    assert len(lexicon) > 50_000
    assert lexicon["空腹"] == "khang1-pak4"
