"""台語服務送進模型前的文字前處理。

模型的訓練文字以漢字為主，有幾類寫法它念不對，實聽驗證過的修正都在這裡：

1. 大括號標記：`{哺乳室}` 查台羅詞典換成調號台羅；`{哺乳室|tshī-ling-sik}`
   直接用給的台羅（詞典有錯讀時用來覆寫）。只轉標記的那段 —— 整句自動
   斷詞會切錯（「家長會使」被切成「家長會」＋「使」）。
2. 發音字典：少數已確認念錯的詞（華語寫法與 V6 轉寫都收），不必標記就換。
3. 電話號碼：整串數字會被念成大數字或吞掉、重複位數；改成逐字國字並分段。
4. 數字調台羅（the3-hui7）轉調號（thè-huī）：數字調的數字會被念出來。

夾在漢字裡的調號台羅模型念得對（「飼奶室」打 tshī-ling-sik 最接近定版）；
一般數字念的是台語，不用轉。華語服務不套用任何一項。
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "data"
LEXICON_PATH = _DATA_DIR / "tailo_lexicon.tsv"
PRONUNCIATIONS_PATH = _DATA_DIR / "pronunciations.json"

# 2 ́ 3 ̀ 5 ̂ 6 ̌ 7 ̄ 8 ̍ 9 ̋；1、4 不標。
_TONE_MARKS = {
    "2": "́",
    "3": "̀",
    "5": "̂",
    "6": "̌",
    "7": "̄",
    "8": "̍",
    "9": "̋",
}

_INITIAL = r"(?:tsh|ts|ph|th|kh|ng|p|b|m|t|n|l|k|g|h|s|j)?"
_VOWEL_RIME = r"[aeiou]{1,3}(?:ng|nn|m|n|p|t|k)?h?"
_SYLLABIC_RIME = r"(?:ng|m)h?"
_SYLLABLE_RE = re.compile(
    rf"{_INITIAL}(?:{_VOWEL_RIME}|{_SYLLABIC_RIME})",
    re.IGNORECASE,
)
# 一個或多個以 - 或 --（輕聲）相連的音節，至少一個帶數字調。
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"([A-Za-z]+[1-9]?(?:-{1,2}[A-Za-z]+[1-9]?)*)"
    r"(?![0-9A-Za-z])"
)
_NUMERIC_SYLLABLE_RE = re.compile(r"([A-Za-z]+)([1-9]?)")

_MARKUP_RE = re.compile(
    r"[{｛]([^{}｛｝|｜]+?)(?:[|｜]([^{}｛｝]*?))?[}｝]"
)

_PHONE_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:"
    r"09\d{2}[-\s]?\d{3}[-\s]?\d{3}"
    r"|\(0\d{1,3}\)\s?\d{3,4}[-\s]?\d{3,4}"
    r"|0[2-8]\d{0,2}[-\s]\d{3,4}[-\s]?\d{3,4}"
    r"|0[2-8]\d{7,8}"
    r")(?![0-9A-Za-z])"
)
_DIGIT_HANZI = dict(zip("0123456789", "零一二三四五六七八九"))
# 三、四碼區碼；其餘市話區碼兩碼。
_LONG_AREA_CODES = ("0826", "0836", "037", "049", "082", "089")
_PHONE_GROUP_JOINER = "，"


def _mark_index(letters: str) -> int | None:
    lower = letters.lower()
    if "a" in lower:
        return lower.index("a")
    if "oo" in lower:
        return lower.index("oo")
    if "o" in lower:
        return lower.index("o")
    if "e" in lower:
        return lower.index("e")
    last_iu = max(lower.rfind("i"), lower.rfind("u"))
    if last_iu >= 0:
        return last_iu
    if "ng" in lower:
        return lower.rfind("ng")
    if "m" in lower:
        return lower.index("m")
    return None


def _diacritic_syllable(letters: str, tone: str) -> str:
    mark = _TONE_MARKS.get(tone)
    if not mark:
        return letters
    index = _mark_index(letters)
    if index is None:
        return letters
    marked = letters[: index + 1] + mark + letters[index + 1 :]
    return unicodedata.normalize("NFC", marked)


def _is_syllable(letters: str) -> bool:
    return _SYLLABLE_RE.fullmatch(letters) is not None


def numeric_to_diacritic(reading: str) -> str:
    """整段台羅（呼叫端或詞典給的）全部轉調號，不檢查音節是否合法。"""

    def convert(match: re.Match[str]) -> str:
        return _diacritic_syllable(match.group(1), match.group(2))

    return _NUMERIC_SYLLABLE_RE.sub(convert, reading)


def convert_numeric_tones(text: str) -> str:
    """把句中的數字調台羅轉成調號。

    只轉每個音節都合乎台羅拼法、且至少一個帶數字調的詞，A4、mp3、
    COVID-19 這類英數字不會被動到。
    """

    def convert(match: re.Match[str]) -> str:
        token = match.group(1)
        parts = re.split(r"(-{1,2})", token)
        syllables = parts[::2]
        if not any(syllable[-1].isdigit() for syllable in syllables):
            return token
        pieces = [_NUMERIC_SYLLABLE_RE.fullmatch(s) for s in syllables]
        if any(p is None or not _is_syllable(p.group(1)) for p in pieces):
            return token
        # A4、A5 這種全大寫單音節是紙張、房號之類的代碼；小寫的 e5（ê）照轉。
        if len(pieces) == 1 and pieces[0].group(1).isupper():
            return token
        converted = [_diacritic_syllable(p.group(1), p.group(2)) for p in pieces]
        out = []
        for index, syllable in enumerate(converted):
            out.append(syllable)
            if index * 2 + 1 < len(parts):
                out.append(parts[index * 2 + 1])
        return "".join(out)

    return _NUMERIC_TOKEN_RE.sub(convert, text)


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, str]:
    lexicon: dict[str, str] = {}
    with LEXICON_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            word, _, reading = line.rstrip("\n").partition("\t")
            if word and reading:
                lexicon[word] = reading
    return lexicon


@lru_cache(maxsize=1)
def load_pronunciations() -> dict[str, str]:
    payload = json.loads(PRONUNCIATIONS_PATH.read_text(encoding="utf-8"))
    return dict(payload["entries"])


def lookup_reading(word: str) -> str | None:
    """發音字典優先（人工確認過），其次是詞典快照；回傳調號台羅。"""
    reading = load_pronunciations().get(word) or load_lexicon().get(word)
    return numeric_to_diacritic(reading) if reading else None


def _replace_spans(text: str, spans: list[tuple[int, int, str, bool]]) -> str:
    """依序換掉 spans；標了 pad 的是台羅，跟漢字、英數字或另一段台羅相鄰時補空格。

    貼著標點或空白就不補。
    """
    pieces: list[tuple[str, bool]] = []
    cursor = 0
    for start, end, replacement, pad in spans:
        pieces += [(text[cursor:start], False), (replacement, pad)]
        cursor = end
    pieces.append((text[cursor:], False))

    out = ""
    after_tailo = False
    for piece, is_tailo in pieces:
        if not piece:
            continue
        # 台羅結尾可能是組合符號（m̄），isalnum 會是 False，所以台羅那側不看字元。
        left = after_tailo or out[-1:].isalnum()
        right = is_tailo or piece[0].isalnum()
        if (after_tailo or is_tailo) and out and left and right:
            out += " "
        out += piece
        after_tailo = is_tailo
    return out


def apply_markup(text: str) -> tuple[str, list[str]]:
    """展開 {詞} 與 {詞|台羅}；回傳新文字與查不到讀音的詞。

    查不到的詞拿掉括號、保留漢字，照原本的念法。
    """
    unresolved: list[str] = []
    spans: list[tuple[int, int, str, bool]] = []
    for match in _MARKUP_RE.finditer(text):
        word = match.group(1).strip()
        given = (match.group(2) or "").strip()
        reading = numeric_to_diacritic(given) if given else lookup_reading(word)
        if reading is None:
            unresolved.append(word)
            spans.append((match.start(), match.end(), word, False))
        else:
            spans.append((match.start(), match.end(), reading, True))
    return (_replace_spans(text, spans) if spans else text), unresolved


def apply_pronunciations(text: str) -> str:
    entries = load_pronunciations()
    if not entries:
        return text
    pattern = re.compile(
        "|".join(re.escape(word) for word in sorted(entries, key=len, reverse=True))
    )
    spans = [
        (
            match.start(),
            match.end(),
            numeric_to_diacritic(entries[match.group(0)]),
            True,
        )
        for match in pattern.finditer(text)
    ]
    return _replace_spans(text, spans) if spans else text


def _phone_groups(digits: str) -> list[str]:
    if digits.startswith("09") and len(digits) == 10:
        return [digits[:4], digits[4:7], digits[7:]]
    area_length = next(
        (len(code) for code in _LONG_AREA_CODES if digits.startswith(code)),
        2,
    )
    area, rest = digits[:area_length], digits[area_length:]
    if len(rest) == 8:
        return [area, rest[:4], rest[4:]]
    if len(rest) in (6, 7):
        return [area, rest[:3], rest[3:]]
    return [area, rest]


def normalize_phone_numbers(text: str) -> str:
    def convert(match: re.Match[str]) -> str:
        raw = match.group(0)
        groups = [g for g in re.split(r"\D+", raw) if g]
        if len(groups) == 1:
            groups = _phone_groups(groups[0])
        return _PHONE_GROUP_JOINER.join(
            "".join(_DIGIT_HANZI[d] for d in group) for group in groups
        )

    return _PHONE_RE.sub(convert, text)


def preprocess_taiwanese(text: str) -> tuple[str, list[str]]:
    """依序套用四項前處理；回傳送進模型的文字與查不到讀音的標記詞。

    順序有意義：標記最先，括號裡的詞才不會先被發音字典換掉；數字調最後，
    前面插入的台羅已是調號，不受影響。
    """
    text, unresolved = apply_markup(text)
    text = apply_pronunciations(text)
    text = normalize_phone_numbers(text)
    text = convert_numeric_tones(text)
    return text, unresolved
