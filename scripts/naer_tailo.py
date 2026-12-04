"""naer 的漢羅台文與官方台羅逐詞對齊。

naer（TAT-MOE）每句的 segments/<split>-json/<語者>/<句>.json 有 `漢羅台文` 與
`台羅`（調號）。台羅以空白分詞、連字號分音節，漢字與音節一對一，所以兩邊
單位數相同時可以逐詞對齊；對不齊本身就是「文字與讀音標註不一致」的訊號。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

NAER_ROOT = Path("/mnt/nas/dataset202607_1/naer")

_CJK = r"㐀-鿿\U00020000-\U0002ffff"
# 漢羅台文的單位：一個漢字，或一段英數字（pha、A006）。
_HANLO_UNIT_RE = re.compile(rf"[{_CJK}]|[A-Za-z0-9À-ɏ̀-ͯḀ-ỿ]+")
# 台羅的詞：英數字加連字號與附加符號；其餘（空白、標點）都是分隔。
_TAILO_WORD_RE = re.compile(r"[A-Za-z0-9À-ɏ̀-ͯḀ-ỿⁿ]+(?:-+[A-Za-z0-9À-ɏ̀-ͯḀ-ỿⁿ]+)*")


@dataclass(frozen=True)
class AlignedWord:
    hanlo: str
    tailo: str
    start: int  # 在漢羅台文字串中的起點
    end: int


def json_path_for(audio: str, split_dir: str) -> Path:
    """manifest 的 audio 路徑 → 同一句的官方標註 json。"""
    parts = Path(audio).parts
    speaker, name = parts[-2], Path(parts[-1]).stem
    return NAER_ROOT / "segments" / f"{split_dir}-json" / speaker / f"{name}.json"


def load_annotation(audio: str, split_dir: str) -> dict | None:
    path = json_path_for(audio, split_dir)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def align(hanlo: str, tailo: str) -> list[AlignedWord] | None:
    """逐詞對齊；單位數對不上回 None。"""
    units = list(_HANLO_UNIT_RE.finditer(hanlo))
    words = _TAILO_WORD_RE.findall(tailo)
    syllable_counts = [len(re.split(r"-+", word)) for word in words]
    if sum(syllable_counts) != len(units):
        return None
    aligned: list[AlignedWord] = []
    cursor = 0
    for word, count in zip(words, syllable_counts):
        span = units[cursor : cursor + count]
        cursor += count
        start, end = span[0].start(), span[-1].end()
        aligned.append(AlignedWord(hanlo[start:end], word, start, end))
    return aligned


def syllable_count(tailo: str) -> int:
    return sum(len(re.split(r"-+", w)) for w in _TAILO_WORD_RE.findall(tailo))


def is_cjk_word(text: str) -> bool:
    return bool(text) and re.fullmatch(rf"[{_CJK}]+", text) is not None
