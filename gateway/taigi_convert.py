"""合成前把華語詞換成台語漢字的選項（預設關閉）。

放在路由層、早於 gateway 的台語前處理：沒打開時完全不經過這裡，送進模型的
文字跟沒有這個功能時相同。先後順序：

1. `{詞}`、`{詞|台羅}` 標記整段保留，不轉換。
2. 發音字典（pronunciations.json）裡的詞也保留：那是人工實聽確認過的念法，
   先被換成別的寫法就對不到了。
3. 其餘文字查表轉成台語漢字。
4. 之後照舊跑 preprocess_taiwanese（標記展開、發音字典、電話、數字調）。
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import re
import sys
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from gateway.service_lang import service_lang
from gateway.text_preprocess import (
    _MARKUP_RE,
    load_pronunciations,
    preprocess_taiwanese,
)
from gateway.zh2tw import table_path

logger = logging.getLogger(__name__)

TAIGI_STATUS_HEADER = "X-Taigi-Convert"
TAIGI_TEXT_HEADER = "X-Taigi-Text"
TAIGI_TEXT_TRUNCATED_HEADER = "X-Taigi-Text-Truncated"
TAIGI_DOMAIN_HEADER = "X-Taigi-Domain"
# 用語範圍：空字串＝一般；hospital＝醫院問答用語。只在 taigi_convert 打開時有效。
TaigiDomain = Literal["", "hospital"]
APPLIED = "applied"
UNAVAILABLE = "unavailable"
# nginx 預設只給整份回應標頭 4 KiB，一個漢字編碼後佔 9 個字元。
_HEADER_MAX_CHARS = 150

_CONVERTER_MODULE = "gateway.zh2tw.converter"
_load_lock = threading.Lock()
# 對照表路徑 → (轉換函式, 不能用的原因)；路徑只在換設定（重啟）時才會變。
_loaded: dict[str, tuple[Callable[..., Any] | None, str | None]] = {}


@dataclass(frozen=True)
class TaigiResult:
    """model_text 交給 gateway；status 為 None 代表呼叫端沒有打開選項。"""

    model_text: str
    status: str | None = None
    spoken: str | None = None
    # 實際套用的用語範圍；一般用語或沒有轉換時是空字串。
    domain: str = ""

    def record_fields(self) -> dict[str, str]:
        """歷史紀錄與批次狀態的欄位；沒打開時不加，格式跟以前相同。"""
        fields = {
            "taigi_convert": self.status,
            "taigi_text": self.spoken,
            "taigi_domain": self.domain or None,
        }
        return {key: value for key, value in fields.items() if value is not None}

    def headers(self) -> dict[str, str]:
        """標頭只能放 ASCII，用 percent-encoding；太長就截斷並標明。"""
        if self.status is None:
            return {}
        headers = {TAIGI_STATUS_HEADER: self.status}
        if self.domain:
            headers[TAIGI_DOMAIN_HEADER] = self.domain
        if self.spoken is None:
            return headers
        cut = min(len(self.spoken), _HEADER_MAX_CHARS)
        # 台羅的調號可能是組合符號（m̄），不能跟前面的字母切開。
        while 0 < cut < len(self.spoken) and unicodedata.combining(
            self.spoken[cut]
        ):
            cut -= 1
        headers[TAIGI_TEXT_HEADER] = quote(self.spoken[:cut])
        if cut < len(self.spoken):
            headers[TAIGI_TEXT_TRUNCATED_HEADER] = "true"
        return headers


def _load(path: Path | None) -> tuple[Callable[..., Any] | None, str | None]:
    if path is None:
        return None, "沒有設定對照表"
    try:
        # 上層目錄沒有權限時 is_file 會拋例外，也不能讓服務起不來。
        if not path.is_file():
            return None, "找不到對照表檔案"
        sys.modules.pop(_CONVERTER_MODULE, None)
        return importlib.import_module(_CONVERTER_MODULE).convert, None
    except ImportError as exc:
        return None, f"缺少套件 {exc.name}"
    except Exception:  # 表壞掉的樣子很多種，任何一種都不能讓服務起不來
        logger.exception("taigi_convert stage=load_failed")
        return None, "對照表讀取失敗"


def _converter() -> tuple[Callable[..., Any] | None, str | None]:
    # 載入約 0.5～2 秒；多個請求同時第一次使用時只載一次。
    path = table_path()
    with _load_lock:
        if str(path) not in _loaded:
            _loaded[str(path)] = _load(path)
        return _loaded[str(path)]


def unavailable_reason() -> str | None:
    """None 代表可以用。華語服務沒有這個功能，也回原因。"""
    if service_lang() != "tw":
        return "只支援台語服務"
    return _converter()[1]


def log_startup_status() -> None:
    if service_lang() != "tw":
        return
    reason = unavailable_reason()
    if reason:
        logger.info("華語轉台文查表未啟用：%s", reason)
    else:
        logger.info("華語轉台文查表已載入")


def _protected_pattern() -> re.Pattern[str]:
    words = sorted(load_pronunciations(), key=len, reverse=True)
    parts = [_MARKUP_RE.pattern, *(re.escape(word) for word in words)]
    return re.compile("|".join(parts))


def _convert_text(
    text: str, convert: Callable[..., Any], domain: str = ""
) -> str:
    def lookup(part: str) -> str:
        return convert(part, domain=domain or None)[0]

    out: list[str] = []
    cursor = 0
    for match in _protected_pattern().finditer(text):
        out += [lookup(text[cursor : match.start()]), match.group(0)]
        cursor = match.end()
    out.append(lookup(text[cursor:]))
    return "".join(out)


def _apply(text: str, domain: str = "") -> TaigiResult:
    if service_lang() != "tw":
        return TaigiResult(text, UNAVAILABLE)
    convert, _reason = _converter()
    if convert is None:
        return TaigiResult(text, UNAVAILABLE)
    try:
        converted = _convert_text(text, convert, domain)
    except Exception:
        logger.exception("taigi_convert stage=convert_failed")
        return TaigiResult(text, UNAVAILABLE)
    return TaigiResult(
        converted, APPLIED, preprocess_taiwanese(converted)[0], domain
    )


async def apply(
    text: str, enabled: bool, domain: TaigiDomain = ""
) -> TaigiResult:
    """不能轉換時照原文合成，用 status=unavailable 標明，讓人知道沒有換過。

    沒有打開轉換時 domain 不生效，也不報錯：呼叫端可以固定帶著它。
    """
    if enabled is not True:
        return TaigiResult(text)
    return await asyncio.to_thread(_apply, text, domain)
