"""華語 → 台語漢字查表。

資料表授權未定，不在 repo 裡；跟 .env 一樣由部署的人放到機器上，再用
VOXCPM_ZH2TW_TABLE 指定。沒有設定就是不啟用。
"""

import os
from pathlib import Path


def table_path() -> Path | None:
    """每次都讀環境變數，測試才能逐案切換。"""
    configured = os.environ.get("VOXCPM_ZH2TW_TABLE", "").strip()
    return Path(configured) if configured else None
