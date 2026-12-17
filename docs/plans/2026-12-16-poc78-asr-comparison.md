# POC-78：Taiwan-Tongues-ASR-CE 對 Breeze-ASR

- 狀態：Draft（2026-12-16）
- Jira：[POC-78](https://ai360c.atlassian.net/browse/POC-78)（指派啓舜）
- 機器：GB10（`10.9.0.37`）
- 由 POC-74 計畫的 9.4 節搬出（2026-12-17）

## 結果

腳本 `scripts/poc74/asr_compare.py`、`asr_ct2_check.py`；數字 `data/poc74/asr_cmp/summary.md`。

錯誤率（越低越好）。Taiwan-Tongues 設定 `zh` 與自動判斷語言，兩者輸出相同。

| 題組 | 段數 | Breeze | Taiwan-Tongues |
|---|---:|---:|---:|
| tai8 真人台語（華語字幕） | 400 | **0.236** | 0.484 |
| naer 真人台語（台語漢字） | 400 | **0.567** | 0.674 |
| zh300 合成華語 | 300 | **0.023** | 0.034 |
| cs100 合成中英夾雜（中文算字、英文算詞） | 100 | 0.226 | **0.104** |

- **台語與華語**：Taiwan-Tongues 都不如 Breeze，不能拿來替代。
- **中英夾雜**：Taiwan-Tongues 較好。Breeze-ASR-26 會把英文翻成中文（例如 email → 電子郵件），所以不能拿來評中英夾雜。
- **官方 CTranslate2 推論版（CPU）**：抽 100 段比較，沒有比 transformers 版好。抽查三個張量，權重與 transformers 版相同。CTranslate2 版模型已刪除。

## 用法結論

台語、華語的評分繼續用 Breeze；中英夾雜改用 Taiwan-Tongues。
