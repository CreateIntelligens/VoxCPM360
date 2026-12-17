"""POC-74：藍鵲功能試玩的 VoxCPM360 對照（線上台語 API）與串流首包時間。

- 數字：內建台語女聲＋逐字稿（一般用法），文字與藍鵲相同。
- 情緒：線上服務選內建聲音會自動帶逐字稿，而有逐字稿時 control_instruction 會被清掉；
  所以這裡上傳同一個參考音檔、不給逐字稿，再加文字指令（「只給參考音」路徑）。
- 串流首包：/api/v1/synthesize/stream，與藍鵲相同的 naer 8 句＋長句 3 句，記收到第一個位元組的時間。
    python3 scripts/poc74/features_tw_api.py   （主機）
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/altos/VoxCPM360")
OUT = ROOT / "data/poc74/features/listen_tw/prod_api"
API = "http://localhost:8800/api/v1/synthesize"
REF = ROOT / "assets/default_reference/cosy-young-female-01.mp3"
REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
EMO_TEXT = "你哪會到這馬才轉來？我等你規暗暝矣。"
NUM_TEXT = "我的電話是0912345678，今仔日是2025年12月17號，一斤賣350箍，打八折。"


def post(url: str, fields: dict, out: Path, upload: Path | None = None) -> dict:
    cmd = ["curl", "-s", "-f", "--max-time", "600", "-o", str(out), "-w",
           "%{time_starttransfer} %{time_total}", "-X", "POST", url]
    for k, v in fields.items():
        cmd += ["--form-string", f"{k}={v}"]
    if upload:
        cmd += ["-F", f"reference_audio=@{upload}"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    first, total = map(float, res.stdout.split())
    return {"first_byte_s": round(first, 3), "total_s": round(total, 3)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = {"engine_id": "voxcpm2", "cfg_value": "2.0", "seed": "1", "queue": "wait"}
    preset = {**base, "reference_preset_id": "cosy-young-female-01", "prompt_text": REF_TEXT}
    meta = []
    meta.append({"name": "numbers", **post(API, {**preset, "text": NUM_TEXT}, OUT / "numbers.wav")})
    for emo, instr in (("none", "用台語說"), ("愉快", "用愉快的語氣，用台語說"),
                       ("生氣", "用生氣的語氣，用台語說"), ("悲傷", "用悲傷的語氣，用台語說")):
        r = post(API, {**base, "text": EMO_TEXT, "control_instruction": instr}, OUT / f"emo_{emo}.wav", upload=REF)
        meta.append({"name": f"emo_{emo}", "control_instruction": instr, **r})
        time.sleep(1)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    naer = [json.loads(x)["plain"] for x in (ROOT / "data/poc74/tw/naer40/eval_set.jsonl").open(encoding="utf-8")][:8]
    longs = [x["text"] for x in json.loads((ROOT / "data/poc74/long/set.json").read_text())[:3]]
    rows = []
    tmp = OUT / "_stream.bin"
    for text in naer + longs:
        s = post(API + "/stream", {**preset, "text": text}, tmp)
        time.sleep(1)
        f = post(API, {**preset, "text": text}, tmp)
        rows.append({"text": text, "stream_first_byte_s": s["first_byte_s"], "stream_total_s": s["total_s"],
                     "nonstream_total_s": f["total_s"]})
        print(rows[-1], flush=True)
        time.sleep(1)
    tmp.unlink(missing_ok=True)
    (ROOT / "data/poc74/features/perf_prod_api.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
