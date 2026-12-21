"""POC-74：藍鵲功能試玩的 VoxCPM360 對照（線上台語 API）與串流首包時間。

- 數字：內建台語女聲＋逐字稿（一般用法），文字與藍鵲相同。
- 情緒：線上服務選內建聲音會自動帶逐字稿，而有逐字稿時 control_instruction 會被清掉；
  所以這裡上傳同一個參考音檔、不給逐字稿，再加文字指令（「只給參考音」路徑）。
- 串流首包：/api/v1/synthesize/stream，與藍鵲相同的 naer 8 句＋長句 3 句，記收到第一塊音訊的時間。
    python3 scripts/poc74/features_tw_api.py   （主機）
"""
import http.client
import json
import subprocess
import time
import uuid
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


def stream_timing(fields: dict) -> dict:
    """收到第一塊音訊（扣掉 WAV 檔頭）的時間；curl 的 time_starttransfer 可能只量到 HTTP 標頭。"""
    boundary = uuid.uuid4().hex
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items()) + f"--{boundary}--\r\n".encode()
    conn = http.client.HTTPConnection("localhost", 8800, timeout=600)
    t0 = time.time()
    conn.request("POST", "/api/v1/synthesize/stream", body,
                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    res = conn.getresponse()
    if res.status != 200:
        raise RuntimeError(f"串流失敗 HTTP {res.status}：{res.read()[:200]!r}")
    got, first = 0, None
    while data := res.read1(65536):
        got += len(data)
        if first is None and got > 44:
            first = time.time() - t0
    conn.close()
    return {"first_audio_s": round(first, 3), "total_s": round(time.time() - t0, 3), "bytes": got}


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
    for text in naer + longs:
        rows.append({"chars": len(text), **stream_timing({**preset, "text": text})})
        print(rows[-1], flush=True)
        time.sleep(1)
    (ROOT / "data/poc74/features/perf_prod_api_stream.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
