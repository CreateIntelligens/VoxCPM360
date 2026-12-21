"""POC-74：VoxCPM360 改打線上台語 API 合成，取代先前離線載入（未經 nano-vLLM、沒有線上文字前處理）的結果。

條件與離線那次相同：內建台語女聲 cosy-young-female-01＋逐字稿、cfg 2.0、DiT 步數用服務預設（10）、同一組 seed。
一次一筆、queue=wait，每筆之間停 1 秒，讓線上其他請求有空檔。
輸出：tw/<題組>/prod_api/plain/<id>_s<seed>.wav（score_tailo_eval.py 會自動當成一個系統評分），
長句：long/prod_api/<id>.wav。meta.jsonl 記 GPU 工作時間（X-GPU-Job-Time）與總時間，算 RTF。
    python3 scripts/poc74/synth_tw_api.py   （主機）
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/altos/VoxCPM360")
API = "http://localhost:8800/api/v1/synthesize"
REF_TEXT = "你好，歡迎使用創造智能台語生成服務，很高興為你服務，請輸入想要生成的文本內容"
TW_SETS = {"naer40": "1,2", "tai8_120": "1,2", "hard": "1,2,3,4,5,6,7,8"}


def synth(text: str, seed: int, wav: Path, speed: float = 1.0) -> dict:
    hdr = wav.with_suffix(".hdr")
    t0 = time.time()
    subprocess.run(
        ["curl", "-s", "-f", "--max-time", "600", "-D", str(hdr), "-o", str(wav), "-X", "POST", API,
         "--form-string", "engine_id=voxcpm2",
         "--form-string", f"text={text}",
         "--form-string", "reference_preset_id=cosy-young-female-01",
         "--form-string", f"prompt_text={REF_TEXT}",
         "--form-string", "cfg_value=2.0",
         "--form-string", f"seed={seed}",
         "--form-string", f"speed={speed}",
         "--form-string", "queue=wait"],
        check=True,
    )
    total = time.time() - t0
    headers = {}
    for line in hdr.read_text(errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    hdr.unlink()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate:format=duration",
                            "-of", "json", str(wav)], capture_output=True, text=True, check=True)
    meta = json.loads(probe.stdout)
    sec = float(meta["format"]["duration"])
    rate = int(meta["streams"][0]["sample_rate"])
    gpu = float(headers.get("x-gpu-job-time", "nan").rstrip("s") or "nan")
    return {"seconds": round(sec, 3), "gpu_seconds": gpu, "total_seconds": round(total, 3),
            "rtf_gpu": round(gpu / sec, 3) if sec else None, "sample_rate": rate,
            "request_id": headers.get("x-request-id")}


def run(jobs, meta_path: Path) -> None:
    with meta_path.open("a", encoding="utf-8") as meta:
        for job in jobs:
            text, seed, wav, key = job[:4]
            speed = job[4] if len(job) > 4 else 1.0
            if wav.exists():
                continue
            for attempt in range(3):
                try:
                    rec = synth(text, seed, wav, speed)
                    break
                except subprocess.CalledProcessError as exc:
                    print("失敗，稍後重試", key, exc, flush=True)
                    wav.unlink(missing_ok=True)
                    time.sleep(30)
            else:
                print("放棄", key, flush=True)
                continue
            meta.write(json.dumps({"id": key[0], "seed": seed, **rec}, ensure_ascii=False) + "\n")
            meta.flush()
            print(key, rec, flush=True)
            time.sleep(1)


def features() -> None:
    """台羅指定與語速（features.py 的台語組），語速用 API 的 speed（加速參考音，與離線那次相同做法）。"""
    out = ROOT / "data/poc74/features/tw/prod_api"
    items = [json.loads(x) for x in (ROOT / "data/tailo_exp/eval/eval_set.jsonl").open(encoding="utf-8")]
    jobs = []
    for seed in (1, 2):
        for it in items:
            name = f"{it['utterance_id']}_s{seed}"
            for cond, text, speed in (("plain", it["plain"], 1.0), ("tailo", it["tailo"], 1.0),
                                      ("speed13", it["plain"], 1.3), ("speed16", it["plain"], 1.6)):
                (out / cond).mkdir(parents=True, exist_ok=True)
                jobs.append((text, seed, out / cond / f"{name}.wav", (name, cond), speed))
    run(jobs, out / "meta.jsonl")


def main() -> None:
    import sys
    if sys.argv[1:] == ["features"]:
        features()
        return
    for name, seeds in TW_SETS.items():
        d = ROOT / "data/poc74/tw" / name
        out = d / "prod_api" / "plain"
        out.mkdir(parents=True, exist_ok=True)
        items = [json.loads(x) for x in (d / "eval_set.jsonl").open(encoding="utf-8")]
        jobs = [(it["plain"], s, out / f"{it['utterance_id']}_s{s}.wav", (it["utterance_id"], name))
                for s in map(int, seeds.split(",")) for it in items]
        run(jobs, out / "meta.jsonl")
    d = ROOT / "data/poc74/long"
    out = d / "prod_api"
    out.mkdir(exist_ok=True)
    items = json.loads((d / "set.json").read_text())
    run([(it["text"], 1, out / f"{it['id']}.wav", (it["id"], "long")) for it in items], out / "meta.jsonl")


if __name__ == "__main__":
    main()
