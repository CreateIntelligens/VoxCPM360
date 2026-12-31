import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

import api
import gateway.history
from gateway import taigi_convert as taigi
from gateway.text_preprocess import load_pronunciations, preprocess_taiwanese
from test_api_gateway import (
    FakeBarbetRuntime,
    FakeDemo,
    FakeStreamingDemo,
    wait_for_batch,
)

VOICE = "voxcpm2-cosy-young-female-01"
FAKE_WORDS = {"我們": "阮", "謝謝": "多謝", "他": "伊"}


def fake_convert(text, domain=None):
    words = {**FAKE_WORDS, **({"可以": "會使"} if domain == "hospital" else {})}
    for word, taigi_word in words.items():
        text = text.replace(word, taigi_word)
    return text, []


@pytest.fixture(autouse=True)
def fresh_loader(monkeypatch):
    monkeypatch.delenv("VOXCPM_ZH2TW_TABLE", raising=False)
    monkeypatch.setattr(taigi, "_loaded", {})


@pytest.fixture
def installed(monkeypatch):
    """假裝這台裝了對照表；真的表授權未定，不能放進 repo。"""
    monkeypatch.setattr(taigi, "_converter", lambda: (fake_convert, None))


def make_client(monkeypatch, tmp_path, demo_class=FakeDemo):
    monkeypatch.setenv("VOXCPM_PRELOAD", "false")
    monkeypatch.setattr(api, "_HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(gateway.history, "_HISTORY_DIR", tmp_path / "history")
    demo = demo_class()
    app = api.create_app(demo, barbet_runtime=FakeBarbetRuntime())
    with TestClient(app) as test_client:
        test_client.demo = demo
        yield test_client


@pytest.fixture
def client(monkeypatch, tmp_path):
    yield from make_client(monkeypatch, tmp_path)


def spoken(client):
    return client.demo.calls[-1]["text"] if "text" in client.demo.calls[-1] else (
        client.demo.calls[-1]["text_input"]
    )


def interactive(client, text, **extra):
    return client.post(
        "/api/v1/synthesize",
        data={"engine_id": "voxcpm2", "text": text, "queue": "reject", **extra},
    )


TEXTS = ["我們謝謝他", "{我們}謝謝他", "電話 0912345678", "the3-hui7 我們", "哺乳室在哪裡"]


@pytest.mark.parametrize("text", TEXTS)
def test_off_by_default_sends_the_same_text_as_before(client, installed, text):
    for extra in ({}, {"taigi_convert": "false"}):
        response = interactive(client, text, **extra)
        assert response.status_code == 200
        assert spoken(client) == preprocess_taiwanese(text)[0]
        assert "x-taigi-text" not in response.headers
    record = client.get("/api/v1/history?limit=1").json()["items"][0]
    assert "taigi_text" not in record


def test_off_never_touches_the_converter(client, monkeypatch):
    def fail(*_args):
        raise AssertionError("沒打開時不該轉換")

    monkeypatch.setattr(taigi, "_apply", fail)
    assert interactive(client, "我們").status_code == 200
    body = {"text": "我們", "voice_id": VOICE}
    assert client.post("/api/v1/tts/synthesize", json=body).status_code == 200


def test_on_converts_and_reports_what_was_spoken(client, installed):
    response = interactive(client, "我們謝謝他", taigi_convert="true")
    assert response.status_code == 200
    assert spoken(client) == "阮多謝伊"
    assert response.headers["x-taigi-convert"] == "applied"
    assert unquote(response.headers["x-taigi-text"]) == "阮多謝伊"
    record = client.get("/api/v1/history?limit=1").json()["items"][0]
    assert record["text"] == "我們謝謝他"
    assert (record["taigi_convert"], record["taigi_text"]) == ("applied", "阮多謝伊")


def test_markup_and_pronunciation_entries_are_not_converted():
    seen = []

    def record(text, domain=None):
        seen.append(text)
        return fake_convert(text)

    word = next(iter(load_pronunciations()))
    text = f"我們{{我們}}他{{謝謝|to-siā}}{word}謝謝"
    expected = f"阮{{我們}}伊{{謝謝|to-siā}}{word}多謝"
    assert taigi._convert_text(text, record) == expected
    assert seen == ["我們", "他", "", "謝謝"]


def broken_table(kind, tmp_path):
    if kind == "unset":
        return ""
    table = tmp_path / "stat.json"
    if kind == "not_json":
        table.write_text("{壞掉", encoding="utf-8")
    if kind == "wrong_shape":
        table.write_text("[]", encoding="utf-8")
    if kind == "null_section":
        table.write_text(
            '{"cnt": {}, "naer": {}, "tai": null, "ctx": {}}', encoding="utf-8"
        )
    if kind == "wrong_entry":
        table.write_text(
            '{"cnt": {}, "naer": {}, "tai": {"我們": 3}, "ctx": {}}', encoding="utf-8"
        )
    return str(table)


@pytest.mark.parametrize(
    "kind",
    ["unset", "missing", "not_json", "wrong_shape", "null_section", "wrong_entry"],
)
def test_without_a_usable_table_everything_still_works(
    kind, monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("VOXCPM_ZH2TW_TABLE", broken_table(kind, tmp_path))
    caplog.set_level("INFO")
    for client in make_client(monkeypatch, tmp_path):
        assert "華語轉台文查表未啟用：" in caplog.text
        for text in TEXTS:
            for extra in ({}, {"taigi_convert": "true"}):
                response = interactive(client, text, **extra)
                assert response.status_code == 200
                assert spoken(client) == preprocess_taiwanese(text)[0]
                assert "x-taigi-text" not in response.headers
        assert response.headers["x-taigi-convert"] == "unavailable"
        record = client.get("/api/v1/history?limit=1").json()["items"][0]
        assert record["taigi_convert"] == "unavailable"

        body = {"text": "我們", "voice_id": VOICE, "taigi_convert": True}
        single = client.post("/api/v1/tts/synthesize", json=body)
        assert single.status_code == 200
        assert single.headers["x-taigi-convert"] == "unavailable"
        batch = client.post("/api/v1/tts/synthesize/batch", json={"items": [body]})
        [item] = wait_for_batch(client, batch.json()["batch_id"])["items"]
        assert (item["status"], item["taigi_convert"]) == ("done", "unavailable")
        assert spoken(client) == "我們"

        [engine, *_] = client.get("/api/v1/catalog").json()["engines"]
        assert engine["capabilities"]["taigi_convert"] is False
        assert engine["capabilities"]["taigi_convert_unavailable_reason"]


def test_an_unreadable_path_does_not_stop_startup(monkeypatch, tmp_path):
    def denied(_self):
        raise PermissionError("上層目錄沒有權限")

    monkeypatch.setenv("VOXCPM_ZH2TW_TABLE", str(tmp_path / "stat.json"))
    monkeypatch.setattr(taigi.Path, "is_file", denied)
    assert taigi._converter() == (None, "對照表讀取失敗")


def test_a_crash_while_converting_falls_back_to_the_original(client, monkeypatch):
    def crash(_text, domain=None):
        raise KeyError("壞掉的項目")

    monkeypatch.setattr(taigi, "_converter", lambda: (crash, None))
    response = interactive(client, "我們", taigi_convert="true")
    assert response.status_code == 200
    assert spoken(client) == "我們"
    assert response.headers["x-taigi-convert"] == "unavailable"


def test_chinese_service_never_converts(client, installed, monkeypatch):
    monkeypatch.setenv("VOXCPM_LANG", "zh")
    response = interactive(client, "我們謝謝他", taigi_convert="true")
    assert response.status_code == 200
    assert spoken(client) == "我們謝謝他"
    assert response.headers["x-taigi-convert"] == "unavailable"


def test_castvoice_single_and_batch(client, installed):
    body = {"text": "我們謝謝他", "voice_id": VOICE, "taigi_convert": True}
    response = client.post("/api/v1/tts/synthesize", json=body)
    assert response.status_code == 200
    assert spoken(client) == "阮多謝伊"
    assert unquote(response.headers["x-taigi-text"]) == "阮多謝伊"

    items = [body, {"text": "我們", "voice_id": VOICE}]
    submitted = client.post("/api/v1/tts/synthesize/batch", json={"items": items})
    status = wait_for_batch(client, submitted.json()["batch_id"])
    assert status["items"][0]["taigi_text"] == "阮多謝伊"
    assert status["items"][0]["taigi_convert"] == "applied"
    assert set(status["items"][1]) == {"index", "status", "audio_url"}


HOSPITAL = {"taigi_domain": "hospital"}


def test_hospital_wording_needs_both_options(client, installed):
    text = "我們可以"
    for extra, expected in (
        (HOSPITAL, text),
        ({"taigi_convert": "false", **HOSPITAL}, text),
        ({"taigi_convert": "true"}, "阮可以"),
        ({"taigi_convert": "true", "taigi_domain": ""}, "阮可以"),
    ):
        response = interactive(client, text, **extra)
        assert response.status_code == 200
        assert spoken(client) == expected
        assert "x-taigi-domain" not in response.headers
        record = client.get("/api/v1/history?limit=1").json()["items"][0]
        assert "taigi_domain" not in record

    response = interactive(client, text, taigi_convert="true", **HOSPITAL)
    assert spoken(client) == "阮會使"
    assert response.headers["x-taigi-domain"] == "hospital"
    record = client.get("/api/v1/history?limit=1").json()["items"][0]
    assert record["taigi_domain"] == "hospital"


def test_streaming_converts_with_the_chosen_wording(monkeypatch, tmp_path, installed):
    url = "/api/v1/synthesize/stream"
    form = {"engine_id": "voxcpm2", "text": "我們可以"}
    for client in make_client(monkeypatch, tmp_path, FakeStreamingDemo):
        for extra, expected in (
            (HOSPITAL, "我們可以"),
            ({"taigi_convert": "true"}, "阮可以"),
            ({"taigi_convert": "true", **HOSPITAL}, "阮會使"),
        ):
            response = client.post(url, data={**form, **extra})
            assert response.status_code == 200
            assert client.demo.stream_calls[-1]["text_input"] == expected
            domain = response.headers.get("x-taigi-domain")
            assert domain == ("hospital" if expected == "阮會使" else None)


def test_hospital_wording_reaches_castvoice(client, installed):
    body = {"text": "我們可以", "voice_id": VOICE, "taigi_convert": True}
    single = client.post("/api/v1/tts/synthesize", json={**body, **HOSPITAL})
    assert spoken(client) == "阮會使"
    assert single.headers["x-taigi-domain"] == "hospital"

    items = [{**body, **HOSPITAL}, body, {"text": "可以", "voice_id": VOICE, **HOSPITAL}]
    submitted = client.post("/api/v1/tts/synthesize/batch", json={"items": items})
    status = wait_for_batch(client, submitted.json()["batch_id"])["items"]
    assert (status[0]["taigi_text"], status[0]["taigi_domain"]) == ("阮會使", "hospital")
    assert status[1]["taigi_text"] == "阮可以"
    assert "taigi_domain" not in status[1]
    assert set(status[2]) == {"index", "status", "audio_url"}


def test_unknown_wording_is_rejected(client, installed):
    bad = {"taigi_domain": "clinic"}
    assert interactive(client, "我們", taigi_convert="true", **bad).status_code == 422
    body = {"text": "我們", "voice_id": VOICE, "taigi_convert": True, **bad}
    single = client.post("/api/v1/tts/synthesize", json=body)
    batch = client.post("/api/v1/tts/synthesize/batch", json={"items": [body]})
    assert 400 <= single.status_code < 500
    assert 400 <= batch.status_code < 500


def test_long_text_header_is_truncated_and_marked():
    def text_headers(spoken_text):
        return taigi.TaigiResult("", taigi.APPLIED, spoken_text).headers()

    headers = text_headers("阮" * 500)
    assert len(headers["X-Taigi-Text"]) < 2000
    assert headers["X-Taigi-Text-Truncated"] == "true"
    assert taigi.TaigiResult("原文").headers() == {}
    # 第 150 個字元是 m̄ 的 m：整個音節留到下一段，不送出半個
    tail = text_headers("阮" * 149 + "m\u0304是")["X-Taigi-Text"]
    assert unquote(tail) == "阮" * 149
    # 全是組合符號時找不到可以切的地方，不能讓合成好的音檔送不出去
    assert text_headers("\u0304" * 400)["X-Taigi-Text"] == ""


def test_catalog_advertises_it_when_usable(client, installed):
    capabilities = client.get("/api/v1/catalog").json()["engines"][0]["capabilities"]
    assert capabilities["taigi_convert"] is True
    assert capabilities["taigi_convert_unavailable_reason"] is None


def test_real_converter_with_a_small_table(monkeypatch, tmp_path):
    pytest.importorskip("jieba")
    table = tmp_path / "stat.json"
    payload = {"cnt": {}, "naer": {}, "tai": {"鄰居": {"厝邊": 9}}, "ctx": {"鄰居": {}}}
    table.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("VOXCPM_ZH2TW_TABLE", str(table))
    result = taigi._apply("鄰居說{鄰居}Hello")
    assert (result.model_text, result.status) == ("厝邊說{鄰居}Hello", "applied")

    # 「要」是必須就換「愛」，有人想做就不套這條規則
    assert taigi._apply("小朋友過馬路要牽手").model_text == "小朋友過馬路愛牽手"
    assert "愛" not in taigi._apply("我要牽手").model_text

    # 醫院用語不必在表裡；發音字典的詞仍然不換，讀音由字典決定
    question = "請問在哪裡繳費？哺乳室在哪裡？"
    assert taigi._apply(question).model_text == question
    hospital = taigi._apply(question, "hospital")
    assert hospital.model_text == "請問在哪裡納錢？哺乳室在哪裡？"
    assert "tshī-ling-sik" in hospital.spoken
    # 名稱不換：領藥櫃台
    counter = taigi._apply("到領藥櫃台領藥", "hospital").model_text
    assert counter == "到領藥櫃台領藥仔"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 只有名字加稱呼也是人名；不是人名時照常換
        ("美嬌小姐", "美嬌小姐"),
        ("長得嬌小", "長得細粒子"),
        # 數字前的「低於」與否定、目標的說法不同，弄錯意思會相反
        ("血壓低於90請回診", "血壓無到90請回診"),
        ("血糖不可低於70", "血糖至少愛有70"),
        ("糖化血色素要低於7%", "糖化血色素要低於7%"),
        ("實測血壓不低於90", "實測血壓至少有90"),
        ("血壓沒有低於90", "血壓至少有90"),
        # 「把手」是名詞還是「把」＋「手」
        ("這個把手壞了", "這个手扞仔壞了"),
        ("請把手伸出來", "請共手伸出來"),
        # 帶東西與帶人是不同的字
        ("請帶健保卡", "請紮健保卡"),
        ("我先帶你去看醫生", "我先𤆬你去看醫生"),
    ],
)
def test_real_converter_fixes_from_listening_tests(
    monkeypatch, tmp_path, text, expected
):
    pytest.importorskip("jieba")
    table = tmp_path / "stat.json"
    payload = {
        "cnt": {},
        # 出現在 naer 的詞會加進斷詞詞典，才會把「嬌小姐」切成「嬌小／姐」
        "naer": {"嬌小": {"細粒子": 9}},
        "tai": {},
        "ctx": {},
    }
    table.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("VOXCPM_ZH2TW_TABLE", str(table))
    assert taigi._apply(text).model_text == expected


@pytest.mark.skipif(shutil.which("git") is None, reason="需要 git")
@pytest.mark.parametrize(
    "path", ["data/zh2tw/stat.json", "gateway/zh2tw/stat.json", "zh2tw_v5/stat.json"]
)
def test_the_table_can_never_be_staged(path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path], cwd=root
    )
    if result.returncode == 128:
        pytest.skip("容器裡讀不到這個 worktree 的 git 資料")
    assert result.returncode == 0
