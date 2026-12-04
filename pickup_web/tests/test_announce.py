"""키오스크 안내 음성 테스트 (pickup/announce.py, pickup/api/announce.py)

실행: cd pickup_web && python3 -m pytest tests/test_announce.py -v
(임시 폴더, edge-tts 는 가짜 — 실제 음성 서버 · OpenAI · 로봇 호출 없음)

지키는 것: 세진 문구를 ast 로만 읽음(있음 · 없음 · 깨짐) / 캐시 이름은 문구 · 목소리 해시, 문구가 바뀌면 새로 /
edge-tts 가 없거나 인터넷이 안 돼도 서버는 그대로 / mp3 없으면 404 / 이벤트 · 오래된 이벤트 버림 /
PICKUP_ANNOUNCE=0 이면 전부 끔 / 시험 API 는 관리자만 /
칸 번호가 들어가는 세진 문구(pickup{basket} · warn_wrong{basket})는 쓰지 않음 (세진 파일에 있어도 칸별 mp3 를 안 만듦)
"""
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 임시 RUNTIME)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from pickup import announce as A  # noqa: E402
from pickup import config  # noqa: E402
from pickup.api import announce as announce_api  # noqa: E402

SEJIN = textwrap.dedent('''
    import os
    from dotenv import load_dotenv          # import 하면 실패해야 함 (ast 로만 읽는지 확인)
    load_dotenv()
    TTS_VOICE = "ko-KR-InJoonNeural"
    TTS_RATE = "+10%"
    TTS_PITCH = "+0Hz"
    VOICE_MESSAGES = {
        "listening":  "네, 말씀하세요.",
        "show_qr":    "QR 보여 주세요.",
        "qr_invalid": "확인 안 되는 QR.",
        "pickup":     "{basket}번 장바구니 가져가세요.",
        "warn_no_qr": "QR 먼저!",
        "warn_wrong": "{basket}번 것을 가져가세요!",
        "goodbye":    "안녕히 가세요.",
    }
    WARNING_MESSAGES = ("warn_no_qr", "warn_wrong")
''')


class FakeTTS:
    """edge_synth 대신: 파일에 문구를 써 둠"""
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def __call__(self, text, path, voice):
        self.calls.append((text, voice["voice"]))
        if self.fail:
            raise self.fail
        Path(path).write_bytes(("MP3 " + text).encode())


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="announce_"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.src = self.dir / "config.py"
        self.src.write_text(SEJIN, encoding="utf-8")
        self.cache = self.dir / "cache"
        self.logs = []

    def hub(self, **kw):
        kw.setdefault("source", self.src)
        kw.setdefault("cache_dir", self.cache)
        kw.setdefault("enabled", True)
        kw.setdefault("synth", FakeTTS())
        kw.setdefault("log", self.logs.append)
        return A.Announcer(**kw)


class MessagesTest(Base):
    def test_reads_sejin_by_ast_without_import(self):
        info = A.load_messages(self.src)          # dotenv 가 없어도 (import 하지 않으니) 읽힘
        self.assertEqual(info["source"], "sejin")
        self.assertEqual(info["messages"]["show_qr"], "QR 보여 주세요.")
        self.assertNotIn("listening", info["messages"])                  # 호출어 응답은 키오스크에서 안 씀
        self.assertNotIn("pickup", info["messages"])                     # 칸 번호 문구는 안 씀
        self.assertNotIn("warn_wrong", info["messages"])
        self.assertFalse(any("{basket}" in t for t in info["messages"].values()))
        self.assertEqual(info["warnings"], {"warn_no_qr"})
        self.assertEqual(info["voice"], {"voice": "ko-KR-InJoonNeural", "rate": "+10%", "pitch": "+0Hz"})
        for k in config.ANNOUNCE_WEB_MESSAGES:                           # 웹 전용 (칸 없는 수령 안내)
            self.assertIn(k, info["messages"])

    def test_missing_file_uses_defaults(self):
        info = A.load_messages(self.dir / "없음.py")
        self.assertEqual(info["source"], "default")
        self.assertIn("파일 없음", info["problem"])
        self.assertEqual(info["messages"]["show_qr"], config.ANNOUNCE_DEFAULT_MESSAGES["show_qr"])
        self.assertEqual(set(info["messages"]), set(config.ANNOUNCE_KEYS) | set(config.ANNOUNCE_WEB_MESSAGES))
        self.assertEqual(info["voice"], config.ANNOUNCE_DEFAULT_VOICE)

    def test_broken_file_uses_defaults(self):
        self.src.write_text("VOICE_MESSAGES = {\n  'show_qr': '어서'\n", encoding="utf-8")   # 괄호 안 닫힘
        info = A.load_messages(self.src)
        self.assertEqual(info["source"], "default")
        self.assertIn("SyntaxError", info["problem"])

    def test_non_literal_or_partial(self):
        self.src.write_text('X = "a"\nVOICE_MESSAGES = make()\n', encoding="utf-8")       # 상수가 아님 → 실행 안 함
        self.assertEqual(A.load_messages(self.src)["source"], "default")
        self.src.write_text('VOICE_MESSAGES = {"show_qr": "어서 와요", "goodbye": 3}\n', encoding="utf-8")
        info = A.load_messages(self.src)
        self.assertEqual(info["source"], "sejin+default")
        self.assertEqual(info["messages"]["show_qr"], "어서 와요")
        self.assertEqual(info["messages"]["goodbye"], config.ANNOUNCE_DEFAULT_MESSAGES["goodbye"])   # 문자열 아님
        self.assertEqual(info["warnings"], set(config.ANNOUNCE_DEFAULT_WARNINGS))

    def test_web_only_messages(self):
        """웹 전용 문구: 수령 (칸 번호 없이) · 섞인 주문 · 실패 이유별 — 세진 파일과 상관없이 늘 있음, 경고 아님"""
        for info in (A.load_messages(self.src), A.load_messages(self.dir / "없음.py")):
            for k in ("pickup_any", "pickup_staff", "pickup_mixed", "qr_already_picked", "qr_expired",
                      "qr_not_ready", "qr_too_many", "qr_network"):
                self.assertIn(k, info["messages"])
                self.assertNotIn("{basket}", info["messages"][k])
                self.assertNotIn(k, info["warnings"])

    def test_real_sejin_file_if_present(self):
        if not config.ANNOUNCE_SOURCE.is_file():
            self.skipTest("세진 config 없음")
        info = A.load_messages()
        self.assertIn(info["source"], ("sejin", "sejin+default"))
        self.assertEqual(set(info["messages"]), set(config.ANNOUNCE_KEYS) | set(config.ANNOUNCE_WEB_MESSAGES))
        self.assertFalse(any("{basket}" in t for t in info["messages"].values()))


class CacheTest(Base):
    def test_build_one_file_per_key_no_basket_files(self):
        tts = FakeTTS()
        h = self.hub(synth=tts)
        r = h.build()
        keys = set(config.ANNOUNCE_KEYS) | set(config.ANNOUNCE_WEB_MESSAGES)
        self.assertEqual((r["made"], r["kept"], r["failed"], r["error"]), (len(keys), 0, 0, None))
        self.assertEqual({k for k, b, _ in h.variants()}, keys)
        self.assertTrue(all(b is None for _, b, _ in h.variants()))       # 칸 1 · 2 mp3 없음
        self.assertIn(("goodbye", None, "안녕히 가세요."), h.variants())
        names = sorted(p.name for p in self.cache.glob("*.mp3"))
        self.assertEqual(len(names), len(keys))
        self.assertFalse([x for x in names if x.startswith(("pickup-", "pickup_1", "pickup_2", "warn_wrong"))])
        self.assertTrue(all(c[1] == "ko-KR-InJoonNeural" for c in tts.calls))   # 세진 목소리
        self.assertFalse(any("장바구니 가져가세요" in c[0] or "{basket}" in c[0] for c in tts.calls))
        self.assertFalse(list(self.cache.glob("*.part")))
        self.assertEqual(h.audio_path("goodbye").read_bytes(), "MP3 안녕히 가세요.".encode())
        self.assertEqual(h.audio_path("goodbye", 7), h.audio_path("goodbye"))   # 칸 번호를 줘도 무시
        self.assertIsNone(h.audio_path("pickup", 1))
        self.assertIsNone(h.audio_path("warn_wrong", 2))

    def test_basket_support_still_works_if_key_added_back(self):
        """칸 번호 문구 처리 코드는 남아 있음 (키 목록에 다시 넣으면 칸 1 · 2 따로)"""
        with mock.patch.object(config, "ANNOUNCE_KEYS", config.ANNOUNCE_KEYS + ("pickup",)):
            h = self.hub()
            h.build()
            self.assertIn(("pickup", 2, "2번 장바구니 가져가세요."), h.variants())
            self.assertEqual(h.audio_path("pickup", 2).read_bytes(), "MP3 2번 장바구니 가져가세요.".encode())
            self.assertEqual(h.announce("pickup", basket=1)["text"], "1번 장바구니 가져가세요.")
            self.assertIsNone(h.announce("pickup"))                     # 칸 번호 필요

    def test_second_build_keeps_files(self):
        h = self.hub()
        h.build()
        tts = FakeTTS()
        h2 = self.hub(synth=tts)
        r = h2.build()
        self.assertEqual(r["made"], 0)
        self.assertEqual(r["kept"], len(h2.variants()))
        self.assertEqual(tts.calls, [])

    def test_changed_text_or_voice_makes_new_file(self):
        h = self.hub()
        h.build()
        old = h.audio_path("show_qr").name
        self.src.write_text(SEJIN.replace("QR 보여 주세요.", "QR 코드를 보여 주세요."), encoding="utf-8")
        tts = FakeTTS()
        h2 = self.hub(synth=tts)
        r = h2.build()
        self.assertEqual(r["made"], 1)
        self.assertEqual(r["removed"], 1)                  # 안 쓰는 예전 파일은 지움
        self.assertNotEqual(h2.audio_path("show_qr").name, old)
        self.assertEqual(tts.calls, [("QR 코드를 보여 주세요.", "ko-KR-InJoonNeural")])
        a = A.audio_name("k", None, "같은 문구", {"voice": "v1", "rate": "+0%", "pitch": "+0Hz"})
        b = A.audio_name("k", None, "같은 문구", {"voice": "v2", "rate": "+0%", "pitch": "+0Hz"})
        self.assertNotEqual(a, b)

    def test_force_rebuilds(self):
        h = self.hub()
        h.build()
        tts = FakeTTS()
        self.assertEqual(self.hub(synth=tts).build(force=True)["made"], len(h.variants()))

    def test_no_edge_tts_server_still_fine(self):
        h = self.hub(synth=FakeTTS(fail=ImportError("No module named 'edge_tts'")))
        r = h.build()
        self.assertIn("edge-tts 없음", r["error"])
        self.assertEqual(r["made"], 0)
        self.assertIsNone(h.audio_path("goodbye"))
        self.assertFalse(h.public_messages()["messages"]["goodbye"]["audio"])
        th = h.start_build()                               # 서버 시작 때: 예외 없이 끝남
        th.join(5)
        self.assertFalse(th.is_alive())

    def test_offline_stops_after_two_failures(self):
        tts = FakeTTS(fail=OSError("Cannot connect to host"))
        r = self.hub(synth=tts).build()
        self.assertIn("연달아 실패", r["error"])
        self.assertEqual(len(tts.calls), 2)                # 2번 실패하면 멈춤 (서버 시작을 오래 붙잡지 않게)
        self.assertEqual(list(self.cache.glob("*.part")), [])               # 만들다 만 파일을 남기지 않음

    def test_real_edge_synth_never_called_here(self):
        self.assertIsNot(self.hub().synth, A.edge_synth)


class EventTest(Base):
    def test_announce_event_and_text(self):
        h = self.hub()
        ev = h.announce("warn_no_qr")
        self.assertEqual((ev["id"], ev["key"], ev["params"], ev["warning"]), (1, "warn_no_qr", {}, True))
        self.assertEqual(ev["text"], "QR 먼저!")
        self.assertFalse(h.announce("goodbye")["warning"])
        self.assertEqual([e["key"] for e in h.pending(0)], ["warn_no_qr", "goodbye"])
        self.assertEqual([e["key"] for e in h.pending(1)], ["goodbye"])

    def test_bad_announce(self):
        h = self.hub()
        self.assertIsNone(h.announce("nope"))
        self.assertIsNone(h.announce("pickup", basket=1))  # 칸 번호 문구는 안 씀
        self.assertIsNone(h.announce("warn_wrong", basket=2))
        self.assertEqual(h.pending(0), [])

    def test_old_events_not_resent(self):
        clock = Clock()
        h = self.hub(clock=clock, ttl=10)
        h.announce("show_qr")
        clock.t += 6
        h.announce("goodbye")
        clock.t += 5                                       # show_qr 11초 · goodbye 5초 전
        self.assertEqual([e["key"] for e in h.pending(0)], ["goodbye"])
        clock.t += 6
        self.assertEqual(h.pending(0), [])

    def test_module_function_uses_hub(self):
        old = A.HUB
        try:
            A.HUB = self.hub()
            self.assertEqual(A.announce("goodbye")["key"], "goodbye")
            self.assertEqual(len(A.HUB.pending(0)), 1)
        finally:
            A.HUB = old

    def test_disabled_does_nothing(self):
        tts = FakeTTS()
        h = self.hub(enabled=False, synth=tts)
        self.assertIsNone(h.announce("goodbye"))
        self.assertEqual(h.pending(0), [])
        self.assertIn("꺼짐", h.build()["error"])
        self.assertIsNone(h.start_build())
        self.assertEqual(tts.calls, [])
        self.assertFalse(self.cache.exists())

    def test_env_switch(self):
        import importlib
        import os
        old = os.environ.get("PICKUP_ANNOUNCE")
        try:
            os.environ["PICKUP_ANNOUNCE"] = "0"
            self.assertFalse(importlib.reload(config).ANNOUNCE_ENABLED)
            os.environ["PICKUP_ANNOUNCE"] = "1"
            self.assertTrue(importlib.reload(config).ANNOUNCE_ENABLED)
        finally:
            if old is None:
                os.environ.pop("PICKUP_ANNOUNCE", None)
            else:
                os.environ["PICKUP_ANNOUNCE"] = old
            importlib.reload(config)


class FakeAccounts:
    def user(self, token):
        return {"admin-token": {"username": "admin", "role": "admin"},
                "user-token": {"username": "user1", "role": "customer"}}.get(token)


class ApiTest(Base):
    def client(self, hub):
        app = FastAPI()
        app.state.svc = SimpleNamespace(accounts=FakeAccounts())
        app.include_router(announce_api.build(app.state.svc, hub=hub))
        return TestClient(app)

    def test_audio_and_404(self):
        h = self.hub()
        h.build()
        c = self.client(h)
        r = c.get("/api/announce/audio/warn_no_qr.mp3")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "audio/mpeg")
        self.assertEqual(r.content, "MP3 QR 먼저!".encode())
        self.assertEqual(c.get("/api/announce/audio/pickup_any.mp3?basket=1").status_code, 200)   # 칸 번호는 무시
        for url in ("/api/announce/audio/pickup.mp3",              # 칸 번호 문구는 안 씀
                    "/api/announce/audio/pickup.mp3?basket=1",
                    "/api/announce/audio/warn_wrong.mp3?basket=2",
                    "/api/announce/audio/nope.mp3",
                    "/api/announce/audio/..%2Fx.mp3"):
            self.assertEqual(c.get(url).status_code, 404, url)

    def test_audio_404_before_build(self):
        self.assertEqual(self.client(self.hub()).get("/api/announce/audio/goodbye.mp3").status_code, 404)

    def test_messages(self):
        h = self.hub()
        h.build()
        d = self.client(h).get("/api/announce/messages").json()
        self.assertTrue(d["enabled"])
        self.assertEqual(d["source"], "sejin")
        self.assertNotIn("pickup", d["messages"])
        self.assertNotIn("warn_wrong", d["messages"])
        self.assertEqual(d["messages"]["warn_no_qr"], {"text": "QR 먼저!", "warning": True, "basket": False, "audio": True})
        self.assertFalse(d["messages"]["pickup_any"]["warning"])
        self.assertTrue(d["messages"]["goodbye"]["audio"])

    def test_test_api_needs_admin(self):
        h = self.hub()
        c = self.client(h)
        body = {"key": "warn_no_qr"}
        self.assertEqual(c.post("/api/announce/test", json=body).status_code, 401)
        self.assertEqual(c.post("/api/announce/test", json=body,
                                headers={"Authorization": "Bearer user-token"}).status_code, 403)
        self.assertEqual(h.pending(0), [])
        r = c.post("/api/announce/test", json=body, headers={"Authorization": "Bearer admin-token"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["event"]["key"], "warn_no_qr")
        self.assertEqual([e["key"] for e in h.pending(0)], ["warn_no_qr"])
        adm = {"Authorization": "Bearer admin-token"}
        self.assertEqual(c.post("/api/announce/test", json={"key": "nope"}, headers=adm).status_code, 400)
        self.assertEqual(c.post("/api/announce/test", json={"key": "pickup", "basket": 1}, headers=adm).status_code, 400)
        self.assertEqual(c.post("/api/announce/test", json={"key": "warn_wrong", "basket": 2}, headers=adm).status_code, 400)

    def test_disabled_api(self):
        h = self.hub(enabled=False)
        c = self.client(h)
        self.assertFalse(c.get("/api/announce/messages").json()["enabled"])
        self.assertEqual(c.get("/api/announce/audio/goodbye.mp3").status_code, 404)
        self.assertEqual(c.get("/api/announce/stream").status_code, 204)   # EventSource 가 다시 연결하지 않음
        r = c.post("/api/announce/test", json={"key": "goodbye"}, headers={"Authorization": "Bearer admin-token"})
        self.assertEqual(r.status_code, 409)

    def test_registered_in_app(self):
        from pickup.api import create_app
        from pickup.service import PickupService
        paths = set(create_app(PickupService()).openapi()["paths"])
        for p in ("/api/announce/messages", "/api/announce/audio/{key}.mp3", "/api/announce/stream", "/api/announce/test"):
            self.assertIn(p, paths)


if __name__ == "__main__":
    unittest.main()
