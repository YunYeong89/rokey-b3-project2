"""봉투 '담긴 모습' 사진 테스트 (pickup/photos.py, service.handle_photo, /api/pickup/photo/{token}.jpg)

실행: cd pickup_web && python3 -m pytest tests/test_bag_photo.py -v
(운영 데이터와 분리된 임시 폴더, 로봇 · ROS 없음, OpenAI 호출 없음 — 담는 순서는 무게 순서)

지키는 것: 사진이 없거나 깨져도 주문 완료 · QR 발급은 그대로 / 사진 주소는 추측 불가능한 token, secret 이 맞는
손님에게만 / 수령 · 만료 때 삭제 / --mock 은 샘플 사진
"""
import io
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 임시 RUNTIME, 무게 순서 계획(OpenAI 안 부름), 샘플 사진 끔)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException  # noqa: E402
from PIL import Image  # noqa: E402

from pickup import config, robot as robot_mod  # noqa: E402
from pickup.api import pickup as pickup_api  # noqa: E402
from pickup.api.schemas import VerifyReq  # noqa: E402
from pickup.config import BAG_PHOTO_DIR, QR_PREFIX, RUNTIME  # noqa: E402
from pickup.orders import Orders  # noqa: E402
from pickup.photos import BagPhotos, normalize, sample_bag_photo  # noqa: E402
from pickup.service import PickupService  # noqa: E402


class FakeRobot:
    mode = "mock"
    def send_order(self, *a, **k): pass
    def send_choice(self, *a, **k): pass
    def request_scan(self): pass
    def send_pickup(self, *a, **k): pass


def clean_runtime():
    """RUNTIME (pytest 로 같이 돌리면 먼저 import 한 테스트가 정한 임시 폴더)의 기록 · 사진 폴더를 비움"""
    isolate_env.check_runtime()
    shutil.rmtree(BAG_PHOTO_DIR, ignore_errors=True)
    for p in Path(RUNTIME).glob("*"):
        if p.is_file():
            p.unlink()


def tearDownModule():
    clean_runtime()          # bag_photos 폴더를 남기지 않음 (다른 테스트 setUp 은 RUNTIME 을 파일만 있다고 보고 unlink)


def jpeg(w=640, h=480, color=(200, 120, 40), exif=False):
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    kw = {}
    if exif:
        e = Image.Exif()
        e[0x010F] = "TestCam"          # Make
        e[0x9003] = "2026:12:04 10:00:00"
        kw["exif"] = e.tobytes()
    img.save(buf, format="JPEG", quality=95, **kw)
    return buf.getvalue()


class BagPhotoTest(unittest.TestCase):
    def setUp(self):
        clean_runtime()                              # 테스트마다 빈 기록 · 처음 재고로
        self.svc = self.new_service()

    def new_service(self):
        svc = PickupService(expire_min=30)
        svc.robot = FakeRobot()
        self.routes = {r.path: r.endpoint for r in pickup_api.build(svc).routes}
        return svc

    # ---------------------------------------------------------------- 도우미
    def new_order(self, items=None):
        with self.svc.store.lock:
            return self.svc.orders.new(items or {"cola": 1})

    def done(self, o, picked=None):
        picked = picked or dict(o["items"])
        self.svc.handle_status({"order_id": o["order_id"], "state": "done", "done": sum(picked.values()),
                                "total": sum(picked.values()), "picked": picked, "staff_items": {}})
        return self.svc.orders.get(o["order_id"])

    def my_view(self, o, secret=None):
        return self.routes["/api/pickup/order/{order_id}"](order_id=o["order_id"],
                                                           secret=o["client_secret"] if secret is None else secret)

    def photo(self, token):
        return self.routes["/api/pickup/photo/{token}.jpg"](token=token)

    def photo_from_view(self, o):
        url = self.my_view(o)["photo_url"]
        self.assertRegex(url, r"^/api/pickup/photo/[A-Za-z0-9_-]{22}\.jpg$")
        return url.rsplit("/", 1)[1][:-4]

    def files(self):
        return sorted(p.name for p in BAG_PHOTO_DIR.glob("*")) if BAG_PHOTO_DIR.exists() else []

    def claim(self, o):
        req = SimpleNamespace(client=SimpleNamespace(host="test"))
        return self.routes["/api/pickup/verify"](VerifyReq(token=QR_PREFIX + o["pickup_token"]), req)

    # ---------------------------------------------------------------- 사진 없어도 완료 · QR
    def test_done_without_photo_still_issues_qr(self):
        o = self.done(self.new_order())
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertTrue(o["pickup_token"] and o["pickup_code"])
        qr = self.routes["/api/pickup/qr/{order_id}.png"](order_id=o["order_id"], secret=o["client_secret"])
        self.assertEqual(qr.body[:8], b"\x89PNG\r\n\x1a\n")
        self.assertNotIn("photo_url", self.my_view(o))
        self.assertEqual(self.files(), [])

    def test_photo_save_failure_does_not_block_done(self):
        o = self.new_order()
        self.assertTrue(self.svc.handle_photo(o["order_id"], jpeg()))
        with mock.patch.object(self.svc.photos, "write", side_effect=OSError("disk full")):
            o = self.done(o)
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertTrue(o["pickup_token"])
        self.assertNotIn("photo_url", self.my_view(o))

    def test_bad_photo_is_ignored(self):
        o = self.new_order()
        self.assertFalse(self.svc.handle_photo(o["order_id"], b"not an image"))
        self.assertFalse(self.svc.handle_photo(o["order_id"], b""))
        self.assertFalse(self.svc.handle_photo(o["order_id"], b"\xff" * (config.PHOTO_MAX_BYTES + 1)))
        gif = io.BytesIO()
        Image.new("RGB", (64, 64)).save(gif, format="GIF")
        self.assertFalse(self.svc.handle_photo(o["order_id"], gif.getvalue()))
        o = self.done(o)
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertNotIn("photo_url", self.my_view(o))

    # ---------------------------------------------------------------- 도착 순서
    def test_photo_before_done_is_attached_at_done(self):
        o = self.new_order()
        self.assertTrue(self.svc.handle_photo(o["order_id"], jpeg()))
        self.assertEqual(self.files(), [])                       # done 전에는 파일로 쓰지 않음
        self.assertNotIn("photo_url", self.my_view(o))
        o = self.done(o)
        token = self.photo_from_view(o)
        self.assertEqual(self.files(), [f"{token}.jpg"])
        self.assertEqual(len(token), 22)                         # 주문 번호가 아닌 128비트 무작위 token
        self.assertNotEqual(token, str(o["order_id"]))
        res = self.photo(token)
        self.assertEqual(res.media_type, "image/jpeg")
        self.assertEqual(res.body[:3], b"\xff\xd8\xff")
        self.assertIn("no-store", res.headers["cache-control"])

    def test_photo_after_done_is_attached_now(self):
        o = self.done(self.new_order())
        self.assertNotIn("photo_url", self.my_view(o))
        self.assertTrue(self.svc.handle_photo(o["order_id"], jpeg()))
        token = self.photo_from_view(o)
        self.assertEqual(self.photo(token).body[:3], b"\xff\xd8\xff")

    def test_second_photo_replaces_first(self):
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg(color=(255, 0, 0)))
        token = self.photo_from_view(o)
        self.svc.handle_photo(o["order_id"], jpeg(color=(0, 0, 255)))
        self.assertEqual(self.photo_from_view(o), token)
        self.assertEqual(self.files(), [f"{token}.jpg"])
        r, g, b = Image.open(io.BytesIO(self.photo(token).body)).getpixel((10, 10))
        self.assertGreater(b, r)

    def test_cancel_or_error_drops_waiting_photo(self):
        for state in ("cancelled", "error"):
            o = self.new_order()
            self.svc.handle_photo(o["order_id"], jpeg())
            self.svc.handle_status({"order_id": o["order_id"], "state": state, "message": "test"})
            self.assertNotIn(o["order_id"], self.svc.photos.pending)
            self.assertFalse(self.svc.handle_photo(o["order_id"], jpeg()))   # 끝난 주문에는 안 붙음
        self.assertEqual(self.files(), [])

    def test_waiting_photo_expires(self):
        photos = BagPhotos(Path(tempfile.mkdtemp(prefix="pickup_photo_test_")), pending_sec=300)
        photos.hold(7, b"jpg", now=1000)
        self.assertIsNone(photos.take(7, now=1000 + 301))
        photos.hold(7, b"jpg", now=1000)
        self.assertEqual(photos.take(7, now=1000 + 10), b"jpg")

    # ---------------------------------------------------------------- 보호
    def test_photo_url_needs_client_secret(self):
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg())
        with self.assertRaises(HTTPException) as cm:
            self.my_view(o, secret="wrong")
        self.assertEqual(cm.exception.status_code, 403)
        with self.svc.store.lock:
            pub = Orders.view(self.svc.orders.get(o["order_id"]), time.time())   # 키오스크 · 직원 화면용
        self.assertNotIn("photo_token", pub)
        self.assertNotIn("photo_url", pub)

    def test_unknown_or_malformed_token_is_404(self):
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg())
        for token in ("A" * 22, "../../orders", "..%2Forders", str(o["order_id"]), "", "a" * 200):
            with self.assertRaises(HTTPException) as cm:
                self.photo(token)
            self.assertEqual(cm.exception.status_code, 404, token)

    # ---------------------------------------------------------------- 삭제
    def test_claim_deletes_photo(self):
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg())
        token = self.photo_from_view(o)
        self.assertTrue(self.claim(o)["ok"])
        self.assertEqual(self.files(), [])
        self.assertIsNone(self.svc.orders.get(o["order_id"])["photo_token"])
        self.assertNotIn(token, self.svc.orders.by_photo)
        with self.assertRaises(HTTPException):
            self.photo(token)
        self.assertNotIn("photo_url", self.my_view(o))
        self.assertFalse(self.svc.handle_photo(o["order_id"], jpeg()))   # 수령 뒤 늦게 온 사진은 버림
        self.assertEqual(self.files(), [])

    def test_expire_deletes_photo(self):
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg())
        token = self.photo_from_view(o)
        with self.svc.store.lock:
            self.svc.orders.sweep(o["expires_at"] + 1)
        self.assertEqual(self.svc.orders.get(o["order_id"])["status"], "expired")
        self.assertEqual(self.files(), [])
        with self.assertRaises(HTTPException):
            self.photo(token)

    def test_photo_endpoint_sweeps_expired_order(self):
        """만료 시각이 지났으면 사진 요청 때 바로 만료 처리 · 삭제 (다른 화면이 sweep 하기 전이라도)"""
        o = self.done(self.new_order())
        self.svc.handle_photo(o["order_id"], jpeg())
        token = self.photo_from_view(o)
        with mock.patch("pickup.api.pickup.time.time", return_value=o["expires_at"] + 1):
            with self.assertRaises(HTTPException):
                self.photo(token)
        self.assertEqual(self.files(), [])

    def test_restart_purges_orphans_and_keeps_waiting_photo(self):
        keep = self.done(self.new_order())
        self.svc.handle_photo(keep["order_id"], jpeg())
        kept = self.photo_from_view(keep)
        gone = self.done(self.new_order())
        self.svc.handle_photo(gone["order_id"], jpeg())
        with self.svc.store.lock:                        # 사진 삭제 전에 꺼진 경우를 흉내: 상태만 바뀌고 파일 · token 남음
            self.svc.orders.get(gone["order_id"])["status"] = "picked_up"
            self.svc.orders.save()
        (BAG_PHOTO_DIR / "orphanorphanorphan0000.jpg").write_bytes(b"x")
        (BAG_PHOTO_DIR / "half.tmp").write_bytes(b"x")
        self.svc = self.new_service()                    # 서버 다시 켜기
        self.assertEqual(self.files(), [f"{kept}.jpg"])
        self.assertIsNone(self.svc.orders.get(gone["order_id"])["photo_token"])
        self.assertEqual(self.photo(kept).body[:3], b"\xff\xd8\xff")

    # ---------------------------------------------------------------- 크기 · 메타데이터
    def test_normalize_resizes_and_strips_exif(self):
        raw = jpeg(3000, 2000, exif=True)
        self.assertIn(b"TestCam", raw)
        out = normalize(raw)
        img = Image.open(io.BytesIO(out))
        self.assertEqual(img.format, "JPEG")
        self.assertEqual(max(img.size), config.PHOTO_MAX_SIDE)
        self.assertEqual(img.size, (1280, 853))
        self.assertNotIn(b"TestCam", out)
        self.assertFalse(img.getexif())
        self.assertLessEqual(len(out), config.PHOTO_TARGET_BYTES)

    def test_normalize_rejects_huge_dimensions(self):
        buf = io.BytesIO()
        Image.new("L", (5000, 5000)).save(buf, format="PNG")   # 작은 파일이지만 픽셀이 너무 많음
        self.assertLess(len(buf.getvalue()), config.PHOTO_MAX_BYTES)
        with self.assertRaises(ValueError):
            normalize(buf.getvalue())

    # ---------------------------------------------------------------- --mock 샘플 사진
    def run_mock(self, o):
        bot = robot_mod.MockRobot(self.svc)
        self.svc.robot = bot
        bot.choice_evt.wait = lambda timeout=None: True   # 재고 부족이면 기다리지 않고 바로 취소 (120초 멈춤 대신 실패)
        with mock.patch.object(robot_mod.time, "sleep", lambda s: None):
            bot._run(o["order_id"], dict(o["items"]))
        return self.svc.orders.get(o["order_id"])

    def test_mock_robot_sends_sample_photo(self):
        with mock.patch.dict(os.environ, {"PICKUP_MOCK_PHOTO": "1"}):   # 실제 --mock 기본값 (테스트 기본은 끔)
            o = self.run_mock(self.new_order({"cola": 2, "cup_ramen": 1}))
        self.assertEqual(o["status"], "ready_for_pickup")
        token = self.photo_from_view(o)
        img = Image.open(io.BytesIO(self.photo(token).body))
        self.assertLessEqual(max(img.size), config.PHOTO_MAX_SIDE)

    def test_mock_robot_without_photo(self):
        with mock.patch.dict(os.environ, {"PICKUP_MOCK_PHOTO": "0"}):
            o = self.run_mock(self.new_order({"cola": 1}))
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertTrue(o["pickup_token"])
        self.assertNotIn("photo_url", self.my_view(o))
        self.assertEqual(self.files(), [])

    def test_sample_photo_without_product_images(self):
        raw = sample_bag_photo({"water": 1, "not_a_product": 2}, {"water": "생수"})
        self.assertEqual(raw[:3], b"\xff\xd8\xff")
        self.assertEqual(Image.open(io.BytesIO(normalize(raw))).format, "JPEG")


if __name__ == "__main__":
    unittest.main()
