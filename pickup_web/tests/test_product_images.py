"""상품 사진 테스트: /api/products 응답의 image 필드 (static/img/products/{id}.png 가 있을 때만)

실행: cd pickup_web && python3 -m unittest tests.test_product_images -v
(운영 데이터와 분리된 임시 폴더 사용, 로봇 명령 없음, OpenAI 호출 없음)
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime · plan_log.jsonl 을 건드리지 않게)
TMP = tempfile.mkdtemp(prefix="pickup_img_test_")
os.environ["PICKUP_RUNTIME_DIR"] = TMP            # pickup 패키지를 import 하기 전에 정해야 함
os.environ.setdefault("PACKING_RESULTS_DIR", str(Path(TMP) / "no_packing_results"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup.api import shop  # noqa: E402
from pickup.config import PRODUCT_IMG_DIR  # noqa: E402
from pickup.service import PickupService  # noqa: E402


class FakeRobot:
    mode = "mock"
    def send_order(self, *a, **k): pass
    def send_choice(self, *a, **k): pass
    def request_scan(self): pass
    def send_pickup(self, *a, **k): pass


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class ProductImageApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        svc = PickupService(expire_min=30)
        svc.robot = FakeRobot()
        router = shop.build(svc)   # create_app 이 붙이는 것과 같은 손님 주문 라우터
        route = next(r for r in router.routes if getattr(r, "path", None) == "/api/products")
        cls.products = {p["id"]: p for p in route.endpoint()["products"]}

    def test_product_with_photo_has_image_url(self):
        """cola.png 가 있으므로 image = /static/img/products/cola.png?v=..."""
        self.assertTrue((PRODUCT_IMG_DIR / "cola.png").exists())
        img = self.products["cola"].get("image")
        self.assertIsNotNone(img)
        self.assertTrue(img.startswith("/static/img/products/cola.png?v="), img)
        self.assertEqual(self.products["cola"]["emoji"], "🥤")   # 이모티콘도 그대로 (사진 실패 시 대체용)

    def test_product_without_photo_has_no_image_key(self):
        """water.png 가 없으므로 image 키 자체가 없음 -> 화면은 이모티콘"""
        self.assertFalse((PRODUCT_IMG_DIR / "water.png").exists())
        self.assertNotIn("image", self.products["water"])
        self.assertEqual(self.products["water"]["emoji"], "💧")


if __name__ == "__main__":
    unittest.main()
