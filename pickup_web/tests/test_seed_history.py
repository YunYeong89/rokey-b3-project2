"""대시보드 더미 기록 (pickup/analytics/seed_history.py) 테스트 — 임시 폴더에서만 (실제 data/runtime 은 안 건드림)

실행: cd pickup_web && python3 -m unittest tests.test_seed_history -v
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime · plan_log.jsonl 을 건드리지 않게)
TMP = tempfile.mkdtemp(prefix="pickup_seed_test_")
os.environ["PICKUP_RUNTIME_DIR"] = str(Path(TMP) / "default")   # pickup 패키지를 import 하기 전에 정해야 함
os.environ.setdefault("PACKING_RESULTS_DIR", str(Path(TMP) / "no_packing_results"))
WEB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEB))

from pickup.analytics import seed_history  # noqa: E402
from pickup.analytics.common import Filters, day_start, kst_date  # noqa: E402
from pickup.analytics.db import AnalyticsDB  # noqa: E402
from pickup.analytics.service import Analytics  # noqa: E402
from pickup.history import CustomerHistory  # noqa: E402

# --demo 결과 지문 (시각 고정, PYTHONHASHSEED=0). 이 기능을 넣기 전 main 코드로 만든 값
# products.json 이나 demo.py 의 시뮬레이션 값을 일부러 바꾸면 이 값도 다시 만들어야 함 (아래 DEMO_FP 를 실행해 출력값으로)
DEMO_FP_EXPECTED = "aa9ab45f597e94072e5d1c48106643015b3f8311f3b5094daa453e26b1e5c631"   # 펩시 상품 추가 후 다시 만든 값
DEMO_FP = r'''
import hashlib, os, sqlite3, sys, tempfile
from pathlib import Path
from unittest import mock
tmp = Path(tempfile.mkdtemp(prefix="fp_"))
os.environ["PICKUP_RUNTIME_DIR"] = str(tmp / "unused")
sys.path.insert(0, os.getcwd())
from pickup.analytics.demo import seed_if_empty
TABLES = [("orders", "*"), ("order_items", "*"), ("purchases", "*"),
          ("rec_events", "ts, customer_id, rec_id, slot, algo, product_id, rank, event, order_id, source"),
          ("robot_logs", "*"), ("stockout_events", "*"),
          ("inventory_history", "date, product_id, stock, warehouse, updated_at")]
with mock.patch("time.time", return_value=1796000000.0):
    seed_if_empty(tmp / "demo")
con = sqlite3.connect(tmp / "demo" / "customer_history.db")
h = hashlib.sha256()
for t, cols in TABLES:
    rows = sorted(repr(r) for r in con.execute(f"SELECT {cols} FROM {t}"))
    h.update(t.encode())
    for r in rows:
        h.update(r.encode())
h.update((tmp / "demo" / "inventory.json").read_bytes())
con.close()
import shutil; shutil.rmtree(tmp, ignore_errors=True)
print(h.hexdigest())
'''


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class SeedHistoryTest(unittest.TestCase):
    def setUp(self):
        self.rt = Path(tempfile.mkdtemp(dir=TMP))
        self.db_path = self.rt / "customer_history.db"

    def q(self, sql, args=()):
        con = sqlite3.connect(self.db_path)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def add_mock_test_records(self):
        """--mock 서버로 받은 테스트 주문 (표시 없음) + history.py seed 샘플 이력 흉내"""
        db = AnalyticsDB(self.db_path)
        hist = CustomerHistory(self.db_path)
        db.order_created({"uid": "a1b2c3d4e5f6", "order_id": 1, "items": {"cola": 1}}, {"cola": 2000}, "mock")
        db.log_robot("order", order_uid="a1b2c3d4e5f6", order_id=1, state="done", success=1, source="mock")
        hist.log_events([{"rec_id": "r-live", "slot": "home", "algo": "popular", "product_id": "cola",
                          "event": "impression", "source": "mock"}])
        hist.record_order("user3", -1, "seed-user3-0", {"cola": 2})
        db.db.close()
        hist.db.close()

    # ---------------------------------------------------------------- 넣기 (더미 1회 ≈ 3초라 확인을 묶음)
    def test_seed_marks_mock_skips_today_keeps_files_and_refuses_twice(self):
        inv = self.rt / "inventory.json"
        inv.write_text(json.dumps([{"id": "cola", "stock": 7, "warehouse": 1}]), encoding="utf-8")
        before = inv.read_bytes()
        made, n = seed_history.seed(self.rt)
        self.assertTrue(made)
        self.assertGreater(n["orders"], 300)
        today0 = day_start(kst_date(time.time()))
        # 모든 주문: source=mock, seed-mock- 표시, 음수 번호, 오늘 전
        self.assertEqual(self.q("SELECT COUNT(*) FROM orders WHERE source!='mock' OR order_uid NOT LIKE 'seed-mock-%'"
                                " OR order_id >= 0 OR created_at >= ?", (today0,))[0][0], 0)
        self.assertEqual(self.q("SELECT COUNT(*) FROM orders WHERE pickup_status='ready_for_pickup'")[0][0], 0)
        for table in ("rec_events", "robot_logs", "stockout_events"):
            self.assertEqual(self.q(f"SELECT COUNT(*) FROM {table} WHERE source!='mock' OR ts >= ?", (today0,))[0][0],
                             0, table)
        self.assertEqual(self.q("SELECT COUNT(*) FROM rec_events WHERE rec_id NOT LIKE 'seed-mock-%'")[0][0], 0)
        # 날짜: 어제까지 30일
        dates = [r[0] for r in self.q("SELECT DISTINCT date FROM inventory_history ORDER BY date")]
        self.assertEqual(len(dates), 30)
        self.assertEqual(dates[-1], kst_date(today0 - 1))
        # 더미 회원 이름 · 음수 주문 번호
        custs = {r[0] for r in self.q("SELECT DISTINCT customer_id FROM purchases")}
        self.assertTrue(custs and all(c.startswith("seed_cust") for c in custs), custs)
        self.assertEqual(self.q("SELECT COUNT(*) FROM purchases WHERE order_id >= 0")[0][0], 0)
        # inventory.json 그대로, orders.json · users.json 안 만듦
        self.assertEqual(inv.read_bytes(), before)
        self.assertFalse((self.rt / "orders.json").exists())
        self.assertFalse((self.rt / "users.json").exists())
        # 두 번째는 넣지 않음
        n1 = self.q("SELECT COUNT(*) FROM orders")[0][0]
        made, have = seed_history.seed(self.rt)
        self.assertFalse(made)
        self.assertEqual(have["orders"], n1)
        self.assertEqual(self.q("SELECT COUNT(*) FROM orders")[0][0], n1)

    # ---------------------------------------------------------------- 실제 기록과 섞일 때 · 지우기
    def test_mixed_with_real_records_then_clear_only_seed(self):
        self.add_mock_test_records()               # --mock 테스트 기록(표시 없음)이 있어도 넣을 수 있어야 함
        yday = kst_date(day_start(kst_date(time.time())) - 1)
        db = AnalyticsDB(self.db_path)
        db._write("INSERT INTO inventory_history (date, product_id, stock, warehouse, updated_at) VALUES (?,?,?,?,?)",
                  (yday, "cola", 99, 88, 1.0))     # 서버가 기록한 실제 재고 칸
        db.db.close()
        self.assertTrue(seed_history.seed(self.rt)[0])
        # 실제 재고 칸은 덮어쓰지 않고, 빈 칸만 mock 으로 채움
        self.assertEqual(self.q("SELECT stock, warehouse, source FROM inventory_history WHERE date=? AND product_id='cola'",
                                (yday,)), [(99, 88, None)])
        self.assertGreater(self.q("SELECT COUNT(*) FROM inventory_history WHERE date=? AND source='mock'", (yday,))[0][0], 0)

        removed = seed_history.clear(self.rt)
        self.assertGreater(removed["orders"], 0)
        db = AnalyticsDB(self.db_path)
        self.assertEqual(set(seed_history.count(db).values()), {0})
        db.db.close()
        # --mock 테스트 기록, history.py 샘플 이력, 실제 재고 칸은 남음
        self.assertEqual(self.q("SELECT order_uid FROM orders"), [("a1b2c3d4e5f6",)])
        self.assertEqual(self.q("SELECT COUNT(*) FROM order_items")[0][0], 1)
        self.assertEqual(self.q("SELECT COUNT(*) FROM robot_logs")[0][0], 1)
        self.assertEqual(self.q("SELECT rec_id FROM rec_events"), [("r-live",)])
        self.assertEqual(self.q("SELECT order_uid FROM purchases"), [("seed-user3-0",)])
        self.assertEqual(self.q("SELECT COUNT(*) FROM stockout_events")[0][0], 0)
        self.assertEqual(self.q("SELECT product_id, stock FROM inventory_history"), [("cola", 99)])
        # 지운 뒤 다시 넣을 수 있음
        self.assertTrue(seed_history.seed(self.rt)[0])

    def test_cli_seed_then_refuse_then_clear(self):
        env = {**os.environ, "PICKUP_RUNTIME_DIR": str(self.rt)}
        run = lambda *a: subprocess.run([sys.executable, "-m", "pickup.analytics.seed_history", *a], cwd=WEB, env=env,
                                        capture_output=True, text=True)
        r = run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("넣었어요", r.stdout)
        r = run()
        self.assertEqual(r.returncode, 1)
        self.assertIn("이미 더미 기록이 있어서", r.stdout)
        r = run("--clear")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("지웠어요", r.stdout)

    # ---------------------------------------------------------------- 대시보드 띠
    def test_dashboard_mock_banner_flag(self):
        a = Analytics(self.db_path, store=None)
        F = lambda **kw: Filters.parse(**{"range": "all", **kw})
        self.assertFalse(a.has_mock(F(), "sales"))
        self.add_mock_test_records()   # --mock 테스트 주문만 있어도 띠
        self.assertTrue(a.has_mock(F(), "sales"))
        self.assertTrue(a.has_mock(F(), "robot"))
        self.assertTrue(a.has_mock(F(), "recommendations"))
        self.assertTrue(a.has_mock(F(source="mock"), "overview"))
        self.assertFalse(a.has_mock(F(source="robot"), "sales"))   # 실제 로봇만 보면 띠 없음
        self.assertFalse(a.has_mock(F(), "experiments"))
        a.db.db.close()

    # ---------------------------------------------------------------- 예전 DB · --demo
    def test_old_inventory_history_gets_source_column(self):
        con = sqlite3.connect(self.db_path)
        con.execute("CREATE TABLE inventory_history (date TEXT NOT NULL, product_id TEXT NOT NULL, stock INTEGER NOT NULL,"
                    " warehouse INTEGER NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (date, product_id))")
        con.execute("INSERT INTO inventory_history VALUES ('2026-01-01','cola',1,2,3.0)")
        con.commit()
        con.close()
        db = AnalyticsDB(self.db_path)
        db.inventory_change("cola", "sale", -1, 0, 0, 2, source="robot")   # 서버 쓰기도 그대로 동작
        db.snapshot([{"id": "water", "stock": 5, "warehouse": 5}])
        db.db.close()
        self.assertIn("source", [r[1] for r in self.q("PRAGMA table_info(inventory_history)")])
        self.assertEqual(self.q("SELECT COUNT(*) FROM inventory_history WHERE source IS NULL")[0][0], 3)

    def test_demo_output_unchanged(self):
        """--demo (seed_if_empty) 결과가 이 기능을 넣기 전과 같음"""
        r = subprocess.run([sys.executable, "-c", DEMO_FP], cwd=WEB, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": "0"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], DEMO_FP_EXPECTED)


if __name__ == "__main__":
    unittest.main()
