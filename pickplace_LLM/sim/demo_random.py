"""콜라 3개(필수) + 무작위 다른 상품을 여러 번 반복해서 담기 — RViz 로 보기 (주문마다 새 상자, 매대는 다시 채움)

  PHOTO_REFILL=1 sim/run_photo.sh --speed 3          # 터미널 1 (RViz)
  sim/demo_random.sh                                 # 터미널 2: 10번 반복
  sim/demo_random.sh --case pair                     # 콜라 3 + 서로 다른 상품 1개씩 (모든 조합)
  sim/demo_random.sh --case mix --n 10               # 무작위 3 ~ 6개 (콜라도 무작위)
  sim/demo_random.sh --case same                     # 콜라 3 + 같은 상품 2개 (매대에 2개 있는 것만)
  python3 sim/demo_random.py --plan --n 10           # (선택) RViz 없이 미리 계산 — 시연 때 기다리지 않게
같은 --seed 면 같은 주문. 결과: sim/out/demo_<케이스>.csv
"""
import argparse, csv, itertools, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SHELF = os.path.join(HERE, "..", "pickplace_sam2", "data", {"rows": "fixed_shelf_rows.json", "photo": "fixed_shelf_photo.json"}.get(
    os.environ.get("PHOTO_SHELF", "rows"), os.environ.get("PHOTO_SHELF", "")))                   # sim/photo_sim.py 와 같은 매대
EXTRA = [p for p in json.load(open(SHELF, encoding="utf-8"))["products"] if p != "cola"]        # 매대에 있는 나머지 상품
NAME = {"cola": "콜라", "pepsi": "펩시", "pineapple": "파인애플", "cider": "사이다", "cup_ramen": "컵라면", "tuna_can": "참치", "spam_can": "스팸", "snack_bag": "과자", "pepero": "빼빼로"}


def orders(n, seed):
    rng = random.Random(seed)
    return [{"cola": 3, **{p: 1 for p in rng.sample(EXTRA, rng.choice((2, 2, 3)))}} for _ in range(n)]


def cases(which):
    """pair: 콜라 3 + 서로 다른 상품 1개씩 (모든 조합) · same: 콜라 3 + 같은 상품 2개 (매대에 2개 있는 것만)"""
    if which == "pair":
        return [{"cola": 3, a: 1, b: 1} for a, b in itertools.combinations(EXTRA, 2)]
    shelf = json.load(open(SHELF, encoding="utf-8"))["products"]
    return [{"cola": 3, p: 2} for p in EXTRA if len(shelf.get(p, {}).get("slots", [])) >= 2]


def mixed(n, seed, most=6):
    """매대에 있는 것 중 무작위 3 ~ most 개 (콜라도 무작위)"""
    shelf = json.load(open(SHELF, encoding="utf-8"))["products"]
    pool = [p for p in ["cola"] + EXTRA for _ in shelf.get(p, {}).get("slots", [])]
    rng, out = random.Random(seed), []
    for _ in range(n):
        got = rng.sample(pool, rng.randint(3, most))
        out.append({p: got.count(p) for p in ["cola"] + EXTRA if p in got})
    return out


def text(items):
    return ", ".join(f"{NAME[p]} {k}" for p, k in items.items())


def plan(todo):
    sys.path.insert(0, HERE)
    import contextlib, io
    import check_motion as C
    for i, it in enumerate(todo, 1):
        b, t = C.Rec(), time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            seq, _ = b.sequence(it)
            steps, skipped, side = b.best_plan(seq)
        print(f"{i}: {text(it)} → {len(steps)}/{len(seq)}{' · 안 들어감 ' + ', '.join(f'{NAME[p]}({w})' for p, w in skipped) if skipped else ''} ({time.time() - t:.0f}초)", flush=True)


def run(todo, pause, out="demo_random"):
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    n = rclpy.create_node("demo_random")
    last, oid = {}, [0]

    def cb(m):
        d = json.loads(m.data)
        if d.get("order_id") == oid[0]:
            last.update(d)
            if d.get("state") == "need_choice":
                ch.publish(String(data=json.dumps({"order_id": oid[0], "choice": "partial"})))
    n.create_subscription(String, "/order_status", cb, 50)
    ch = n.create_publisher(String, "/order_choice", 10)
    pub = n.create_publisher(String, "/order", 10)
    t = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t < 30:
        rclpy.spin_once(n, timeout_sec=0.2)
    if pub.get_subscription_count() == 0:
        sys.exit("로봇 서버가 없습니다 — 먼저 PHOTO_REFILL=1 sim/run_photo.sh --speed 3")
    time.sleep(0.5)
    rows = []
    for i, it in enumerate(todo, 1):
        oid[0], t = int(time.time() * 10) % 2000000000, time.time()
        last.clear()
        print(f"[{i}/{len(todo)}] 주문: {text(it)}", flush=True)
        pub.publish(String(data=json.dumps({"order_id": oid[0], "items": it, "source": "web"})))
        while last.get("state") not in ("done", "cancelled", "error"):
            rclpy.spin_once(n, timeout_sec=0.5)
            if time.time() - t > 900:
                sys.exit("15분 넘게 응답 없음 — RViz 창을 닫았는지 확인하세요")
        got = last.get("picked") or {}
        sk = last.get("skipped") or []
        aside = ", ".join(NAME.get(p, p) for p, w in sk if "왼쪽에 둠" in w)
        skip = ", ".join(f"{NAME.get(p, p)}({w})" for p, w in sk if "왼쪽에 둠" not in w)
        rows.append([i, text(it), text(got) if got else "-", aside, skip, last["state"], round(time.time() - t)])
        print(f"        → {last['state']} · 담음: {rows[-1][2]}" + (f" · 왼쪽에 둠: {aside}" if aside else "") + (f" · 못 집음: {skip}" if skip else "") + f" · {rows[-1][6]}초", flush=True)
        if last["state"] == "error":
            print("        " + str(last.get("message")), flush=True)
            break
        end = time.time() + pause
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.2)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", out + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["회", "주문", "담음", "장바구니 왼쪽에 둠", "못 집음", "상태", "초"]] + rows)
    print(f"끝: {len(rows)}번, 전부 상자에 담은 것 {sum(not r[3] and not r[4] for r in rows)}번 — sim/out/{out}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1201)
    ap.add_argument("--pause", type=float, default=3.0, help="주문 사이 쉬는 시간(초)")
    ap.add_argument("--case", choices=("random", "pair", "same", "mix"), default="random")
    ap.add_argument("--orders", nargs="+", metavar="cola=3,tuna_can=1", help="주문을 직접 (이때 --case 는 무시)")
    ap.add_argument("--plan", action="store_true", help="미리 계산만")
    a = ap.parse_args()
    if a.orders:
        a.case, todo = "orders", [{p: int(n) for p, n in (x.split("=") for x in o.split(","))} for o in a.orders]
    else:
        todo = orders(a.n, a.seed) if a.case == "random" else mixed(a.n, a.seed) if a.case == "mix" else cases(a.case)
    plan(todo) if a.plan else run(todo, a.pause, "demo_" + a.case)
