"""상품 목록 (data/products.json)

재고 필드: stock = 진열 재고(손님 화면에 보이는 수량), warehouse = 창고 재고
robot: true = 실물(로봇이 매대에서 집음), false = 가상(직원이 준비)
"""
import json

from .config import PRODUCT_IMG_DIR, PRODUCTS_FILE


def load_products(path=PRODUCTS_FILE):
    return json.loads(path.read_text(encoding="utf-8"))["products"]


PRODUCTS = load_products()
IS_ROBOT = {p["id"]: p.get("robot", False) for p in PRODUCTS}
NAMES = {p["id"]: p["name"] for p in PRODUCTS}


def split_items(items):
    """주문을 로봇이 담을 상품 / 직원이 준비할 상품으로 나누기"""
    robot_items = {k: v for k, v in items.items() if v > 0 and IS_ROBOT.get(k)}
    staff_items = {k: v for k, v in items.items() if v > 0 and not IS_ROBOT.get(k)}
    return robot_items, staff_items


def product_image(pid, img_dir=PRODUCT_IMG_DIR):
    """static/img/products/{id}.png 가 있으면 화면용 URL, 없으면 None.
    요청마다 확인하므로 사진 파일만 넣으면 서버를 다시 켜지 않아도 나옴.
    ?v=수정 시각: 같은 이름으로 사진을 바꿨을 때 브라우저가 예전 사진을 쓰지 않게"""
    f = img_dir / f"{pid}.png"
    try:
        v = int(f.stat().st_mtime)
    except OSError:
        return None
    return f"/static/img/products/{pid}.png?v={v}"


def with_image(p):
    """상품 dict 복사본에 image 필드 추가 (사진이 없으면 image 키 자체를 넣지 않음)"""
    url = product_image(p["id"])
    return {**p, "image": url} if url else dict(p)
