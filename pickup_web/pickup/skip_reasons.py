"""로봇이 건너뛴 상품(skipped) — 로봇 이유(영어 문장) → 손님용 한국어, 상품별로 묶기

로봇 bridge 의 /order_status done · error 에 skipped = [[상품 id, 이유], ...] 가 옴 (origin/package vision_project:
worker.skip ← prepare(place.py) 실패 · 집기(detection.py, grasp.py) 실패 · place 실패). 이유 문장에는 좌표·숫자가
섞여 있으므로 앞부분(소문자)으로 분류. 표에 없는 이유는 "로봇이 담지 못했어요".
"""

UNKNOWN = "로봇이 담지 못했어요"

# (분류 키, 손님 문구, 이유 앞부분들) — 위에서부터 먼저 맞는 것
TABLE = [
    ("not_robot", "로봇이 다루지 않는 상품이에요",
     ("not a robot product", "is not in products.json")),
    ("bag_full", "봉투가 꽉 찼어요",
     ("no room in the bag", "no bag spot for", "no reserved bag spot")),
    ("bag_path", "봉투에 안전하게 넣을 방법을 찾지 못했어요",
     ("no feasible place path", "no wall-clear release pose", "no collision-free path to move bag object",
      "no collision-free view above the basket", "basket search failed", "basket localization", "basket turned",
      "no free handoff slot", "no controller ik for a vertical view")),
    ("not_found", "매대에서 상품을 찾지 못했어요",
     ("requested object was not segmented",)),
    ("no_grasp", "상품을 집을 방법을 찾지 못했어요",
     ("no feasible grasp", "no feasible pre-grasp", "too few measured", "no observed target thickness",
      "measured geometry does not support", "normal grasp needs", "orbit target", "continuous observation")),
    ("motion", "집거나 넣는 동작이 실패했어요",
     ("pick ", "rg2 ", "robot moved", "place failed after reaching the bag")),
]
TEXT = {key: ko for key, ko, _ in TABLE}


def classify(reason):
    """로봇 이유 문장 → 분류 키 (모르면 'unknown')"""
    r = str(reason or "").strip().lower()
    for key, _, heads in TABLE:
        for h in heads:
            # 'is not in products.json' 은 문장 중간, 나머지는 앞부분
            if (r.startswith(h) if h != "is not in products.json" else h in r):
                return key
    return "unknown"


def to_ko(reason):
    """로봇 이유 문장 → 손님용 한국어"""
    return TEXT.get(classify(reason), UNKNOWN)


def group(rows):
    """[[id, 이유], ...] → (skipped {id: 개수}, skip_reasons {id: 손님 문구}, skip_raw [[id, 이유], ...])
    같은 상품이 여러 번이면 개수로 묶고 이유는 첫 번째 것. 모양이 잘못된 줄은 버림"""
    skipped, reasons, raw = {}, {}, []
    for row in rows or []:
        if isinstance(row, (list, tuple)) and row:
            pid, why = str(row[0]), (str(row[1]) if len(row) > 1 and row[1] is not None else "")
        elif isinstance(row, str):        # 이유 없이 id 만 온 경우
            pid, why = row, ""
        else:
            continue
        if not pid:
            continue
        skipped[pid] = skipped.get(pid, 0) + 1
        reasons.setdefault(pid, to_ko(why))
        raw.append([pid, why])
    return skipped, reasons, raw
