"""웹 주문 → 담는 순서 → 팀원 잡기 코드가 쓸 키워드 목록 (로봇은 움직이지 않음)

  order_to_keywords({"cola": 2, "cup_ramen": 1}, order_id=7)
  → {"order_id": 7, "keywords": ["coke", "coke", "cupnoodle"], "sequence_ids": ["cola", "cola", "cup_ramen"],
     "names_ko": ["콜라", "콜라", "컵라면"], "source": "llm" | "weight", "skipped": [...], "reasons": [...],
     "pack_ids": [...]}     ← 키워드가 없는 상품(파인애플 등)까지 넣은 전체 담는 순서 (로봇 실행용)

순서: config.PICK_PRIORITY == "llm" 이면 기존 llm_order (LLM 실패 · 개수가 주문과 다르면 무게 순서로 — packing_planner 규칙 그대로),
      그 밖이면 무게 순서 (order_sequence). 순서는 주문 전체로 정하고, 키워드 표(data/vision_labels.json)에 없는 상품만 뺀다.
"""
from logic import pick_place as PP                        # (numpy · scipy · cv2 필요 — 웹 venv 는 시스템 패키지를 씀)
from logic import vision_labels

SKIP_NO_LABEL = "키워드 표에 없음 (data/vision_labels.json)"


def _info():
    return {p["id"]: p for p in PP.load_products()}


def plan_keywords(items, order_id=None, info=None, priority=None, **llm_kw):
    """→ (키워드 dict, llm_order 결과 또는 None). robot_server 는 이 계획을 집기에도 그대로 씀 (LLM 을 두 번 부르지 않게)"""
    import config
    info = _info() if info is None else info
    items = {str(k): int(v) for k, v in items.items() if int(v) > 0}
    priority = priority or config.PICK_PRIORITY
    plan = None
    if not items:
        sequence, source = [], "weight"
    elif priority == "llm":
        plan = PP.llm_order(items, info, **llm_kw)
        sequence, source = list(plan["sequence"]), ("llm" if plan["source"] == "llm" else "weight")
    else:
        sequence, source = PP.order_sequence(items, info), "weight"
    reasons = plan["steps"] if plan is not None and source == "llm" else []
    out = _build(sequence, source, items, info, reasons, order_id)
    if plan is not None and source != "llm" and plan.get("error"):
        out["llm_error"] = plan["error"]                     # 무게 순서로 바꾼 이유 (LLM 실패 · 개수 불일치 · 시간 초과 · 키 없음)
    return out, plan


def _build(sequence, source, items, info, steps, order_id):
    """담는 순서 → 키워드 dict (표에 없는 상품은 keywords 에서 빼고 skipped 로)"""
    labels = vision_labels.load()
    keep = [pid for pid in sequence if pid in labels]
    skipped = [{"id": pid, "count": n, "name": info.get(pid, {}).get("name", pid), "reason": SKIP_NO_LABEL}
               for pid, n in items.items() if pid not in labels]
    if skipped:
        print("[keywords] 키워드 표에 없어 뺌: " + ", ".join(f"{s['id']} {s['count']}개" for s in skipped))
    name = lambda pid: info.get(pid, {}).get("name", pid)
    reasons = [{"id": s["product_id"], "name": name(s["product_id"]), "keyword": labels.get(s["product_id"]), "reason": s["reason"]}
               for s in steps]
    return {"order_id": order_id,
            "keywords": [labels[pid] for pid in keep],
            "sequence_ids": keep,
            "names_ko": [name(pid) for pid in keep],
            "source": source,
            "skipped": skipped,
            "reasons": reasons,
            "pack_ids": list(sequence)}                       # 로봇이 담는 전체 순서 (키워드가 없는 상품도 포함 — 우리 포장 루프용)


def from_web_plan(web_plan, items, order_id=None, info=None):
    """웹이 /order 에 넣어 보낸 plan → (키워드 dict, 로봇이 쓸 llm_order 모양 계획). LLM 을 다시 부르지 않는다.
    재고 부족으로 개수가 줄었거나 대체 상품이 생기면: 계획 순서에서 남는 것만 쓰고, 새로 생긴 상품은 무게 순서로 뒤에 (adjusted)"""
    from collections import Counter
    info = _info() if info is None else info
    items = {str(k): int(v) for k, v in items.items() if int(v) > 0}
    need = Counter(items)
    seq = []
    for pid in web_plan.get("pack_ids") or web_plan.get("sequence_ids") or []:
        if need[pid] > 0:
            seq.append(pid)
            need[pid] -= 1
    extra = PP.order_sequence({p: n for p, n in need.items() if n > 0}, info)
    adjusted = bool(extra) or len(seq) != len(web_plan.get("pack_ids") or web_plan.get("sequence_ids") or [])
    seq += extra
    source = web_plan.get("source", "weight")
    why = {r["id"]: r.get("reason", "") for r in web_plan.get("reasons") or []}
    steps = [{"product_id": p, "reason": why.get(p) or ("웹 계획에 없어 무게 순서로 뒤에" if p in extra else "웹 계획")} for p in seq]
    out = _build(seq, source, items, info, steps if source == "llm" else [], order_id)
    out.update(origin="web", adjusted=adjusted)
    if web_plan.get("llm_error"):
        out["llm_error"] = web_plan["llm_error"]
    plan = {"sequence": seq, "steps": steps, "notes": "", "source": "llm" if source == "llm" else "fallback",
            "error": None, "seconds": 0.0, "model": "web"}
    return out, plan


def order_to_keywords(items, order_id=None, **kw):
    return plan_keywords(items, order_id, **kw)[0]


def describe(kw):
    """한 줄: 담는 순서: 콜라(coke) → 콜라(coke) → 컵라면(cupnoodle) [llm, 웹 계획]"""
    body = " → ".join(f"{n}({k})" for n, k in zip(kw["names_ko"], kw["keywords"])) or "(없음)"
    tag = kw["source"] + (", 웹 계획" if kw.get("origin") == "web" else "") + (" (개수 조정)" if kw.get("adjusted") else "")
    line = f"담는 순서: {body} [{tag}]"
    if kw["skipped"]:
        line += " — 키워드 없음: " + ", ".join(f"{s['name']} {s['count']}개" for s in kw["skipped"])
    return line


def describe_ko(kw, info=None):
    """웹 상태 메시지용 (한국어만) — 로봇이 담는 전체 순서 (키워드가 없는 상품도)"""
    info = _info() if info is None else info
    ids = kw.get("pack_ids") or kw["sequence_ids"]
    return "담는 순서: " + (" → ".join(info.get(pid, {}).get("name", pid) for pid in ids) or "(없음)")
