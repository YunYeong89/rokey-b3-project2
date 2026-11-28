"""LLM 으로 '담는 순서' 정하기 — 로봇·ROS·pickplace_sam3/config 에 의존하지 않음 (필요한 값은 전부 인자로 받음)

  inp = build_input(order, products, specs, bag)      # LLM 에 줄 입력 JSON (주문된 상품만)
  res = plan_order(order, products, specs, bag, fallback=order_sequence)
      → {"sequence": [pid, ...], "steps": [{"product_id", "reason"}], "notes", "source": "llm" | "fallback",
         "error": str | None, "seconds", "model"}

  order    {상품 id: 개수}
  products {상품 id: {"name": ..., "packing": {...}}}           (products.json / config.NEW_PRODUCTS 의 항목 그대로 넣어도 됨)
  specs    {상품 id: {"weight_g", "size_mm": [긴 변, 짧은 변, 높이], "fragile"}}   (로봇이 실제로 쓰는 값 — item_spec)
  bag      make_bag(BASKET_SIZE, CONTAINER_DEPTH, CONTAINER_MAX)
  fallback 주문 → pid 목록 (LLM 이 실패했을 때 쓸 순서, 예: pick_place.order_sequence). 결과에서 top_only 상품만 뒤로 보냄

LLM 응답은 두 가지만 확인한다 (검사기 없는 최소 버전):
  (1) 주문한 상품이 개수만큼 빠짐없이, 더 많지도 않게 들어 있는지
  (2) top_only 상품이 모두 top_only 가 아닌 상품보다 뒤에 있는지
어긋나거나 API 오류 · 시간 초과 · 키 없음이면 fallback 순서 (source="fallback", error 에 이유).
호출마다 data/plan_log.jsonl 에 한 줄씩 기록한다.
"""
import json
import os
import time
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_FILE = os.path.join(HERE, "prompts", "system_ko.txt")
LOG_FILE = os.path.join(HERE, "data", "plan_log.jsonl")
ENV_PATH = os.path.join(HERE, "..", "LLM_sam3", ".env")    # LLM_sam3 의 명령 해석과 같은 키 파일

DEFAULT_MODEL = "gpt-4o"
DEFAULT_TIMEOUT = 20.0

PACKING_KEYS = ("rigid", "upright_only", "can_lie", "rolls_when_lying", "top_only", "stack_on_top", "non_food")
# packing 이 없는 상품 (new_item 등) — 모르면 보수적으로: 단단하지 않음, 맨 위 전용, 위에 못 올림
DEFAULT_PACKING = {"rigid": False, "upright_only": False, "can_lie": False, "rolls_when_lying": False,
                   "top_only": True, "stack_on_top": "no", "non_food": False}


# ------------------------------------------------------------------ 입력
def make_bag(size_mm, fill_height_mm, max_height_mm):
    """봉투 정보 (pickplace_sam3/config 의 BASKET_SIZE, CONTAINER_DEPTH, CONTAINER_MAX)"""
    return {"floor_mm": {"width": float(size_mm[0]), "depth": float(size_mm[1])},
            "fill_height_mm": float(fill_height_mm), "max_height_mm": float(max_height_mm)}


def packing_of(product):
    """상품의 담기 속성 (없는 키는 보수적 기본값) → (속성, 표에 있었는지)"""
    given = (product or {}).get("packing")
    if not isinstance(given, dict):
        return dict(DEFAULT_PACKING), False
    return {k: given.get(k, DEFAULT_PACKING[k]) for k in PACKING_KEYS}, True


def clean_order(order):
    return {pid: int(n) for pid, n in order.items() if int(n) > 0}


def build_input(order, products, specs, bag):
    """주문된 상품만 골라 {"bag", "products", "order"} — LLM 에 그대로 JSON 으로 보냄"""
    order = clean_order(order)
    rows = {}
    for pid in order:
        product = products.get(pid) or {}
        spec = specs.get(pid) or {}
        packing, known = packing_of(product)
        rows[pid] = {"name": product.get("name", pid),
                     "weight_g": spec.get("weight_g"),
                     "size_mm": spec.get("size_mm"),
                     "fragile": bool(spec.get("fragile", product.get("fragile", False))),   # 로봇이 쓰는 값 하나만
                     **packing,
                     "packing_known": known}
    return {"bag": bag, "products": rows, "order": order}


def output_schema(pids):
    """Structured Outputs (strict) 스키마 — product_id 는 주문된 id 만"""
    return {
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {
                "type": "object",
                "properties": {"product_id": {"type": "string", "enum": sorted(pids)},
                               "reason": {"type": "string"}},
                "required": ["product_id", "reason"],
                "additionalProperties": False}},
            "notes": {"type": "string"},
        },
        "required": ["steps", "notes"],
        "additionalProperties": False,
    }


# ------------------------------------------------------------------ 확인
def top_only_ids(inp):
    return {pid for pid, row in inp["products"].items() if row.get("top_only")}


def check_sequence(sequence, order, top_only):
    """두 가지만 확인 → 문제 설명 또는 None"""
    want, got = Counter(clean_order(order)), Counter(sequence)
    if want != got:
        diff = [f"{pid} 주문 {want.get(pid, 0)}개 / 응답 {got.get(pid, 0)}개"
                for pid in sorted(set(want) | set(got)) if want.get(pid, 0) != got.get(pid, 0)]
        return "상품 개수가 주문과 다름: " + ", ".join(diff)
    last_normal = max((i for i, pid in enumerate(sequence) if pid not in top_only), default=-1)
    early = [pid for i, pid in enumerate(sequence) if pid in top_only and i < last_normal]
    if early:
        return "맨 위 전용(top_only) 상품이 다른 상품보다 앞에 있음: " + ", ".join(dict.fromkeys(early))
    return None


def top_only_last(sequence, top_only):
    """순서는 그대로 두고 top_only 상품만 뒤로 (안정 정렬)"""
    return [p for p in sequence if p not in top_only] + [p for p in sequence if p in top_only]


def _default_fallback(order, inp):
    """fallback 을 안 주면: 무거운 것부터 (같은 상품은 연달아)"""
    ranked = sorted(order, key=lambda pid: -(inp["products"][pid].get("weight_g") or 0))
    return [pid for pid in ranked for _ in range(order[pid])]


# ------------------------------------------------------------------ OpenAI
def load_api_key(env_path=None):
    """LLM_sam3/.env (command_parser 와 같은 파일) → 없으면 환경변수 OPENAI_API_KEY"""
    env_path = env_path or ENV_PATH
    if os.path.exists(env_path):
        try:
            from dotenv import dotenv_values
            values = dotenv_values(env_path)
        except ImportError:                      # python-dotenv 가 없으면 직접 읽음
            values = {}
            with open(env_path, encoding="utf-8") as f:
                for line in f:
                    if "=" in line and not line.lstrip().startswith("#"):
                        k, v = line.split("=", 1)
                        values[k.strip()] = v.strip().strip("\"'")
        key = values.get("OPENAI_API_KEY") or values.get("OPENAI_APIKEY")
        if key:
            return key
    return os.environ.get("OPENAI_API_KEY") or None


def make_client(api_key, timeout):
    from openai import OpenAI                    # llm 모드에서만 필요 (다른 모드는 openai 없이도 돎)
    return OpenAI(api_key=api_key, timeout=timeout, max_retries=0)


def call_llm(client, model, system, inp, timeout):
    """→ 응답 원문 (JSON 문자열)"""
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        timeout=timeout,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": json.dumps(inp, ensure_ascii=False)}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "packing_order", "strict": True,
                                         "schema": output_schema(inp["order"])}},
    )
    msg = resp.choices[0].message
    if getattr(msg, "refusal", None):
        raise RuntimeError(f"모델이 답하지 않음: {msg.refusal}")
    return msg.content


# ------------------------------------------------------------------ 한 번에
def plan_order(order, products, specs, bag, *, fallback=None, model=DEFAULT_MODEL, timeout=DEFAULT_TIMEOUT,
               client=None, api_key=None, prompt_file=PROMPT_FILE, log_file=LOG_FILE):
    """주문 → 담는 순서. 실패해도 항상 순서를 돌려준다 (source 로 구분)"""
    order = clean_order(order)
    inp = build_input(order, products, specs, bag)
    top_only = top_only_ids(inp)
    t0 = time.monotonic()
    raw, steps, notes, error = None, None, "", None
    try:
        if not order:
            raise ValueError("빈 주문")
        if client is None:
            key = api_key or load_api_key()
            if not key:
                raise RuntimeError(f"OpenAI 키 없음 ({os.path.normpath(ENV_PATH)} 또는 OPENAI_API_KEY)")
            client = make_client(key, timeout)
        with open(prompt_file, encoding="utf-8") as f:
            system = f.read()
        raw = call_llm(client, model, system, inp, timeout)
        data = json.loads(raw)
        steps = [{"product_id": str(s["product_id"]), "reason": str(s.get("reason", ""))} for s in data["steps"]]
        notes = str(data.get("notes", ""))
        error = check_sequence([s["product_id"] for s in steps], order, top_only)
    except Exception as e:                       # 키 없음 · 네트워크 · 시간 초과 · 형식 오류 → 대체 순서
        error = f"{type(e).__name__}: {e}"

    if error is None:
        source, sequence = "llm", [s["product_id"] for s in steps]
    else:
        source, notes = "fallback", ""           # 쓰지 않은 LLM 응답의 메모는 출력하지 않음 (원문은 기록에 남음)
        base = list(fallback(order)) if fallback else _default_fallback(order, inp)
        sequence = top_only_last(base, top_only)
        steps = [{"product_id": pid, "reason": "LLM 대신 무게 기준 순서" + (" (맨 위 전용이라 뒤로)" if pid in top_only else "")}
                 for pid in sequence]
    result = {"sequence": sequence, "steps": steps, "notes": notes, "source": source, "error": error,
              "seconds": round(time.monotonic() - t0, 2), "model": model}
    _log(log_file, order, inp, raw, result)
    return result


def _log(log_file, order, inp, raw, result):
    if not log_file:
        return
    row = {"time": datetime.now().isoformat(timespec="seconds"), "order": order, "input": inp, "raw_response": raw,
           "sequence": result["sequence"], "source": result["source"], "error": result["error"],
           "seconds": result["seconds"], "model": result["model"]}
    try:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as e:                         # 기록 실패로 로봇을 멈추지 않음
        print(f"[planner] 기록 실패: {e}")
