"""기준 성능 실험 실행기 — 바구니 × 조건 × temperature × 반복 + 입력 순서 섞기 (pickplace_LLM 폴더에서)

  python3 -m packing_planner.experiments.run_baseline                 # 전체 (호출 수 · 예상 비용을 보여 주고 확인)
  python3 -m packing_planner.experiments.run_baseline --limit 3       # 앞 바구니 3개만
  python3 -m packing_planner.experiments.run_baseline --per-difficulty 1   # 난이도마다 1개씩 (파일 순서로 앞에서부터)
  python3 -m packing_planner.experiments.run_baseline --ids medium_04 conflict_01   # 바구니 직접 고르기
  python3 -m packing_planner.experiments.run_baseline --model gpt-4o-mini --temps 0
  python3 -m packing_planner.experiments.evaluate results/baseline_<날짜>   # 그다음 평가

조건 (prompts/baseline/):
  A_name_only    상품 이름만 + 목표만 있는 짧은 지시문
  B_props_frame  이름 + 속성 JSON + 목표 · 고려할 점 (고정 순서 규칙 없음)
  C_props_rules  이름 + 속성 JSON + 지금 쓰는 규칙 8개 (prompts/system_ko.txt 를 고정 복사)
출력 형식은 셋 다 같은 Structured Outputs 스키마 (planner.output_schema). 코드의 확인 · 대체(fallback)는 끄고 원본 그대로 저장.

격자 (기본):
  원래 입력 순서 : 바구니 × 조건 × temperature(0, 0.7) × 반복 5
  섞은 입력 순서 : 바구니 × 조건 × 섞기 3가지 × 1회 (temperature 0) — 원래 순서의 첫 반복과 비교
같은 --out 으로 다시 돌리면 raw.jsonl 에 이미 있는 호출은 건너뜀 (이어서 돌리기).
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from .. import planner
from . import baskets as B

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(planner.HERE, "prompts", "baseline")
RESULTS_DIR = os.path.join(HERE, "results")

CONDITIONS = {                 # 이름: (지시문 파일, 상품 정보)
    "A_name_only": ("A_name_only.txt", "names"),
    "B_props_frame": ("B_props_frame.txt", "props"),
    "C_props_rules": ("C_props_rules.txt", "props"),
}
# USD / 1M 토큰 (입력, 출력) — 공개 단가를 옮겨 적은 추정치. 실제 청구액이 아님 (바뀌면 여기만 고치기)
PRICES = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60)}
OUT_TOKENS_PER_STEP = 45       # 예상 비용용: 단계 하나(product_id + 이유 한 문장)의 출력 토큰 어림값
OUT_TOKENS_BASE = 60           # notes · JSON 틀


# ------------------------------------------------------------------ 상품 · 입력
def load_world():
    """로봇 상품(packing 속성이 있는 것) + 실험용 새 상품 → (products, specs, bag)
    무게 · 크기 · fragile 은 로봇이 쓰는 item_spec 값 (pick_place.planner_inputs), 봉투는 pickplace_sam2/config"""
    from ..__main__ import robot_side
    _config, pick_place = robot_side()
    info = {p["id"]: p for p in pick_place.load_products() if "packing" in p}
    products, specs, bag = pick_place.planner_inputs({pid: 1 for pid in info}, info)
    for pid, p in B.load_extra().items():
        products[pid] = {"name": p["name"], "packing": p["packing"]}
        specs[pid] = {"weight_g": p["weight_g"], "size_mm": p["size_mm"], "fragile": p["fragile"]}
    return products, specs, bag


def make_input(order, mode, world):
    """주문(키 순서 = LLM 이 보는 순서) → LLM 입력 JSON"""
    products, specs, bag = world
    if mode == "props":
        return planner.build_input(order, products, specs, bag)
    return {"bag": bag, "products": {pid: {"name": products[pid]["name"]} for pid in order}, "order": dict(order)}


def shuffled_orders(basket, k):
    """바구니의 상품 입력 순서를 섞은 k 가지 (바구니 id 로 고정된 난수 — 다시 돌려도 같음)"""
    pids = list(basket["order"])
    out = []
    for i in range(1, k + 1):
        rng = random.Random(f"{basket['id']}-shuffle-{i}")
        perm = pids[:]
        for _ in range(10):                      # 가능하면 원래 순서와 다르게
            rng.shuffle(perm)
            if perm != pids or len(pids) < 2:
                break
        out.append({pid: basket["order"][pid] for pid in perm})
    return out


def read_prompt(cond):
    with open(os.path.join(PROMPT_DIR, CONDITIONS[cond][0]), encoding="utf-8") as f:
        return f.read()


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ 호출 목록
def select_baskets(baskets, ids=None, per_difficulty=None, limit=None):
    """--ids (그 순서대로) → --per-difficulty (난이도마다 앞에서 N 개, 파일 순서 유지) → --limit"""
    if ids:
        by_id = {b["id"]: b for b in baskets}
        missing = [i for i in ids if i not in by_id]
        if missing:
            sys.exit(f"시험지에 없는 바구니: {', '.join(missing)}")
        baskets = [by_id[i] for i in dict.fromkeys(ids)]
    if per_difficulty:
        seen = {}
        picked = []
        for b in baskets:
            seen[b["difficulty"]] = seen.get(b["difficulty"], 0) + 1
            if seen[b["difficulty"]] <= per_difficulty:
                picked.append(b)
        baskets = picked
    return baskets[:limit] if limit else baskets


def plan_jobs(baskets, conditions, temps, repeats, n_shuffles, shuffle_temp, world):
    jobs = []
    for b in baskets:
        variants = [("orig", b["order"])] + [(f"shuf{i}", o) for i, o in enumerate(shuffled_orders(b, n_shuffles), 1)]
        for cond in conditions:
            mode = CONDITIONS[cond][1]
            for variant, order in variants:
                grid = [(t, r) for t in temps for r in range(repeats)] if variant == "orig" else [(shuffle_temp, 0)]
                for temp, rep in grid:
                    jobs.append({"key": f"{b['id']}|{cond}|{temp}|{variant}|{rep}", "basket_id": b["id"],
                                 "difficulty": b["difficulty"], "condition": cond, "temperature": temp,
                                 "variant": variant, "repeat": rep, "input": make_input(order, mode, world)})
    # 섞은 입력의 기준(원래 순서 · shuffle_temp · 반복 0)이 원래 격자에 없으면 추가
    have = {j["key"] for j in jobs}
    for b in baskets:
        for cond in conditions:
            key = f"{b['id']}|{cond}|{shuffle_temp}|orig|0"
            if n_shuffles and key not in have:
                jobs.append({"key": key, "basket_id": b["id"], "difficulty": b["difficulty"], "condition": cond,
                             "temperature": shuffle_temp, "variant": "orig", "repeat": 0,
                             "input": make_input(b["order"], CONDITIONS[cond][1], world)})
                have.add(key)
    return jobs


def count_tokens(text):
    """예상 비용용 토큰 수 (tiktoken 이 있으면 정확히, 없으면 UTF-8 바이트 / 3 으로 어림)"""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:
        return len(text.encode("utf-8")) // 3


def estimate(jobs, model):
    prompts = {c: count_tokens(read_prompt(c)) for c in {j["condition"] for j in jobs}}
    tin = sum(prompts[j["condition"]] + count_tokens(json.dumps(j["input"], ensure_ascii=False)) + 20 for j in jobs)
    tout = sum(OUT_TOKENS_BASE + OUT_TOKENS_PER_STEP * sum(j["input"]["order"].values()) for j in jobs)
    price = PRICES.get(model)
    cost = (tin * price[0] + tout * price[1]) / 1e6 if price else None
    return tin, tout, cost


# ------------------------------------------------------------------ 호출
def call(client, model, system, inp, temperature, timeout):
    """→ (응답 원문, 입력 토큰, 출력 토큰)"""
    resp = client.chat.completions.create(
        model=model, temperature=temperature, timeout=timeout,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": json.dumps(inp, ensure_ascii=False)}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "packing_order", "strict": True,
                                         "schema": planner.output_schema(inp["order"])}},
    )
    msg = resp.choices[0].message
    usage = getattr(resp, "usage", None)
    if getattr(msg, "refusal", None):
        raise RuntimeError(f"모델이 답하지 않음: {msg.refusal}")
    return msg.content, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def check_model(client, model):
    """실행 전에 1토큰 호출로 모델 접근 확인 → 문제 설명 또는 None (권한 없는 모델로 전부 실패하는 것을 막음)"""
    try:
        client.chat.completions.create(model=model, messages=[{"role": "user", "content": "1"}], max_tokens=1)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:200]}"


def list_models(client):
    try:
        return sorted(m.id for m in client.models.list())
    except Exception:
        return []


def done_keys(raw_path):
    if not os.path.exists(raw_path):
        return set()
    with open(raw_path, encoding="utf-8") as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def run(jobs, out_dir, client, model, timeout=60.0, workers=4, progress=True):
    """호출해서 raw.jsonl 에 한 줄씩 (이미 있는 key 는 건너뜀) → 이번에 한 호출 수"""
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw.jsonl")
    skip = done_keys(raw_path)
    todo = [j for j in jobs if j["key"] not in skip]
    systems = {c: read_prompt(c) for c in CONDITIONS}
    lock, n_done = threading.Lock(), [0]

    def one(job):
        t0 = time.monotonic()
        raw = err = tin = tout = None
        try:
            raw, tin, tout = call(client, model, systems[job["condition"]], job["input"], job["temperature"], timeout)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        row = {k: job[k] for k in ("key", "basket_id", "difficulty", "condition", "temperature", "variant", "repeat")}
        row.update(model=model, input_order=list(job["input"]["order"]), prompt_sha=sha(systems[job["condition"]]),
                   raw_response=raw, error=err, seconds=round(time.monotonic() - t0, 3),
                   input_tokens=tin, output_tokens=tout, time=datetime.now().isoformat(timespec="seconds"))
        with lock:
            with open(raw_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_done[0] += 1
            if progress and (n_done[0] % 10 == 0 or n_done[0] == len(todo) or err):
                print(f"  {n_done[0]}/{len(todo)}" + (f"  ⚠️ {job['key']}: {err}" if err else ""), flush=True)

    if skip:
        print(f"  이미 있는 호출 {len(jobs) - len(todo)}개는 건너뜀")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in as_completed([pool.submit(one, j) for j in todo]):
            fut.result()
    return len(todo)


def write_config(out_dir, args, meta, baskets, n_jobs):
    cfg = {"time": datetime.now().isoformat(timespec="seconds"), "args": vars(args), "n_jobs": n_jobs,
           "baskets_status": meta.get("status"), "baskets": [b["id"] for b in baskets],
           "baskets_file": os.path.relpath(os.path.abspath(getattr(args, "baskets", None) or B.BASKETS_FILE), HERE),
           "prompts": {c: {"file": CONDITIONS[c][0], "sha": sha(read_prompt(c)), "input": CONDITIONS[c][1]}
                       for c in args.conditions},
           "prices_usd_per_1m": PRICES, "note": "코드의 확인 · 대체(fallback)는 끄고 LLM 원본 순서로 평가"}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner.experiments.run_baseline")
    ap.add_argument("--model", default="gpt-4o", help="gpt-4o (기본) / gpt-4o-mini 등 — 실행 전에 이 키로 쓸 수 있는지 확인함")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.7])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--shuffles", type=int, default=3, help="입력 순서를 섞은 버전 수 (0 = 안 함)")
    ap.add_argument("--shuffle-temp", type=float, default=0.0)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None, help="앞에서부터 바구니 N 개만 (--ids · --per-difficulty 를 고른 뒤 적용)")
    ap.add_argument("--ids", nargs="+", default=None, help="이 바구니들만 (id)")
    ap.add_argument("--per-difficulty", type=int, default=None, help="난이도마다 N 개씩 (파일 순서로 앞에서부터)")
    ap.add_argument("--baskets", default=B.BASKETS_FILE)
    ap.add_argument("--out", default=None, help="결과 폴더 (같은 폴더면 이어서 돌림)")
    ap.add_argument("--workers", type=int, default=4, help="동시 호출 수")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--yes", action="store_true", help="확인 없이 바로 실행")
    args = ap.parse_args(argv)

    meta, baskets = B.load(args.baskets)
    world = load_world()
    problems = B.check(baskets, set(world[0]))
    if problems:
        sys.exit("시험지 문제:\n" + "\n".join(problems))
    baskets = select_baskets(baskets, args.ids, args.per_difficulty, args.limit)
    jobs = plan_jobs(baskets, args.conditions, args.temps, args.repeats, args.shuffles, args.shuffle_temp, world)
    tag = "".join([f"_ids{len(args.ids)}" if args.ids else "", f"_per{args.per_difficulty}" if args.per_difficulty else "",
                   f"_limit{args.limit}" if args.limit else ""])
    out_dir = args.out or os.path.join(RESULTS_DIR, f"baseline_{datetime.now():%Y%m%d_%H%M}{tag}")
    todo = len(jobs) - len(done_keys(os.path.join(out_dir, "raw.jsonl")))
    tin, tout, cost = estimate([j for j in jobs], args.model)
    n_orig = sum(j["variant"] == "orig" for j in jobs)
    print(f"시험지: {len(baskets)}개 바구니 (상태: {meta.get('status', '?')}) / 조건 {', '.join(args.conditions)} / 모델 {args.model}")
    print("바구니: " + ", ".join(f"{b['id']}({B.DIFFICULTY[b['difficulty']]})" for b in baskets))
    print(f"호출: 전체 {len(jobs)} (원래 순서 {n_orig} = 바구니 × 조건 × temperature {args.temps} × 반복 {args.repeats}"
          f" [+기준], 섞은 순서 {len(jobs) - n_orig}) / 이번에 할 것 {todo}")
    print(f"예상 토큰: 입력 약 {tin:,} · 출력 약 {tout:,} → 예상 비용 약 "
          + (f"${cost * todo / max(len(jobs), 1):.2f} (단가 {PRICES[args.model]} USD/1M, 추정)" if cost is not None else "? (단가 모름)"))
    print(f"결과: {os.path.relpath(out_dir)}")
    if todo == 0:
        print("할 호출이 없습니다.")
        return out_dir
    if not args.yes and input("실행할까요? [y/N] > ").strip().lower() != "y":
        sys.exit("취소했습니다.")

    key = planner.load_api_key()
    if not key:
        sys.exit(f"OpenAI 키 없음 ({os.path.normpath(planner.ENV_PATH)} 또는 OPENAI_API_KEY)")
    from openai import OpenAI
    client = OpenAI(api_key=key, timeout=args.timeout, max_retries=3)    # 실험은 일시 오류(429 등)를 재시도
    problem = check_model(client, args.model)
    if problem:
        sys.exit(f"모델 {args.model} 을(를) 쓸 수 없습니다: {problem}\n  이 키로 조회되는 모델: {', '.join(list_models(client)) or '?'}")
    os.makedirs(out_dir, exist_ok=True)
    write_config(out_dir, args, meta, baskets, len(jobs))
    t0 = time.monotonic()
    n = run(jobs, out_dir, client, args.model, args.timeout, args.workers)
    print(f"완료: {n}개 호출, {time.monotonic() - t0:.0f}초 → {os.path.relpath(os.path.join(out_dir, 'raw.jsonl'))}")
    print(f"평가: python3 -m packing_planner.experiments.evaluate {os.path.relpath(out_dir)}")
    return out_dir


if __name__ == "__main__":
    main()
