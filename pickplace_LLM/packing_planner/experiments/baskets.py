"""시험지 (test_baskets.jsonl) 읽기 · 확인 · 사람이 보는 표 만들기

  한 줄 = 바구니 하나: {"id", "order": {pid: 개수}, "must_before": [[a, b], ...], "free": [[a, b], ...], "difficulty", "note"}
    must_before [a, b] : a 를 b 보다 먼저 담아야 함 (같은 상품 여러 개면 a 전부가 b 전부보다 먼저)
    free        [a, b] : 순서 상관없음 (채점하지 않음 — 사람이 일부러 비워 둔 쌍이라는 표시)
  맨 위 줄 {"_meta": {...}} 은 검수 상태 등 설명 (바구니가 아님)

  python3 -m packing_planner.experiments.baskets check              # 형식 · 상품 id · 쌍 확인
  python3 -m packing_planner.experiments.baskets review             # test_baskets_review.md 다시 만들기
  python3 -m packing_planner.experiments.baskets blank [--force]    # must_before 를 비운 test_baskets_blank.jsonl
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASKETS_FILE = os.path.join(HERE, "test_baskets.jsonl")
BLANK_FILE = os.path.join(HERE, "test_baskets_blank.jsonl")
REVIEW_FILE = os.path.join(HERE, "test_baskets_review.md")
EXTRA_FILE = os.path.join(HERE, "products_extra.json")

DIFFICULTY = {"easy": "쉬움", "medium": "보통", "conflict": "충돌", "many": "많음", "new": "새 상품"}


def paths_for(path):
    """시험지 파일 → 같은 이름의 검수표 · blank (test_baskets.jsonl → test_baskets_review.md, test_baskets_blank.jsonl)"""
    stem = os.path.splitext(os.path.abspath(path))[0]
    return {"review": stem + "_review.md", "blank": stem + "_blank.jsonl"}


def load(path=BASKETS_FILE):
    """→ (meta, [바구니])"""
    meta, baskets = {}, []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "_meta" in row:
                meta = row["_meta"]
                continue
            row.setdefault("must_before", [])
            row.setdefault("free", [])
            row["_line"] = n
            baskets.append(row)
    return meta, baskets


def save(path, meta, baskets):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for b in baskets:
            row = {k: b[k] for k in ("id", "order", "must_before", "free", "difficulty", "note") if k in b}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_extra(path=EXTRA_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["products"]


def check(baskets, known_ids):
    """문제 목록 (비면 통과)"""
    problems, seen = [], set()
    for b in baskets:
        bid = b.get("id")
        where = f"{bid} (줄 {b.get('_line')})"
        if not bid or bid in seen:
            problems.append(f"{where}: id 가 없거나 겹침")
        seen.add(bid)
        if b.get("difficulty") not in DIFFICULTY:
            problems.append(f"{where}: difficulty 는 {list(DIFFICULTY)} 중 하나")
        order = b.get("order") or {}
        for pid, n in order.items():
            if pid not in known_ids:
                problems.append(f"{where}: 모르는 상품 {pid}")
            if not isinstance(n, int) or n < 1:
                problems.append(f"{where}: {pid} 개수가 1 이상 정수가 아님")
        pairs = {}
        for key in ("must_before", "free"):
            for pair in b.get(key, []):
                if len(pair) != 2 or pair[0] == pair[1] or any(p not in order for p in pair):
                    problems.append(f"{where}: {key} {pair} — 주문에 있는 서로 다른 두 상품이어야 함")
                    continue
                k = frozenset(pair)
                if k in pairs:
                    problems.append(f"{where}: {pair} 가 {pairs[k]} 에 이미 있음 (한 쌍은 한 번만)")
                pairs[k] = key
        must = [tuple(p) for p in b.get("must_before", []) if len(p) == 2]
        if _has_cycle(must):
            problems.append(f"{where}: must_before 에 순환이 있음 (a→b→…→a)")
    return problems


def _has_cycle(pairs):
    graph = {}
    for a, b in pairs:
        graph.setdefault(a, set()).add(b)
    state = {}

    def visit(n):
        state[n] = 1
        for m in graph.get(n, ()):
            if state.get(m) == 1 or (m not in state and visit(m)):
                return True
        state[n] = 2
        return False

    return any(n not in state and visit(n) for n in list(graph))


def render_review(meta, baskets, names, filename="test_baskets.jsonl"):
    """사람이 고치기 쉬운 표 (바구니마다 한 줄)"""
    name = lambda pid: names.get(pid, pid)
    lines = [
        f"# 시험지 검수표 ({filename})",
        "",
        f"> **상태: {meta.get('status', '?')}** — {meta.get('note', '')}",
        "",
        f"고치는 곳은 `{filename}` 입니다 (이 표는 `python3 -m packing_planner.experiments.baskets review --file ...` 로 다시 만듦).",
        "`A → B` = A 를 B 보다 먼저 담아야 함. `A ~ B` = 순서 상관없음(채점 안 함). 표에 없는 쌍도 채점하지 않습니다.",
        "",
        "| id | 난이도 | 주문 | 먼저 담아야 함 (must_before) | 상관없음 (free) | 메모 |",
        "|---|---|---|---|---|---|",
    ]
    for b in baskets:
        order = ", ".join(f"{name(p)}×{n}" if n > 1 else name(p) for p, n in b["order"].items())
        must = "<br>".join(f"{name(a)} → {name(c)}" for a, c in b["must_before"]) or "—"
        free = "<br>".join(f"{name(a)} ~ {name(c)}" for a, c in b["free"]) or "—"
        lines.append(f"| `{b['id']}` | {DIFFICULTY.get(b['difficulty'], b['difficulty'])} | {order} | {must} | {free} | {b.get('note', '')} |")
    counts = {}
    for b in baskets:
        counts[b["difficulty"]] = counts.get(b["difficulty"], 0) + 1
    lines += ["", "바구니 수: " + ", ".join(f"{DIFFICULTY[k]} {v}" for k, v in counts.items()) + f" (전체 {len(baskets)})", ""]
    return "\n".join(lines)


def product_names():
    """로봇 상품(products.json + config.NEW_PRODUCTS) + 실험용 상품 이름 — pickplace_sam3/config 만 읽음 (가벼움)"""
    root = os.path.abspath(os.path.join(HERE, "..", "..", "pickplace_sam3"))
    if root not in sys.path:
        sys.path.insert(0, root)
    import config
    with open(config.products_file(), encoding="utf-8") as f:
        products = json.load(f)["products"]
    names = {p["id"]: p["name"] for p in products + list(config.NEW_PRODUCTS) if "packing" in p}
    names.update({pid: p["name"] for pid, p in load_extra().items()})
    return names


def main():
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner.experiments.baskets")
    ap.add_argument("cmd", choices=["check", "review", "blank"])
    ap.add_argument("--file", default=BASKETS_FILE)
    ap.add_argument("--force", action="store_true", help="blank: 이미 있어도 덮어씀 (두 번째 사람이 적은 내용이 지워짐)")
    args = ap.parse_args()
    names = product_names()
    meta, baskets = load(args.file)
    problems = check(baskets, set(names))
    if args.cmd == "check":
        print("\n".join(problems) if problems else f"✅ {len(baskets)}개 바구니 문제 없음 (상태: {meta.get('status')})")
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("먼저 고칠 것:\n" + "\n".join(problems))
    out = paths_for(args.file)
    if args.cmd == "review":
        with open(out["review"], "w", encoding="utf-8") as f:
            f.write(render_review(meta, baskets, names, os.path.basename(args.file)))
        print(f"→ {os.path.relpath(out['review'])}")
    else:
        if os.path.exists(out["blank"]) and not args.force:
            sys.exit(f"{os.path.relpath(out['blank'])} 이 이미 있습니다 (두 번째 사람이 적은 내용이 있을 수 있음). 덮어쓰려면 --force")
        blank_meta = {"status": "두 번째 검수자용 — must_before 를 직접 채우세요",
                      "note": "test_baskets.jsonl 을 보지 말고 바구니마다 [먼저, 나중] 쌍을 적습니다. free · note 는 비워 둠 (첫 번째 사람의 답이 보이지 않게)"}
        save(out["blank"], blank_meta, [dict(b, must_before=[], free=[], note="") for b in baskets])   # 메모도 비움 (답이 보이지 않게)
        print(f"→ {os.path.relpath(out['blank'])}")


if __name__ == "__main__":
    main()
