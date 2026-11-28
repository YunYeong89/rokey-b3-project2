"""기준 성능 실험 평가 — raw.jsonl + 시험지 → summary.csv, report.html (API 호출 없음)

  python3 -m packing_planner.experiments.evaluate packing_planner/experiments/results/baseline_<날짜>

지표 (원래 입력 순서 응답 기준, 조건 × temperature 별):
  형식 오류율    API 오류 / JSON 오류 / 없는 상품 / 빠짐(주문한 상품이 아예 없음) / 개수 틀림 — 하나라도 있으면 형식 오류
  쌍 위반율      형식이 맞는 응답에서, 시험지 must_before [a, b] 중 어긴 쌍의 비율 (a 의 마지막이 b 의 처음보다 뒤면 어김)
  바구니 통과율  형식이 맞고 어긴 쌍이 0 인 응답의 비율 (형식 오류는 실패) — 난이도별로도
  일관성        같은 바구니 · 조건 · temperature 의 반복들 중 가장 많이 나온 순서의 비율, 반복끼리의 평균 쌍 불일치
  입력 순서 민감도  원래 순서와 섞은 순서들(temperature = 섞기 temperature, 반복 0)의 결과가 하나라도 다른 바구니 비율
  사람 일치율    test_baskets_blank.jsonl 이 채워져 있으면, 두 사람 must_before 의 쌍 일치 (Jaccard) · 반대로 적은 쌍
"""
import argparse
import csv
import html
import json
import os
from collections import Counter, defaultdict
from itertools import combinations

from . import baskets as B
from .run_baseline import PRICES

FORMAT_KINDS = ("api_error", "json_error", "unknown_item", "missing", "count_wrong")
FORMAT_NAMES = {"api_error": "API 오류", "json_error": "JSON 오류", "unknown_item": "없는 상품",
                "missing": "빠짐", "count_wrong": "개수 틀림"}
COND_NAMES = {"A_name_only": "A 이름만", "B_props_frame": "B 속성 + 목표", "C_props_rules": "C 속성 + 규칙 8개"}


# ------------------------------------------------------------------ 응답 하나
def parse_row(row, order):
    """→ {"seq": [pid] | None, "steps": [...], "format": None | 종류, "detail": 설명}"""
    if row.get("error") or row.get("raw_response") is None:
        return {"seq": None, "steps": [], "format": "api_error", "detail": row.get("error") or "응답 없음"}
    try:
        data = json.loads(row["raw_response"])
        steps = [{"product_id": str(s["product_id"]), "reason": str(s.get("reason", ""))} for s in data["steps"]]
    except (ValueError, KeyError, TypeError) as e:
        return {"seq": None, "steps": [], "format": "json_error", "detail": f"{type(e).__name__}: {e}"}
    seq = [s["product_id"] for s in steps]
    got, want = Counter(seq), Counter(order)
    unknown = sorted(set(got) - set(want))
    missing = sorted(p for p in want if got[p] == 0)
    wrong = sorted(p for p in want if got[p] and got[p] != want[p])
    kind = "unknown_item" if unknown else "missing" if missing else "count_wrong" if wrong else None
    detail = "; ".join(x for x in (f"없는 상품 {unknown}" if unknown else "", f"빠짐 {missing}" if missing else "",
                                   f"개수 틀림 {[(p, got[p], want[p]) for p in wrong]}" if wrong else "") if x)
    return {"seq": seq, "steps": steps, "format": kind, "detail": detail}


def violated_pairs(seq, must_before):
    """[a, b] = a 전부가 b 전부보다 먼저. 둘 다 순서에 있는 쌍만 본다 → 어긴 쌍 목록"""
    first, last = {}, {}
    for i, p in enumerate(seq):
        first.setdefault(p, i)
        last[p] = i
    return [(a, b) for a, b in must_before if a in first and b in first and last[a] > first[b]]


def pair_disagreement(s1, s2):
    """두 순서에서 (서로 다른 상품 쌍의) 앞뒤가 다른 비율 — 같은 상품 여러 개는 처음 위치로. 비교할 쌍이 없으면 0"""
    f1 = {p: s1.index(p) for p in dict.fromkeys(s1)}
    f2 = {p: s2.index(p) for p in dict.fromkeys(s2)}
    common = sorted(set(f1) & set(f2))
    pairs = list(combinations(common, 2))
    if not pairs:
        return 0.0
    return sum((f1[a] < f1[b]) != (f2[a] < f2[b]) for a, b in pairs) / len(pairs)


def consistency(seqs):
    """반복 결과들 (형식 오류는 None) → (가장 많이 나온 순서의 비율, 형식이 맞는 반복끼리 평균 쌍 불일치 | None)"""
    if not seqs:
        return None, None
    keys = [tuple(s) if s is not None else ("<형식 오류>",) for s in seqs]
    modal = Counter(keys).most_common(1)[0][1] / len(keys)
    valid = [s for s in seqs if s is not None]
    pairs = list(combinations(valid, 2))
    dis = sum(pair_disagreement(a, b) for a, b in pairs) / len(pairs) if pairs else None
    return modal, dis


def human_agreement(baskets1, baskets2):
    """두 사람의 must_before 비교 → None (두 번째가 비어 있음) 또는 {"jaccard", "per_basket", "conflicts", "n"}"""
    b2 = {b["id"]: b for b in baskets2}
    if not any(b["must_before"] for b in baskets2):
        return None
    inter = union = 0
    per, conflicts = [], []
    for b in baskets1:
        other = b2.get(b["id"])
        if other is None:
            continue
        s1 = {tuple(p) for p in b["must_before"]}
        s2 = {tuple(p) for p in other["must_before"]}
        u = s1 | s2
        inter += len(s1 & s2)
        union += len(u)
        per.append({"id": b["id"], "jaccard": len(s1 & s2) / len(u) if u else 1.0, "only_1": sorted(s1 - s2),
                    "only_2": sorted(s2 - s1)})
        conflicts += [(b["id"], a, c) for a, c in s1 if (c, a) in s2]
    return {"jaccard": inter / union if union else 1.0, "per_basket": per, "conflicts": conflicts, "n": len(per)}


# ------------------------------------------------------------------ 전체
def evaluate(rows, baskets, shuffle_temp=0.0):
    by_id = {b["id"]: b for b in baskets}
    parsed = []
    for r in rows:
        b = by_id.get(r["basket_id"])
        if b is None:
            continue
        p = parse_row(r, b["order"])
        viol = violated_pairs(p["seq"], b["must_before"]) if p["format"] is None else []
        parsed.append({**r, **p, "violations": viol, "n_pairs": len(b["must_before"]),
                       "passed": p["format"] is None and not viol})

    groups = defaultdict(list)                      # (조건, temperature) → 원래 순서 응답
    for p in parsed:
        if p["variant"] == "orig":
            groups[(p["condition"], p["temperature"])].append(p)

    summary = []
    for (cond, temp), ps in sorted(groups.items()):
        n = len(ps)
        fmt = Counter(p["format"] for p in ps if p["format"])
        valid = [p for p in ps if p["format"] is None]
        pairs_total = sum(p["n_pairs"] for p in valid)
        pairs_bad = sum(len(p["violations"]) for p in valid)
        by_diff = defaultdict(list)
        for p in ps:
            by_diff[p["difficulty"]].append(p["passed"])
        reps = defaultdict(list)
        for p in ps:
            reps[p["basket_id"]].append(p["seq"] if p["format"] is None else None)
        cons = [consistency(v) for v in reps.values() if len(v) > 1]
        modal = [c[0] for c in cons if c[0] is not None]
        dis = [c[1] for c in cons if c[1] is not None]
        tin = sum(p.get("input_tokens") or 0 for p in ps)
        tout = sum(p.get("output_tokens") or 0 for p in ps)
        model = ps[0].get("model")
        price = PRICES.get(model)
        summary.append({
            "model": model, "condition": cond, "temperature": temp, "n_calls": n,
            "format_error_rate": sum(fmt.values()) / n, **{f"n_{k}": fmt.get(k, 0) for k in FORMAT_KINDS},
            "pair_violation_rate": pairs_bad / pairs_total if pairs_total else None,
            "basket_pass_rate": sum(p["passed"] for p in ps) / n,
            **{f"pass_{d}": (sum(v) / len(v) if (v := by_diff.get(d)) else None) for d in B.DIFFICULTY},
            "consistency_modal_share": sum(modal) / len(modal) if modal else None,
            "consistency_pair_disagreement": sum(dis) / len(dis) if dis else None,
            "mean_seconds": sum(p.get("seconds") or 0 for p in ps) / n,
            "input_tokens": tin, "output_tokens": tout,
            "cost_usd": (tin * price[0] + tout * price[1]) / 1e6 if price else None,
        })

    # 입력 순서 민감도: (바구니, 조건) 별 원래 순서(반복 0) vs 섞은 순서들 — temperature = shuffle_temp
    sens = defaultdict(dict)
    for p in parsed:
        if p["temperature"] == shuffle_temp and p["repeat"] == 0:
            sens[(p["basket_id"], p["condition"])][p["variant"]] = p
    sensitivity = defaultdict(lambda: {"n": 0, "differs": 0, "dis": []})
    sens_rows = []
    for (bid, cond), vs in sorted(sens.items()):
        if "orig" not in vs or len(vs) < 2:
            continue
        keys = {v: (tuple(p["seq"]) if p["format"] is None else ("<형식 오류>",)) for v, p in vs.items()}
        differs = len(set(keys.values())) > 1
        s = sensitivity[cond]
        s["n"] += 1
        s["differs"] += differs
        o = vs["orig"]
        for v, p in vs.items():
            if v != "orig" and o["format"] is None and p["format"] is None:
                s["dis"].append(pair_disagreement(o["seq"], p["seq"]))
        sens_rows.append({"basket_id": bid, "condition": cond, "differs": differs, "n_distinct": len(set(keys.values())),
                          "passed": {v: p["passed"] for v, p in vs.items()}})
    sensitivity = {c: {"n_baskets": s["n"], "differs_rate": s["differs"] / s["n"] if s["n"] else None,
                       "mean_pair_disagreement": sum(s["dis"]) / len(s["dis"]) if s["dis"] else None}
                   for c, s in sensitivity.items()}
    for row in summary:
        row["input_order_sensitivity"] = (sensitivity.get(row["condition"]) or {}).get("differs_rate") \
            if row["temperature"] == shuffle_temp else None

    # 실패 사례: 형식이 맞는데 쌍을 많이 어긴 응답 (같은 바구니 · 조건 · 순서는 한 번만, 몇 번 나왔는지 표시)
    seen = {}
    for p in parsed:
        if p["variant"] != "orig" or p["format"] is not None or not p["violations"]:
            continue
        k = (p["basket_id"], p["condition"], tuple(p["seq"]))
        if k in seen:
            seen[k]["count"] += 1
            seen[k]["temps"].add(p["temperature"])
            continue
        seen[k] = {**p, "count": 1, "temps": {p["temperature"]}}
    failures = sorted(seen.values(), key=lambda p: (-len(p["violations"]) / max(p["n_pairs"], 1), -p["count"]))[:10]
    format_fails = [p for p in parsed if p["variant"] == "orig" and p["format"]][:10]
    return {"summary": summary, "sensitivity": sensitivity, "sensitivity_rows": sens_rows,
            "failures": failures, "format_failures": format_fails, "parsed": parsed}


# ------------------------------------------------------------------ 출력
SUMMARY_FIELDS = ["model", "condition", "temperature", "n_calls", "format_error_rate", *[f"n_{k}" for k in FORMAT_KINDS],
                  "pair_violation_rate", "basket_pass_rate", *[f"pass_{d}" for d in B.DIFFICULTY],
                  "consistency_modal_share", "consistency_pair_disagreement", "input_order_sensitivity",
                  "mean_seconds", "input_tokens", "output_tokens", "cost_usd"]


def write_csv(path, summary):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for row in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k in SUMMARY_FIELDS})


def pct(x):
    return "—" if x is None else f"{x * 100:.0f}%"


def _money(x):
    return "—" if x is None else f"${x:.3f}"


def _bars(rows, value_key, label_fn, title, color="var(--acc)"):
    """가로 막대 그래프 (inline SVG) — 값은 0~1"""
    h, gap, lw, bw = 22, 8, 170, 360
    height = len(rows) * (h + gap) + 30
    out = [f'<figure><figcaption>{html.escape(title)}</figcaption>'
           f'<svg viewBox="0 0 {lw + bw + 60} {height}" width="100%" role="img" aria-label="{html.escape(title)}">']
    for i, r in enumerate(rows):
        y = 10 + i * (h + gap)
        v = r.get(value_key)
        w = 0 if v is None else bw * max(0.0, min(1.0, v))
        out.append(f'<text x="{lw - 8}" y="{y + h * 0.7}" text-anchor="end" class="lb">{html.escape(label_fn(r))}</text>'
                   f'<rect x="{lw}" y="{y}" width="{bw}" height="{h}" rx="4" class="track"/>'
                   f'<rect x="{lw}" y="{y}" width="{w:.1f}" height="{h}" rx="4" fill="{color}"/>'
                   f'<text x="{lw + bw + 8}" y="{y + h * 0.7}" class="val">{pct(v)}</text>')
    out.append("</svg></figure>")
    return "".join(out)


def _diff_chart(summary):
    """난이도별 통과율 — 조건 × temperature 마다 한 줄, 난이도 5칸"""
    diffs = list(B.DIFFICULTY)
    cw, lw, h, gap = 92, 190, 22, 8
    height = len(summary) * (h + gap) + 40
    out = [f'<figure><figcaption>난이도별 바구니 통과율</figcaption><svg viewBox="0 0 {lw + cw * len(diffs) + 10} {height}" width="100%" role="img" aria-label="난이도별 통과율">']
    for j, d in enumerate(diffs):
        out.append(f'<text x="{lw + j * cw + cw / 2}" y="14" text-anchor="middle" class="lb">{B.DIFFICULTY[d]}</text>')
    for i, r in enumerate(summary):
        y = 24 + i * (h + gap)
        out.append(f'<text x="{lw - 8}" y="{y + h * 0.7}" text-anchor="end" class="lb">{html.escape(_label(r))}</text>')
        for j, d in enumerate(diffs):
            v = r.get(f"pass_{d}")
            op = 0.12 if v is None else 0.15 + 0.85 * v
            out.append(f'<rect x="{lw + j * cw + 3}" y="{y}" width="{cw - 6}" height="{h}" rx="4" fill="var(--acc)" fill-opacity="{op:.2f}"/>'
                       f'<text x="{lw + j * cw + cw / 2}" y="{y + h * 0.7}" text-anchor="middle" class="cell">{pct(v)}</text>')
    out.append("</svg></figure>")
    return "".join(out)


def _label(r):
    return f"{COND_NAMES.get(r['condition'], r['condition'])} · t={r['temperature']:g}"


def write_report(path, res, cfg, meta, baskets, names, agreement):
    name = lambda pid: names.get(pid, pid)
    S = res["summary"]
    esc = html.escape
    rows = "".join(
        f"<tr><td>{esc(_label(r))}</td><td class=n>{r['n_calls']}</td><td class=n>{pct(r['format_error_rate'])}</td>"
        f"<td class=n>{pct(r['pair_violation_rate'])}</td><td class=n><b>{pct(r['basket_pass_rate'])}</b></td>"
        f"<td class=n>{pct(r['consistency_modal_share'])}</td><td class=n>{pct(r['consistency_pair_disagreement'])}</td>"
        f"<td class=n>{pct(r['input_order_sensitivity'])}</td><td class=n>{r['mean_seconds']:.1f}s</td>"
        f"<td class=n>{_money(r['cost_usd'])}</td></tr>" for r in S)
    fmt_rows = "".join(
        f"<tr><td>{esc(_label(r))}</td>" + "".join(f"<td class=n>{r[f'n_{k}']}</td>" for k in FORMAT_KINDS) + "</tr>" for r in S)
    diff_rows = "".join(
        f"<tr><td>{esc(_label(r))}</td>" + "".join(f"<td class=n>{pct(r.get(f'pass_{d}'))}</td>" for d in B.DIFFICULTY) + "</tr>" for r in S)
    sens = "".join(f"<tr><td>{esc(COND_NAMES.get(c, c))}</td><td class=n>{s['n_baskets']}</td><td class=n>{pct(s['differs_rate'])}</td>"
                   f"<td class=n>{pct(s['mean_pair_disagreement'])}</td></tr>" for c, s in sorted(res["sensitivity"].items()))

    def fail_card(p):
        reasons = {s["product_id"]: s["reason"] for s in p["steps"]}
        involved = dict.fromkeys(x for pair in p["violations"] for x in pair)
        return (f"<div class=card><div class=hd><code>{esc(p['basket_id'])}</code> · {esc(B.DIFFICULTY.get(p['difficulty'], ''))} · "
                f"{esc(COND_NAMES.get(p['condition'], p['condition']))} · t={', '.join(f'{t:g}' for t in sorted(p['temps']))} · "
                f"같은 순서 {p['count']}회 · 어긴 쌍 {len(p['violations'])}/{p['n_pairs']}</div>"
                f"<p><b>LLM 순서</b> {' → '.join(esc(name(x)) for x in p['seq'])}</p>"
                f"<p><b>어긴 쌍</b> " + ", ".join(f"<span class=bad>{esc(name(a))} 가 {esc(name(b))} 보다 먼저여야 함</span>" for a, b in p["violations"]) + "</p>"
                "<ul>" + "".join(f"<li><b>{esc(name(x))}</b>: {esc(reasons.get(x, ''))}</li>" for x in involved) + "</ul></div>")

    fails = "".join(fail_card(p) for p in res["failures"]) or "<p>쌍을 어긴 응답이 없습니다.</p>"
    ffails = "".join(f"<tr><td><code>{esc(p['basket_id'])}</code></td><td>{esc(_label(p))}</td><td>{esc(FORMAT_NAMES[p['format']])}</td>"
                     f"<td>{esc(p['detail'])}</td></tr>" for p in res["format_failures"])
    if agreement is None:
        agree = "<p class=sub>test_baskets_blank.jsonl 이 아직 비어 있어 계산하지 않았습니다 (두 번째 사람이 must_before 를 채우면 다시 평가).</p>"
    else:
        agree = (f"<p>바구니 {agreement['n']}개, 쌍 일치(Jaccard) <b>{pct(agreement['jaccard'])}</b>, 서로 반대로 적은 쌍 {len(agreement['conflicts'])}개</p>"
                 + ("<ul>" + "".join(f"<li><code>{esc(b)}</code>: 1번은 {esc(name(a))} → {esc(name(c))}, 2번은 반대</li>" for b, a, c in agreement["conflicts"]) + "</ul>" if agreement["conflicts"] else ""))
    warn = "" if meta.get("status") == "검수 완료" else (
        f"<div class=warn>⚠️ 시험지 상태: <b>{esc(meta.get('status', '?'))}</b> — must_before 가 사람 검수 전 초안이라 "
        "점수는 파이프라인 확인용입니다.</div>")
    a = cfg.get("args", {})
    doc = f"""<!doctype html><html lang=ko><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>LLM 포장 순서 기준 성능 — {esc(os.path.basename(os.path.dirname(path)))}</title>
<style>
:root{{--bg:#fafaf8;--card:#fff;--ink:#1d1f23;--sub:#5b616b;--line:#e3e4e0;--acc:#0f766e;--bad:#b42318;--warn:#fdf3e4;--code:#f1f1ee}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15171a;--card:#1d2024;--ink:#e8e9eb;--sub:#a0a6b0;--line:#30343a;--acc:#5eead4;--bad:#f87171;--warn:#33280f;--code:#262a2f}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
.wrap{{max-width:1000px;margin:0 auto;padding:36px 20px 80px}} h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:19px;margin:40px 0 10px}}
.sub{{color:var(--sub)}} table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);font-size:13.5px;margin:8px 0}}
th,td{{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:var(--code);font-weight:600}}
td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} code{{background:var(--code);padding:1px 5px;border-radius:4px;font-size:12.5px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:10px 0}} .card p{{margin:4px 0}}
.hd{{font-size:13px;color:var(--sub)}} .bad{{color:var(--bad)}} .warn{{background:var(--warn);padding:10px 14px;border-radius:8px;margin:14px 0}}
figure{{margin:14px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}} figcaption{{font-weight:600;margin-bottom:6px}}
svg .lb,svg .val,svg .cell{{font-size:12px;fill:var(--ink)}} svg .track{{fill:var(--code)}}
</style></head><body><div class=wrap>
<h1>LLM 포장 순서 — 프롬프트만 쓴 기준 성능</h1>
<p class=sub>모델 {esc(str(a.get('model')))} · 바구니 {len(baskets)}개 · 조건 {esc(', '.join(COND_NAMES.get(c, c) for c in a.get('conditions', [])))} ·
temperature {esc(str(a.get('temps')))} × 반복 {a.get('repeats')} · 섞은 입력 {a.get('shuffles')}가지 (t={a.get('shuffle_temp')}) · 실행 {esc(cfg.get('time', '?'))}</p>
{warn}
<p class=sub>코드의 확인 · 대체는 끄고 LLM 원본 순서를 채점했습니다. 쌍 위반율은 형식이 맞는 응답만, 통과율은 형식 오류를 실패로 셉니다.
일관성: 같은 바구니 · 조건 · temperature 반복 중 가장 많이 나온 순서의 비율(높을수록 일관) / 반복끼리 상품 쌍 앞뒤가 다른 비율(낮을수록 일관).</p>

<h2>요약</h2>
<table><tr><th>조건 · temperature</th><th>호출</th><th>형식 오류</th><th>쌍 위반</th><th>바구니 통과</th><th>같은 순서 비율</th><th>반복 간 불일치</th><th>입력 순서 민감도</th><th>평균 시간</th><th>비용(추정)</th></tr>{rows}</table>
{_bars(S, "basket_pass_rate", _label, "바구니 통과율 (높을수록 좋음)")}
{_bars(S, "pair_violation_rate", _label, "쌍 위반율 (낮을수록 좋음)", "var(--bad)")}

<h2>난이도별 통과율</h2>
<table><tr><th>조건 · temperature</th>{''.join(f'<th>{v}</th>' for v in B.DIFFICULTY.values())}</tr>{diff_rows}</table>
{_diff_chart(S)}

<h2>형식 오류 내역 (건수)</h2>
<table><tr><th>조건 · temperature</th>{''.join(f'<th>{FORMAT_NAMES[k]}</th>' for k in FORMAT_KINDS)}</tr>{fmt_rows}</table>
{('<table><tr><th>바구니</th><th>조건</th><th>종류</th><th>내용</th></tr>' + ffails + '</table>') if ffails else ''}

<h2>입력 순서 민감도 (t={a.get('shuffle_temp')})</h2>
<p class=sub>원래 순서 + 섞은 순서 {a.get('shuffles')}가지의 결과가 하나라도 다르면 "다름". 쌍 불일치는 원래 순서 결과와 비교.</p>
<table><tr><th>조건</th><th>바구니</th><th>결과가 다른 바구니</th><th>원래 순서 대비 쌍 불일치</th></tr>{sens}</table>

<h2>사람 두 명의 must_before 일치</h2>{agree}

<p><a href="details.html">바구니별 결과 보기 (details.html) →</a></p>
<h2>실패 사례 상위 {len(res['failures'])}개</h2>
<p class=sub>형식은 맞지만 어긴 쌍의 비율이 큰 순서. 같은 바구니 · 조건 · 순서는 한 번만 보여 주고 몇 번 나왔는지 표시.</p>
{fails}
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def write_details(path, res, baskets, names, meta):
    """바구니마다: 넣은 주문 · 정답 쌍 → 조건 × temperature 별로 나온 순서 (몇 번, 통과, 어긴 쌍, 이유)"""
    esc = html.escape
    name = lambda pid: names.get(pid, pid)
    by_b = defaultdict(list)
    for p in res["parsed"]:
        by_b[p["basket_id"]].append(p)
    conds = [c for c in COND_NAMES if any(p["condition"] == c for p in res["parsed"])]

    def seq_text(seq):
        return " → ".join(esc(name(x)) for x in seq)

    def outcome_rows(ps):
        """같은 순서끼리 묶어 한 줄씩 (형식 오류는 내용별로)"""
        groups = {}
        for p in ps:
            k = ("ok", tuple(p["seq"])) if p["format"] is None else ("fmt", p["format"], p["detail"])
            groups.setdefault(k, []).append(p)
        out = []
        for k, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            p = g[0]
            cnt = f"{len(g)}/{len(ps)}"
            if p["format"] is not None:
                out.append(f"<tr class=fail><td class=n>{cnt}</td><td>✗ 형식 오류</td><td colspan=2>{esc(FORMAT_NAMES[p['format']])}: {esc(p['detail'])}</td></tr>")
                continue
            ok = "✓ 통과" if p["passed"] else f"✗ {len(p['violations'])}쌍 어김"
            bad = ", ".join(f"{esc(name(a))} → {esc(name(b))}" for a, b in p["violations"]) or "—"
            reasons = "".join(f"<li><b>{esc(name(s['product_id']))}</b> {esc(s['reason'])}</li>" for s in p["steps"])
            out.append(f"<tr class={'pass' if p['passed'] else 'fail'}><td class=n>{cnt}</td><td>{ok}</td>"
                       f"<td>{seq_text(p['seq'])}<details><summary>LLM 이 쓴 이유</summary><ol>{reasons}</ol></details></td>"
                       f"<td>{bad}</td></tr>")
        return "".join(out)

    index, sections = [], []
    for b in baskets:
        ps = by_b.get(b["id"], [])
        if not ps:
            continue
        cells = []
        for c in conds:
            orig = [p for p in ps if p["condition"] == c and p["variant"] == "orig"]
            rate = sum(p["passed"] for p in orig) / len(orig) if orig else None
            cls = "" if rate is None else "good" if rate == 1 else "bad" if rate == 0 else "mid"
            cells.append(f"<td class='n {cls}'>{pct(rate)}</td>")
        order = ", ".join(f"{esc(name(p))}×{n}" if n > 1 else esc(name(p)) for p, n in b["order"].items())
        index.append(f"<tr><td><a href='#{esc(b['id'])}'><code>{esc(b['id'])}</code></a></td><td>{esc(B.DIFFICULTY.get(b['difficulty'], ''))}</td>"
                     f"<td>{order}</td>{''.join(cells)}</tr>")
        must = "".join(f"<li>{esc(name(a))} → {esc(name(c))}</li>" for a, c in b["must_before"]) or "<li>—</li>"
        free = ", ".join(f"{esc(name(a))} ~ {esc(name(c))}" for a, c in b["free"]) or "—"
        body = []
        for c in conds:
            for t in sorted({p["temperature"] for p in ps if p["condition"] == c and p["variant"] == "orig"}):
                g = [p for p in ps if p["condition"] == c and p["temperature"] == t and p["variant"] == "orig"]
                body.append(f"<tr class=grp><th colspan=4>{esc(COND_NAMES.get(c, c))} · temperature {t:g} · 원래 입력 순서 ({len(g)}회)</th></tr>" + outcome_rows(g))
            sh = [p for p in ps if p["condition"] == c and p["variant"] != "orig"]
            if sh:
                order_note = " / ".join(f"{esc(p['variant'])}: " + ", ".join(esc(name(x)) for x in p.get("input_order", [])) for p in sh)
                body.append(f"<tr class=grp><th colspan=4>{esc(COND_NAMES.get(c, c))} · 섞은 입력 순서 {len(sh)}가지 "
                            f"<span class=sub>({order_note})</span></th></tr>" + outcome_rows(sh))
        sections.append(f"<section id='{esc(b['id'])}'><h2><code>{esc(b['id'])}</code> {esc(B.DIFFICULTY.get(b['difficulty'], ''))}</h2>"
                        f"<div class=meta><div><b>주문</b> (LLM 에 들어간 원래 순서) {order}</div>"
                        f"<div><b>먼저 담아야 함</b><ul>{must}</ul></div><div><b>상관없음</b> {free}</div>"
                        f"<div class=sub>{esc(b.get('note', ''))}</div></div>"
                        f"<table><tr><th>횟수</th><th>결과</th><th>LLM 순서</th><th>어긴 쌍</th></tr>{''.join(body)}</table>"
                        f"<p><a href='#top'>↑ 목록</a></p></section>")
    warn = "" if meta.get("status") == "검수 완료" else f"<div class=warn>⚠️ 시험지 상태: <b>{esc(meta.get('status', '?'))}</b> — 정답 쌍이 검수 전 초안입니다.</div>"
    doc = f"""<!doctype html><html lang=ko><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>바구니별 결과</title><style>
:root{{--bg:#fafaf8;--card:#fff;--ink:#1d1f23;--sub:#5b616b;--line:#e3e4e0;--acc:#0f766e;--good:#e8f5ec;--bad:#fdecea;--mid:#fdf3e4;--code:#f1f1ee;--grp:#eef4f3}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15171a;--card:#1d2024;--ink:#e8e9eb;--sub:#a0a6b0;--line:#30343a;--acc:#5eead4;--good:#163020;--bad:#3a1c1c;--mid:#33280f;--code:#262a2f;--grp:#1a2a28}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.6 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
.wrap{{max-width:1050px;margin:0 auto;padding:32px 20px 80px}} h1{{font-size:24px;margin:0 0 6px}} h2{{font-size:18px;margin:36px 0 8px}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);font-size:13.5px;margin:8px 0}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:var(--code);font-weight:600}}
tr.grp th{{background:var(--grp);font-weight:600}} tr.pass td:nth-child(2){{color:var(--acc);font-weight:600}} tr.fail td:nth-child(2){{color:#b42318;font-weight:600}}
td.n{{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}} td.good{{background:var(--good)}} td.bad{{background:var(--bad)}} td.mid{{background:var(--mid)}}
code{{background:var(--code);padding:1px 5px;border-radius:4px}} .sub{{color:var(--sub);font-weight:400}} .meta{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}}
.meta ul{{margin:2px 0 4px 18px;padding:0}} details summary{{cursor:pointer;color:var(--sub);font-size:12.5px}} details ol{{margin:4px 0 0 18px;padding:0}}
.warn{{background:var(--mid);padding:10px 14px;border-radius:8px;margin:12px 0}} a{{color:var(--acc)}}
</style></head><body><div class=wrap id=top>
<h1>바구니별 결과</h1>
<p class=sub>통과 = 주문한 상품이 개수만큼 정확히 들어 있고(형식), 시험지의 "먼저 담아야 함" 쌍을 하나도 어기지 않음.
[A → B] 는 A 가 여러 개면 A 전부가 B 의 처음보다 먼저여야 함. "상관없음"과 표에 없는 쌍은 채점하지 않음.</p>
{warn}
<table><tr><th>바구니</th><th>난이도</th><th>주문</th>{''.join(f'<th>{esc(COND_NAMES[c])}<br><span class=sub>원래 순서 통과율</span></th>' for c in conds)}</tr>{''.join(index)}</table>
{''.join(sections)}
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def load_rows(run_dir):
    with open(os.path.join(run_dir, "raw.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner.experiments.evaluate")
    ap.add_argument("run_dir")
    ap.add_argument("--baskets", default=None, help="시험지 (기본: 실행할 때 쓴 파일 — config.json 의 baskets_file)")
    ap.add_argument("--blank", default=None, help="두 번째 사람이 채운 시험지 (기본: 시험지 이름_blank.jsonl)")
    args = ap.parse_args(argv)
    cfg_path = os.path.join(args.run_dir, "config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
    baskets_file = args.baskets or (os.path.join(B.HERE, cfg["baskets_file"]) if cfg.get("baskets_file") else B.BASKETS_FILE)
    args.blank = args.blank or B.paths_for(baskets_file)["blank"]
    meta, baskets = B.load(baskets_file)
    ids = set(cfg.get("baskets") or [b["id"] for b in baskets])
    baskets = [b for b in baskets if b["id"] in ids]
    res = evaluate(load_rows(args.run_dir), baskets, shuffle_temp=(cfg.get("args") or {}).get("shuffle_temp", 0.0))
    agreement = None
    if os.path.exists(args.blank):
        agreement = human_agreement(baskets, [b for b in B.load(args.blank)[1] if b["id"] in ids])
    try:
        names = B.product_names()
    except Exception:
        names = {}
    write_csv(os.path.join(args.run_dir, "summary.csv"), res["summary"])
    write_report(os.path.join(args.run_dir, "report.html"), res, cfg, meta, baskets, names, agreement)
    write_details(os.path.join(args.run_dir, "details.html"), res, baskets, names, meta)
    print(f"{'조건 · t':<22} {'호출':>4} {'형식오류':>6} {'쌍위반':>6} {'통과':>6} {'같은순서':>6} {'민감도':>6}")
    for r in res["summary"]:
        print(f"{_label(r):<22} {r['n_calls']:>5} {pct(r['format_error_rate']):>7} {pct(r['pair_violation_rate']):>7} "
              f"{pct(r['basket_pass_rate']):>7} {pct(r['consistency_modal_share']):>7} {pct(r['input_order_sensitivity']):>7}")
    print(f"→ {os.path.relpath(os.path.join(args.run_dir, 'report.html'))}, details.html (바구니별), summary.csv")
    return res


if __name__ == "__main__":
    main()
