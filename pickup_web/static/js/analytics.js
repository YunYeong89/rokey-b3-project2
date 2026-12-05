/* ================================================================
   관리자 📊 분석 (Analytics Dashboard)  - index.js 다음에 불러옴 ($, won, API, Server, toast, pad2 사용)
   서버가 집계한 결과(/api/analytics/*)만 받아 그림. 그래프는 static/vendor/chart.umd.min.js (Chart.js 4)
   - 탭을 바꾸거나 다시 그릴 때 이전 그래프를 모두 destroy (중복 표시·메모리 누수 방지)
   - 열려 있는 동안 10초마다 /api/analytics/version 만 확인하고, 값이 바뀌었을 때(주문 완료 등)만 다시 불러옴
   ================================================================ */
const Dash = (() => {
  // 탭 5개 (KPI 4개 + 그래프 2~3개) + 맨 끝 오프라인 실험
  const TABS = [
    ["overview", "오늘 운영"], ["sales", "판매 · 고객"], ["inventory", "재고"], ["recommendations", "추천"],
    ["robot", "로봇 · 포장"], ["experiments", "실험"]];
  // 탭마다 쓰는 필터 (오늘 운영은 정해진 기간: 오늘 / 최근 7일 / 누적, 실험은 결과 파일이라 필터 없음)
  const USES = {overview: ["source"], sales: ["range", "product", "category", "source"], inventory: ["range", "source"],
    recommendations: ["range", "product", "category", "source"], robot: ["range", "source"], experiments: []};
  const RANGES = [["today", "오늘"], ["7d", "최근 7일"], ["30d", "최근 30일"], ["all", "전체"], ["custom", "기간 지정"]];
  const POLL_MS = 10000;

  let tab = "overview", data = null, version = null, timer = null, seq = 0, opts = null, csv = null;
  const F = {range: "30d", start: "", end: "", product: "", category: "", source: "all"};
  const charts = new Map();

  // ---------------------------------------------------------- 공통 도우미
  const css = n => getComputedStyle(document.querySelector(".an-root") || document.documentElement).getPropertyValue(n).trim();
  const S = i => css(`--s${(i % 8) + 1}`);           // 범주 색 (고정 순서)
  const BRAND = () => css("--brand") || "#0f766e";
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const num = n => n == null ? "-" : Number(n).toLocaleString("ko-KR");
  const krw = n => n == null ? "-" : won(Math.round(n));
  const pct = (r, d = 1) => r == null ? "-" : (r * 100).toFixed(d) + "%";
  const sec = s => s == null ? "-" : s < 60 ? `${(+s).toFixed(1)}초` : `${Math.floor(s / 60)}분 ${Math.round(s % 60)}초`;
  const hms = t => {const d = new Date(t * 1000); return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`};
  const md = d => d && d.length >= 10 ? `${+d.slice(5, 7)}/${+d.slice(8, 10)}` : d;   // 2026-11-27 -> 11/27

  function destroyCharts() {charts.forEach(c => c.destroy()); charts.clear()}

  function kpi(label, value, opt = {}) {
    const na = value == null || value === "-";
    return `<div class="kpi ${opt.cls || ""}"><small>${label}</small>${na
      ? `<b class="na">${opt.na || "데이터 수집 중"}</b>` : `<b>${value}</b>`}${opt.sub ? `<span class="kx">${opt.sub}</span>` : ""}</div>`;
  }
  function collect(c) {   // {status: collecting | not_collected, reason, have, need}
    if (!c) return "";
    const nc = c.status === "not_collected";
    const meter = c.need ? `<div class="meter"><i style="width:${Math.min(100, Math.round((c.have || 0) / c.need * 100))}%"></i></div>
      <small>${c.have ?? 0} / ${c.need}</small>` : "";
    return `<div class="collect ${nc ? "nc" : ""}"><b>${nc ? "⛔ 미수집" : "⏳ 데이터 수집 중"}</b><div>${esc(c.reason)}${meter}</div></div>`;
  }
  const isOk = x => x && x.status === "ok";
  const panel = (title, body, sub = "", cls = "") =>
    `<div class="panel ${cls}"><div class="ph"><h3>${title}</h3>${sub ? `<span class="sub" style="color:var(--muted)">${sub}</span>` : ""}</div>${body}</div>`;
  const box = (id, cls = "") => `<div class="chart-box ${cls}"><canvas id="${id}" role="img"></canvas></div>`;
  const legend = items => `<div class="legend">${items.map(([name, color, dash]) =>
    `<span><i class="${dash ? "dash" : ""}" style="${dash ? `border-color:${color}` : `background:${color}`}"></i>${name}</span>`).join("")}</div>`;
  function table(head, rows, opt = {}) {
    if (!rows.length) return `<div class="empty">${opt.empty || "아직 데이터가 없어요"}</div>`;
    return `<div class="tscroll"><table><thead><tr>${head.map(h => `<th class="${h[1] || ""}">${h[0]}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(r => `<tr>${r.map((v, i) => `<td class="${head[i][1] || ""}">${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  // ---------------------------------------------------------- 그래프 (Chart.js)
  function base(extra = {}) {
    const grid = "#efeadf", muted = css("--muted") || "#6b736f";
    return {
      responsive: true, maintainAspectRatio: false, animation: {duration: 250},
      interaction: {mode: "index", intersect: false},
      plugins: {legend: {display: false}, tooltip: {backgroundColor: "#1f2a28", padding: 10, cornerRadius: 10,
        titleFont: {weight: "700"}, bodyFont: {size: 12}, callbacks: extra.tooltip || {}}},
      scales: {
        // callback 을 undefined 로 넘기면 Chart.js 기본 라벨(범주 이름)이 사라지고 번호(0, 1, 2 ...)가 나옴 -> 있을 때만 넣음
        x: {grid: {display: false}, border: {color: grid}, ticks: {color: muted, font: {size: 11}, maxRotation: 0, autoSkip: true,
          ...(extra.xTick ? {callback: extra.xTick} : {})}},
        y: {beginAtZero: true, grid: {color: grid}, border: {display: false},
          ticks: {color: muted, font: {size: 11}, precision: 0, ...(extra.yTick ? {callback: extra.yTick} : {})}}}};
  }
  function chart(id, type, labels, datasets, opt = {}) {
    const el = document.getElementById(id);
    if (!el || typeof Chart === "undefined") return;
    if (charts.has(id)) charts.get(id).destroy();
    const o = base(opt);
    if (opt.horizontal) {
      o.indexAxis = "y";
      o.interaction = {mode: "nearest", axis: "y", intersect: false};
      [o.scales.x, o.scales.y] = [o.scales.y, o.scales.x];
      delete o.scales.x.ticks.callback;
      delete o.scales.y.ticks.callback;
      if (opt.yTick) o.scales.x.ticks.callback = opt.yTick;
      o.scales.y.ticks.autoSkip = false;
    }
    if (opt.yMax != null) o.scales[opt.horizontal ? "x" : "y"].max = opt.yMax;
    if (opt.stacked) {o.scales.x.stacked = true; o.scales.y.stacked = true}
    const ds = datasets.map((d, i) => {
      const color = d.color || S(i);
      return type === "line"
        ? {borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: labels.length > 31 ? 0 : 3,
          pointHoverRadius: 5, tension: .25, spanGaps: true, borderDash: d.dash ? [6, 4] : undefined, ...d}
        : {backgroundColor: color, borderRadius: 4, borderSkipped: "start", maxBarThickness: 26,
          borderColor: css("--card") || "#fffdf8", borderWidth: opt.stacked ? {top: 2} : 0, ...d};
    });
    charts.set(id, new Chart(el, {type, data: {labels, datasets: ds}, options: o}));
  }
  function donut(id, labels, values, opt = {}) {
    const el = document.getElementById(id);
    if (!el || typeof Chart === "undefined") return;
    if (charts.has(id)) charts.get(id).destroy();
    const total = values.reduce((a, b) => a + b, 0);
    charts.set(id, new Chart(el, {type: "doughnut", data: {labels, datasets: [{data: values,
      backgroundColor: labels.map((_, i) => opt.colors ? opt.colors[i] : S(i)), borderColor: css("--card") || "#fff", borderWidth: 2}]},
      options: {responsive: true, maintainAspectRatio: false, cutout: "62%", animation: {duration: 250},
        plugins: {legend: {position: "right", labels: {boxWidth: 10, boxHeight: 10, font: {size: 12},
          generateLabels: c => c.data.labels.map((l, i) => ({text: `${l}  ${opt.fmt ? opt.fmt(values[i]) : num(values[i])} (${total ? Math.round(values[i] / total * 100) : 0}%)`,
            fillStyle: c.data.datasets[0].backgroundColor[i], strokeStyle: "transparent", index: i}))}},
          tooltip: {backgroundColor: "#1f2a28", callbacks: {label: c => ` ${c.label}: ${opt.fmt ? opt.fmt(c.raw) : num(c.raw)} (${total ? (c.raw / total * 100).toFixed(1) : 0}%)`}}}}}));
  }
  // 히트맵: 한 가지 색의 진하기 (HTML 표, 칸에 마우스를 올리면 값)
  function heatmap(rows, cols, values, opt = {}) {
    const flat = values.flat().filter(v => v != null), max = Math.max(1, ...flat);
    const cell = (v, r, c) => {
      if (v == null) return `<td class="self" title="${esc(rows[r])}"></td>`;
      const a = v / max, bg = `color-mix(in srgb, ${BRAND()} ${Math.round(8 + a * 92)}%, #f4fbf9)`;
      return `<td style="background:${bg};color:${a > .55 ? "#fff" : "var(--ink)"}" title="${esc(opt.title ? opt.title(r, c, v) : `${rows[r]} · ${cols[c]}: ${v}`)}">${opt.show ? (v || "") : ""}</td>`;
    };
    return `<div class="tscroll"><table class="heat"><thead><tr><th></th>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
      <tbody>${values.map((row, r) => `<tr><th style="text-align:right">${esc(rows[r])}</th>${row.map((v, c) => cell(v, r, c)).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="heat-legend">0<i></i>${opt.maxLabel ? opt.maxLabel(max) : num(max)}</div>`;
  }

  // ---------------------------------------------------------- 필터 바
  function qs() {
    const p = new URLSearchParams();
    for (const k of USES[tab]) {
      if (k === "range") {p.set("range", F.range); if (F.range === "custom") {p.set("start", F.start); p.set("end", F.end)}}
      else if (F[k]) p.set(k, F[k]);
    }
    return p.toString();
  }
  function renderFilters() {
    const use = new Set(USES[tab]), o = opts || {products: [], categories: []};
    $("#anFilters").innerHTML = `
      <div class="seg" ${use.has("range") ? "" : "hidden"}>${RANGES.map(([k, t]) => `<button data-range="${k}" class="${F.range === k ? "on" : ""}">${t}</button>`).join("")}</div>
      <span ${use.has("range") && F.range === "custom" ? "" : "hidden"}><input type="date" id="anStart" value="${F.start}"> ~ <input type="date" id="anEnd" value="${F.end}"></span>
      <label ${use.has("product") ? "" : "hidden"}>상품 <select id="anProduct"><option value="">전체</option>${o.products.map(p => `<option value="${p.id}" ${F.product === p.id ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select></label>
      <label ${use.has("category") ? "" : "hidden"}>카테고리 <select id="anCategory"><option value="">전체</option>${o.categories.map(c => `<option ${F.category === c ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>
      <label ${use.has("source") ? "" : "hidden"} title="mock = 데모 로봇(--mock)으로 만든 데이터, robot = 실제 로봇, replay = Instacart 손님 재생 시뮬레이션">데이터 <select id="anSource">
        ${[["all", "전체"], ["robot", "실제 로봇"], ["mock", "데모(mock)"], ["replay", "시뮬레이션(replay)"]].map(([k, t]) => `<option value="${k}" ${F.source === k ? "selected" : ""}>${t}</option>`).join("")}</select></label>
      <div class="r"><span class="upd" id="anUpd">-</span>
        <button class="btn sm ghost" id="anReload" title="지금 다시 불러오기">↻</button>
        <button class="btn sm" id="anCsv">⬇ CSV</button></div>`;
  }
  function wireFilters() {
    const root = $("#anFilters");
    root.addEventListener("click", e => {
      const b = e.target.closest("[data-range]");
      if (b) {
        F.range = b.dataset.range;
        if (F.range === "custom" && !F.start) {const t = new Date(), s = new Date(Date.now() - 6 * 864e5); F.end = ymd(t); F.start = ymd(s)}
        renderFilters(); load(); return;
      }
      if (e.target.id === "anReload") load(true);
      if (e.target.id === "anCsv") downloadCsv();
    });
    root.addEventListener("change", e => {
      const id = e.target.id, v = e.target.value;
      if (id === "anStart") F.start = v; else if (id === "anEnd") F.end = v;
      else if (id === "anProduct") F.product = v; else if (id === "anCategory") F.category = v;
      else if (id === "anSource") F.source = v;
      else return;
      if ((id === "anStart" || id === "anEnd") && (!F.start || !F.end)) return;
      load();
    });
  }
  const ymd = d => `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;

  // ---------------------------------------------------------- 불러오기 / 자동 갱신
  async function load(manual) {
    const my = ++seq;
    if (API !== Server) {
      $("#anBody").innerHTML = collect({status: "not_collected", reason: "분석은 서버(web_server.py)를 켜야 볼 수 있어요. 지금은 브라우저 데모예요"});
      return;
    }
    $("#anBody").style.opacity = .55;
    try {
      const d = await API.analytics(tab, qs());
      if (my !== seq) return;   // 늦게 온 예전 응답은 버림
      data = d; version = d.version;
      if (d.options) opts = d.options;
      else if (!opts) {try {opts = (await API.analytics("products", "range=today")).options; renderFilters()} catch {}}
      destroyCharts();
      csv = null;
      $("#anBody").innerHTML = "";
      if (d.replay)   // 서버가 판단: 지금 화면에 Instacart 재생 데이터가 보일 때만 (로봇 · 실험 탭은 없음)
        body(`<div class="banner sim">🧪 시뮬레이션 데이터 (Instacart 손님 재생) — 실제 매장 기록이 아니에요</div>`);
      if (d.mock)     // 서버가 판단: 데모(mock) 기록이 섞여 있을 때 (seed_history 더미, --mock · --demo 서버 주문)
        body(`<div class="banner sim">🧪 시연 데이터 포함 — 데모(mock) 기록이 섞여 있어요. 실제 기록만 보려면 위 '데이터'에서 '실제 로봇'을 고르세요</div>`);
      RENDER[tab](d);
      $("#anUpd").textContent = `마지막 갱신 ${hms(d.generated_at)}`;
      if (manual) toast("최신 데이터로 갱신했어요");
    } catch (e) {
      if (my !== seq) return;
      $("#anBody").innerHTML = `<div class="panel an-err">불러오지 못했어요: ${esc(e.message)}</div>`;
    } finally {if (my === seq) $("#anBody").style.opacity = 1}
  }
  async function poll() {
    if (document.hidden || API !== Server) return;
    try {const v = (await API.analytics("version", "")).version; if (version && v !== version) load()} catch {}
  }

  // ---------------------------------------------------------- CSV (지금 보고 있는 탭의 표)
  function setCsv(name, head, rows) {(csv ||= []).push({name, head, rows})}
  function downloadCsv() {
    if (!csv || !csv.length) {toast("내려받을 표가 없어요"); return}
    const q = v => {const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s};
    const text = csv.map(t => [`# ${t.name}`, t.head.map(q).join(","), ...t.rows.map(r => r.map(q).join(","))].join("\n")).join("\n\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["﻿" + text], {type: "text/csv;charset=utf-8"}));   // BOM: 엑셀 한글
    a.download = `rokey_${tab}_${ymd(new Date())}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  const body = html => $("#anBody").insertAdjacentHTML("beforeend", html);
  const period = d => d.period ? `<div class="an-period">기간: ${esc(d.period.label)} · 한국 시간 기준</div>` : "";

  // ---------------------------------------------------------- 탭별 화면
  const RENDER = {
    overview(d) {
      const k = d.kpi;
      body(`<div class="kpis an">
        ${kpi("오늘 매출", d.empty ? null : krw(k.today_revenue))}${kpi("오늘 주문 수", d.empty ? null : num(k.today_orders))}
        ${kpi("로봇 작업 성공률", k.robot_success == null ? null : pct(k.robot_success), {sub: "누적 · 완료 / (완료+오류)"})}
        ${kpi("재고 보충 필요 상품", num(k.low_stock), {cls: k.low_stock ? "amber" : "", sub: "품절 포함"})}</div>
        <div class="an-grid two an-sec">
          ${panel("최근 7일 매출", d.empty ? collect({status: "collecting", reason: "완료된 주문이 생기면 표시돼요"}) : box("ovWeek"))}
          ${panel("주문 상태 비율", d.status.length ? box("ovStatus") : collect({status: "collecting", reason: "주문이 없어요"}), "전체 주문")}
        </div>`);
      if (!d.empty) chart("ovWeek", "line", d.week.labels.map(md), [{label: "매출", data: d.week.revenue, color: BRAND()}],
        {yTick: v => num(v), tooltip: {label: c => ` 매출 ${krw(c.raw)}`}});
      if (d.status.length) donut("ovStatus", d.status.map(s => s.name), d.status.map(s => s.count));
      setCsv("KPI", ["지표", "값"], Object.entries(k));
      setCsv("최근 7일 매출", ["날짜", "매출"], d.week.labels.map((l, i) => [l, d.week.revenue[i]]));
      setCsv("주문 상태", ["상태", "건수"], d.status.map(s => [s.name, s.count]));
    },

    sales(d) {
      const k = d.kpi, c = d.customers;
      body(period(d) + `<div class="kpis an">
        ${kpi("매출", d.empty ? null : krw(k.revenue), {sub: d.empty ? "" : `주문 ${num(k.orders)}건 · ${num(k.units)}개`})}
        ${kpi("평균 주문 금액", k.aov == null ? null : krw(k.aov))}
        ${kpi("재구매 고객 비율", k.repeat_rate == null ? null : pct(k.repeat_rate), {na: "회원 주문 부족", sub: "구매 회원 중 2번 이상 주문"})}
        ${kpi("만료 (미수령)", num(k.expired), {cls: k.expired ? "amber" : "", sub: "매출 제외"})}</div>`);
      if (d.empty) {body(collect({status: "collecting", reason: "이 기간·필터에 판매 완료된 주문이 없어요"})); return}
      const top = d.by_revenue.slice(0, 10);
      body(`<div class="an-grid two an-sec">
        ${panel("상품별 매출 순위", box("saRank", "tall"), "상위 10 · 막대에 마우스를 올리면 판매량")}
        ${panel("신규 · 재구매 고객", isOk(c) ? box("saCust") + `<div class="note">신규 = 이 기간까지 주문 1번 · 재구매 = 2번 이상 (회원만)</div>` : collect(c))}
      </div>`);
      body(panel("요일 × 시간대 판매량", heatmap(d.heatmap.rows, d.heatmap.cols.map(h => h % 3 ? "" : h), d.heatmap.values,
        {title: (r, c2, v) => `${d.heatmap.rows[r]}요일 ${c2}시: ${v}개`}), "칸에 마우스를 올리면 값"));
      chart("saRank", "bar", top.map(p => p.name), [{label: "매출", data: top.map(p => p.revenue), color: BRAND()}],
        {horizontal: true, yTick: v => num(v), tooltip: {label: x => ` ${krw(x.raw)} · ${num(top[x.dataIndex].qty)}개 · 주문 ${top[x.dataIndex].orders}건`}});
      if (isOk(c)) donut("saCust", ["신규 (첫 주문)", "재구매"], [c.first, c.repeat]);
      setCsv("KPI", ["지표", "값"], Object.entries(k));
      setCsv("상품별", ["상품", "카테고리", "판매량", "매출", "주문 수"], d.by_revenue.map(p => [p.name, p.category, p.qty, p.revenue, p.orders]));
      setCsv("요일 × 시간대", ["요일", ...d.heatmap.cols.map(h => `${h}시`)], d.heatmap.values.map((row, i) => [d.heatmap.rows[i], ...row]));
    },

    inventory(d) {
      const held = d.held, mm = d.mismatch;
      if (d.history_note) body(`<div class="banner">📌 ${esc(d.history_note)}</div>`);
      body(period(d) + `<div class="kpis an">
        ${kpi("보충 필요 상품", num(d.reorder_count), {cls: d.reorder_count ? "amber" : "", sub: "목표 재고보다 적음"})}
        ${kpi("품절 상품", num(d.out_count), {cls: d.out_count ? "red" : "", sub: "진열 + 창고 0개"})}
        ${kpi("장부 vs 카메라 불일치", num(mm.length), {cls: mm.length ? "red" : "", sub: mm.length ? mm.slice(0, 3).map(m => `${esc(m.name)} ${m.stock}→${m.vision}`).join(" · ") : "로봇이 센 개수와 진열 재고 비교"})}
        ${kpi("재고 회전율", isOk(held) && held.turnover != null ? `${held.turnover}회` : null, {na: "재고 기록 수집 중", sub: "기간 판매량 / 평균 보유 재고"})}</div>`);
      const need = d.rows.filter(r => r.reorder).sort((a, b) => b.reorder - a.reorder);
      body(`<div class="an-grid two an-sec">
        ${panel("현재 재고 vs 목표 재고", legend([["현재 재고 (진열+창고)", S(0)], ["적용 목표", S(1)]]) + box("ivCmp", "tall"), d.enough_history ? "목표 = 판매 예측 기반" : "목표 = 관리자 설정")}
        ${panel("상품별 보충 수량", need.length ? box("ivNeed", "tall") : `<div class="empty">보충이 필요한 상품이 없어요</div>`, "목표 − (현재 + 입고 예정 − 처리 중 주문)")}
      </div>`);
      const short = function (v) {const l = this.getLabelForValue(v); return l.length > 4 ? l.slice(0, 4) + "…" : l};
      chart("ivCmp", "bar", d.rows.map(r => r.name), [{label: "현재 재고", data: d.rows.map(r => r.on_hand)}, {label: "적용 목표", data: d.rows.map(r => r.target_applied)}], {xTick: short});
      if (need.length) chart("ivNeed", "bar", need.map(r => r.name), [{label: "보충 필요", data: need.map(r => r.reorder), color: BRAND()}], {horizontal: true, tooltip: {label: x => ` ${x.raw}개`}});
      setCsv("상품별 재고", ["상품", "진열", "창고", "현재", "일평균 판매", "일 예측", "예측 모델", "보호기간 예상 판매", "안전재고", "설정 목표", "예측 목표", "적용 목표", "입고 예정", "처리 중 주문", "재고 포지션", "보충 필요", "상태"],
        d.rows.map(r => [r.name, r.stock, r.warehouse, r.on_hand, r.avg_daily, r.forecast_daily, r.forecast_model, r.forecast_protect, r.safety, r.target_config, r.target_forecast, r.target_applied, r.incoming, r.reserved, r.position, r.reorder, r.state]));
      setCsv("장부 vs 카메라", ["상품", "진열 재고(장부)", "카메라"], mm.map(m => [m.name, m.stock, m.vision]));
      if (isOk(held)) setCsv("회전율", ["상품", "평균 보유", "판매량", "회전율"], held.rows.map(r => [r.name, r.avg_held, r.sold, r.turnover]));
    },

    recommendations(d) {
      const k = d.kpi;
      body(period(d) + `<div class="kpis an">
        ${kpi("추천 노출", num(k.impression))}
        ${kpi("클릭률 CTR", k.ctr == null ? null : pct(k.ctr, 2), {sub: "클릭 = 장바구니에 담기"})}
        ${kpi("구매 전환율", k.conversion == null ? null : pct(k.conversion, 2), {sub: "구매 / 노출"})}
        ${kpi("추천 상품 매출", krw(k.rec_revenue), {sub: k.rec_revenue_share == null ? "" : `전체 매출의 ${pct(k.rec_revenue_share)}`})}</div>`);
      if (d.empty) {body(collect(d.status)); return}
      const algos = d.by_algo, L = d.lift, p = d.by_product;
      body(`<div class="an-grid two an-sec">
        ${panel(`<span class="pill R">R</span> <span class="pill S">S</span> <span class="pill C">C</span> 인기 · 유형별 CTR · 구매 전환율`, legend([["CTR", S(0)], ["구매 전환율", S(1)]]) + box("rcAlgo"))}
        ${panel("상품 간 lift", isOk(L) ? heatmap(L.names, L.names.map(n => n.slice(0, 3)), L.lift,
          {show: true, title: (r, c2, v) => `${L.names[r]} × ${L.names[c2]}: lift ${v}`, maxLabel: m => `lift ${m}`})
          + `<div class="note">판매 상위 상품끼리. lift &gt; 1 이면 우연보다 자주 함께 구매 (이 웹의 실제 주문 ${num(L.orders)}건)</div>` : collect(L))}
      </div>`);
      body(panel("상품별 추천 노출 · 구매", legend([["노출", S(0)], ["구매", S(1)]]) + box("rcProd", "tall"), "노출 상위 15 · 막대에 마우스를 올리면 CTR · 매출"));
      chart("rcAlgo", "bar", algos.map(r => r.name), [{label: "CTR", data: algos.map(r => r.ctr == null ? null : +(r.ctr * 100).toFixed(2))},
        {label: "구매 전환율", data: algos.map(r => r.conversion == null ? null : +(r.conversion * 100).toFixed(2))}],
        {yTick: v => v + "%", tooltip: {label: x => ` ${x.dataset.label} ${x.raw ?? "-"}% · 노출 ${num(algos[x.dataIndex].impression)}`}});
      chart("rcProd", "bar", p.map(r => r.name), [{label: "노출", data: p.map(r => r.impression)}, {label: "구매", data: p.map(r => r.purchase)}],
        {horizontal: true, tooltip: {label: x => ` ${x.dataset.label} ${num(x.raw)} · CTR ${pct(p[x.dataIndex].ctr, 2)} · ${krw(p[x.dataIndex].revenue)}`}});
      if (d.bandit) {   // 장바구니 밴딧을 켠 적이 있을 때만 (PICKUP_REC_CART_MODE=bandit)
        const B = d.bandit;
        body(panel("장바구니 밴딧 · 팔별", table([["팔"], ["세션", "num"], ["노출", "num"], ["클릭", "num"], ["CTR", "num"], ["새 상품 클릭", "num"], ["학습한 세션", "num"]],
          B.map(r => [esc(r.arm), num(r.sessions) + (r.open ? ` <small>(열림 ${r.open})</small>` : ""), num(r.imp), num(r.clk), pct(r.ctr, 2), num(r.new_clk), num(r.learned)]),
          {empty: "아직 밴딧 세션이 없어요 (로그인 손님이 장바구니에 담으면 시작)"})
          + `<div class="note">로그인 손님의 장바구니 세션(주문 또는 30분 미사용으로 마감) · 상품 · 분류 필터는 적용 안 됨</div>`
          + `<button class="btn ghost" id="bdReset" style="margin-top:10px">사전 학습 값으로 되돌리기</button>`, "기간 = 세션 시작 시각"));
        $("#bdReset").addEventListener("click", async () => {
          if (!confirm("장바구니 밴딧 학습 상태를 사전 학습 값으로 되돌릴까요? (지금까지 배운 값은 사라져요, 기록은 남아요)")) return;
          try {await API.post("/api/bandit/reset"); toast("사전 학습 값으로 되돌렸어요"); load(true)} catch (e) {toast(e.message || "되돌리기 실패")}
        });
        setCsv("장바구니 밴딧", ["팔", "세션", "노출", "클릭", "CTR", "새 상품 클릭", "학습한 세션"], B.map(r => [r.arm, r.sessions, r.imp, r.clk, r.ctr, r.new_clk, r.learned]));
      }
      setCsv("유형별", ["구분", "노출", "클릭", "CTR", "구매", "구매 전환율", "판매 금액"], algos.map(r => [r.name, r.impression, r.click, r.ctr, r.purchase, r.conversion, r.revenue]));
      setCsv("상품별", ["상품", "노출", "클릭", "CTR", "구매", "판매 금액"], p.map(r => [r.name, r.impression, r.click, r.ctr, r.purchase, r.revenue]));
    },

    robot(d) {
      const k = d.kpi, g = d.grasp;
      body(period(d) + `<div class="kpis an">
        ${kpi("로봇 작업(주문) 건수", num(k.tasks), {sub: `완료 ${k.done} · 오류 ${k.error} · 손님 취소 ${k.cancelled}`})}
        ${kpi("로봇 작업 성공률", k.success_rate == null ? null : pct(k.success_rate), {sub: "완료 / (완료+오류)"})}
        ${kpi("주문당 평균 시간", k.avg_order_sec == null ? null : sec(k.avg_order_sec), {sub: k.avg_robot_sec == null ? "" : `손님 선택 대기 제외 ${sec(k.avg_robot_sec)}`})}
        ${kpi("로봇 오류", num(k.errors), {cls: k.errors ? "red" : ""})}</div>`);
      if (d.replay_only) {body(collect({status: "not_collected", reason: d.note})); return}
      if (d.empty) body(collect({status: "collecting", reason: "로봇이 주문을 처리하면 기록돼요 (/order_status 를 그대로 기록, ROS2 구조 변경 없음)"}));
      body(`<div class="an-grid two an-sec">
        ${panel("상품별 집기 · 놓기 성공률", isOk(g) ? (g.place_collected ? legend([["집기", S(0)], ["놓기", S(1)]]) : "") + box("rbGrasp", "tall")
          + (d.place_note ? `<div class="note">${esc(d.place_note)}</div>` : "") : collect(g))}
        ${panel("오류 유형", d.error_types.length ? box("rbErr") : `<div class="empty">오류 기록이 없어요</div>`)}
      </div>`);
      if (isOk(g)) {
        const rows = g.rows, ds = [{label: "집기", data: rows.map(r => r.rate == null ? null : +(r.rate * 100).toFixed(1)), color: g.place_collected ? S(0) : BRAND()}];
        if (g.place_collected) ds.push({label: "놓기", data: rows.map(r => r.place_rate == null ? null : +(r.place_rate * 100).toFixed(1)), color: S(1)});
        chart("rbGrasp", "bar", rows.map(r => r.name), ds, {horizontal: true, yMax: 100, yTick: v => v + "%",
          tooltip: {label: x => x.dataset.label === "집기" ? ` 집기 ${x.raw ?? "-"}% (${rows[x.dataIndex].success}/${rows[x.dataIndex].attempts})` : ` 놓기 ${x.raw ?? "-"}% (시도 ${rows[x.dataIndex].place_attempts})`}});
        setCsv("상품별 집기 · 놓기", ["상품", "집기 시도", "집기 성공", "집기 성공률", "놓기 시도", "놓기 성공률"], rows.map(r => [r.name, r.attempts, r.success, r.rate, r.place_attempts, r.place_rate]));
      }
      if (d.error_types.length) chart("rbErr", "bar", d.error_types.map(e => e.name), [{label: "건수", data: d.error_types.map(e => e.count), color: S(7)}], {horizontal: true});
      setCsv("KPI", ["지표", "값"], Object.entries(k));
      setCsv("오류 유형", ["유형", "건수"], d.error_types.map(e => [e.name, e.count]));
    },

    experiments(d) {
      const R = d.rec, L = d.llm;
      body(`<div class="banner">🧪 운영 기록이 아니라 오프라인 실험 결과 파일을 그대로 보여 줘요 (필터 적용 안 됨)</div>`);
      body(`<div class="an-grid two an-sec">
        ${panel("추천 오프라인 평가 Hit@3", isOk(R) ? box("exRec") + `<div class="note">Instacart 테스트 ${num(R.n)}건 (구매 이력 있는 고객). 추천 3개 안에 실제로 산 상품이 든 비율</div>` : collect(R))}
        ${panel("LLM 담는 순서 · 입력 방식 비교", isOk(L) ? table([["입력 방식"], ["실행", "r"], ["계획 생성률", "r"], ["평균 시간", "r"]],
          L.rows.map(r => [esc(r.mode), num(r.runs), pct(r.generation_rate), sec(r.avg_seconds)]))
          + `<div class="note">모델 ${esc(L.models.join(", "))} · 실행 횟수가 적어 통계적 결론은 아니에요</div>` : collect(L))}
      </div>`);
      if (isOk(R)) {
        chart("exRec", "bar", R.rows.map(r => r.name), [{label: "Hit@3", data: R.rows.map(r => +(r.hit3 * 100).toFixed(2)), color: BRAND()}],
          {horizontal: true, yMax: 100, yTick: v => v + "%", tooltip: {label: x => ` Hit@3 ${x.raw}% · Hit@1 ${pct(R.rows[x.dataIndex].hit1, 2)}`}});
        setCsv("추천 Hit@3", ["방법", "Hit@1", "Hit@3", "MRR@3"], R.rows.map(r => [r.name, r.hit1, r.hit3, r.mrr3]));
      }
      if (isOk(L)) setCsv("LLM 입력 방식", ["입력 방식", "실행", "계획 생성률", "평균 시간(초)", "평균 비용(USD)"], L.rows.map(r => [r.mode, r.runs, r.generation_rate, r.avg_seconds, r.avg_cost_usd]));
    },
  };

  // ---------------------------------------------------------- 탭 열기 / 닫기 (index.js 의 show() 가 부름)
  let wired = false;
  function open() {
    document.body.classList.add("wide");
    if (!wired) {
      wired = true;
      $("#anSub").innerHTML = TABS.map(([k, ko]) => `<button data-t="${k}">${ko}</button>`).join("");
      $("#anSub").addEventListener("click", e => {const b = e.target.closest("[data-t]"); if (b && b.dataset.t !== tab) {tab = b.dataset.t; markTab(); renderFilters(); load()}});
      wireFilters();
      document.addEventListener("visibilitychange", () => {if (!document.hidden && timer) poll()});
    }
    markTab(); renderFilters(); load();
    clearInterval(timer); timer = setInterval(poll, POLL_MS);
  }
  function close() {
    clearInterval(timer); timer = null; seq++;
    destroyCharts();
    document.body.classList.remove("wide");
  }
  function markTab() {document.querySelectorAll("#anSub [data-t]").forEach(b => b.classList.toggle("on", b.dataset.t === tab))}
  return {open, close};
})();
