/* 🛒 장바구니 반출 감시 (관리자만) — ../basket_guard 를 웹에서 보기 (서버: pickup/api/guard.py)
   - 헤더 버튼: 어느 탭에서든 감시 상태 표시 (경보면 빨갛게 깜빡임), 누르면 이 탭으로
   - 탭: 실시간 영상(구역 · 상자 · 상태 오버레이 포함) · 상태 · 경보 스냅샷 · 리셋 · 이벤트 기록 · 감시 시작/끄기
   - 키오스크에서 QR 수령이 끝나면 서버가 basket_guard 에 알려서 그 주문 바구니는 들고 나가도 경보가 울리지 않음
   index.js 의 전역(Server, API, sess, isAdmin, show, toast, $)을 사용 */
const Guard = (() => {
  const STATE = {STANDBY: "standby", MONITORING: "mon", AUTHORIZED: "auth", ALARM: "alarm"};
  const BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
  let opened = false, last = null, lastAlarm = null, busy = false;
  const tok = () => encodeURIComponent(sess?.token || "");
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

  async function fetchStatus() {
    if (!isAdmin() || API !== Server) return null;      // 관리자 + 실제 서버일 때만
    try { return await Server.j("/api/guard/status"); }
    catch (e) { return e.status === 401 || e.status === 403 ? null : {online: false}; }
  }

  function header(d) {
    const s = d.status || {};
    let txt = "🛒 감시 꺼짐", cls = "off";
    if (d.online) {
      if (s.state === "ALARM") { txt = "🚨 반출 경보"; cls = "alarm"; }
      else if (s.state === "AUTHORIZED") { txt = `🛒 반출 허용 ${s.auth_code || ""}`; cls = "auth"; }
      else if (s.state === "MONITORING") { txt = "🛒 감시 중"; cls = "mon"; }
      else { txt = "🛒 반출 감시"; cls = "standby"; }
    }
    if (d.starting) { txt = "🛒 켜는 중…"; cls = "off"; }
    const b = $("#guardBtn");
    b.textContent = txt; b.className = "gbtn " + cls;
  }

  function setStream(on, boot) {
    const img = $("#gStream"), want = on && opened ? `/api/guard/stream?t=${tok()}&b=${encodeURIComponent(boot || "")}` : "";
    if (img.dataset.src === want) return;
    img.dataset.src = want;
    img.src = want || BLANK;              // 빈 그림으로 바꿔야 영상 연결이 끊김
    $("#gNoVid").hidden = !want;
    $("#gNoVid").textContent = "영상 연결 중…";
  }

  function render(d) {
    const up = d.online && !d.starting;          // starting: 켜졌지만 모델을 불러오는 중 (첫 화면 전)
    $("#gOff").hidden = up; $("#gWrap").hidden = !up;
    if (!up) {
      setStream(false);
      const st = $("#gStart");
      st.disabled = !!d.starting || d.can_start === false;
      st.textContent = d.starting ? "켜는 중… (모델을 불러오는 데 10~20초)" : "▶ 감시 시작";
      if (d.can_start === false) $("#gOffMsg").textContent = "basket_guard 폴더를 찾지 못했어요 (PICKUP_GUARD_DIR)";
      else if (d.service) $("#gOffMsg").textContent = "상시 실행 서비스(basket-guard)가 멈춰 있어요. ▶ 감시 시작을 누르면 다시 켜지고, 그 뒤로는 꺼져도 자동으로 다시 켜져요.";
      return;
    }
    setStream(true, d.boot);              // 다시 켜졌으면 boot 가 바뀌어 새로 연결 (새로고침 안 해도 됨)
    const s = d.status || {};
    const st = $("#gState"); st.textContent = s.state_text || s.state || "-"; st.className = "g-state " + (STATE[s.state] || "");
    $("#gMute").textContent = s.muted ? "음소거 해제" : "음소거";
    const a = s.state === "ALARM" ? d.alarm : null;
    $("#gAlarm").hidden = !a;
    $("#gReset").classList.toggle("hot", !!a);
    if (a) {
      $("#gAlarmTime").textContent = "발생 시각 " + a.time;
      $("#gAlarmReason").textContent = a.reason || "";
      $("#gAlarmCap").textContent = a.caption || "";
      $("#gAlarmBack").textContent = s.clear_on_return
        ? (s.basket_in_zone_now ? "✅ 장바구니 제자리 복귀 확인 — 곧 자동 해제" : "장바구니: 보관 구역에 없음 — 제자리에 놓으면 자동 해제")
        : (s.basket_in_zone_now ? "✅ 장바구니 제자리 복귀 확인 — 확인 후 [경보 해제]" : "장바구니: 보관 구역에 없음 — 경보는 [경보 해제] 전까지 계속 울려요");
      const src = `/api/guard/alarm.jpg?t=${tok()}&v=${encodeURIComponent(a.time)}`;
      if ($("#gAlarmImg").dataset.src !== src) { $("#gAlarmImg").dataset.src = src; $("#gAlarmImg").src = src; }
    }
    const ev = (d.events || []).slice(-40).reverse();
    $("#gLog").innerHTML = ev.map(e => `<li class="${esc(e.level)}"><time>${esc(e.time)}</time>${esc(e.message)}</li>`).join("")
      || `<li>기록 없음</li>`;
  }

  async function tick() {
    if (busy) return;
    busy = true;
    try {
      const d = await fetchStatus();
      if (!d) return;
      header(d);
      const a = d.online && d.status?.state === "ALARM" ? d.alarm : null;
      if (a && a.time !== lastAlarm) {          // 새 경보: 다른 탭을 보고 있어도 알림
        lastAlarm = a.time;
        if (!opened) toast("🚨 미인증 장바구니 반출 감지 — 🛒 반출 감시 탭을 확인하세요");
      }
      last = d;
      if (opened) render(d);
    } finally { busy = false; }
  }
  (function loop() { tick().finally(() => setTimeout(loop, opened ? 700 : 2000)); })();

  async function cmd(c, extra) {
    try { await Server.post("/api/guard/command", {cmd: c, ...(extra || {})}); }
    catch (e) { toast(e.message); }
    setTimeout(tick, 200);
  }
  $("#gReset").onclick = () => cmd("reset");
  $("#gMute").onclick = () => cmd("mute", {value: !last?.status?.muted});
  $("#gStop").onclick = async () => {
    if (!confirm("반출 감시를 끌까요? ▶ 감시 시작을 누르기 전까지 꺼져 있고, 그동안은 바구니를 들고 나가도 경보가 울리지 않아요.")) return;
    try { await Server.post("/api/guard/stop"); toast("반출 감시를 끕니다"); } catch (e) { toast(e.message); }
    setTimeout(tick, 1000);
  };
  $("#gStart").onclick = async () => {
    try {
      const r = await Server.post("/api/guard/start");
      toast(r.result === "running" ? "이미 켜져 있어요" : "반출 감시를 켭니다 (10~20초)");
    } catch (e) { toast(e.message); }
    tick();
  };
  $("#guardBtn").onclick = () => show("guard");
  $("#gStream").onload = () => { if ($("#gStream").dataset.src) $("#gNoVid").hidden = true; };
  $("#gStream").onerror = () => {               // 끊기면 다음 갱신 때 다시 연결
    if (!$("#gStream").dataset.src) return;
    $("#gStream").dataset.src = ""; $("#gNoVid").hidden = false; $("#gNoVid").textContent = "영상이 끊겼어요 — 다시 연결 중…";
  };

  return {
    open() { opened = true; document.body.classList.add("g-wide"); if (last) render(last); tick(); },
    close() { opened = false; document.body.classList.remove("g-wide"); setStream(false); },
  };
})();
