/* 키오스크 안내 음성 (서버 pickup/announce.py · /api/announce/*)
 *
 * 원칙: 판단은 웹 서버가, 키오스크는 "무엇을 재생하라"만 받아서 재생.
 *   - QR 결과(kiosk.js showOk / showFail)는 서버를 기다리지 않고 바로: KioskAnnounce.qrResult(ok, order, reason)
 *   - 그 밖의 안내(show_qr, warn_no_qr, goodbye)는 서버 SSE /api/announce/stream
 * 재생 규칙 (순수 함수 Rules — 테스트: /kiosk?selftest, node --test tests/js):
 *   - 경고(warn_*)는 삐삐 후 재생, 재생 중인 안내를 끊고 먼저
 *   - 일반 안내는 큐에, STALE_MS 넘게 밀린 것은 버림
 *   - 같은 안내(키 + 칸)가 재생 중 · 대기 중이거나 방금(REPEAT_MS) 끝났으면 하나만
 *   - 수령 성공 안내(pickup_any · pickup_staff)가 끝나면 GOODBYE_AFTER_MS 뒤 goodbye. 미리 큐에 넣지 않고 끝난 때부터 셈
 *     (mp3 · 브라우저 음성 · 자막만 모두 같음). 그 사이 새 QR · 번호 확인이나 다른 안내가 시작되면 취소
 * 소리: mp3 → 실패하면 speechSynthesis(ko-KR) → 그것도 없으면 자막만. 자막은 소리를 꺼도 항상 보임
 * 자동 재생 제한: 한 번 터치해서 소리를 엶 ("🔊 소리 켜기"). 켬/끔은 localStorage 에 기억
 */
(function (root) {
  "use strict";

  /* ---------------------------------------------------------------- 재생 규칙 (DOM 없음) */
  const Rules = {
    STALE_MS: 5000,     // 일반 안내가 이보다 오래 밀리면 버림
    REPEAT_MS: 2000,    // 같은 안내가 끝난 지 이 시간 안에 또 오면 버림
    GOODBYE_AFTER_MS: 3000,                          // 수령 성공 안내가 끝나고 goodbye 까지
    GOODBYE_AFTER: ["pickup_any", "pickup_staff", "pickup_mixed"],   // 이 안내가 끝나면 goodbye
    // QR 실패 이유 → 안내 (웹 전용 문구, 없는 주문 · 잘못된 QR 은 세진 qr_invalid)
    FAIL_KEYS: {unknown: "qr_invalid", unknown_manual: "qr_invalid", already_picked: "qr_already_picked",
                expired: "qr_expired", not_ready: "qr_not_ready", too_many: "qr_too_many", network: "qr_network"},

    id(ev) { return ev.key + (ev.basket != null ? ":" + ev.basket : "") },

    /* state {playing: ev|null, queue: [ev], lastEnd: {id, at}|null} + 새 ev → 무엇을 할지
     *   {play: ev|null (바로 재생, playing 이 있으면 끊고), queue: 새 큐, drop: null|"dup"|"repeat"} */
    offer(state, ev, now) {
      const id = Rules.id(ev), queue = state.queue || [];
      const playingSame = state.playing && Rules.id(state.playing) === id;
      if (playingSame) return {play: null, queue, drop: "dup"};
      if (state.lastEnd && state.lastEnd.id === id && now - state.lastEnd.at < Rules.REPEAT_MS)
        return {play: null, queue, drop: "repeat"};
      if (ev.warning) return {play: ev, queue: queue.filter(q => Rules.id(q) !== id), drop: null};
      if (queue.some(q => Rules.id(q) === id)) return {play: null, queue, drop: "dup"};
      if (!state.playing && !queue.length) return {play: ev, queue, drop: null};
      return {play: null, queue: [...queue, ev], drop: null};
    },

    /* 재생이 끝난 뒤 다음 것: 오래된 일반 안내는 버림 (경고는 큐에 들어가지 않음) */
    next(queue, now) {
      const q = [...(queue || [])], dropped = [];
      while (q.length) {
        const ev = q.shift();
        if (now - ev.at > Rules.STALE_MS) { dropped.push(ev); continue }
        return {ev, queue: q, dropped};
      }
      return {ev: null, queue: q, dropped};
    },

    /* goodbye 예약 (gb = {at: 재생할 시각 | null}). 끝난 안내 ev 가 수령 성공이면 now + GOODBYE_AFTER_MS */
    endGoodbye(gb, ev, now) {
      gb.at = Rules.GOODBYE_AFTER.includes(ev.key) ? now + Rules.GOODBYE_AFTER_MS : null;
      return gb.at;
    },
    /* 새 QR · 번호 확인, 또는 다른 안내 시작 → 취소 */
    cancelGoodbye(gb) { gb.at = null },
    /* 지금 재생할 때인가 (재생하면 예약을 지움) */
    dueGoodbye(gb, now) {
      if (gb.at == null || now < gb.at) return false;
      gb.at = null;
      return true;
    },

    /* QR 결과 → 안내 {key, basket, then} (서버를 기다리지 않음). then = 끝나면 바로 이어서 말할 안내들
       수령 성공은 칸 번호 없이 pickup_any (주문에 basket 이 있어도), 직원 준비 상품만이면 pickup_staff,
       로봇 상품 + 직원 상품이면 pickup_any 뒤에 pickup_mixed.
       로봇이 건너뛴 상품(skipped)은 직원이 대신 전달하므로 직원 상품과 같게 셈 */
    forQR(ok, order, reason) {
      if (ok) {
        const picked = Object.keys((order && order.picked) || {}).length;
        const skipped = Object.keys((order && order.skipped) || {}).length;
        const staff = Object.keys((order && order.staff_items) || {}).length + skipped;
        if (!picked && staff) return {key: "pickup_staff", basket: null, then: []};
        return {key: "pickup_any", basket: null, then: picked && staff ? ["pickup_mixed"] : []};
      }
      return {key: Rules.FAIL_KEYS[reason] || "qr_invalid", basket: null, then: []};
    },

    /* 안내 ev 가 끝까지 나왔을 때 바로 이어서 말할 것 {key, then} 또는 null (큐를 거치지 않음 — 5초 버림에 안 걸림) */
    afterEnd(ev) {
      return ev.then && ev.then.length ? {key: ev.then[0], then: ev.then.slice(1)} : null;
    },

    /* 문구의 {basket} 채우기 (칸이 필요한데 없으면 null) */
    text(msg, basket) {
      if (!msg) return null;
      if (!msg.basket) return msg.text;
      return basket == null ? null : msg.text.split("{basket}").join(String(basket));
    },
  };

  if (typeof document === "undefined") {          // node 테스트
    if (typeof module !== "undefined") module.exports = {Rules};
    return;
  }

  /* ---------------------------------------------------------------- 플레이어 (브라우저) */
  const STORE_KEY = "kioskSound";                 // "on" | "off"
  const CAPTION_HOLD_MS = 700;
  let cfg = null;                                 // GET /api/announce/messages
  let unlocked = false, actx = null;
  const audio = new Audio();
  audio.preload = "auto";
  const st = {playing: null, queue: [], lastEnd: null};
  let stopCurrent = null, seenIds = new Set();
  const gb = {at: null};                          // goodbye 예약 (Rules.endGoodbye)
  let gbTimer = null;

  const $ = s => document.querySelector(s);
  const soundOn = () => localStorage.getItem(STORE_KEY) !== "off";

  function log(...a) { console.debug("[announce]", ...a) }

  /* ---- 소리 켜기 버튼 (헤더): need = 터치 필요(큰 버튼), on = 🔊, off = 🔇 */
  function renderButton() {
    const b = $("#annSound");
    if (!b) return;
    if (!cfg || !cfg.enabled) { b.hidden = true; return }
    b.hidden = false;
    const mode = !soundOn() ? "off" : unlocked ? "on" : "need";
    b.className = "ann-sound " + mode;
    b.textContent = mode === "need" ? "🔊 소리 켜기" : mode === "on" ? "🔊" : "🔇";
    b.title = mode === "off" ? "안내 음성 꺼짐 (눌러서 켜기)" : mode === "on" ? "안내 음성 켜짐 (눌러서 끄기)" : "눌러서 안내 음성 켜기";
  }

  function silentWav(samples = 800) {     // 0.1초 무음 WAV (8 kHz, 8 bit) — 파일 없이
    const b = new Uint8Array(44 + samples), v = new DataView(b.buffer);
    const w = (o, t) => [...t].forEach((c, i) => b[o + i] = c.charCodeAt(0));
    w(0, "RIFF"); v.setUint32(4, 36 + samples, true); w(8, "WAVEfmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 8000, true); v.setUint32(28, 8000, true); v.setUint16(32, 1, true); v.setUint16(34, 8, true);
    w(36, "data"); v.setUint32(40, samples, true); b.fill(128, 44);
    return "data:audio/wav;base64," + btoa(String.fromCharCode(...b));
  }

  function unlock() {          // 터치 안에서: 오디오 · WebAudio · 음성 합성을 엶
    if (unlocked) return;
    try {
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      if (actx.state === "suspended") actx.resume();
    } catch { actx = null }
    // 무음 한 번 재생 → 이 Audio 요소를 나중에 터치 없이 재생할 수 있음 (iPad Safari)
    audio.src = silentWav();
    audio.play().then(() => audio.pause()).catch(() => {});
    try { if (window.speechSynthesis) speechSynthesis.speak(Object.assign(new SpeechSynthesisUtterance(" "), {volume: 0})) } catch {}
    unlocked = true;
    renderButton();
  }

  function onButton(e) {
    e.stopPropagation();
    if (!soundOn() || !unlocked) {            // 꺼짐 → 켬, 또는 켬인데 아직 터치 전 → 소리 열기
      localStorage.setItem(STORE_KEY, "on");
      unlock();
      beep(1).then(() => play("show_qr"));      // 켜졌다는 확인음 "삐" 뒤에 "어서 오세요. 화면 속 QR 코드를..."
    } else {
      localStorage.setItem(STORE_KEY, "off");
      stopAll();
    }
    renderButton();
  }

  /* ---- 자막 */
  function caption(text, warning) {
    const c = $("#annCaption");
    if (!c) return;
    clearTimeout(caption.t);
    if (!text) { caption.t = setTimeout(() => c.classList.remove("on"), CAPTION_HOLD_MS); return }
    c.textContent = text;
    c.className = "ann-caption on" + (warning ? " warn" : "");
  }

  /* ---- 소리 */
  function beep(times = 2) {
    return new Promise(resolve => {
      if (!actx) return resolve();
      try {
        const t0 = actx.currentTime + 0.02;
        for (let i = 0; i < times; i++) {
          const o = actx.createOscillator(), g = actx.createGain();
          o.type = "square"; o.frequency.value = 1320;
          g.gain.setValueAtTime(0.0001, t0 + i * 0.25);
          g.gain.exponentialRampToValueAtTime(0.25, t0 + i * 0.25 + 0.01);
          g.gain.exponentialRampToValueAtTime(0.0001, t0 + i * 0.25 + 0.15);
          o.connect(g).connect(actx.destination);
          o.start(t0 + i * 0.25); o.stop(t0 + i * 0.25 + 0.16);
        }
        setTimeout(resolve, times * 250 + 80);
      } catch { resolve() }
    });
  }

  function playMp3(ev, isStopped) {
    return new Promise((resolve, reject) => {
      const q = ev.basket != null ? `?basket=${encodeURIComponent(ev.basket)}` : "";
      let done = false, guard;
      const fin = (ok, why) => {
        if (done) return; done = true;
        clearTimeout(guard);
        audio.onended = audio.onerror = audio.onloadedmetadata = null;
        ok ? resolve() : reject(why);
      };
      audio.onended = () => fin(true);
      audio.onloadedmetadata = () => { if (isFinite(audio.duration) && ev.onDuration) ev.onDuration(audio.duration) };
      audio.onerror = () => fin(false, "mp3 없음 · 재생 오류");
      guard = setTimeout(() => fin(false, "mp3 시간 초과"), 20000);
      audio.src = `/api/announce/audio/${encodeURIComponent(ev.key)}.mp3${q}`;
      audio.currentTime = 0;
      audio.play().then(() => log("mp3:", ev.key, ev.basket ?? "")).catch(e => fin(false, e && e.name));
      stopCurrent = () => { audio.pause(); fin(true) };
      if (isStopped()) stopCurrent();
    });
  }

  function speak(text) {
    return new Promise((resolve, reject) => {
      const ss = window.speechSynthesis;
      if (!ss || !window.SpeechSynthesisUtterance) return reject("speechSynthesis 없음");
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "ko-KR";
      const ko = ss.getVoices().find(v => /^ko/i.test(v.lang));
      if (ko) u.voice = ko;
      let done = false;
      const fin = () => { if (!done) { done = true; resolve() } };
      u.onend = fin;
      u.onerror = () => { if (!done) { done = true; reject("speechSynthesis 오류") } };
      setTimeout(fin, 3000 + text.length * 250);         // onend 가 안 오는 브라우저 대비
      stopCurrent = () => { ss.cancel(); fin() };
      ss.cancel();
      ss.speak(u);
    });
  }

  const wait = ms => new Promise(r => { const t = setTimeout(r, ms); stopCurrent = () => { clearTimeout(t); r() } });

  /* ev 하나 재생 (자막 + 소리). 끊기면 stopCurrent() */
  async function run(ev) {
    let stopped = false;
    const isStopped = () => stopped;
    stopCurrent = () => { stopped = true };
    caption(ev.text, ev.warning);
    try {
      if (soundOn() && unlocked) {
        if (ev.warning) { await beep(2); if (stopped) return }
        try { await playMp3(ev, isStopped) }
        catch (why) {
          if (stopped) return;
          log("mp3 대신 브라우저 음성:", ev.key, why);
          try { await speak(ev.text) }
          catch (why2) { if (stopped) return; log("자막만:", why2); await wait(2500 + ev.text.length * 120) }
        }
      } else {
        await wait(2500 + ev.text.length * 120);          // 소리 없이 자막만 (읽을 시간)
      }
    } finally {
      if (st.playing === ev) finish(ev);
    }
  }

  function cancelGoodbye() {
    if (gb.at != null) log("goodbye 취소");
    Rules.cancelGoodbye(gb);
    clearTimeout(gbTimer); gbTimer = null;
  }

  function finish(ev) {
    st.playing = null; stopCurrent = null;
    st.lastEnd = {id: Rules.id(ev), at: Date.now()};
    log("끝:", ev.key);
    // 수령 성공 안내가 끝났으면 goodbye 예약 (끝난 때부터 셈 — 큐에 넣지 않으니 5초 버림 규칙에 안 걸림)
    if (Rules.endGoodbye(gb, ev, Date.now()) != null) {
      clearTimeout(gbTimer);
      gbTimer = setTimeout(() => { gbTimer = null; if (Rules.dueGoodbye(gb, Date.now())) play("goodbye") },
        Rules.GOODBYE_AFTER_MS);
    }
    const chain = Rules.afterEnd(ev);
    if (chain) {                                    // 이어 말하기 (pickup_any → pickup_mixed): 끝남 알림은 마지막 것에서
      const next = makeEv(chain.key, null, {then: chain.then, whenDone: ev.whenDone, onDuration: ev.onDuration});
      ev.whenDone = null;
      if (next) { start(next); return }
    }
    settle(ev, true);
    const n = Rules.next(st.queue, Date.now());
    st.queue = n.queue;
    n.dropped.forEach(d => { log("오래돼서 버림:", d.key); settle(d, false) });
    if (n.ev) start(n.ev); else caption(null);
  }

  function settle(ev, ok) {                         // 그 안내를 기다리던 쪽(결과 화면)에 끝났다고 알림
    const f = ev && ev.whenDone;
    if (ev) ev.whenDone = null;
    if (f) try { f(ok) } catch {}
  }

  function start(ev) {
    if (ev.key !== "goodbye") cancelGoodbye();     // 다른 안내가 시작되면 goodbye 취소
    if (st.playing && stopCurrent) {                 // 끊기 (finally 의 finish 는 건너뜀)
      const s = stopCurrent, old = st.playing;
      st.playing = null; s(); settle(old, false);
    }
    st.playing = ev;
    run(ev);
  }

  function stopAll() {
    st.queue.forEach(q => settle(q, false));
    st.queue = [];
    cancelGoodbye();
    if (st.playing && stopCurrent) { const s = stopCurrent, old = st.playing; st.playing = null; s(); settle(old, false) }
    caption(null);
  }

  /* 안내 하나 받기: {key, basket} → 문구를 붙여 규칙대로 */
  function makeEv(key, basket = null, extra = {}) {
    if (!cfg || !cfg.enabled) return null;
    const msg = cfg.messages[key];
    const text = Rules.text(msg, basket);
    if (!text) { log("모르는 안내 · 칸 번호 없음:", key, basket); return null }
    return {key, basket: msg.basket ? basket : null, text, warning: !!msg.warning, at: Date.now(), ...extra};
  }

  function play(key, basket = null, extra = {}) {
    const ev = makeEv(key, basket, extra);
    if (!ev) { settle(extra, false); return false }
    const d = Rules.offer(st, ev, Date.now());
    st.queue = d.queue;
    if (d.drop) { log("버림:", d.drop, key); settle(ev, false); return false }
    if (d.play) start(d.play);
    return true;
  }

  /* ---- 서버 SSE */
  function connect() {
    if (!window.EventSource || connect.es) return;
    const es = connect.es = new EventSource("/api/announce/stream");
    es.onmessage = e => {
      let ev;
      try { ev = JSON.parse(e.data) } catch { return }
      if (seenIds.has(ev.id)) return;
      seenIds.add(ev.id);
      if (seenIds.size > 200) seenIds = new Set([...seenIds].slice(-100));
      // 오래된 것은 서버가 거름 (재연결 때 ANNOUNCE_EVENT_TTL). 태블릿 시계는 서버와 다를 수 있어 여기서는 안 봄
      play(ev.key, ev.params && ev.params.basket != null ? ev.params.basket : null);
    };
    es.onerror = () => { if (es.readyState === EventSource.CLOSED) connect.es = null };   // 204(꺼짐) 등
  }

  async function init() {
    if (location.search.includes("selftest")) return selftest();
    try {
      const r = await fetch("/api/announce/messages");
      cfg = await r.json();
    } catch { setTimeout(init, 10000); return }
    renderButton();
    if (!cfg.enabled) return;
    $("#annSound")?.addEventListener("click", onButton);
    // 소리를 켜 둔 키오스크: 아무 곳이나 처음 터치해도 소리가 열림
    //   (버튼 자체는 빼고 — 누르는 순간 버튼이 작아지면 손을 뗄 때 버튼 밖이라 click 이 안 옴)
    const anyTouch = e => {
      if (e.target.closest && e.target.closest("#annSound")) return;
      document.removeEventListener("pointerdown", anyTouch, true);
      if (soundOn()) unlock();
    };
    document.addEventListener("pointerdown", anyTouch, true);
    if (window.speechSynthesis) speechSynthesis.getVoices();   // 목소리 목록 미리 불러오기
    connect();
  }

  /* ---- /kiosk?selftest : 재생 규칙 테스트 결과를 화면에 */
  async function selftest() {
    const s = document.createElement("script");
    s.src = "js/kiosk_announce_cases.js";
    s.onload = () => {
      const res = root.KioskAnnounceCases.run(Rules);
      const box = document.createElement("pre");
      box.id = "annSelftest";
      box.className = "ann-selftest " + (res.failed ? "fail" : "ok");
      box.textContent = `재생 규칙 테스트: ${res.passed} 통과 / ${res.failed} 실패\n\n` + res.lines.join("\n");
      document.body.appendChild(box);
      document.title = `selftest ${res.failed ? "FAIL" : "OK"} ${res.passed}/${res.passed + res.failed}`;
    };
    document.head.appendChild(s);
  }

  root.KioskAnnounce = {
    Rules, play, stopAll, unlock,
    cancelGoodbye,                                  // kiosk.js: 새 QR · 번호를 확인하기 시작할 때
    /* QR 결과 안내. → Promise<boolean>: 소리로 끝까지 나오면 true (결과 화면을 그때까지 유지),
       소리가 꺼졌거나 · 끊겼거나 · 못 냈으면 false (화면은 기본 시간에 닫힘). onDuration(초): mp3 길이를 알게 되면 */
    qrResult(ok, order, reason, {onDuration} = {}) {
      const a = Rules.forQR(ok, order, reason);
      const audible = soundOn() && unlocked;
      return new Promise(resolve => {
        const extra = {then: a.then};
        if (audible) Object.assign(extra, {whenDone: resolve, onDuration});
        if (!play(a.key, a.basket, extra) || !audible) resolve(false);
      });
    },
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})(typeof window !== "undefined" ? window : globalThis);
