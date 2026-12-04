/* 키오스크 재생 규칙 테스트 (kiosk_announce.js 의 Rules) — 브라우저 /kiosk?selftest 와 node 가 같이 씀
 *   node:  cd pickup_web && node --test tests/js/
 */
(function (root) {
  "use strict";
  const ev = (key, at, o = {}) => ({key, basket: null, at, warning: key.startsWith("warn_"), text: key, ...o});

  const CASES = [
    ["빈 상태에서 일반 안내는 바로 재생", R => {
      const d = R.offer({playing: null, queue: []}, ev("show_qr", 0), 0);
      return d.play && d.play.key === "show_qr" && !d.queue.length && !d.drop;
    }],
    ["재생 중이면 일반 안내는 큐에", R => {
      const d = R.offer({playing: ev("show_qr", 0), queue: []}, ev("goodbye", 100), 100);
      return !d.play && d.queue.length === 1 && d.queue[0].key === "goodbye";
    }],
    ["경고는 재생 중이어도 바로 (끊고 먼저)", R => {
      const d = R.offer({playing: ev("goodbye", 0), queue: [ev("show_qr", 0)]}, ev("warn_no_qr", 50), 50);
      return d.play && d.play.key === "warn_no_qr" && d.queue.length === 1 && d.queue[0].key === "show_qr";
    }],
    ["같은 경고가 재생 중이면 하나만", R => {
      const d = R.offer({playing: ev("warn_no_qr", 0), queue: []}, ev("warn_no_qr", 10), 10);
      return !d.play && d.drop === "dup";
    }],
    ["같은 일반 안내가 재생 중이면 하나만", R => {
      const d = R.offer({playing: ev("qr_invalid", 0), queue: []}, ev("qr_invalid", 10), 10);
      return !d.play && d.drop === "dup" && !d.queue.length;
    }],
    ["같은 안내가 큐에 있으면 하나만", R => {
      const d = R.offer({playing: ev("show_qr", 0), queue: [ev("goodbye", 5)]}, ev("goodbye", 10), 10);
      return d.drop === "dup" && d.queue.length === 1;
    }],
    ["다른 안내는 차례로 큐에", R => {
      const d = R.offer({playing: ev("show_qr", 0), queue: [ev("goodbye", 5)]}, ev("qr_invalid", 10), 10);
      return !d.drop && d.queue.length === 2 && d.queue[1].key === "qr_invalid";
    }],
    ["방금 끝난 같은 안내는 버림 (REPEAT_MS 안)", R => {
      const st = {playing: null, queue: [], lastEnd: {id: "qr_invalid", at: 1000}};
      return R.offer(st, ev("qr_invalid", 1500), 1500).drop === "repeat"
        && !!R.offer(st, ev("qr_invalid", 1000 + R.REPEAT_MS + 1), 1000 + R.REPEAT_MS + 1).play;
    }],
    ["다음 안내: 5초 넘게 밀린 것은 버림", R => {
      const n = R.next([ev("show_qr", 0), ev("goodbye", 4000)], R.STALE_MS + 1000);
      return n.ev && n.ev.key === "goodbye" && n.dropped.length === 1 && n.dropped[0].key === "show_qr";
    }],
    ["다음 안내: 전부 오래됐으면 없음", R => {
      const n = R.next([ev("show_qr", 0), ev("goodbye", 10)], R.STALE_MS + 100);
      return n.ev === null && n.dropped.length === 2 && !n.queue.length;
    }],
    ["다음 안내: 큐 순서대로", R => {
      const n = R.next([ev("goodbye", 0), ev("show_qr", 1)], 100);
      return n.ev.key === "goodbye" && n.queue.length === 1 && n.queue[0].key === "show_qr";
    }],
    ["QR 성공 → pickup_any (이어 말하기 없음)", R => {
      const a = R.forQR(true, {picked: {cola: 1}, staff_items: {}});
      return a.key === "pickup_any" && a.then.length === 0;
    }],
    ["로봇 상품 + 직원 상품 → pickup_any 뒤에 pickup_mixed", R => {
      const a = R.forQR(true, {picked: {cola: 1}, staff_items: {spam: 1}});
      return a.key === "pickup_any" && a.then.join() === "pickup_mixed";
    }],
    ["이어 말하기: 끝나면 다음 것, 마지막이면 없음", R => {
      const n = R.afterEnd({key: "pickup_any", then: ["pickup_mixed"]});
      return n.key === "pickup_mixed" && n.then.length === 0 && R.afterEnd({key: "pickup_mixed", then: []}) === null
        && R.afterEnd({key: "show_qr"}) === null;
    }],
    ["pickup_mixed 가 끝나면 goodbye", R => {
      const gb = {at: null};
      R.endGoodbye(gb, ev("pickup_mixed", 0), 0);
      return R.dueGoodbye(gb, R.GOODBYE_AFTER_MS);
    }],
    ["QR 성공, 주문에 칸 번호가 있어도 → pickup_any (칸 번호 안내 안 함)", R => {
      const a = R.forQR(true, {basket: 2, picked: {cola: 1}, staff_items: {}});
      return a.key === "pickup_any" && a.basket === null;
    }],
    ["QR 성공, 직원 준비 상품만 → pickup_staff", R =>
      R.forQR(true, {picked: {}, staff_items: {spam: 1}}).key === "pickup_staff"
      && R.forQR(true, {basket: 1, picked: {}, staff_items: {spam: 1}}).key === "pickup_staff"],
    ["로봇이 건너뛴 상품 (직원이 전달) → pickup_any 뒤에 pickup_mixed", R => {
      const a = R.forQR(true, {picked: {cola: 1}, staff_items: {}, skipped: {spam_can: 2}});
      return a.key === "pickup_any" && a.then.join() === "pickup_mixed";
    }],
    ["로봇이 전부 건너뜀 (직원이 전달) → pickup_staff", R =>
      R.forQR(true, {picked: {}, staff_items: {}, skipped: {spam_can: 1}}).key === "pickup_staff"],
    ["QR 실패: 없는 주문 · 잘못된 QR → qr_invalid (세진 문구)", R =>
      ["unknown", "unknown_manual", "이상한이유", undefined].every(r => R.forQR(false, null, r).key === "qr_invalid")],
    ["QR 실패 이유별 안내 (이미 수령 · 만료 · 준비 중 · 너무 많이 틀림 · 서버 끊김)", R =>
      R.forQR(false, null, "already_picked").key === "qr_already_picked"
      && R.forQR(false, null, "expired").key === "qr_expired"
      && R.forQR(false, null, "not_ready").key === "qr_not_ready"
      && R.forQR(false, null, "too_many").key === "qr_too_many"
      && R.forQR(false, null, "network").key === "qr_network"
      && R.forQR(false, null, "expired").then.length === 0],
    ["수령 성공 안내가 끝나고 GOODBYE_AFTER_MS 뒤 goodbye (정상)", R => {
      const gb = {at: null};
      R.endGoodbye(gb, ev("pickup_any", 0), 10000);               // 끝난 때부터 셈 (큐에 넣지 않음)
      const early = R.dueGoodbye(gb, 10000 + R.GOODBYE_AFTER_MS - 1);
      const late = R.dueGoodbye(gb, 10000 + R.GOODBYE_AFTER_MS);
      return R.GOODBYE_AFTER_MS === 3000 && !early && late && gb.at === null && !R.dueGoodbye(gb, 99999);
    }],
    ["pickup_staff 가 끝나도 goodbye", R => {
      const gb = {at: null};
      R.endGoodbye(gb, ev("pickup_staff", 0), 0);
      return R.dueGoodbye(gb, R.GOODBYE_AFTER_MS);
    }],
    ["성공 안내가 오래 밀렸다 끝나도 goodbye 는 버리지 않음 (끝난 때부터 셈)", R => {
      const gb = {at: null}, end = 0 + R.STALE_MS * 3;            // 안내가 STALE_MS 보다 길게 걸림
      R.endGoodbye(gb, ev("pickup_any", 0), end);
      return R.dueGoodbye(gb, end + R.GOODBYE_AFTER_MS);
    }],
    ["3초 안에 새 QR → goodbye 취소", R => {
      const gb = {at: null};
      R.endGoodbye(gb, ev("pickup_any", 0), 1000);
      R.cancelGoodbye(gb);                                         // kiosk.js verify() 시작 때
      return !R.dueGoodbye(gb, 1000 + R.GOODBYE_AFTER_MS + 1);
    }],
    ["3초 안에 qr_invalid 시작 → goodbye 취소, qr_invalid 가 끝나도 다시 예약 안 함", R => {
      const gb = {at: null};
      R.endGoodbye(gb, ev("pickup_any", 0), 1000);
      R.cancelGoodbye(gb);                                         // 다른 안내 start()
      R.endGoodbye(gb, ev("qr_invalid", 1500), 4000);              // qr_invalid 가 끝남
      return !R.dueGoodbye(gb, 20000);
    }],
    ["다른 안내가 끝나면 goodbye 없음", R => {
      const gb = {at: null};
      return ["qr_invalid", "show_qr", "warn_no_qr", "goodbye"].every(k => {
        R.endGoodbye(gb, ev(k, 0), 0);
        return !R.dueGoodbye(gb, 60000);
      });
    }],
    ["문구 그대로 (칸 번호를 줘도 무시)", R =>
      R.text({text: "안녕히 가십시오.", basket: false}, 3) === "안녕히 가십시오." && R.text(undefined) === null],
  ];

  function run(Rules) {
    let passed = 0, failed = 0;
    const lines = [];
    for (const [name, fn] of CASES) {
      let ok = false, err = "";
      try { ok = !!fn(Rules) } catch (e) { err = " — " + e.message }
      ok ? passed++ : failed++;
      lines.push(`${ok ? "✅" : "❌"} ${name}${err}`);
    }
    return {passed, failed, lines};
  }

  const api = {CASES, run};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.KioskAnnounceCases = api;
})(typeof window !== "undefined" ? window : globalThis);
