const PREFIX = "ROKEY-PICKUP:";
const RESULT_MS = 3000;        // 결과 화면을 보여 주는 최소 시간 (안내 음성이 나오면 음성이 끝날 때까지)
const RESULT_MAX_MS = 20000;   // 음성이 끝났다는 알림이 없어도 이 시간이면 닫음
const SAME_QR_IGNORE_MS = 6000; // 같은 QR 이 계속 보이면 이 시간 동안은 다시 확인하지 않음
const SCAN_EVERY_MS = 150;
const FAIL_TEXT = {
  already_picked: ["🔁", "이미 수령한 주문이에요", "같은 QR은 다시 쓸 수 없어요"],
  expired:        ["⌛", "만료된 주문이에요", "직원에게 픽업 번호를 알려 주세요"],
  not_ready:      ["⏳", "아직 준비 중이에요", "로봇이 담고 있어요. 휴대폰에 픽업 번호가 뜨면 다시 보여 주세요"],
  unknown:        ["❓", "알 수 없는 QR이에요", "로키편의점 픽업 QR이 맞는지 확인해 주세요"],
  unknown_manual: ["❓", "번호가 맞지 않아요", "픽업 번호와 확인번호 4자리를 다시 확인해 주세요"],
  too_many:       ["✋", "잠시 후 다시 시도해 주세요", "실패가 너무 많아 잠깐 막혔어요"],
  network:        ["📡", "서버에 연결할 수 없어요", "직원에게 알려 주세요"],
};

const $ = s => document.querySelector(s);
const video = $("#video"), canvas = document.createElement("canvas"), ctx = canvas.getContext("2d", {willReadFrequently: true});
let names = {}, detector = null, busy = false, last = {text: null, t: 0}, resetTimer = null, resultSeq = 0;

setInterval(() => { $("#clock").textContent = new Date().toTimeString().slice(0, 5) }, 1000);
$("#clock").textContent = new Date().toTimeString().slice(0, 5);

fetch("/api/products").then(r => r.json())
  .then(d => { for (const p of d.products) names[p.id] = p })
  .catch(() => {});

/* ---------------- 카메라 (전면 / 후면 전환)
 * 처음 쪽: URL ?cam=front|back > localStorage(kioskCam) > 전면. facingMode 는 {ideal} 로 요청 → 원하는 쪽이 없으면 있는 카메라로 열림
 * 카메라가 2개 이상일 때만 "🔄 카메라 전환" (첫 스트림을 연 뒤 enumerateDevices — 권한 전에는 장치 정보가 비어 있을 수 있음)
 * 화면 거울 반전은 전면일 때만 (CSS video.mirror). QR 인식은 반전 없는 원본 프레임 (detector.detect(video) · drawImage(video))
 */
const CAM_KEY = "kioskCam";                                // localStorage: "front" | "back"
const CAM_FACING = {front: "user", back: "environment"};
const CAM_NAME = {front: "전면", back: "후면"};
let camStream = null, camSide = "front", camCount = 0, camSwitching = false, scanning = false;

function camWanted() {
  const q = new URLSearchParams(location.search).get("cam");
  if (q === "front" || q === "back") return q;               // URL 이 우선
  return localStorage.getItem(CAM_KEY) === "back" ? "back" : "front";
}

function camFail(msg) {
  $("#camerr").classList.add("on"); $("#frame").style.display = "none";
  $("#camerrMsg").innerHTML = msg + "<br><br>오른쪽 <b>수동 입력</b>을 쓰세요.";
  $("#engine").textContent = "카메라 없음 · 수동 입력만 가능";
  $("#camSwitch").hidden = true;
}

function camNote(msg) {                                    // 카메라 화면 위 짧은 안내
  const n = $("#camNote");
  n.textContent = msg; n.classList.add("on");
  clearTimeout(camNote.t); camNote.t = setTimeout(() => n.classList.remove("on"), 3500);
}

function camStop() {
  if (camStream) camStream.getTracks().forEach(t => t.stop());
  camStream = null; video.srcObject = null;
}

/* 연 스트림이 실제로 어느 쪽인지 (facingMode 를 알려 주지 않는 노트북 웹캠 등은: 카메라가 하나면 전면, 아니면 요청한 쪽) */
function camActualSide(stream, wanted) {
  const f = stream.getVideoTracks()[0]?.getSettings?.().facingMode;
  if (f === "environment") return "back";
  if (f === "user") return "front";
  return camCount === 1 ? "front" : wanted;
}

async function camOpen(side) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {facingMode: {ideal: CAM_FACING[side]}, width: {ideal: 1280}, height: {ideal: 720}}, audio: false});
  camStream = stream;
  video.srcObject = stream;
  await video.play().catch(() => {});
  return stream;
}

async function camCountDevices() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    camCount = devs.filter(d => d.kind === "videoinput").length;
  } catch { camCount = 0 }
  $("#camSwitch").hidden = camCount < 2;
}

function camShow(side) {
  camSide = side;
  video.classList.toggle("mirror", side === "front");      // 전면만 거울처럼
  $("#engine").textContent = `QR 인식: ${detector ? "BarcodeDetector (브라우저 기본)" : "jsQR"} · ${CAM_NAME[side]} 카메라`
    + (camCount ? ` (카메라 ${camCount}개)` : "");
}

async function startCamera() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    camFail(`보안 연결(https)이나 localhost가 아니라서 브라우저가 카메라를 막았어요.<br>
      가게 PC에서 <code>http://localhost:8000/kiosk</code> 로 열어 주세요.`);
    return;
  }
  const wanted = camWanted();
  let stream;
  try {
    stream = await camOpen(wanted);
  } catch (e) {
    camFail(e.name === "NotAllowedError" ? "카메라 권한이 거부되었어요. 주소창의 카메라 아이콘에서 허용해 주세요."
      : e.name === "NotFoundError" ? "연결된 카메라가 없어요." : `카메라 오류: ${e.name || e.message}`);
    return;
  }
  await camCountDevices();                                 // 권한을 받은 뒤라 장치 목록이 정확함
  if ("BarcodeDetector" in window) {
    try {
      const formats = await BarcodeDetector.getSupportedFormats();
      if (formats.includes("qr_code")) detector = new BarcodeDetector({formats: ["qr_code"]});
    } catch {}
  }
  if (!detector && typeof jsQR !== "function") { camFail("QR 인식 기능을 불러오지 못했어요 (static/vendor/jsQR.js)."); return }
  camShow(camActualSide(stream, wanted));
  if (!scanning) { scanning = true; loop() }
}

/* 🔄 카메라 전환: 지금 스트림의 track 을 모두 멈춘 뒤 반대쪽으로. 실패하면 이전 쪽으로 되돌림 */
async function switchCamera() {
  if (camSwitching || camCount < 2) return;
  camSwitching = true;
  const btn = $("#camSwitch"), prev = camSide, next = prev === "front" ? "back" : "front";
  btn.disabled = true;
  camStop();                                               // 태블릿은 카메라 둘을 동시에 못 여는 경우가 많음
  try {
    const stream = await camOpen(next);
    const got = camActualSide(stream, next);
    camShow(got);
    localStorage.setItem(CAM_KEY, got);
    if (got !== next) camNote(`${CAM_NAME[next]} 카메라가 없어 ${CAM_NAME[got]} 카메라를 써요`);
  } catch (e) {
    camStop();
    try {
      const stream = await camOpen(prev);
      camShow(camActualSide(stream, prev));
      camNote(`${CAM_NAME[next]} 카메라를 열지 못했어요 — ${CAM_NAME[prev]} 카메라로 돌아왔어요`);
    } catch (e2) {
      camFail(`카메라를 다시 열지 못했어요: ${e2.name || e2.message}`);
    }
  } finally {
    camSwitching = false; btn.disabled = false;
  }
}
/* 지금 카메라 상태 (점검 · 자동 시험용) */
function camState() {
  return {side: camSide, wanted: camWanted(), count: camCount, switching: camSwitching, mirror: video.classList.contains("mirror"),
          tracks: camStream ? camStream.getTracks().map(t => t.readyState) : []};
}
$("#camSwitch").addEventListener("click", switchCamera);
navigator.mediaDevices?.addEventListener?.("devicechange", () => { if (camStream) camCountDevices() });

async function readQR() {
  if (video.readyState < 2 || !video.videoWidth) return null;
  if (detector) {
    const r = await detector.detect(video);
    return r.length ? r[0].rawValue : null;
  }
  const w = Math.min(640, video.videoWidth), h = Math.round(video.videoHeight * w / video.videoWidth);
  canvas.width = w; canvas.height = h;
  ctx.drawImage(video, 0, 0, w, h);
  const code = jsQR(ctx.getImageData(0, 0, w, h).data, w, h, {inversionAttempts: "dontInvert"});
  return code ? code.data : null;
}

async function loop() {
  if (!busy) {
    try { const text = await readQR(); if (text) onQR(text) } catch {}
  }
  setTimeout(loop, SCAN_EVERY_MS);
}

function onQR(text) {
  const now = Date.now();
  // 같은 QR 이 연속으로 잡혀도 한 번만 확인 (계속 보이는 동안은 시간 연장)
  if (text === last.text && now - last.t < SAME_QR_IGNORE_MS) { last.t = now; return }
  last = {text, t: now};
  if (!text.startsWith(PREFIX)) { showFail("unknown"); return }
  verify("/api/pickup/verify", {token: text.slice(PREFIX.length)});
}

/* ---------------- 수동 입력 */
$("#check").addEventListener("input", e => { e.target.value = e.target.value.replace(/\D/g, "").slice(0, 4) });
$("#manual").addEventListener("submit", e => {
  e.preventDefault();
  if (busy) return;
  const code = $("#code").value.trim(), check = $("#check").value.trim();
  if (!code) { $("#code").focus(); return }
  if (check.length !== 4) { $("#check").focus(); return }
  verify("/api/pickup/manual", {pickup_code: code, check}, true);
});

/* ---------------- 화면 키패드: 입력칸을 터치하면 나옴 (터치 화면에서 OS 키보드가 안 뜨는 키오스크용) */
const PAD = {
  code: ["A", "1", "2", "3", "-", "4", "5", "6", "⌫", "7", "8", "9", "지움", "0", "다음 ›"],
  check: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "⌫", "0", "확인"],
};
let padFor = null;
function showPad(id) {
  padFor = id;
  const pad = $("#kpad");
  pad.className = "kpad " + id;
  pad.innerHTML = PAD[id].map(k => `<button type="button" data-k="${k}" class="${/^\d$|^A$|^-$/.test(k) ? "" : "fn"}">${k}</button>`).join("");
  pad.hidden = false;
  $("#manual").closest(".panel").classList.add("typing");     // 키패드가 들어가게 안내 문구를 숨기고 칸을 줄임
  document.querySelectorAll("#manual input").forEach(el => el.classList.toggle("on", el.id === id));
}
function hidePad() {
  $("#kpad").hidden = true; padFor = null;
  $("#manual").closest(".panel").classList.remove("typing");
  document.querySelectorAll("#manual input").forEach(el => el.classList.remove("on"));
}
["code", "check"].forEach(id => {
  const el = $("#" + id);
  el.addEventListener("pointerdown", () => showPad(id));
  el.addEventListener("focus", () => showPad(id));
});
$("#kpad").addEventListener("pointerdown", e => e.preventDefault());   // 키를 눌러도 입력칸 선택이 풀리지 않게
$("#kpad").addEventListener("click", e => {
  const k = e.target.dataset?.k;
  if (!k || !padFor) return;
  const el = $("#" + padFor);
  if (k === "⌫") el.value = el.value.slice(0, -1);
  else if (k === "지움") el.value = "";
  else if (k === "다음 ›") { $("#check").focus(); showPad("check"); return }
  else if (k === "확인") { hidePad(); $("#manual").requestSubmit(); return }
  else if (el.value.length < el.maxLength) el.value += k;
  el.dispatchEvent(new Event("input"));
  if (padFor === "check" && el.value.length === 4) $("#manualBtn").focus();
});

/* ---------------- 서버 확인 + 결과 화면 */
async function verify(url, body, manual = false) {
  if (busy) return;
  busy = true;
  window.KioskAnnounce?.cancelGoodbye();          // 새 QR · 번호 → 앞 손님 인사(goodbye) 취소
  showResult("wait", `<div class="r-icon">🔎</div><div class="r-title">확인 중…</div>`, false);
  let r, d = {};
  try {
    r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    d = await r.json().catch(() => ({}));
  } catch { showFail("network"); return }
  if (r.ok && d.ok) showOk(d.order);
  else showFail(d.reason === "unknown" && manual ? "unknown_manual" : d.reason || "network");
}

/* 상품 그림: image(사진 URL)가 있으면 <img>, 없거나 로딩 실패하면 이모티콘 */
const escA = v => String(v ?? "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
window.picFail = el => el.replaceWith(document.createTextNode(el.dataset.e || ""));
const pic = p => p.image
  ? `<img class="pimg-i" src="${escA(p.image)}" alt="${escA(p.name)}" data-e="${escA(p.emoji)}" onerror="picFail(this)">`
  : (p.emoji ?? "");
const label = (id, n) => { const p = names[id]; return `${p ? pic(p) + " " + p.name : id} ${n}개` };

function showOk(o) {
  const picked = Object.entries(o.picked || {}), staff = Object.entries(o.staff_items || {});
  const staffTxt = staff.map(([k, n]) => label(k, n)).join(", ");
  // 로봇이 건너뛴 상품: 직원에게 받아 감 (이유는 쉬운 문구)
  const skipped = Object.entries(o.skipped || {}), why = o.skip_reasons || {};
  const skipHtml = skipped.length ? `<div class="r-skip"><div class="r-skip-h">⚠️ 로봇이 담지 못한 상품 — 직원에게 받아 가세요</div>${skipped.map(([k, n]) =>
    `<div>${label(k, n)} <small>· ${escA(why[k] || "로봇이 담지 못했어요")}</small></div>`).join("")}</div>` : "";
  const slot = o.slot ? `<div class="r-slot"><b>${o.slot}번</b> 구역의 장바구니를 들고 가세요</div>` : "";
  showResult("ok", `
    <div class="r-icon">✅</div>
    <div class="r-sub">주문번호</div>
    <div class="r-code">${o.pickup_code}</div>
    ${slot || `<div class="r-title">${picked.length ? `바구니 ${o.pickup_code}을 가져가세요` : "수령 확인됐어요"}</div>`}
    ${picked.length ? `<div class="r-items">${picked.map(([k, n]) => `<span>${label(k, n)}</span>`).join("")}</div>` : ""}
    ${skipHtml}
    ${staff.length ? `<div class="r-staff">🧑‍💼 직원에게 ${staffTxt}를 받아 가세요</div>` : ""}`,
    true, opts => window.KioskAnnounce?.qrResult(true, o, null, opts));      // 안내 음성 (kiosk_announce.js)
}

function showFail(reason) {
  const [icon, title, msg] = FAIL_TEXT[reason] || FAIL_TEXT.unknown;
  showResult("fail", `<div class="r-icon">${icon}</div><div class="r-title">${title}</div><div class="r-msg">${msg}</div>`,
    true, opts => window.KioskAnnounce?.qrResult(false, null, reason, opts));   // 안내 음성 (kiosk_announce.js)
}

/* 결과 화면: 최소 RESULT_MS, 안내 음성이 나오면 끝날 때까지 (최대 RESULT_MAX_MS). 음성이 꺼짐 · 실패면 RESULT_MS 에 닫힘
   voice({onDuration}) → Promise<boolean> (KioskAnnounce.qrResult). 진행 막대는 mp3 길이를 알게 되면 그 길이로 다시 */
function showResult(kind, html, autoClose = true, voice = null) {
  busy = true;
  const seq = ++resultSeq, el = $("#result");
  el.className = `result on ${kind}`;
  el.innerHTML = html + (autoClose ? `<div class="r-bar run" style="animation-duration:${RESULT_MS}ms"></div>` : "");
  clearTimeout(resetTimer);
  if (!autoClose) return;
  const bar = el.querySelector(".r-bar");
  const minShown = new Promise(r => { resetTimer = setTimeout(r, RESULT_MS) });
  let spoken = Promise.resolve(false);
  try {
    const p = voice && voice({onDuration: sec => {
      if (seq !== resultSeq) return;
      bar.classList.remove("run"); void bar.offsetWidth;                  // 막대를 다시 채워 음성 길이만큼
      bar.style.animationDuration = `${Math.round(sec * 1000)}ms`; bar.classList.add("run");
    }});
    if (p && p.then) spoken = Promise.race([p.catch(() => false), new Promise(r => setTimeout(r, RESULT_MAX_MS))]);
  } catch {}
  Promise.all([minShown, spoken]).then(() => { if (seq === resultSeq) reset() });
}

function reset() {  // 다시 스캔 대기. 결과 화면 동안은 QR 을 안 읽으므로 같은 QR 무시 시간을 닫힌 때부터 다시 셈
  hidePad();
  if (last.text) last.t = Date.now();
  $("#result").className = "result";
  $("#code").value = ""; $("#check").value = "";
  busy = false;
}

startCamera();
