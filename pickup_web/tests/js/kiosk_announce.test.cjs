// 키오스크 재생 규칙 (static/js/kiosk_announce.js Rules) — node 가 있는 PC 에서:  cd pickup_web && node --test tests/js/
// 같은 테스트를 브라우저에서: https://<PC IP>:8000/kiosk?selftest
const test = require("node:test");
const assert = require("node:assert");
const {Rules} = require("../../static/js/kiosk_announce.js");
const {CASES} = require("../../static/js/kiosk_announce_cases.js");

for (const [name, fn] of CASES) {
  test(name, () => assert.ok(fn(Rules)));
}
