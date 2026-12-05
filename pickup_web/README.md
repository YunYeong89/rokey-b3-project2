# 로키편의점 픽업 주문 웹

손님이 웹에서 주문하면 로봇이 매대에서 재고를 확인하고 상품을 바구니에 담습니다.
직원 화면에서는 재고를 **창고 / 진열 / 카메라** 세 가지로 나눠 봅니다.

| 구분 | 필드 | 뜻 |
|---|---|---|
| 창고 재고 | `warehouse` | 매대에 아직 안 꺼낸 재고. **입고 +5** 버튼으로 늘어남 |
| 진열 재고 | `stock` | 매대에 놓인 재고. 손님 화면의 "남은 n개", 로봇이 집는 대상. **진열 +1**은 창고에서 1개를 꺼내 옮김 |
| 카메라 | (`/vision_count`) | 로봇이 매대를 찍어 센 개수. 진열 재고와 다르면 "불일치", **카메라값 반영**으로 진열 재고를 고침 |

상태: 진열 재고가 `LOW_STOCK`(=1) 이하이면 **보충 필요**, 이때 창고 재고도 0이면 **발주 필요**

### 실물 / 가상 상품
| 구분 | `robot` | 개수 | 처리 |
|---|---|---|---|
| 실물 | `true` | 9종 | 로봇이 매대에서 카메라로 확인하고 집어서 바구니에 담음 |
| 가상 | `false` | 19종 | 로봇은 건너뛰고 **직원이 준비**. 완료 상태 JSON의 `staff_items`로 전달 |

## 폴더 구조
```
pickup_web/
├── web_server.py          웹 서버 실행 진입점 (옵션 처리 → pickup 패키지 조립)
├── robot_order_node.py    로봇 쪽 주문 처리 ROS2 노드 뼈대. TODO 자리에 기존 robot_control 함수 연결
├── pickup/                서버 코드 (패키지)
│   ├── config.py          경로·설정값 (픽업 만료, 실패 제한, LOW_STOCK …) 한곳에서 관리
│   ├── catalog.py         상품 목록 (data/products.json), 로봇/직원 상품 나누기
│   ├── inventory.py       재고(진열·창고·카메라)와 직원 알림 (Store)
│   ├── orders.py          주문·픽업 기록, 픽업 번호·확인번호 (Orders)
│   ├── history.py         고객 구매 이력·추천 반응 (SQLite). CLI: python3 -m pickup.history
│   ├── auth.py            로그인 계정·세션 (admin / user). CLI: python3 -m pickup.auth
│   ├── recommender.py     추천 (Recommender.home / for_basket / substitute)
│   ├── rec_lgbm.py        선택 옵션: 첫 화면 LightGBM 랭킹 (특징 계산 · 모델 점수, 아래 "LightGBM 첫 화면")
│   ├── rec_newitem.py     선택 옵션: 장바구니 칸3 새 상품 칸 (아래 "새 상품 칸")
│   ├── rec_bandit.py      선택 옵션: 장바구니 방식을 손님마다 고르는 LinUCB 밴딧 (아래 "장바구니 밴딧")
│   ├── robot.py           웹 ↔ 로봇 연결: RobotLink(ROS2) / MockRobot(데모)
│   ├── service.py         위를 하나로 묶은 서버 상태 (PickupService), 로봇 상태 처리
│   └── api/               FastAPI 라우터 (화면별)
│       ├── auth.py        로그인 (/api/login, logout, me) + 권한 확인 (current_user, require_admin)
│       ├── shop.py        손님 주문 (/api/products, order, status, choice)
│       ├── recommend.py   추천·반응 기록·고객 이력 (/api/recommend*, rec_event, rec_stats(관리자), customer)
│       ├── staff.py       직원 화면 (/api/inventory, scan, restock, pickups, members) - 관리자만
│       ├── pickup.py      QR 픽업 (/api/pickup/*)
│       ├── pages.py       화면 html, /data/* 공개 파일
│       └── schemas.py     요청 본문 모델
├── static/
│   ├── index.html         손님 주문 화면(+ 픽업 QR) + 직원 재고·픽업 대기 화면 (탭으로 전환, 직원 탭은 관리자만)
│   ├── kiosk.html         가게 픽업 키오스크 (/kiosk). 카메라로 QR 인식 또는 번호 입력
│   ├── css/, js/          화면별 스타일·스크립트 (index.*, kiosk.*)
│   ├── vendor/jsQR.js     QR 인식 라이브러리 jsQR 1.4.0 (Apache-2.0). 가게 네트워크가 막혀도 되게 파일로 포함
│   └── manifest.json, icon.png   휴대폰 "홈 화면에 추가"용 (PWA)
├── data/
│   ├── products.json      상품 목록(28종)·속성·매대 위치. 서버, 로봇 노드, 브라우저 데모가 모두 읽음
│   ├── recommend/         추천 엔진이 읽는 분석 결과 (아래 "분석 데이터 파일")
│   └── runtime/           서버가 만드는 파일 (git 제외, /data 로 공개 안 함)
│       ├── inventory.json       재고. 지우면 products.json 기본값으로 초기화
│       ├── orders.json          주문·픽업 기록. 서버를 다시 켜도 수령 대기 주문 유지
│       ├── customer_history.db  고객 구매 이력·추천 반응
│       └── users.json           로그인 계정 (비밀번호는 PBKDF2 해시). 없으면 기본 계정으로 새로 만듦
└── analysis/              추천 실험 모음 (analysis/README.md): 노트북 01~06 · 04_2 · 05_1, scripts/ (웹 재생 · 비교 · 밴딧 실험),
                           recommender/ (결과). 서버는 관리자 '실험' 탭에서 evaluation_v3/experiment_results.csv 만 읽음
```
- `/data/*` 로는 `products.json`, `recommend/*` 만 내려받을 수 있음 (`runtime/` 은 404)
- 화면 html 은 css·js 를 상대 경로로 불러서, 서버 없이 `static/index.html` 을 직접 열어도 동작

## 실행
```bash
pip install fastapi uvicorn "qrcode[pil]"   # 컨테이너 안이면 --break-system-packages
# 또는 pip install -r requirements.txt  (첫 화면 LightGBM 옵션용 lightgbm 포함. 없어도 서버는 R 로 동작)
# 또는 QR 패키지만 apt 로: sudo apt install python3-qrcode

# 1) 로봇 없이 웹만 시연 (데모 로봇이 흉내 냄)
python3 web_server.py --mock
python3 web_server.py --mock --pickup-expire-min 1   # 픽업 만료를 1분으로 (테스트용)

# 2) 로봇 연결 (ROS2 환경을 source 한 터미널에서)
python3 web_server.py                # 터미널 1
python3 robot_order_node.py          # 터미널 2
```
- 손님 화면: `http://<PC IP>:8000/` (로그인 안 해도 주문 가능)
- 직원 화면: `http://<PC IP>:8000/#staff` (관리자 로그인 필요)
- 픽업 키오스크: 가게 PC(로봇 PC)에서 `http://localhost:8000/kiosk` (아래 "QR 픽업" 참고)
- 같은 와이파이의 휴대폰에서 접속 → 공유 메뉴 → **홈 화면에 추가** 하면 앱처럼 열립니다.
- `index.html`만 브라우저로 열어도 서버 없이 **브라우저 데모**로 동작합니다.

### 관리자 대시보드에 더미 기록 채우기 (`pickup/analytics/seed_history.py`)
`--demo` 없이 실제 기록 폴더(`data/runtime`)의 대시보드에도 그래프가 보이게, **어제까지 30일치** 더미 기록을 한 번만 넣습니다. **서버를 끈 상태에서** 실행하세요.
```bash
python3 -m pickup.analytics.seed_history            # 넣기 (이미 있으면 넣지 않고 알려 줌)
python3 -m pickup.analytics.seed_history --clear    # 더미만 지우기
```
- 모든 기록은 `source='mock'`이고 주문 uid · 추천 rec_id 가 `seed-mock-` 로 시작 → 지우기는 이 표시가 있는 행만 (`--mock` 테스트 주문은 남음)
- 주문 번호는 음수, 더미 회원은 `seed_cust01`~`40` (로그인 계정 아님 → 실제 회원 추천에 영향 없음), 오늘 기록 없음
- `inventory.json` · `orders.json` · `users.json` · 카메라 개수는 안 건드림. `inventory_history` 는 실제 기록이 없는 (날짜, 상품) 칸만 채움 (`source='mock'`)
- 대시보드에 mock 기록(더미 또는 `--mock` 주문)이 섞여 있으면 위쪽에 **🧪 시연 데이터 포함** 띠. 데이터 필터를 "실제 로봇"으로 바꾸면 실제 기록만

## 로그인 (`pickup/auth.py`, `data/runtime/users.json`)
손님 화면 오른쪽 위 **👤 로그인** → ID + 비밀번호. 로그인하지 않아도 손님 화면(주문·픽업)은 그대로 쓸 수 있습니다.

| 구분 | 기본 계정 | 할 수 있는 것 |
|---|---|---|
| 관리자 | `admin` / `admin1234` | **📋 직원 · 재고**(재고, 점검, 보충, 픽업 대기, 키오스크 열기) + **👥 회원** 탭만. 주문 화면·장바구니 바·추천은 안 보임 |
| 손님 | `user1` / `user1234` | 주문할 때 구매 이력 저장 → 첫 화면 "평소 자주 구매하시는 상품", **🧾 구매 이력** 탭 |
| 손님 (추가) | `user2`, `user3` / `user1234` | `python3 -m pickup.auth set` 으로 추가한 계정 (샘플 이력: user2 우유·시리얼, user3 콜라·과자) |
| 비회원 | (로그인 안 함) | 주문·픽업 가능, 추천은 인기 상품, 구매 이력 저장 안 함 |

- 서버를 처음 켤 때 `users.json`이 없으면 위 기본 계정으로 만듭니다. **시연용 비밀번호이므로 실제로 쓸 때는 바꾸세요**
- 탭: 비회원 🛒 주문하기 / 손님 🛒 주문하기 · 🧾 구매 이력(본인 주문 내역과 자주 산 상품) / 관리자 📋 직원 · 재고 · 👥 회원(계정별 구매 완료 주문 수, 마지막 구매, 자주 산 상품)
  - 관리자는 로그인 직후와 새로고침 때 📋 직원 · 재고가 첫 화면. `#history`, `#staff`, `#members` 로 바로 열기
- 직원 탭은 관리자에게만 보이고, 서버도 직원 API를 관리자 token 에만 허용합니다 (비로그인 401, 손님 403). 키오스크(`/kiosk`)는 로그인 없이 동작
- 구매 이력의 고객 id = 로그인 ID. 서버가 세션으로 정하므로 다른 사람의 이력을 볼 수 없음
- 로그인 유지 `SESSION_HOURS`(=12)시간. 세션은 서버 메모리에 있어서 **서버를 다시 켜면 다시 로그인**해야 함
- 로그인 실패가 1분에 10번을 넘으면 그 IP 는 잠시 막음 (429)
- 브라우저 데모(서버 없음)에서는 같은 기본 계정으로 역할만 흉내 냅니다

```bash
python3 -m pickup.auth list              # 계정 목록
python3 -m pickup.auth set admin admin   # 비밀번호 바꾸기 (입력 받음). 새 ID 면 계정 추가 (role: admin / user)
python3 -m pickup.auth delete user1      # 계정 삭제
# 바꾼 뒤 서버를 다시 켜면 반영
```

## ROS2 토픽 (모두 `std_msgs/String`, 내용은 JSON)
| 토픽 | 방향 | 예시 |
|---|---|---|
| `/order` | 웹 → 로봇 | `{"order_id":3,"items":{"tuna_can":2,"milk_pack":1},"source":"web"}` (`source`: web = 주문마다 새 봉투 / voice = 같은 봉투에 이어 담기) |
| `/order_choice` | 웹 → 로봇 | `{"order_id":3,"choice":"substitute","substitute":"spam_can"}` |
| `/scan_request` | 웹 → 로봇 | `{"reason":"manual"}` |
| `/pickup` | 웹 → 로봇 | `{"order_id":3,"pickup_code":"A-017"}` 손님이 키오스크에서 수령 완료 (`--mock`이면 로그만) |
| `/order_status` | 로봇 → 웹 | `{"state":"picking","current":"tuna_can","done":1,"total":3,...}` |
| `/vision_count` | 로봇 → 웹 | `{"tuna_can":1,"spam_can":3}` |
| `/bag_command` | 웹 → 로봇 | `{"req_id":1,"cmd":"remove","pid":"cola","count":1}` 음성 '빼줘' · '새 봉투' (`cmd`: remove / new_bag / clear_returned / status) |
| `/bag_status` | 로봇 → 웹 | `{"req_id":1,"cmd":"remove","ok":true,"removed":1,"note":"","in_bag":{"tuna_can":1}}` |
| `/emergency/status` | 로봇 → 웹 | 손 감지 감시 노드(원준 `vision_project/emergency.py`) 상태, 초당 20번. 웹은 `order_id` · `pause_id` · `pause_cause` · `state` 만 씀 (아래 '손 감지 일시정지') |

`state` 값: `checking`(재고 확인) → `need_choice`(재고 부족, 손님 선택 대기) → `picking` → `done` / `cancelled` / `error`
로봇 서버(`pickplace_LLM/pickplace_sam3/robot_server.py`)는 `picking` · `done` 에 LLM 이 정한 담는 순서와 이유(`plan`), 완료에 못 담은 상품(`skipped`) · 봉투 안(`in_bag`)을 더 보냅니다.

## 음성 주문 (`/api/voice`, `pickup/api/voice.py`)
음성 앱(`pickplace_LLM/LLM_sam3/main.py --web http://localhost:8000`)이 웹 주문을 만듭니다 (`orders.json` 의 `source: "voice"`). 재고 · 픽업 · 분석에 웹 주문과 똑같이 잡힙니다.
| API | 내용 |
|---|---|
| `POST /api/voice/order {items}` | 주문 → `{order_id}`. 로봇이 바쁘면 409 |
| `GET /api/voice/order/{id}` | 진행 상태 · 담은 상품 · 못 담은 상품 · 봉투 안 · LLM 순서 |
| `POST /api/voice/bag {cmd, pid, count}` | 봉투 명령 (빼기 · 새 봉투 등). 꺼낸 상품은 창고 재고로 되돌리고 직원 알림 |

음성 주문은 고를 화면이 없어서, 재고가 부족하면 손님 선택 대신 **있는 만큼만** 담습니다 (`choice: "partial"` 자동).

## 연결 팁
- 상품 `id`(tuna_can, spam_can …)를 **YOLO 클래스 이름과 똑같이** 맞추면 변환 코드가 필요 없습니다.
- 실제 로봇 연결은 `pickplace_LLM/pickplace_sam3/robot_server.py` (이 토픽들을 구현, LLM 순서로 담기). `robot_order_node.py` 는 예전 뼈대입니다.
- 로봇 없이 웹 + 로봇 서버(가상 팔) + RViz 를 맥북에서 한 번에: `pickplace_LLM/sim/run_mac.sh` (pickplace_LLM/README 12절).
- `robot_order_node.py`는 주문을 스레드에서 처리합니다. 담는 도중에도 손님 선택(`/order_choice`)을 받기 위해서입니다.
  DSR 모션 함수가 같은 노드의 spin과 충돌하면 `MultiThreadedExecutor`를 쓰거나 모션 전용 노드를 따로 두세요.
- 재고는 `data/runtime/inventory.json`에 저장됩니다. 지우면 `data/products.json` 기본값으로 초기화됩니다.
- 완료 상태(`state: "done"`)에는 `picked`(로봇이 담은 상품) 외에 `staff_items`(직원이 준비할 가상 상품, 예: `{"cola": 1}`)가 함께 옵니다.
- 픽업 번호는 서버가 만들므로 로봇 노드는 `done`만 보내면 됩니다. `/pickup`을 받는 `on_pickup()`은 TODO(바구니를 픽업대로 옮기기)입니다.

## 🛒 장바구니 반출 감시 (`../basket_guard`, `pickup/guard.py`, `pickup/api/guard.py`)
C270 카메라로 보관 구역의 바구니를 지켜보다가 **키오스크 QR 수령 없이** 들고 나가면 경보를 울리는 프로그램과 연결합니다.

- **키오스크 수령 완료 → 반출 허용**: `/api/pickup/verify` · `/manual` 이 성공하면 basket_guard 에 픽업 번호를 보내 30초 동안 경보를 끕니다
  (응답을 기다리지 않음. basket_guard 가 꺼져 있어도 수령은 그대로 됨)
- 관리자 헤더 **🛒 반출 감시** 버튼: 어느 탭에서든 감시 상태 (대기 / 감시 중 / 반출 허용 A-017 / 🚨 반출 경보 깜빡임 / 감시 꺼짐), 누르면 탭으로
- 관리자 **🛒 반출 감시** 탭 (`#guard`): 실시간 영상(구역 · 상자 오버레이) · 상태 · 경보 스냅샷 · 경보 해제 · 테스트 인증/경보 · 음소거 · 이벤트 기록
  - **▶ 감시 시작 / ■ 감시 끄기**: 상시 실행 서비스(`basket_guard/install_service.sh` → systemd `--user` `basket-guard`)가 있으면
    `systemctl --user start|stop`, 없으면 `main.py --headless` 를 직접 실행 (로그 `basket_guard/data/guard_web.log`) · 종료 요청
- API (모두 관리자): `GET /api/guard/status`, `POST /api/guard/command {cmd: reset|authorize|test_alarm|mute}`, `POST /api/guard/start|stop`,
  `GET /api/guard/stream?t=<token>` · `/api/guard/alarm.jpg?t=<token>` (`<img>` 는 헤더를 못 보내서 token 을 주소로)
- 설정: `PICKUP_GUARD_URL` (기본 `http://127.0.0.1:8010`), `PICKUP_GUARD_DIR` (기본 `../basket_guard`). 테스트 `tests/test_guard.py`
- **가져가는 구역(slot)**: 로봇 `order_status`(done)의 `slot`(1 / 2) → 주문에 저장(`orders.json` 의 `slot`) →
  손님 내 픽업 · 키오스크 결과 · 직원 픽업 대기 표에 "N번 구역", 키오스크 수령 시 반출 감시에 그 구역만 허용. `--mock` 은 홀수 주문 1번 · 짝수 2번
- 키오스크 수동 입력칸을 터치하면 화면 키패드(A · 0~9 · - · ⌫ · 다음/확인)가 나옵니다 (터치 화면에서 OS 키보드가 안 뜨는 경우)

## QR 픽업
```
손님 주문 → 로봇 담기(done) → 서버가 픽업 번호(A-017)·QR 발급 → 손님 화면에 QR 표시
→ 손님이 가게 키오스크 카메라에 QR → 키오스크가 상품·바구니 안내 → "수령 완료" (같은 QR 다시 못 씀)
```

### 주문 상태 (`data/runtime/orders.json`의 `status`)
| status | 뜻 |
|---|---|
| `in_progress` | 로봇이 확인·담는 중 (로봇 상태 `checking`/`need_choice`/`picking`) |
| `ready_for_pickup` | 로봇이 `done`을 보냄 → 픽업 번호·token 발급, 수령 대기 |
| `picked_up` | 키오스크에서 수령 완료 |
| `expired` | 준비 후 `PICKUP_EXPIRE_MIN`(=30)분 안에 안 가져감. 직원 화면에 "만료 · 바구니 정리"로 표시 |
| `cancelled` / `error` | 로봇이 취소·오류를 보냄 |

- 저장 필드: `order_id, pickup_code, pickup_token, items, picked, staff_items, status, created_at, ready_at, picked_up_at, expires_at` (+ 손님 확인용 `client_secret`, 시간은 유닉스 초)
- `pickup_code`: `A-001` ~ `A-999`를 돌아가며 사용 (수령 대기 중인 번호는 건너뜀). 화면 표시·바구니 라벨용
- `pickup_token`: `secrets.token_urlsafe(16)`. **QR 내용은 `ROKEY-PICKUP:{pickup_token}`** 뿐이고 `order_id`는 넣지 않음
- 확인번호 4자리: `pickup_token`의 SHA-256에서 만든 숫자. QR이 안 될 때 픽업 번호와 함께 입력
- 만료 시간은 `pickup/config.py`의 `PICKUP_EXPIRE_MIN` 또는 `--pickup-expire-min`으로 변경
- 서버를 다시 켜면 `ready_for_pickup` 주문은 그대로 유지되고, 담는 중(`in_progress`)이던 주문은 이어서 할 수 없으므로 `error`로 바뀜
- `data/runtime/orders.json`을 지우면 기록과 주문 번호가 처음부터 다시 시작 (손님 화면의 저장된 주문도 사라짐)

### 픽업 API
| API | 설명 |
|---|---|
| `POST /api/order` | 응답에 `client_secret` 추가: `{"order_id": 3, "client_secret": "..."}` |
| `GET /api/pickup/order/{order_id}?secret=` | 손님 화면용 내 주문 상태 (픽업 번호, 확인번호 `check`, 만료 시각, 로봇 진행 상황). secret 이 틀리면 403 |
| `GET /api/pickup/qr/{order_id}.png?secret=` | QR PNG. `ready_for_pickup`일 때만, `client_secret`이 맞을 때만 (없거나 틀리면 403, 준비 전·수령 후 409) |
| `POST /api/pickup/verify` | `{"token": "..."}` (QR 내용 전체를 보내도 됨) → 성공 `{"ok": true, "order": {...}}` |
| `POST /api/pickup/manual` | `{"pickup_code": "A-017", "check": "1234"}` → verify 와 같음 |
| `GET /api/pickups` | 직원 화면용: 수령 대기 + 최근 3시간 안에 만료된 주문 |

verify / manual 실패는 **400** `{"ok": false, "reason": ..., "message": ...}`

| reason | 뜻 |
|---|---|
| `already_picked` | 이미 수령한 주문 |
| `expired` | 만료된 주문 |
| `not_ready` | 아직 로봇이 담는 중 |
| `unknown` | 없는 token / 번호·확인번호 불일치 / 취소된 주문 |

같은 IP에서 `unknown` 실패가 **1분에 10번**(`FAIL_MAX`, `FAIL_WINDOW_SEC`)을 넘으면 잠시 **429** `too_many`.
(무차별 대입만 막으려는 것이라 `already_picked` 등은 세지 않음 → 키오스크가 수령한 QR을 다시 읽어도 키오스크가 막히지 않음)

### 손님 화면
- 주문하면 `order_id`, `client_secret`을 브라우저 `localStorage`에 저장 → 새로고침해도 진행 상황·QR이 다시 열림
- 담기가 끝나면 큰 픽업 번호, QR, 확인번호, 만료까지 남은 시간, 로봇이 담은 상품 / 직원이 준비할 상품 표시
- 키오스크에서 수령하면 손님 화면도 "수령 완료"로 바뀜 (2초마다 확인)
- 상단 **🎫 내 픽업** 버튼: 저장된 주문의 QR 화면 다시 열기
- QR 아래 "🔆 키오스크에 보여 줄 때 화면 밝기를 높여 주세요" 안내
- 로그인한 손님은 **🧾 구매 이력**에서 수령 대기 중인 주문의 **🎫 픽업 QR 보기** (다른 기기에서 로그인해도 다시 열 수 있음).
  `GET /api/customer` 가 본인 주문 중 `ready_for_pickup` 인 것에만 `pickup: {order_id, client_secret, pickup_code, expires_at}` 를 붙여 줌
- 브라우저 데모(서버 없이 `index.html`만 열기)에서는 픽업 번호만 흉내 내고 QR·키오스크는 동작하지 않음

### 로봇이 건너뛴 상품 (`pickup/skip_reasons.py`)
- 로봇 bridge 의 done · error 에 오는 `skipped = [[상품 id, 이유], ...]` 를 주문에 저장:
  `skipped {id: 개수}`, `skip_reasons {id: 손님 문구}`, `skip_raw` (로봇 원문 — 직원 API · 분석에만, 손님 화면에는 안 보냄).
  같은 done 이 또 와도 처음 것만
- 이유 문구 (로봇 원문 앞부분으로 분류, 모르면 "로봇이 담지 못했어요"): 로봇이 다루지 않는 상품이에요 · 봉투가 꽉 찼어요 ·
  봉투에 안전하게 넣을 방법을 찾지 못했어요 · 매대에서 상품을 찾지 못했어요 · 상품을 집을 방법을 찾지 못했어요 · 집거나 넣는 동작이 실패했어요
- 건너뛴 상품은 항상 직원이 대신 전달: 직원 준비 상품처럼 done 때 재고에서 빼고 판매(`order_items.handled_by='staff_skip'`) · 구매 이력에 넣음
- `robot_logs` 에 `kind='skip'` 한 줄씩 (`error_type` = 이유 분류, `message` = 원문). 건너뛴 상품의 집기 기록은 실패(`error_type='skip'`)
- 화면: 손님(수령 대기 · 수령 완료) · 키오스크 수령 성공은 "⚠️ 로봇이 담지 못한 상품" 목록 (로봇이 담은 상품 아래, 직원 준비 상품 위).
  키오스크 음성은 직원 상품과 같게 (`pickup_any` → `pickup_mixed`, 전부 건너뛰면 `pickup_staff`).
  직원 픽업 표에는 "⚠️ 담지 못함 N개" 태그와 목록 (마우스를 올리면 로봇 원문)
- 맥북 시험: `PICKUP_MOCK_SKIP=spam_can python3 web_server.py --mock` (여러 개 `spam_can,cola`, 확률 `random:0.3`)

### 손 감지 일시정지 (`/emergency/status`, `pickup/emergency_watch.py`)
로봇이 상품을 집을 때 손이 150 mm 안에 들어오면 emergency 노드가 로봇을 멈추고, 손이 빠지면(200 mm 밖 또는 1초 동안 안 보임) 다시 찾아 집습니다.
웹은 이 상태를 **화면에 보여 주기만** 합니다 (로봇 명령 없음).
- 멈춤 판단: `pause_id` 가 있으면 멈춤 (`pause_cause` 가 `Hand…` 면 손, 아니면 안전 확인), `state: "fault"` 는 자동으로 다시 움직이지 않는 정지.
  `would_pause` · `block_motion` 은 쓰지 않음 (센서 준비 안 됨 · 로그 전용 모드에서도 true)
- 손님 진행 화면: 웹이 그 주문을 `picking` 중이고 `order_id` 가 같을 때만, 진행 문구 자리에 안내 (제목 · 단계 · 진행 바는 그대로)
  | 종류 | 안내 |
  |---|---|
  | 손 (`pause_cause: Hand within stop distance`) | ✋ 매대에 손이 감지되어 잠시 멈췄어요 · 손이 빠지면 이어서 담아요 |
  | 안전 확인 (센서 · 통신) | ⏸ 잠시 멈췄어요 · 안전을 확인한 뒤 이어서 담아요 |
  | fault | ⏸ 로봇이 멈췄어요 · 직원이 확인하고 있어요 |

  풀린 뒤 1초 유지(깜빡임 방지) · 토픽이 3초 안 오면 해제 · 주문이 done / error / cancelled 면 해제
- 직원 · 관리자 화면: fault 가 나면 상단 빨간 배너 "⚠️ 로봇 정지 · 주문 #번호 · 확인 필요" (관리자면 어느 탭에서든, `GET /api/robot_alert` 2초마다) +
  직원 알림 목록에 같은 줄. fault 가 풀리거나 주문이 done / error / cancelled 면 배너 해제 (토픽이 끊겨도 배너는 남김)
- 설정: `PICKUP_EMERGENCY_TOPIC` (기본 `/emergency/status`, `off` 면 구독 안 함 — 화면 모두 예전과 같음)
- 맥북 시험: `PICKUP_MOCK_HAND_PAUSE=1 python3 web_server.py --mock` → 첫 상품을 집는 도중 4초 멈춤 뒤 이어서 담음
  (`safety` = 안전 확인 안내, `fault` = 1초 뒤 fault → 직원 배너 → 주문 오류로 끝남)
- 실제 로봇 없이 ROS 로 시험 (가상 환경만: `export ROS_DOMAIN_ID=73 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, 웹은 `--mock` 없이 실행, 주문을 넣어 `picking` 일 때):
  ```bash
  # 멈춤 (주문 번호를 바꿔서). 노드처럼 계속 보내야 함 — Ctrl+C 로 멈추면 3초 뒤 손님 안내가 사라짐
  ros2 topic pub --rate 5 /emergency/status std_msgs/msg/String \
    "{data: '{\"protocol\": 1, \"state\": \"paused_safety\", \"order_id\": 3, \"pause_id\": \"test1\", \"pause_cause\": \"Hand within stop distance\"}'}"
  # 풀림
  ros2 topic pub --rate 5 /emergency/status std_msgs/msg/String \
    "{data: '{\"protocol\": 1, \"state\": \"running\", \"order_id\": 3, \"pause_id\": null}'}"
  # fault (직원 배너)
  ros2 topic pub --rate 5 /emergency/status std_msgs/msg/String \
    "{data: '{\"protocol\": 1, \"state\": \"fault\", \"order_id\": 3, \"pause_id\": \"test1\"}'}"
  ```

### 키오스크 (`/kiosk`)
픽업은 **손님이 휴대폰에 띄운 QR을 매장 키오스크 카메라가 읽는 방식** 하나입니다 (매장 화면에 QR을 띄우지 않음).

**실행 방법**
1. 로봇 PC(서버를 켠 PC)에 웹캠을 연결하고 `python3 web_server.py` (또는 `--mock`)
2. 터미널에 출력되는 주소 중 **`http://localhost:8000/kiosk`** 를 그 PC 의 브라우저(Chrome 권장)로 열기
   - 관리자 화면 📋 직원 · 재고 위쪽의 **🖥 픽업 키오스크 열기** 링크로도 열 수 있음 (새 탭)
   - 처음 한 번 카메라 권한을 허용. 전체 화면(F11)으로 두면 키오스크처럼 쓸 수 있음
3. 손님이 휴대폰 QR을 화면의 네모 안에 맞추면 자동으로 수령 처리

```
[web] 손님 화면     http://192.168.0.12:8000/          (같은 와이파이의 휴대폰에서)
[web] 픽업 키오스크 http://localhost:8000/kiosk   (이 PC 의 브라우저에서 열어야 카메라가 켜짐)
[web] 직원 화면     http://192.168.0.12:8000/#staff    (관리자 로그인)
```

**태블릿 등 다른 기기에서 열 때 (`--https`)**

브라우저는 **https 또는 localhost** 에서만 카메라를 열어 줍니다. `http://<PC IP>:8000/kiosk` 로 열면 카메라가 막혀
"카메라를 열 수 없어요" 안내가 나옵니다. 태블릿에서 카메라를 쓰려면 아래 둘 중 하나:

① 서버를 https 로 열기 (권장 — 안드로이드 · 아이패드 모두)
```bash
# 처음 한 번: 서버 PC 에서 이 PC IP 용 인증서 만들기 (pickup_web 폴더에 cert.pem · key.pem)
sudo apt install mkcert libnss3-tools     # Ubuntu (맥: brew install mkcert)
mkcert -install                           # 이 PC 에 로컬 인증 기관(CA) 설치 — 이 PC 브라우저는 바로 믿음
cd pickup_web
mkcert -cert-file cert.pem -key-file key.pem <PC IP> localhost 127.0.0.1     # PC IP: hostname -I (맥: ipconfig getifaddr en0)

python3 web_server.py --https             # 다른 경로면 --cert 경로/cert.pem --key 경로/key.pem
```
```
[web] 손님 화면     https://192.168.0.12:8000/          (같은 와이파이의 휴대폰에서)
[web] 픽업 키오스크 https://192.168.0.12:8000/kiosk (태블릿에서 열기)
[web] 직원 화면     https://192.168.0.12:8000/#staff    (관리자 로그인)
```
- 파일이 없으면 서버가 위 mkcert 명령(지금 PC IP 를 넣어서)을 출력하고 종료합니다
- 인증서는 만든 때의 **PC IP 에만** 맞습니다. 와이파이가 바뀌어 IP 가 달라지면 mkcert 명령을 다시 실행
- `cert.pem` · `key.pem` 은 `.gitignore` 에 있음 (PC 마다 따로 만들고, 개인 키라 올리지 않음)
- 태블릿이 이 인증서를 믿게 하려면 mkcert 의 **루트 인증서**를 태블릿에 설치합니다.
  파일 위치: 서버 PC 에서 `mkcert -CAROOT` 가 알려 주는 폴더의 `rootCA.pem` (**`rootCA-key.pem` 은 절대 옮기지 않기**)
  - **아이패드 (Safari)**
    1. `rootCA.pem` 을 아이패드로 보냄 (AirDrop · 메일 등). 확장자를 `rootCA.crt` 로 바꿔 보내면 잘 열림
    2. 설정 → **프로파일이 다운로드됨** → 설치 (암호 입력)
    3. 설정 → 일반 → 정보 → **인증서 신뢰 설정** → mkcert 항목을 **켬** (이걸 안 하면 계속 "안전하지 않음")
    4. Safari 로 `https://<PC IP>:8000/kiosk` → 카메라 허용
  - **안드로이드 (Chrome)**
    1. `rootCA.pem` 을 `rootCA.crt` 로 이름을 바꿔 태블릿으로 복사
    2. 설정 → 보안 → 암호화 및 사용자 인증 정보 → **인증서 설치 → CA 인증서** → 파일 선택 (기기마다 메뉴 이름이 조금 다름)
    3. Chrome 으로 `https://<PC IP>:8000/kiosk` → 카메라 허용
  - 루트 인증서를 설치하지 않으면 "연결이 비공개로 설정되어 있지 않습니다" 경고가 뜸 → 고급 → 계속 진행으로 시험은 가능
    (브라우저 · 기기에 따라 카메라가 막힐 수 있음)

② 안드로이드 Chrome flag (https 없이 시험용, **아이패드 Safari 는 안 됨**)
1. 태블릿 Chrome 주소창에 `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
2. **Insecure origins treated as secure** 칸에 `http://<PC IP>:8000` 입력 → **Enabled** → 아래 **Relaunch**
3. `http://<PC IP>:8000/kiosk` 를 열고 카메라 허용 (서버는 `--https` 없이 그대로)
- PC IP 가 바뀌면 flag 의 주소도 바꿔야 함

- **카메라 없이도 수령 가능**: 키오스크 오른쪽에 손님 화면의 **픽업 번호(A-017) + 확인번호 4자리** 입력 → 확인

**화면 동작**
- 가로 화면 기준. 카메라 영상에서 QR을 자동 인식 (브라우저 기본 `BarcodeDetector`, 없으면 `static/vendor/jsQR.js` — 인터넷 없이 동작)
- 성공: 초록 화면에 픽업 번호, 상품 목록, "바구니 A-017을 가져가세요", 직원 준비 상품이 있으면 "직원에게 ○○를 받아 가세요"
  → 서버가 `/pickup` 토픽 발행, 손님 화면은 "수령 완료", 직원 화면 픽업 대기에서 사라짐
- 실패: 이유별 빨간 화면 (이미 수령 / 만료 / 아직 준비 중 / 알 수 없는 QR). 3초 뒤 다시 스캔 대기
- 같은 QR이 계속 보이면 6초 동안 다시 확인하지 않음 (verify 한 번만 호출)
- 키오스크는 로그인 없이 동작 (QR 의 token / 확인번호로만 수령)
- **카메라 전환 (태블릿 전면 / 후면)**: 카메라가 2개 이상이면 카메라 화면 오른쪽 아래 **🔄 카메라 전환**. 고른 쪽은 태블릿에 기억
  - 주소로 정하기: `/kiosk?cam=back` (후면) · `/kiosk?cam=front` (전면) — 주소가 기억한 값보다 우선
  - 원하는 쪽 카메라가 없으면(카메라 하나인 기기 · 노트북) 있는 카메라로 열고 버튼은 숨김. 전환에 실패하면 이전 카메라로 돌아가고 짧게 안내
  - 화면 좌우 반전(거울)은 전면일 때만. QR 인식은 반전 없는 원본 영상으로

### 키오스크 안내 음성 (`pickup/announce.py`, `static/js/kiosk_announce.js`)
세진 음성 코드와 **같은 문구 · 목소리**(edge-tts `ko-KR-SunHiNeural`)를 웹이 mp3 로 만들어 태블릿 브라우저에서 재생합니다.
판단은 웹이 하고, 키오스크는 "무엇을 재생하라"만 받아서 재생합니다.

- 문구: `pickplace_LLM/LLM_sam2/config.py` 의 `VOICE_MESSAGES` · `WARNING_MESSAGES` · `TTS_VOICE` 를 **ast 로만 읽음**
  (import 안 함). 없거나 깨지면 `pickup/config.py` 의 같은 기본 문구. 쓰는 키는 `show_qr` · `qr_invalid` · `warn_no_qr` · `goodbye`
  (`config.ANNOUNCE_KEYS`). 칸 번호가 들어가는 `pickup{basket}` · `warn_wrong{basket}` 은 쓰지 않고, 수령 안내는 웹 전용 `pickup_any` · `pickup_staff`
- mp3: 서버 시작 때 백그라운드로 `data/runtime/announce_cache/` 에 키마다 하나 (문구가 바뀌면 새로).
  수동: `python3 -m pickup.announce build` (`--force` 다시 만들기) · `python3 -m pickup.announce list`
- edge-tts 가 없거나 인터넷이 안 되면 서버는 그대로, 키오스크가 브라우저 음성(`speechSynthesis`, ko-KR)으로 대신 말하고, 그것도 없으면 자막만
  (설치: `python3 -m pip install --user --break-system-packages edge-tts`)
- 언제 나오나 (키오스크가 바로 재생):
  - QR 수령 성공 → `pickup_any`, 직원 준비 상품만 있으면 `pickup_staff`, 로봇 상품 + 직원 상품이면 `pickup_any` 뒤에 `pickup_mixed`("나머지 물품은 직원에게 받아 가 주세요.")
  - 실패 → 없는 주문 · 잘못된 QR `qr_invalid`(세진), 이미 수령 `qr_already_picked`, 만료 `qr_expired`, 준비 중 `qr_not_ready`,
    너무 많이 틀림 `qr_too_many`("잠시 후 다시 시도해 주세요."), 서버 끊김 `qr_network`("…직원을 불러 주세요.")
  - 웹 전용 문구는 모두 `pickup/config.py` 의 `ANNOUNCE_WEB_MESSAGES`
  - 결과 화면은 최소 3초, 안내 음성이 나오면 끝날 때까지 (진행 막대 = 음성 길이, 최대 20초). 같은 QR 무시 시간(6초)은 화면이 닫힌 때부터 그 밖의 안내는 서버 코드가 `from pickup.announce import announce; announce("warn_no_qr")`
  → SSE `/api/announce/stream` → 키오스크
- 재생 규칙: 경고(`warn_*`)는 삐삐 후, 재생 중인 안내를 끊고 먼저 / 일반 안내는 차례로, 5초 넘게 밀리면 버림 / 같은 안내는 하나만.
  재생하는 동안 화면 아래 자막
- 수령 성공 안내가 끝나고 3초 뒤 `goodbye`("감사합니다, 안녕히 가십시오.") — 시간은 `kiosk_announce.js` 의 `GOODBYE_AFTER_MS`.
  그 사이 새 QR · 번호 확인이나 다른 안내가 시작되면 취소 (브라우저 음성 · 자막만일 때도 같음)
- 키오스크 첫 화면 오른쪽 위 **🔊 소리 켜기** 를 한 번 누름 (브라우저 자동 재생 제한) → "삐" 뒤에 `show_qr`. 🔊/🔇 로 켬 · 끔, 태블릿에 기억
- 끄기: 서버를 켜기 전에 `export PICKUP_ANNOUNCE=0`
- API: `GET /api/announce/messages` · `GET /api/announce/audio/{key}.mp3`(없으면 404) · `GET /api/announce/stream`(SSE) ·
  `POST /api/announce/test {key}`(관리자)
- 시험 (관리자 토큰으로):
  ```bash
  TOK=$(curl -sk -X POST https://<PC IP>:8000/api/login -H 'Content-Type: application/json' \
        -d '{"username":"admin","password":"admin1234"}' | python3 -c "import json,sys;print(json.load(sys.stdin)['token'])")
  curl -sk -X POST https://<PC IP>:8000/api/announce/test -H "Authorization: Bearer $TOK" \
       -H 'Content-Type: application/json' -d '{"key":"warn_no_qr"}'
  ```
- 재생 규칙 테스트: 브라우저로 `/kiosk?selftest`, node 가 있으면 `node --test tests/js/`. 서버: `python3 -m pytest tests/test_announce.py`

## 추천 (Switching Hybrid)
추천 목적에 따라 화면별로 알고리즘을 나눕니다. 가중합(Weighted Hybrid)은 쓰지 않습니다.

| 화면 | 대상 | 알고리즘 | 화면 문구 |
|---|---|---|---|
| 첫 화면 | 구매 이력 있는 고객 | **R** 재구매 Top 3 (모자라면 인기 상품으로 보충) + 뒤에 **인기 상품 2개** (`HOME_POPULAR_WITH_R`) | 🔁 평소 자주 구매하시는 상품 |
| 첫 화면 | 신규 고객 / 비회원 | **Popularity** Top 3 | 🔥 인기 상품 추천 |
| 장바구니 | 장바구니에 상품이 있을 때 | **방금 담은 상품**의 연관 상품 2개 + **장바구니 전체** 기준 1개 (`BASKET_LAST_K`). 연관은 **S** 같은 코너 → **C** 다른 코너, 모자라면 인기 상품 | 💡 함께 구매하면 좋은 상품 |
| 재고 부족 | 로봇이 재고 부족 발견 | `our_recs.json`의 `substitute` (기존과 같음) | 부족한 만큼 ○○로 바꿀게요 |

### 왜 이렇게 나눴나 (Colab 오프라인 실험, `pattern_analysis_v3`)
Instacart 주문 76,781건 (Validation 38,390 / Final Test 38,391), 11개 알고리즘, 가중치 66개 조합 Grid Search.

| 알고리즘 | Hit@3 | 재구매 상품 | 신규 구매 상품 |
|---|---:|---:|---:|
| R | **62.94%** | **75.91%** | 4.01% |
| Popularity | 35.92% | 39.42% | 20.02% |
| S | 32.70% | 35.45% | **20.22%** |
| C | 23.04% | 24.19% | 17.81% |
| 기존 Lift 비교군 | 18.83% | | |
| Random | 12.52% | | |

- 최적 가중치가 R=1.0, S=0, C=0 (`hybrid_weights.json`) → 섞으면 오히려 손해. 정답의 약 82%가 재구매 상품이라 첫 화면은 R.
- R은 새 상품을 거의 못 맞힘(4.01%) → 새 상품 탐색은 장바구니에서 S, C가 따로 맡음.
- 신규 고객 모의 실험에서는 Popularity(35.92%)가 가장 좋음 → 이력 없으면 인기 상품.
- ⚠️ 화면을 나누는 방식 자체는 **아직 검증되지 않은 설계**라서 노출·클릭·구매를 기록합니다 (아래 "추천 반응 기록").

### 점수 계산
- **R** = 이 고객이 그 상품을 산 주문 수 / 이 고객의 구매 완료 주문 수. 한 주문에서 여러 개 사도 1번. 같은 R이면 최근에 산 것, 그다음 인기도 순. 문구: "주문 3번 중 2번 구매"
- **S, C** 연관 점수 = `0.5 × confidence + 0.5 × max(0, 1 − 1/lift)` (`hybrid_scores_optimized.json`의 `score`, `lift_weight`=0.5). 동시 구매 200건(`min_count`) 이상인 관계만 들어 있음
  - **S** (상품 → 상품, `s_pairs` 8개): 초콜릿↔다크초콜릿, 과자↔나초·토르티야 칩, 콜라↔오렌지 탄산음료, 요구르트↔딸기 요구르트. 문구: "콜라와 같은 코너 · 함께 구매 8.3배"
  - **C** (코너 → 코너, `c_pairs`): lift > 1인 관계만 사용 (434개 중 120개. 나머지는 오히려 덜 같이 사는 관계). 대상 코너에서는 재고 있는 가장 인기 상품 1개. 문구: "콜라와 함께 구매 1.7배"
  - 장바구니 **전체**를 봄: 여러 상품과 관련 있으면 점수를 더함. 순서는 S → C → 인기 상품
- **Popularity** = 그 상품군이 들어 있는 주문 비율 (`hybrid_scores_optimized.json`의 `popularity`, 없으면 `our_recs.json`)

### 공통 규칙
- 품절(진열 재고 0), 이미 장바구니에 담은 상품, 판매 목록(`products.json`)에 없는 상품 제외
- 같은 상품 중복 없음, 한 목록에 같은 코너는 1개, 최대 3개
- 장바구니가 비면 장바구니 추천 없음 (영역이 숨겨짐)
- 분석 파일이 없거나 깨지면 인기 상품(그것도 없으면 재고 순)으로, DB 오류·추천 오류가 나도 빈 목록으로 응답하고 주문은 계속 됨
- 순서는 `Recommender._rank()` 하나에서 정함 → 나중에 밴딧(클릭·구매 반응)을 붙일 때 여기만 바꾸면 됨
- `new_item`(분석 데이터 없는 실험 상품)은 인기 상품이 모자랄 때만 나옴. 예전의 "20% 확률로 끼워 넣기"는 `NEW_ITEM_RATE = 0.0`으로 꺼 둠

### API
| API | 설명 |
|---|---|
고객은 요청의 `Authorization: Bearer <token>`(로그인 세션)으로 정합니다. token 이 없으면 비회원.
| API | 설명 |
|---|---|
| `POST /api/login` | `{"username", "password"}` → `{"token", "username", "role"}` (틀리면 401) |
| `POST /api/logout`, `GET /api/me` | 로그아웃 / 지금 로그인한 사용자 |
| `GET /api/recommend/home?basket=` | 첫 화면. `{"items", "mode": "personal"/"popular", "title", "rec_id", "n_orders"}` |
| `GET /api/recommend?basket=a,b` | 장바구니. `basket` 은 **담은 순서** (마지막 = 방금 담은 상품). `{"items", "title", "rec_id"}` |
| `POST /api/order` | `rec_attrib`(추천을 눌러 담은 상품 `{pid: {slot, algo, rec_id, rank}}`) 추가 |
| `GET /api/customer` | 로그인한 본인의 구매 이력·상품별 R 점수·최근 주문 20건 (비로그인 401) |
| `GET /api/members` | (관리자) 계정별 `role`, `n_orders`, `last_purchase`, 자주 산 상품 `top` 3개 |
| `POST /api/rec_event` | 추천 클릭 기록 `{"event":"click","slot":"home"/"cart","product_id","algo","rec_id","rank"}` |
| `GET /api/rec_stats` | (관리자) 화면(slot)·알고리즘별 노출 / 클릭 / 구매 수, CTR, 구매율 |

추천 항목: `{"id", "name", "emoji", "reason", "algo": "R"/"L"/"S"/"C"/"N"/"popular", "level", "score", "basis": {"from", "confidence", "lift"}}`
(`level`은 예전 화면 색 이름과 호환: S=`strong`, C=`weak`, 인기=`popular`, R=`personal`)

### 고객 구매 이력 (`pickup/history.py`, `data/runtime/customer_history.db`)
- **고객 식별**: 로그인 ID 가 `customer_id` (위 "로그인"). 로그인 안 하면 비회원 = 인기 상품, 이력 저장 안 함
- `purchases` 테이블: `customer_id, order_id, order_uid, product_id, quantity, purchased_at, order_status`
  - **로봇이 담기를 끝낸(done) 주문만** 저장. 취소(`cancelled`)·실패(`error`)는 저장하지 않음
  - 저장하는 상품은 실제로 준비된 상품(`picked` + `staff_items`, 대체 상품 포함)
  - `order_status`: `completed` → 수령하면 `picked_up`, 안 가져가서 만료되면 `expired` (**R 계산에서 뺌**)
  - 같은 주문은 `order_uid`로 한 번만 저장 (로봇이 `done`을 두 번 보내거나, `orders.json`을 지워 주문 번호가 다시 1부터 시작해도 안전)
- Instacart의 고객 ID·개인 구매 이력은 쓰지 않음. Instacart는 인기도와 S·C 연관성 계산에만, 개인화(R)는 이 웹의 실제 고객 이력만 사용
- DB를 지우면 모든 고객이 신규 고객(인기 상품)으로 돌아감

```bash
python3 -m pickup.history seed        # 시연용 샘플: user1·user2(우유·시리얼), user3(콜라·과자)
python3 -m pickup.history seed --heavy  # + user4: 주문 20번 · 주문마다 4~5개 (이력 많은 손님, 장바구니 밴딧 시연용)
python3 -m pickup.history show user1  # 이력과 R 점수
python3 -m pickup.history events      # 추천 노출/클릭/구매 집계
```

### 추천 반응 기록 (`rec_events` 테이블)
| event | 언제 |
|---|---|
| `impression` | 서버가 추천 목록을 줄 때 (항목마다, 순위 포함) |
| `click` | 손님이 추천 카드·칩을 눌러 담을 때 |
| `purchase` | 추천에서 담은 상품이 들어 있는 주문을 로봇이 완료했을 때 (주문의 `rec_attrib`로 연결) |

`slot`(home / cart)과 `algo`(R / L / S / C / N / popular, L = LightGBM 옵션, N = 새 상품 칸)별로 모아서 화면 분리 방식이 효과가 있는지 비교할 수 있습니다 (`GET /api/rec_stats`).
장바구니 밴딧을 켜면 장바구니 노출 · 클릭에 `arm`(고른 팔)과 `episode_id`(세션)가 같이 남습니다 (밴딧을 안 쓰면 NULL).

### Mock 모드로 추천 시험
```bash
python3 -m pickup.history seed
python3 web_server.py --mock
```
1. 처음 접속 → "🔥 인기 상품 추천"
2. 👤 로그인 → `user1` / `user1234` → "🔁 평소 자주 구매하시는 상품" (우유, 시리얼 …)
3. 콜라를 담으면 아래에 "💡 함께 구매하면 좋은 상품" (오렌지 탄산음료 S, 생수·초콜릿 C)
4. 주문하면(데모 로봇이 완료) 이력이 쌓여 첫 화면 R이 바뀜. `python3 -m pickup.auth set user2 user` 로 새 손님을 만들어 주문하면 신규 → 기존 고객 전환을 볼 수 있음
5. 로그아웃 → `admin` / `admin1234` 로 로그인하면 📋 직원 · 재고 탭이 나타남

브라우저 데모(서버 없이 `index.html`만 열기)는 구매 이력이 없어 첫 화면은 인기 상품, 장바구니는 예전 `our_recs.json` 방식의 간이 추천입니다.

### 분석 데이터 파일 (Colab `pattern_analysis_v3`)
`data/recommend/` 에 있는 4개만 서버가 읽고, 나머지는 `analysis/recommender/` 에 있습니다 (참고용).
| 파일 | 내용 | 사용 |
|---|---|---|
| `data/recommend/hybrid_scores_optimized.json` | 27개 상품군의 코너 id, 인기도, S·C 점수(`s_pairs`, `c_pairs`), 가중치 | 추천 엔진이 읽음 |
| `data/recommend/same_aisle_scores.json`, `cross_aisle_scores.json` | 관계별 count, confidence, lift (scope: all / aisles_1_5 / aisles_2_5) | 추천 이유(배수), C의 lift > 1 거르기 |
| `analysis/recommender/evaluation_v3/hybrid_weights.json` | Grid Search 최적 가중치 R=1, S=0, C=0 | 참고 (Switching 근거) |
| `analysis/recommender/pattern_analysis_v3/product_mapping.csv` | Instacart 상품 12,972개 → 우리 상품 id 매핑 | 참고 (일관성 확인) |
| `analysis/recommender/pattern_analysis_v3/repurchase_summary.csv` | 상품군별 재구매 고객 비율 | 참고 |
| `data/recommend/our_recs.json` | 예전 추천 결과 | 대체 상품, 인기도 예비값 |
| `analysis/recommender/rec_scores.json` 등 | 예전 코너 단위 계산 결과 | 사용 안 함 (참고용) |

- 27개 분석 상품 id는 모두 `products.json`에 있음 (23개 기존 + 가상 4종 `tortilla_chips`, `dark_chocolate`, `strawberry_yogurt`, `orange_soda`)
- 새 4종은 기존 상품과 같은 Instacart 코너로 세분화됨 (과자 107, 초콜릿 45, 콜라 77, 요구르트 120) → `products.json`의 `aisle` 이름도 같게 맞춤
- `product_mapping.csv`의 상품별 코너 id와 `hybrid_scores_optimized.json`의 `item_aisle`이 모두 일치함을 확인
- `new_item`은 분석 데이터에 없음 (인기도 0)

### 기본값과 선택 옵션 정리
기본값: 첫 화면 `REC_HOME_MODEL="r"`, 장바구니 `REC_CART_MODE="A"`, 칸3 `NEWITEM_MODE="sc"` — 아래 선택 옵션은 모두 설정(환경변수)으로 계속 고를 수 있습니다.

새 상품 모드(R+lgbm 등)는 오프라인에서 새 상품 Hit@3이 높았지만(S→C 25.0% → LGBM 36.0%),
웹 재생에서는 A가 전체 CTR·묶음 적중·새 상품 클릭 모두 높아 기본값은 A로 유지한다.

| 웹 재생 (손님 1,000명 × seed 1·2·3, seed 간 범위) | 전체 CTR | 묶음 적중 | 새 상품 클릭 |
|---|---|---|---|
| A (기본) | 4.8% ~ 5.7% | 12.9% ~ 15.7% | 57 ~ 76 |
| R+sc_new | 2.0% ~ 2.4% | 5.8% ~ 7.0% | 36 ~ 52 |
| R+newpop | 2.0% ~ 2.5% | 6.0% ~ 7.4% | 38 ~ 52 |
| R+lgbm | 2.5% ~ 2.6% | 7.3% ~ 7.7% | 50 ~ 62 |

재생 결과 파일 (git 제외 — 다시 만들려면 아래 비교 스크립트 실행):
- 첫 화면 R / LGBM: `analysis/recommender/lgbm_v1/replay_compare.md` (표는 커밋됨, 원본 기록은 `data/rec_compare/s<seed>_*/`)
- 장바구니 A / B / C / D: `data/rec_compare/compare_cart.md` (표는 `replay_compare.md` 의 '장바구니' 절에도)
- 칸3 새 상품 칸 (NEWITEM_MODE): `data/rec_compare/newitem/newitem_ab.csv`, `newitem_ab.html`
- R 1칸 + 새 상품 2칸 (REC_CART_MODE R+…): `data/rec_compare/newitem_r/newitem_r.csv`, `newitem_r.html`, `newitem_r_check.csv`

### 선택 옵션: LightGBM 첫 화면 (`REC_HOME_MODEL`, `pickup/rec_lgbm.py`)
05번 노트북(`analysis/05_LightGBM_Ranking.ipynb`, 결과 `analysis/recommender/lgbm_v1/`)의 LambdaRank 모델로
**단골 손님 첫 화면의 R 3자리** 순서를 정합니다. 인기 상품 2자리, 처음 온 손님(인기순), 장바구니 추천은 그대로입니다.

| 설정 (`pickup/config.py`) | 값 | 환경변수 |
|---|---|---|
| `REC_HOME_MODEL` | `"r"` 재구매율 (기본) / `"lgbm"` LightGBM | `PICKUP_REC_HOME_MODEL` |
| `REC_LGBM_EMPTY_BASKET` | `"zero"` 장바구니 특징 0 (기본) / `"fill"` 학습 평균 | `PICKUP_REC_LGBM_EMPTY_BASKET` |

```bash
pip install lightgbm
PICKUP_REC_HOME_MODEL=lgbm python3 web_server.py --mock      # 서버 로그: "[recommender] 첫 화면 단골 추천: LightGBM (빈 장바구니 zero)"
```
- 추천 기록 `algo` 는 **`L`** → 분석 탭 · `rec_stats` 에서 R 과 나뉘어 보임. 화면 색은 R 과 같은 단골 카드
- 화면 문구는 시간 특징으로: "지난번 구매 후 2번째 주문 · 12일 — 평소 이맘때 다시 사셨어요" (`due_ratio` 0.7~1.5), 1.5 넘으면 "— 평소보다 오래됐어요", 산 적 없으면 "처음 사 보는 상품 · 구매 패턴 추천"
- 모델의 27개 상품군에 없는 상품
  - **proxy** (`products.json` 의 `lgbm_proxy`): `cider` → `cola`, `pepero` → `choco_box`. 상품군 특징(`item`, `popularity`, S · C)은 proxy 것, 이력 특징은 그 상품 자체 구매 이력.
    장바구니 특징도 상품군 단위 (후보와 같은 상품군은 장바구니에서 뺌 — 학습 때 후보 상품군은 장바구니에 없었음)
  - 점수가 같으면 (예: 사이다 · 콜라 둘 다 산 적 없어 특징이 같을 때) 인기도(특징값) → 재고 많은 쪽 → 상품 id 순
  - proxy 도 없는 상품(`pineapple`, `new_item`)은 **R 로 끼워 넣기**: 그 상품의 R 이 LGBM 3자리 중 R 이 가장 낮은 상품보다 높으면 그 자리를 바꿈 (같으면 안 바꿈). LGBM 이 3자리를 못 채우면 R 순으로 채움
- **lightgbm 이 없거나 모델 파일(`data/recommend/lgbm_v1/`)을 못 읽으면** 경고 한 줄만 찍고 R 로 동작. 점수 계산 중 오류가 나도 그 요청은 R
- cold 모델(`model_cold.txt`, 이력 · 시간 특징을 NaN)은 비교용으로만 읽어 둠 (`LGBMHome.score(..., model="cold")`)
- 장바구니가 빈 첫 화면: 학습 때는 장바구니에 1개 이상 있었음 → `zero` 는 basket_size=0 (학습에 없던 값), `fill` 은 학습 평균 (`lgbm_basket_means.json`, 노트북 출력 `describe()` 의 mean)

특징 20개 (`data/recommend/lgbm_v1/lgbm_features.json` 순서, 노트북과 같은 정의). 주문 1..n = 이 웹의 구매 완료 · 수령 주문, 지금 = n+1번째 주문

| 묶음 | 특징 | 뜻 |
|---|---|---|
| 상품 | `item`(범주형), `popularity` | 상품군 번호, Instacart 주문 중 그 상품군이 든 비율 |
| 이력 | `R`, `cnt`, `n_prior_orders`, `user_mapped_per_order` | 산 주문 비율, 산 주문 수, 지난 주문 수 n, 주문당 모델 상품군 수 |
| 시간 | `last_gap` | 지금 주문 번호 − 마지막으로 산 주문 번호 |
| | `days_since` | 마지막으로 산 뒤 지난 날짜 |
| | `mean_interval`, `due_ratio` | (마지막 − 처음 산 날) / (산 횟수 − 1) (2번 이상), `days_since / mean_interval` |
| | `days_since_prior_order`, `dow`, `hour` | 지난 주문 뒤 날짜, 요일(0=일요일), 시간 (한국 시간) |
| 장바구니 | `S`, `C`, `S_evidence`, `C_evidence`, `lift_max`, `same_aisle_in_basket`, `basket_size` | 04번 S · C 점수 평균과 근거 수, 다른 코너 lift 최댓값, 같은 코너 상품 수, 담은 수 |

- 날짜는 Instacart `days_since_prior_order` 처럼 주문 사이 간격을 하루 단위로 반올림하고 30일에서 자른 뒤 누적
- 산 적 없는 상품은 `cnt` 0, `R` 0, 시간 특징 NaN (노트북과 같음). S · C · lift 는 `hybrid_scores_optimized.json` / `cross_aisle_scores.json` (노트북 공식으로 다시 계산해 같음을 확인)

05번 결과 (Instacart test 38,391건, Hit@3)

| 대상 | 기존 | LightGBM |
|---|---:|---:|
| 이력 있는 손님 | R 62.94% | **64.91%** (시간 특징 뺀 모델 63.39%) |
| 처음 온 손님 (모의) | 인기순 35.92% | 36.55% (cold) |

중요 특징 (gain): `last_gap` 37.3%, `R` 28.3%, `days_since` 9.0%, `item` 6.6%

웹 재생 비교 (같은 손님으로 R / LGBM(zero) / LGBM(fill)):
```bash
python3 analysis/scripts/replay_instacart.py --instacart data/instacart --keep-gaps --home-model lgbm --fresh   # 한 방식만
python3 analysis/scripts/compare_rec_home.py --instacart data/instacart --customers 300 --seeds 1 2 3          # 표: data/rec_compare/compare.md
```
`--keep-gaps`: 과거 주문 시각을 Instacart 주문 간격(일) 그대로 (0일 = 같은 날 1시간 전) → 웹에서 다시 계산한 간격이 Instacart 값과 같음. 결과 표는 `analysis/recommender/lgbm_v1/replay_compare.md`

### 선택 옵션: 장바구니 칸3 '새 상품 칸' (`NEWITEM_MODE`, `pickup/rec_newitem.py`)
Colab 06번(`analysis/06_NewItem_Embedding_LightGBM.ipynb`, 결과 `analysis/recommender/newitem_v1/`). 장바구니 방식 A 에서 **칸1 · 칸2 는 그대로**(방금 담은 상품 S→C), **칸3 만** 바꿉니다.

| `NEWITEM_MODE` (환경변수 `PICKUP_NEWITEM_MODE`) | 칸3 |
|---|---|
| `"sc"` (기본) | 장바구니 전체 S→C — 지금 그대로 |
| `"sc_new"` | 새 상품 후보 중 S×100 + C + 0.001×인기 |
| `"newpop"` | 새 상품 후보 중 `item_new_pop` (첫 주문이 아닌 주문에서 처음 산 비율) |
| `"lgbm"` | 새 상품 후보 중 `model_newitem.txt` 점수 (lightgbm 을 못 불러오면 `newpop`, 로그 한 줄) |

```bash
PICKUP_NEWITEM_MODE=lgbm python3 web_server.py --mock    # 로그: "[recommender] 장바구니 칸3 새 상품 칸: lgbm"
```
- **새 상품 후보** = 산 적 없고, 장바구니에 없고, 재고 있고, 칸1 · 칸2 에 없는 상품. 모델 27개 상품군 + proxy(`cider`→`cola`, `pepero`→`choco_box`). `pineapple` · `new_item` 은 데이터가 없어 후보에서 빠짐
- 후보가 0개(또는 오류)면 칸3 은 `sc` 그대로 (`Recommender.newitem_fallback` 에 횟수). 동점은 인기도 → 재고 → 상품 id
- 칸3 추천 기록 `algo` 는 **`N`** (분석 탭에서 "N · 새 상품 칸"). 비회원 · 이력 없는 손님도 같은 규칙 (이력 · 손님 취향 특징은 0)
- 웹이 읽는 파일: `data/recommend/newitem_v1/` (`model_newitem.txt`, `newitem_features.json`, `item_vectors.json`, `item_new_pop.json`)
- 특징 22개 (노트북 `score_table` 과 같은 정의, 테스트로 1e-5 안 일치 확인): 상품(`item`, `popularity`, `item_new_pop`), 장바구니(S · C … `basket_size`, `rec_lgbm` 계산 재사용),
  이력(`hist_S` · `hist_C` = R 가중 평균 같은/다른 코너 점수, `hist_lift_max`), 임베딩(`emb_basket` 장바구니 벡터 합과 코사인, `emb_basket_max`, `emb_user` R 가중 벡터와 코사인),
  손님(`n_prior_orders`, `user_distinct`, `user_new_rate` = 산 상품군 수 / 상품군별 산 주문 수 합, `days_since_prior_order`, `dow`, `hour`)
- 웹 재생 비교: `python3 analysis/scripts/compare_rec_newitem.py --instacart data/instacart --customers 1000 --seeds 1 2 3` → `data/rec_compare/newitem/newitem_ab.csv`, `newitem_ab.html` (git 제외)

### 비교 실험용: 장바구니 3칸 방식 (`REC_CART_MODE`, 환경변수 `PICKUP_REC_CART_MODE`, 기본 `"A"`)
| 값 | 3칸 |
|---|---|
| `A` | 지금 방식 (방금 담은 상품 S→C 2칸 + 장바구니 전체 1칸) |
| `B` | 예전에 산 상품(R 순) 먼저, 남는 칸은 A |
| `C` | 1칸 가장 최근에 산 상품 + 1칸 S→C + 1칸 안 사 본 인기 상품 |
| `D` | 1칸 LGBM 상위 예전 구매(실제 장바구니 특징) + 1칸 S→C + 1칸 안 사 본 인기 상품 (lightgbm 없으면 1칸은 C 처럼) |

비회원 · 이력 없는 손님은 모든 방식에서 A. 칸을 못 채우면 A 방식 → 인기 상품으로.

R 1칸 + 새 상품 2칸 (같은 `REC_CART_MODE`):
| 값 | 3칸 |
|---|---|
| `R+sc_new` | R 1칸 + 새 상품 후보 중 S×100 + C + 0.001×인기 2칸 |
| `R+newpop` | R 1칸 + 새 상품 후보 중 `item_new_pop` 2칸 |
| `R+lgbm` | R 1칸 + 새 상품 후보 중 `model_newitem` 2칸 (lightgbm 없으면 newpop) |

- R 칸: 장바구니에 없고 재고 있는 산 상품 중 R 1위 (동점 인기 → 재고 → id). 세 모드가 같은 규칙이라 같은 손님 · 같은 장바구니면 같은 상품. 추천 기록 `algo` R
- 새 상품 2칸: 산 적 없고, 장바구니에 없고, 재고 있고, R 칸 상품이 아닌 것 (`NEWITEM_MODE` 와 같은 후보 · 점수, `algo` N). 코너 1개 제한은 없음
- R 후보가 없으면(새 손님 · 비회원 등) R 칸도 새 상품으로 (`Recommender.r_fallback`), 새 상품이 모자라면 A 방식으로 채움 (`new_short`)
- 비교: `python3 analysis/scripts/compare_rec_newitem_r.py --customers 1000 --seeds 1 2 3` → `data/rec_compare/newitem_r/newitem_r.csv`, `newitem_r.html`, `newitem_r_check.csv` (git 제외) 비교: `python3 analysis/scripts/compare_rec_cart.py --instacart data/instacart --customers 1000 --seeds 1 2 3` (표: `data/rec_compare/compare_cart.md`)

### 선택 옵션: 장바구니 밴딧 (`REC_CART_MODE="bandit"`, `pickup/rec_bandit.py`)
로그인 손님마다 LinUCB 가 장바구니 방식(팔) **A · B · C · D · A+newpop · R+newpop** 중 하나를 골라 그 장바구니 세션 동안 고정합니다.
팔마다 위 표의 기존 방식을 그대로 쓰므로 재고 · 중복 · 코너 1개 규칙은 같습니다. 비회원은 A, 기본값(`A`)이면 밴딧 코드는 아예 쓰지 않습니다.

- 오프라인 근거: `analysis/scripts/bandit_loop.py` (Instacart 재생 손님, 개발 70% / 최종 확인 30%). 최종 확인에서 클릭률은 B 와 같고(6.68% vs 6.67%) 새 상품 비율은 높음.
  설정 α 0.2, λ 3.5, 기존 재생 손님 2,962명으로 미리 학습 (`data/recommend/bandit_v1/warm_start.json`, 팔별 A · b 합계 행렬만 — `python3 analysis/scripts/bandit_export_warm.py --src <bandit_loop 결과 폴더>`)
- 특징 6개: `[1, 이력 있음, log1p(n)/3, 평균 장바구니/5, 최고 재구매율, min(지난 주문 뒤 날짜, 30)/30]` (n = 상품 2개 이상인 지난 주문 수, 표준화 없음)
- 세션: 첫 장바구니 추천에서 팔을 고르고, **주문할 때** 또는 **30분 동안 장바구니 추천이 없으면** 마감
- 보상: `(클릭 + λ × 새 상품 클릭) / 노출` (새 상품 = 세션 시작 때 산 적 없는 상품). 세션마다 한 번만 학습, 상태는 `bandit_state` 표 (서버를 다시 켜도 이어짐)
- ε 확률로 무작위 팔, 고른 팔의 선택 확률을 `bandit_episodes.propensity` 에 기록 (나중에 오프라인 정책 평가용)
- LightGBM 이 없으면 D, 새 상품 데이터가 없으면 A+newpop · R+newpop 은 고를 수 없는 팔로 빼고 동작

| 환경변수 | 기본 | |
|---|---|---|
| `PICKUP_REC_CART_MODE` | `A` | `bandit` 이면 켬 |
| `PICKUP_BANDIT_LEARN` | `1` | `0` 이면 고르기 · 기록만, 학습 안 함 |
| `PICKUP_BANDIT_EPS` | `0.05` | 무작위 팔 확률 (`0` 이면 없음) |
| `PICKUP_BANDIT_ALPHA` | `0.2` | UCB 탐색 폭 |
| `PICKUP_BANDIT_LAMBDA` | `3.5` | 새 상품 클릭 가중치 |
| `PICKUP_BANDIT_IDLE_MIN` | `30` | 세션 마감 (분) |

관리자: `GET /api/bandit` (팔별 세션 · 노출 · 클릭 · 새 상품 클릭 · 학습 수), `POST /api/bandit/reset` (사전 학습 값으로 되돌리기).
장바구니 추천 응답에 `arm` 이 붙음 (손님 화면은 쓰지 않음, 확인용).

**시연** (고르기만, 학습 · 무작위 없음 → 같은 손님은 늘 같은 팔):
```bash
python3 -m pickup.history seed --heavy                 # user1~3 (주문 3번) + user4 (주문 20번 · 4~5개)
python3 -m pickup.auth set user4 user                  # user4 로그인 계정 (비밀번호 입력, 예: user1234)
PICKUP_REC_CART_MODE=bandit PICKUP_BANDIT_LEARN=0 PICKUP_BANDIT_EPS=0 python3 web_server.py --mock
# 로그: "[bandit] 장바구니 밴딧 켜짐: 팔 [...] · ε 0.0 · 학습 끔"
```
| 손님 | 고르는 팔 | 화면 |
|---|---|---|
| user1 · user2 · user3 (주문 3번) | A+newpop | A 2칸 + 칸3 '처음 보는 상품' |
| user4 (주문 20번, 4~5개) | B | 예전에 산 상품(R 순) 먼저 |
| 처음 온 손님 (이력 없음) | C (이력이 없어 A 와 같은 추천) | A |
| 비회원 | — | A |

## 상품 바꾸기
`data/products.json` 하나만 고치면 서버·로봇 노드·브라우저 데모에 함께 반영됩니다.

| 필드 | 뜻 |
|---|---|
| `products[].id` / `name` / `emoji` / `price` | 상품 id(=YOLO 클래스 이름) / 이름 / 아이콘 / 가격(원) |
| `products[].stock` / `warehouse` | 처음 진열 재고 / 창고 재고 |
| `products[].category` | 손님 화면 카테고리 탭: 식품 / 음료 / 간식 / 생활용품 (기타는 "전체"에만) |
| `products[].aisle` | Instacart 코너 이름 (사람이 읽는 용도. 추천은 `hybrid_scores_optimized.json`의 `item_aisle` 코너 id 사용) |
| `products[].robot` | `true` 실물(로봇이 집음) / `false` 가상(직원 준비, 손님 화면 태그: 직원 준비) |
| `products[].shelf` | 매대 위치 `"upper"` / `"lower"` (실물만. 로봇 노드의 `SHELF_VIEW_POSE`가 이 값으로 만들어짐) |
| `products[].fragile` | 깨지기 쉬움 → 약하게·천천히 집기 (직원 화면 태그: 깨짐주의) |
| `products[].deformable` | 모양이 변함 (직원 화면 태그: 말랑) |
| `products[].registered` | `false`면 처음 보는 상품 실험용 (직원 화면 태그: 미등록) |

대체 상품은 `data/recommend/our_recs.json`, 함께 구매 추천·인기도는 `data/recommend/hybrid_scores_optimized.json`에서 관리합니다. 새 상품을 추천에 넣으려면 Colab 분석에도 같은 id로 추가하세요 (없으면 추천에는 인기도 0으로만 나옴).

> ⚠️ **상품을 바꾸면 `data/runtime/inventory.json`을 지울 것.** `inventory.json`에는 예전 상품의 재고(진열·창고)가 남아 있어 새 상품 목록과 맞지 않습니다. 서버는 상품 정보는 `products.json`에서, 재고 숫자만 `inventory.json`에서 가져오지만, 재고를 처음 값으로 되돌리려면 지워야 합니다.
>
> 브라우저 데모는 `/data/products.json`, `/data/recommend/our_recs.json`을 불러오고, 실패하면(파일로 직접 열기 등) `static/js/index.js` 안의 `FALLBACK`, `FALLBACK_RECS`를 씁니다. 이 기본값도 같이 맞춰 두면 좋습니다.
