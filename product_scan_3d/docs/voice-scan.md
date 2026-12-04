# 음성 스캔 (supervisor를 거쳐)

물건 하나를 정자세와 뒤집은 자세로 궤도 촬영하고, 병합해서 point cloud와 mesh를 만든다.
project2 `feature/voice-scan`의 독립 프로그램(`voice_scan.py`, 로봇을 직접 움직임)을 **로봇은 supervisor만
움직이도록** 나눈 것이다.

```
마이크 ─▶ voice_command ─scan observe/up/down─▶ /supervisor/command ─▶ supervisor ─product_scan─▶ scan_node ─▶ 로봇
 스피커 ◀─────────── /robot_state (feedback, result) · /product_scan/status (병합) ◀───────────────────┘
```

- `product_scan/voice_command.py`: 듣고 말하고 상품명을 확인하고 supervisor 명령만 보낸다. **로봇·카메라에 직접 닿지 않는다.**
- `product_scan/scan_job.py`, `scan_node.py`: 로봇 작업 셋. 모두 HOME_J (0, 0, 90, 0, 90, 90)에서 시작하고 끝난다
  ([supervisor 연결](supervisor-integration.md)).

## 여섯 단계

말은 모두 **"자비스"**로 시작해야 알아듣는다(호출어 없이 들린 말로는 아무 일도 하지 않는다).
"자비스"만 부르면 "네, 말씀하세요"라고 답하고 8초 동안 명령을 기다린다.

| 단계 | 사람이 하는 말 | supervisor 작업 (로봇) | 안내 음성 |
|---|---|---|---|
| 1 | "자비스, 물건 스캔해줘" | 없음 (HOME_J에서 기다림) | "물품을 정자세로 놓아주세요." |
| 2-3 | "자비스, 물건 올렸어" | `scan observe`: HOME_J → 관찰 자세 → 한 장 → HOME_J | 문제: "(이유). 제대로 올려주세요." 후 다시 기다림 |
| | | 찾으면 상품명을 묻는다 | "제품 명칭이 뭔가요?" → "○○, 맞나요?" |
| | "네" | `scan up` + 관찰 id: 잰 X, Y 둘레로 계획(약 13분) → 궤도 촬영 → HOME_J | 피드백 planning: "경로 계산 중입니다." → to_start: "정자세 스캔 진행하겠습니다." |
| (실물) | "네" | 계획만 끝난 목표(`needs_approval`)를 `approved_plan`으로 다시 보냄 | "경로 계산이 끝났습니다. 스캔을 시작할까요?" |
| 4 | | 없음 | "뒤집은 자세로 놓아주세요." |
| 5 | "자비스, 물건 뒤집어서 올렸어" | `scan observe` → `scan down` + 관찰 id (10 mm 안이면 정자세 계획을 다시 씀) | (다시 계획하면 "경로 계산 중입니다.") → "뒤집은 형상 스캔 진행하겠습니다." |
| 6 | | 스캔 노드가 뒤에서 병합 | "스캔 완료되었습니다." → "point cloud와 mesh가 형성 되었습니다." (실패: "병합에 실패했어요. 촬영 데이터는 저장돼 있어요.") |

독립 프로그램과 다른 점:

- 로봇이 단계 사이에 HOME_J에 있다. 1단계에서는 움직이지 않고(물건을 놓는 동안 팔이 영역 위에 있지 않음),
  상품명은 관찰 작업이 HOME_J로 돌아온 뒤에 묻는다. "제대로 올려주세요" 뒤 다시 볼 때마다 관찰 자세를 오간다(왕복 수십 초).
- "정자세 스캔 진행하겠습니다."는 궤도를 시작하는 피드백(to_start)에서 말하고, 스캔 노드는 그 뒤 `announce_s`(기본 3초)
  기다렸다가 움직인다(독립 프로그램의 말한 뒤 3초 대기와 같음).
- 뒤집은 물건으로 정자세 계획을 다시 쓰면 계획 피드백이 없어서 "경로 계산 중입니다."를 말하지 않는다.
- "자비스, 취소": 대화를 끝낸다(로봇은 이미 HOME_J). 로봇 작업 중 "멈춰": supervisor에 `cancel` → 스캔 노드가
  계획의 홈을 거쳐 HOME_J로 돌아온다(마이크가 짧게 들을 수 있을 때만. `--text`에서는 듣지 않는다). 움직이는 중인
  동작을 끊지는 않으므로 비상정지를 대신하지 않는다.
- 대화가 끝나면(완료·취소·실패 모두) `scan_end`를 보내 supervisor의 스캔 잠금을 푼다(아래).
- 10분(1분 × 10번) 동안 "물건 올렸어"가 없으면 멈춘다.
- 실물 모드에서는 새 계획마다 "경로 계산이 끝났습니다. 스캔을 시작할까요?"를 묻고 "네"일 때만 움직인다(5분 안에 답해야 함,
  [승인 방안 A](supervisor-integration.md#실물-승인-방안-a-말로-한-확인-구현함)). 정자세 계획을 다시 쓰는 뒤집은 스캔은 묻지 않는다.

## 상품명과 상품 사전

상품 사전(`--catalog`, 기본 `config/products.toml`)은 **스캔 노드 설정의 `catalog`와 같은 파일**이어야 한다
(두 프로그램을 같은 PC에서 실행). 이름이나 별칭이 같으면 그 상품이고, 아니면 LLM(gpt-4o)이 기존 상품인지
(예: "코카콜라 뚱캔" → `coke_bc`) 새 상품인지 판단한다(`naming.py`).

- 기존 상품을 다른 이름으로 불렀으면 그 이름을 `aliases`에 추가한다.
- 새 상품은 **정자세 스캔 전에** 관찰 결과(카메라 추정 치수)로 `estimated = true`와 함께 등록한다. 스캔 노드가 촬영
  (상품 치수로 확인)과 병합(가족: 캔·컵은 회전체, 추정 치수의 상자·봉지는 관측 표면 `surface`)에 쓰기 때문이다.
  스캔을 중간에 그만두어도 항목이 남는다. 자로 잰 값으로 고치고 `estimated` 줄을 지운다.
- 스캔 노드가 virtual이면(`/product_scan/status`의 `mode`) 사전에 쓰지 않는다.

## 실행

ROS·로봇 드라이버·카메라, 수정한 supervisor, 스캔 노드(`[observe]`가 있는 설정)를 먼저 띄운다.

```bash
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash   # rokey_interfaces 포함
python3 -m product_scan.voice_command --catalog config/products.toml --env-file ~/.env
```

- `--text`: 마이크·스피커 대신 터미널(“멈춰”는 듣지 않음). `--once`: 한 번만.
- OpenAI 키(`OPENAI_API_KEY` 또는 `--env-file`): 음성 인식(Whisper)과 새 상품명 판단. 키 없이 `--text`면 사전에 있는
  이름만 알아듣는다.
- 안내 음성은 **음성 주문(LLM_sam2)과 같은 목소리**다: edge-tts "선희"(`ko-KR-SunHiNeural`, 키 필요 없음, 문장을 처음 만들 때만
  인터넷). edge-tts가 없거나 인터넷이 끊기면 로컬 espeak-ng 기계음으로 대신해 멈추지 않는다(`voice_io.TeamTTS`, LLM_sam2의
  `voice/speaker.py`와 같은 설정). 만든 음성은 `--speech-cache`(기본 `data/voice/speech_cache`)에 저장하고, 시작할 때 정해진
  문장을 모두 미리 만든다. 선희 목소리에는 `pip install edge-tts`와 `ffmpeg`이 필요하다(LLM_sam2 `requirements.txt`에도 있음).
  둘 다 안 되면 문장을 화면에만 찍고 계속한다.
- `--mic-threshold`, `--wake-extra`는 독립 프로그램과 같다.

## 마이크 "자비스" 충돌 (LLM_sam2 음성 주문)

`pickplace_LLM/LLM_sam2`(음성 주문)도 같은 마이크에서 "자비스"로 깬다(`voice/wakeup_word.py`, 같은 `wake_match.py` 규칙).
둘을 동시에 켜면 "자비스, 물건 올렸어"를 두 프로그램이 다 듣고, 한쪽이 녹음하는 동안 다른 쪽이 마이크를 놓친다.
**지금은 둘 중 하나만 켠다.** 같이 쓰는 방법(아직 구현하지 않음, 선택 필요):

1. **듣는 프로그램 하나가 나눠 준다 (권장).** LLM_sam2의 `WakeupWord`가 계속 마이크를 갖고, 호출어 뒤 문장이
   스캔 말(`naming.TRIGGER`: "스캔해줘" 등)이면 그 대화가 끝날 때까지 이후의 말을 스캔 대화에 넘기고, 아니면 주문 해석기로
   보낸다. `VoiceCommand`는 `say`/`listen`만 가진 음성 객체를 받으므로 LLM_sam2의 `Speaker`·`STT`를 감싸 넘기면 된다.
   두 폴더는 모듈 이름(`config`, `logic`)이 겹쳐 한 프로세스에서 import하기 어렵다(`pickplace_bridge.py` 참고).
   그래서 실제로는 2번처럼 토픽으로 넘기는 편이 쉽다.
2. **토픽으로 나눈다.** 마이크를 가진 쪽이 호출어 뒤 문장을 `/voice/utterance`(String)로 내고, 스캔 대화는 그
   토픽을 듣는다(`voice_command`에 토픽 입력용 음성 객체 추가). 스캔 대화가 진행 중이면 주문 쪽은 그 말을 무시한다
   (`/robot_state`의 `scan_hold` 또는 스캔 대화가 내는 상태 토픽).
3. 호출어를 다르게 한다(예: 스캔은 "프라이데이"). 가장 간단하지만 `wake_match.py` 규칙을 새로 만들고 검증해야 한다.

## 확인한 것 / 하지 않은 것

[supervisor 연결의 "확인한 것"](supervisor-integration.md#확인한-것)에 함께 적었다.
