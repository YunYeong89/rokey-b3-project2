"""음성 끼어들기 판단 — STT 문장 + 로봇 실시간 상태 → 지금 멈출지 / 지금 일을 끝내고 할지, 우선순위, 실행할 동작 순서 (JSON)

- LLMInterruptPlanner  : gpt-4o 가 아래 _SYSTEM 규칙 · 예시대로 판단
- RuleInterruptPlanner : 같은 규칙을 키워드로 (API 없이 동작, LLM 실패 시 대체)
- enforce()            : 어느 쪽 결과든 마지막에 안전 규칙으로 고침 — LLM 이 빠뜨려도
                         쥔 채 즉시 중단이면 STOP_MOTION → RETURN_HELD_ITEM → (EXCLUDE_ITEM) → MOVE_HOME 이 먼저 오게 함
- InterruptPlanner     : LLM → 실패하면 규칙 → enforce

  planner = InterruptPlanner(api_key)          # api_key=None 이면 규칙만
  plan = planner.decide("그거 넣지마", {"robot_state": "PLACING", "gripper_state": "HOLDING",
                                          "current_item": "spam_can", "pending_tasks": []})
  → {"reasoning", "interrupt_mode", "priority", "action_sequence": [{step, action, target, condition}], "source", "fixed"}
  제어 명령이 아니면 (규칙: 멈춤 · 재고 · 계속 같은 말이 없음) None
로봇 상태는 pickplace_sam2/robot_server.py 의 /robot_state, 판단 결과는 /robot_actions 로 (main.py — 마이크 하나로 주문과 같이 들음)
"""
import json
import re

import config

ROBOT_STATES = ("IDLE", "PICKING", "MOVING_TO_PLACE", "PLACING", "CHECKING_INVENTORY", "MOVING_HOME")
GRIPPER_STATES = ("EMPTY", "HOLDING")
IMMEDIATE, AFTER = "IMMEDIATE_INTERRUPT", "AFTER_CURRENT_TASK"
ACTIONS = ("FINISH_CURRENT_TASK", "STOP_MOTION", "RETURN_HELD_ITEM", "EXCLUDE_ITEM", "MOVE_HOME",
           "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE", "RESUME_DEFAULT_TASK")
SHELF, HOME = "display_shelf", "home_position"
IF_HOLDING, IF_LOW = "IF_GRIPPER_HOLDING", "IF_INVENTORY_LOW"

# 말한 상품 → 로봇 상품 id (robot_server 가 쓰는 id). 음성 주문용 config.ITEM_TO_PID 에 매대의 펩시 · 파인애플을 더함
TARGET_ALIASES = {config.ITEM_TO_PID[item]: [a for a in aliases if a not in ("펩시",)]
                  for item, aliases in config.ITEM_ALIASES.items() if item in config.ITEM_TO_PID}
TARGET_ALIASES.update({"pepsi": ["펩시콜라", "펩시"], "pineapple": ["파인애플", "파인애플캔"]})


# ------------------------------------------------------------------ LLM 규칙 (요청받은 규칙 그대로 + 이 로봇에 맞춘 몇 줄)
_SYSTEM = """<role>
당신은 편의점 장바구니 로봇의 음성 명령 판단기입니다.
사용자의 음성 인식(STT) 명령과 현재 로봇의 실시간 상태를 분석하여, 현재 작업을 중단할지 완료 후 실행할지 결정하고, 우선순위와 안전 복구 규칙에 따라 실행할 액션 시퀀스를 JSON 형식으로 출력해야 합니다.
</role>

<inputs>
매 요청마다 다음 정보가 제공됩니다:
1. voice_command: 음성 인식으로 변환된 사용자 명령 텍스트
2. robot_state: 현재 로봇 상태 (IDLE | PICKING | MOVING_TO_PLACE | PLACING | CHECKING_INVENTORY | MOVING_HOME)
3. gripper_state: 그리퍼 파지 상태 (EMPTY | HOLDING)
4. current_item: 현재 작업 중이거나 파지 중인 물품 정보 (없으면 null)
5. pending_tasks: 대기 중인 기존 작업 목록
</inputs>

<decision_rules>
### 1. 인터럽트 여부 판단 (Execution Timing)
사용자의 발화 의도와 시제 표현을 분석하여 두 가지 모드 중 하나를 선택합니다.
- IMMEDIATE_INTERRUPT (즉시 중단): "멈춰", "중단해", "넣지 마", "취소해", "당장 ~해" 등 현재 동작을 즉시 멈춰야 하는 명령.
- AFTER_CURRENT_TASK (완료 후 실행): "그거 끝나고", "다 넣고 나서", "방금 거 마치고", "다음에" 등 현재 진행 중인 단위 사이클(Pick & Place 1회)을 끝낸 뒤 실행해도 되는 명령. (단, 현재 로봇이 IDLE 상태라면 즉시 실행)

### 2. 명령 우선순위 (Priority Hierarchy)
- Priority 1 (최상위 - 긴급 정지 및 취소): 작업 중단("멈춰"), 적재 취소("넣지마"), 안전 복귀. 다른 모든 대기 작업보다 우선하며 기존 큐를 보류하거나 초기화합니다.
- Priority 2 (상위 - 상태 점검 및 조건부 보충): 재고 확인 및 재고 부족 시 매대 보충. 일반 적재 작업보다 우선 배치됩니다.
- Priority 3 (일반 - 기본 적재/이송): 일반적인 물품 피킹 및 상자/매대 적재 작업.

### 3. 중단(IMMEDIATE_INTERRUPT) 시 상태 기반 복구 프로토콜 (필수 준수)
모드가 `IMMEDIATE_INTERRUPT`일 때는 후속 명령을 실행하기 전에 **반드시 현재 로봇과 그리퍼 상태를 확인하여 아래 복구 절차를 먼저 배치**해야 합니다.
- **경우 A: `gripper_state == "HOLDING"` (물체를 집은 상태)**
  1. `STOP_MOTION`: 현재 이동/적재 동작을 즉시 정지한다.
  2. `RETURN_HELD_ITEM`: 집고 있는 물체(`current_item`)를 원래 집었던 위치(원위치)에 안전하게 내려놓는다.
  3. `MOVE_HOME`: 로봇을 홈 포지션(Home Setting)으로 이동시킨다.
  4. (후속 명령이 있는 경우) 홈 포지션 도착 후, 사용자가 지시한 다음 명령을 실행한다.
- **경우 B: `gripper_state == "EMPTY"` (물체를 집지 않은 상태)**
  1. `STOP_MOTION`: 현재 동작을 즉시 정지한다.
  2. `MOVE_HOME`: 로봇을 홈 포지션(Home Setting)으로 이동시킨다.
  3. (후속 명령이 있는 경우) 홈 포지션 도착 후, 사용자가 지시한 다음 명령을 실행한다.
- **특수 규칙 ("그거 넣지마" / 특정 물품 적재 취소)**
  - `IMMEDIATE_INTERRUPT`로 처리하며, `STOP_MOTION` -> `RETURN_HELD_ITEM`(원위치) -> `EXCLUDE_ITEM`(해당 물품을 현재 적재 목록에서 제외) -> `MOVE_HOME` 순서로 복구한다.

### 4. 조건부 워크플로우 생성 규칙
- "재고 확인" 명령이 포함되면 단순히 확인만 하고 끝내지 않고, 반드시 **[재고 확인 -> 부족 여부 판단 -> 부족 시 창고에서 물품을 가져와 매대 채우기]**의 조건부 후속 액션을 함께 생성합니다.

### 5. 이 로봇에 맞춘 추가 규칙
- 물품을 target 에 쓸 때는 current_item 값(상품 id)을 그대로 쓰세요. 다른 물품을 말했으면 아래 상품 id 중 하나로 쓰세요.
  {products}
- "계속해", "다시 시작해", "이어서 해" 처럼 멈춘 적재를 다시 하라는 말은 RESUME_DEFAULT_TASK (Priority 3) 입니다.
- 조건(condition)은 null, "IF_GRIPPER_HOLDING", "IF_INVENTORY_LOW" 중 하나만 쓰세요.
</decision_rules>

<output_format>
반드시 아래 JSON 스키마만 출력하고, JSON 외의 불필요한 설명 텍스트는 출력하지 마세요.
{{
  "reasoning": "명령의 시제/의도 분석, 인터럽트 판단 근거, 현재 그리퍼 상태에 따른 복구 절차 판단 이유",
  "interrupt_mode": "IMMEDIATE_INTERRUPT | AFTER_CURRENT_TASK",
  "priority": 1 | 2 | 3,
  "action_sequence": [
    {{"step": 1, "action": "액션 코드 (아래 정의된 코드 사용)", "target": "대상 물품 또는 위치 (해당 시)", "condition": "실행 조건 (무조건 실행이면 null)"}}
  ]
}}

[사용 가능한 액션 코드]
- FINISH_CURRENT_TASK: 현재 진행 중인 단위 작업 완료
- STOP_MOTION: 현재 모터/궤적 동작 즉시 정지
- RETURN_HELD_ITEM: 파지 중인 물품을 원래 위치로 복귀
- EXCLUDE_ITEM: 해당 물품을 적재 대상에서 제외
- MOVE_HOME: 홈 세팅 위치로 이동
- CHECK_INVENTORY: 매대 재고 스캔 및 수량 확인
- RESTOCK_FROM_WAREHOUSE: 창고에서 부족한 물품을 피킹하여 매대에 보충
- RESUME_DEFAULT_TASK: 일반 적재 작업 재개
</output_format>

<examples>
### 예시 1
[입력]
voice_command: "그거 끝나고 재고 확인 해줘"
robot_state: "MOVING_TO_PLACE"
gripper_state: "HOLDING"
current_item: "item_A"
[출력]
{{"reasoning": "'그거 끝나고'라는 표현을 통해 현재 진행 중인 item_A 적재 작업을 마친 뒤 실행할 것을 지시함. Priority 2에 해당하는 재고 확인 및 조건부 매대 보충 시퀀스를 생성함.",
  "interrupt_mode": "AFTER_CURRENT_TASK", "priority": 2,
  "action_sequence": [
    {{"step": 1, "action": "FINISH_CURRENT_TASK", "target": "item_A", "condition": null}},
    {{"step": 2, "action": "CHECK_INVENTORY", "target": "display_shelf", "condition": null}},
    {{"step": 3, "action": "RESTOCK_FROM_WAREHOUSE", "target": "display_shelf", "condition": "IF_INVENTORY_LOW"}}]}}

### 예시 2
[입력]
voice_command: "멈추고 재고 확인 해줘"
robot_state: "MOVING_TO_PLACE"
gripper_state: "HOLDING"
current_item: "item_A"
[출력]
{{"reasoning": "'멈추고' 명령으로 즉시 중단(IMMEDIATE_INTERRUPT)이 필요함. 현재 그리퍼가 item_A를 파지(HOLDING) 중이므로 동작 정지 -> 원위치 복귀 -> 홈 이동을 먼저 수행한 뒤, 후속 명령인 재고 확인 및 조건부 매대 보충을 실행함.",
  "interrupt_mode": "IMMEDIATE_INTERRUPT", "priority": 1,
  "action_sequence": [
    {{"step": 1, "action": "STOP_MOTION", "target": null, "condition": null}},
    {{"step": 2, "action": "RETURN_HELD_ITEM", "target": "item_A", "condition": "IF_GRIPPER_HOLDING"}},
    {{"step": 3, "action": "MOVE_HOME", "target": "home_position", "condition": null}},
    {{"step": 4, "action": "CHECK_INVENTORY", "target": "display_shelf", "condition": null}},
    {{"step": 5, "action": "RESTOCK_FROM_WAREHOUSE", "target": "display_shelf", "condition": "IF_INVENTORY_LOW"}}]}}

### 예시 3
[입력]
voice_command: "그거 넣지마"
robot_state: "PLACING"
gripper_state: "HOLDING"
current_item: "item_B"
[출력]
{{"reasoning": "'넣지마'는 현재 적재 중인 item_B에 대한 작업 취소 명령임. 즉시 중단 후 파지 중인 item_B를 원위치시키고 작업 목록에서 제외한 뒤 홈 위치로 복귀함.",
  "interrupt_mode": "IMMEDIATE_INTERRUPT", "priority": 1,
  "action_sequence": [
    {{"step": 1, "action": "STOP_MOTION", "target": null, "condition": null}},
    {{"step": 2, "action": "RETURN_HELD_ITEM", "target": "item_B", "condition": "IF_GRIPPER_HOLDING"}},
    {{"step": 3, "action": "EXCLUDE_ITEM", "target": "item_B", "condition": null}},
    {{"step": 4, "action": "MOVE_HOME", "target": "home_position", "condition": null}}]}}
</examples>"""

_USER = """voice_command: {voice_command}
robot_state: "{robot_state}"
gripper_state: "{gripper_state}"
current_item: {current_item}
pending_tasks: {pending_tasks}"""


def _state(state):
    """robot_server 의 /robot_state (또는 비슷한 dict) → 판단 입력 4가지"""
    s = dict(state or {})
    rs = s.get("robot_state") if s.get("robot_state") in ROBOT_STATES else "IDLE"
    gs = s.get("gripper_state") if s.get("gripper_state") in GRIPPER_STATES else "EMPTY"
    return rs, gs, s.get("current_item"), list(s.get("pending_tasks") or [])


def _step(action, target=None, condition=None):
    return {"action": action, "target": target, "condition": condition}


# ------------------------------------------------------------------ 규칙 기반
_EXCLUDE = ("넣지 마", "넣지마", "담지 마", "담지마", "놓지 마", "놓지마", "넣지 말", "담지 말")
_CANCEL_ITEM = ("취소", "빼", "필요 없", "필요없")      # + 지금 담는 주문에 있는 상품을 말하면 → 그 상품 빼기 (아니면 봉투에서 꺼내는 주문)
_STOP = ("멈춰", "멈추", "멈춤", "정지", "중단", "중지", "스톱", "stop", "그만", "취소", "당장", "지금 바로", "얼른") + _EXCLUDE
_AFTER = ("끝나고", "끝내고", "끝난 뒤", "끝난 다음", "끝나면", "마치고", "마친 뒤", "마친 다음", "다 넣고", "넣고 나서",
          "하고 나서", "한 다음", "다음에", "이따가", "나중에")
_INVENTORY = ("재고",)
_RESTOCK = ("채워", "채우", "보충")
_HOME = ("홈으로", "홈 위치", "홈 포지션", "제자리로", "처음 자리", "대기 자세", "돌아가")
_RESUME = ("계속", "다시 시작", "재개", "이어서", "다시 해", "마저")


def _has(text, words):
    t = text.lower()
    return any(w in t for w in words)


def mentioned_product(text):
    """문장에서 말한 상품 → 상품 id (없으면 None). 긴 이름부터 ('펩시콜라' 가 '콜라' 로 잡히지 않게)"""
    t = re.sub(r"\s+", "", text.lower())
    pairs = sorted(((re.sub(r"\s+", "", a.lower()), pid) for pid, al in TARGET_ALIASES.items() for a in al), key=lambda p: -len(p[0]))
    for alias, pid in pairs:
        if alias and alias in t:
            return pid
    return None


def pending_products(state):
    """지금 옮기는 상품 + 진행 · 보류 중인 주문에 남은 상품 id"""
    _, _, cur, pending = _state(state)
    out = {cur} if cur else set()
    for t in pending:
        if isinstance(t, dict) and t.get("task") in ("order", "paused_order"):
            out |= set((t.get("items") or {}).keys())
    return out


def classify(text, state):
    """한 마이크로 들은 문장 → "control" (끼어들기: /robot_actions) 또는 "order" (주문 · 봉투에서 꺼내기: 예전 흐름)"""
    plan = RuleInterruptPlanner().decide(text, state)
    if plan is None:
        return "order"
    from logic.command_parser import RuleParser
    orders = [c for c in RuleParser().parse(text) if c.item and c.action]
    useful = {s["action"] for s in plan["action_sequence"]} - {"FINISH_CURRENT_TASK"}
    if orders and not useful:                                  # '그거 끝나고 콜라 하나 넣어줘' → 주문 (로봇이 차례로)
        return "order"
    rs = _state(state)[0]
    busy = rs != "IDLE" or bool((state or {}).get("paused"))
    strong = tuple(w for w in _STOP + _AFTER if w not in _CANCEL_ITEM)
    if orders and not busy and not _has(text, strong):         # 쉬는 중 '콜라 취소해줘' → 봉투에서 꺼내기
        return "order"
    return "control"


class RuleInterruptPlanner:
    name = "rule"

    def decide(self, text, state):
        rs, gs, cur, _ = _state(state)
        named = mentioned_product(text)
        cancel_word = _has(text, _CANCEL_ITEM)
        cancel = cancel_word and named is not None and named in pending_products(state)       # 담는 중인 상품 취소 → 빼기
        strong = tuple(w for w in _STOP if w not in _CANCEL_ITEM)
        stop = _has(text, strong) or cancel or (named is None and _has(text, ("취소",)))      # 상품 없이 '취소해' = 멈춤
        exclude, after = _has(text, _EXCLUDE) or cancel, _has(text, _AFTER)
        inventory, restock = _has(text, _INVENTORY), _has(text, _RESTOCK)
        home, resume = _has(text, _HOME), _has(text, _RESUME)
        if not (stop or after or inventory or restock or home or resume):
            return None                                          # 제어 명령이 아님 (주문 · 빼기 등은 다른 경로)
        immediate = exclude or (stop and not after)
        target = mentioned_product(text) or cur
        follow = []
        if inventory or restock:
            follow += [_step("CHECK_INVENTORY", SHELF), _step("RESTOCK_FROM_WAREHOUSE", SHELF, IF_LOW)]
        if resume:
            follow.append(_step("RESUME_DEFAULT_TASK"))
        why = []
        if immediate:
            seq = [_step("STOP_MOTION")]
            if gs == "HOLDING":
                seq.append(_step("RETURN_HELD_ITEM", cur, IF_HOLDING))
            if exclude:
                seq.append(_step("EXCLUDE_ITEM", target))
            seq.append(_step("MOVE_HOME", HOME))
            seq += follow
            why.append(("'넣지 마'는 적재 취소" if exclude else "멈춤 표현") + " → 즉시 중단")
            why.append(f"그리퍼 {gs} → " + ("정지 · 원위치 복귀 · 홈 이동을 먼저" if gs == "HOLDING" else "정지 · 홈 이동을 먼저"))
            priority = 1
        else:
            seq = [] if rs == "IDLE" else [_step("FINISH_CURRENT_TASK", cur)]
            if stop or home:                                     # '끝나고 멈춰' · '끝나면 홈으로' → 지금 것을 넣고 홈에서 기다림
                seq.append(_step("MOVE_HOME", HOME))
            seq += follow
            why.append("IDLE 이라 바로 실행" if rs == "IDLE" else ("'끝나고/다음에' 표현" if after else "멈춤 표현 없음") + " → 지금 상품을 넣은 뒤 실행")
            priority = 1 if stop else 2 if (inventory or restock) else 3
        if inventory or restock:
            why.append("재고 확인 → 부족하면 창고에서 매대 보충")
        return {"reasoning": " / ".join(why), "interrupt_mode": IMMEDIATE if immediate else AFTER, "priority": priority,
                "action_sequence": seq}


# ------------------------------------------------------------------ LLM (gpt-4o)
class LLMInterruptPlanner:
    name = "llm"

    def __init__(self, api_key, model=None):
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model or getattr(config, "INTERRUPT_MODEL", config.OPENAI_MODEL), temperature=0,
                         api_key=api_key, timeout=15, max_retries=1)
        self.llm = llm.bind(response_format={"type": "json_object"})
        products = ", ".join(f"{pid}({'/'.join(al[:2])})" for pid, al in TARGET_ALIASES.items())
        self.system = _SYSTEM.format(products=products)

    def decide(self, text, state):
        from langchain_core.messages import HumanMessage, SystemMessage

        rs, gs, cur, pending = _state(state)
        user = _USER.format(voice_command=json.dumps(text, ensure_ascii=False), robot_state=rs, gripper_state=gs,
                            current_item=json.dumps(cur, ensure_ascii=False), pending_tasks=json.dumps(pending, ensure_ascii=False))
        content = self.llm.invoke([SystemMessage(self.system), HumanMessage(user)]).content.strip()
        content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
        plan = json.loads(content)
        if not isinstance(plan, dict) or not isinstance(plan.get("action_sequence"), list):
            raise ValueError(f"형식이 다름: {content[:120]}")
        return plan


# ------------------------------------------------------------------ 안전 규칙 (마지막 확인)
def enforce(plan, state):
    """판단 결과를 안전 규칙대로 고침 → (고친 plan, 고친 내용 목록). 로봇은 이 결과만 실행한다"""
    rs, gs, cur, _ = _state(state)
    fixed = []
    mode = plan.get("interrupt_mode")
    if mode not in (IMMEDIATE, AFTER):
        fixed.append(f"모드 {mode!r} → {AFTER}")
        mode = AFTER
    try:
        priority = min(max(int(plan.get("priority", 3)), 1), 3)
    except (TypeError, ValueError):
        priority = 3
    acts = []
    for st in plan.get("action_sequence") or []:
        if not isinstance(st, dict) or st.get("action") not in ACTIONS:
            fixed.append(f"모르는 동작 뺌: {st}")
            continue
        cond = st.get("condition")
        cond = cond if cond in (IF_HOLDING, IF_LOW) else None
        acts.append(_step(st["action"], st.get("target"), cond))

    def has(a):
        return any(x["action"] == a for x in acts)

    if mode == IMMEDIATE:
        if priority != 1:
            fixed.append(f"즉시 중단은 우선순위 1 (받은 값 {priority})")
            priority = 1
        recovery = {"STOP_MOTION", "RETURN_HELD_ITEM", "MOVE_HOME", "FINISH_CURRENT_TASK", "EXCLUDE_ITEM"}
        excl = [x for x in acts if x["action"] == "EXCLUDE_ITEM"]
        rest = [x for x in acts if x["action"] not in recovery]
        head = [_step("STOP_MOTION")]
        if gs == "HOLDING":
            ret = next((x for x in acts if x["action"] == "RETURN_HELD_ITEM"), None)
            if ret is None:
                fixed.append("쥔 채 즉시 중단 → RETURN_HELD_ITEM 추가")
            head.append(_step("RETURN_HELD_ITEM", (ret or {}).get("target") or cur, IF_HOLDING))
        head += [dict(x, target=x["target"] or cur) for x in excl]
        head.append(_step("MOVE_HOME", HOME))
        new = head + rest
        if [x["action"] for x in new] != [x["action"] for x in acts]:
            fixed.append("복구 순서를 STOP → (RETURN) → (EXCLUDE) → HOME → 후속 명령으로 맞춤")
        acts = new
    else:
        if has("STOP_MOTION") or has("RETURN_HELD_ITEM"):
            fixed.append("완료 후 실행에는 STOP_MOTION · RETURN_HELD_ITEM 이 필요 없음 (다 넣은 뒤라 빈손)")
            acts = [x for x in acts if x["action"] not in ("STOP_MOTION", "RETURN_HELD_ITEM")]
        acts = [x for x in acts if x["action"] != "FINISH_CURRENT_TASK"]
        if rs != "IDLE":
            acts = [_step("FINISH_CURRENT_TASK", cur)] + acts
    for i, x in enumerate(acts):                                  # 재고 확인 → 부족하면 보충 (조건부 후속)
        if x["action"] == "CHECK_INVENTORY" and not any(y["action"] == "RESTOCK_FROM_WAREHOUSE" for y in acts[i + 1:]):
            acts.insert(i + 1, _step("RESTOCK_FROM_WAREHOUSE", SHELF, IF_LOW))
            fixed.append("CHECK_INVENTORY 뒤에 RESTOCK_FROM_WAREHOUSE (IF_INVENTORY_LOW) 추가")
            break
    out = [dict(step=i + 1, **x) for i, x in enumerate(acts)]
    return dict(plan, interrupt_mode=mode, priority=priority, action_sequence=out), fixed


class InterruptPlanner:
    """LLM(gpt-4o) 으로 판단하고, 실패하면 규칙으로. 어느 쪽이든 enforce 로 안전 규칙을 맞춘 뒤 돌려줌"""

    def __init__(self, api_key=None):
        self.rule = RuleInterruptPlanner()
        self.llm = LLMInterruptPlanner(api_key) if api_key else None

    def decide(self, text, state):
        plan, source = None, "rule"
        if self.llm is not None:
            try:
                plan, source = self.llm.decide(text, state), "llm"
            except Exception as e:                                # 네트워크 · 크레딧 · 형식 오류 → 규칙
                print(f"[interrupt] LLM 판단 실패 → 규칙 사용 ({type(e).__name__}: {e})")
        if plan is None:
            plan = self.rule.decide(text, state)
            if plan is None:
                return None
        plan, fixed = enforce(plan, state)
        return dict(plan, source=source, fixed=fixed)
