"""편의점 음성 명령 로봇 (LLM_sam2) — 말로 주문하면 pickplace_sam2 가 카메라(SAM2 + DINOv3)로 매대를 보고 집어 봉투에 넣는다.
마이크 하나로 주문과 '끼어들기'(멈춰 · 그거 넣지마 · 끝나고 재고 확인 · 계속해)를 같이 듣는다.

흐름: "자비스" 호출 → "네, 말씀하세요" → 5초 녹음 → Whisper STT → 문장 나누기 (logic/interrupt_planner.classify)
      ├ 끼어들기 → 판단 (gpt-4o, 실패하면 규칙 → 안전 규칙) → /robot_actions → robot_server 가 실행   (--ros · --web 일 때)
      └ 주문 · 빼기 → 품목/개수/행동 추출 (gpt-4o, 실패하면 규칙) → 판단 (logic/store_robot.py) → 로봇
        주문은 뒤에서 하나씩 처리하고, 그동안에도 계속 듣는다 (일하는 중에 "멈춰" 가 들리게)

  source ~/cobot2_ws/install/setup.bash
  python3 main.py --ros                    # robot_server 에 ROS 로 바로 (가상: sim/run_photo.sh, 실제: robot_server.py) — 끼어들기 됨
  python3 main.py --web http://localhost:8000 [--text]   # 웹을 거쳐 주문 (웹 주문으로 기록, 로봇은 robot_server.py) — 끼어들기 됨
  python3 main.py --gripper ros            # 로봇 서버 없이 이 프로세스가 직접 (먼저 pickplace_sam2/teach.py) — 끼어들기 안 됨
  python3 main.py --ros --text             # 마이크 대신 키보드로 입력 (주문도, '멈춰' 도)
  python3 main.py --ros --text --rule      # OpenAI 없이 (규칙 기반 해석 · 판단)
  python3 main.py --ros --dry-run          # 끼어들기는 판단만 출력하고 로봇에는 보내지 않음
  python3 main.py --detector gdino ...     # 인식기 바꾸기 (직접 모드, 기본: pickplace_sam2 의 config.DETECTOR = sam2_dinov3)
  python3 main.py --priority llm ...       # 담는 순서를 LLM 이 정함 (직접 모드, 기본: pickplace_sam2 의 config.PICK_PRIORITY)
  시뮬레이션과 같이 쓸 때: export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST (sim/run_photo.sh 와 같게)
"""
import argparse
import json
import queue
import sys
import threading

import config
from logic.command_parser import CommandParser, RuleParser
from logic.interrupt_planner import InterruptPlanner, RuleInterruptPlanner, classify
from logic.pickplace_bridge import PickplaceBridge
from logic.web_bridge import WebBridge
from logic.store_robot import StoreRobot

IDLE_STATE = {"robot_state": "IDLE", "gripper_state": "EMPTY", "current_item": None, "pending_tasks": []}


def listen(stt):
    """호출어를 기다렸다가 명령 문장을 하나씩 돌려준다."""
    from voice.speaker import Speaker
    from voice.wakeup_word import WakeupWord

    wakeup = WakeupWord(stt=stt)
    cue = Speaker()
    cue.prepare("listening")              # "네, 말씀하세요." 미리 합성
    while True:
        print(f"\n🎙  '{config.WAKEWORD_PHRASE}' 라고 불러주세요... (Ctrl+C: 종료)")
        rest = wakeup.wait()
        if len(rest) >= 2:                # "자비스, 멈춰" → 다시 녹음하지 않고 바로 명령으로 (급할 때 이렇게)
            yield rest
            continue
        cue.say("listening")              # 끝난 뒤 녹음 시작
        text = stt.speech2text()
        if text:
            yield text
        else:
            print("  🤖 말씀을 듣지 못했어요. 다시 불러주세요.")


def type_in():
    """키보드로 명령 문장 입력 (--text). q = 끝, n = 새 봉투, r = 내려놓는 곳 치움"""
    print("\n⌨  명령을 입력하세요 (예: 콜라 두 개랑 라면 하나 추가해줘 / 콜라 하나 빼줘 / 멈춰 / 그거 넣지마 / 계속해)"
          " — q: 끝, n: 새 봉투, r: 내려놓는 곳 치움")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            return
        if text.lower() in ("q", "quit", "exit"):
            return
        if text:
            yield text


class OrderWorker:
    """주문 · 빼기 · 봉투 명령을 뒤에서 하나씩 처리 (그동안 마이크는 계속 들음)"""

    def __init__(self, robot, parser):
        self.robot, self.parser = robot, parser
        self.jobs = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, job):
        """job: 문장 (해석해서 주문) 또는 함수"""
        if self.jobs.unfinished_tasks:
            print("  ⏳ 앞의 일이 끝나면 할게요")
        self.jobs.put(job)

    def _run(self):
        while True:
            job = self.jobs.get()
            try:
                if callable(job):
                    job()
                else:
                    self.robot.handle(self.parser.parse(job))
            except Exception as e:                      # 한 명령의 오류로 듣기를 멈추지 않음
                print(f"  🤖 처리 중 오류: {type(e).__name__}: {e}")
            finally:
                self.jobs.task_done()


def interrupt(text, link, planner, dry_run):
    """끼어들기 문장이면 판단해서 /robot_actions 로 보내고 True (주문이면 False)"""
    state = link.state()
    if state is None:
        print("  ⚠️ /robot_state 를 받지 못했어요 (robot_server 가 켜져 있나요? 같은 ROS_DOMAIN_ID?) — 쉬는 중으로 보고 판단")
    state = state or IDLE_STATE
    if classify(text, state) != "control":
        return False
    print(f"  [로봇: {state['robot_state']} · 그리퍼 {state['gripper_state']} · 상품 {state.get('current_item')}]")
    plan = planner.decide(text, state)
    if plan is None:
        return False
    print("  🛑 끼어들기 " + json.dumps({k: plan[k] for k in ("interrupt_mode", "priority")}, ensure_ascii=False) + ": "
          + " → ".join(s["action"] + (f"({s['target']})" if s.get("target") else "") for s in plan["action_sequence"]))
    print(f"     {plan.get('reasoning', '')}  (판단: {plan['source']}" + (f" · 안전 규칙으로 고침: {'; '.join(plan['fixed'])}" if plan["fixed"] else "") + ")")
    if not dry_run:
        link.send_actions(plan)
    return True


def main():
    ap = argparse.ArgumentParser(description="편의점 음성 명령 로봇 (LLM_sam2 → pickplace_sam2)")
    ap.add_argument("--gripper", choices=["modbus", "ros"], default="modbus",
                    help="(직접 모드) modbus: 실제 RG2 직결(기본값) / ros: /onrobot/sendCommand (m0609_rg2_bringup 의 가상·실제 그리퍼)")
    ap.add_argument("--text", action="store_true", help="마이크 대신 키보드로 명령 입력")
    ap.add_argument("--rule", action="store_true", help="OpenAI 없이 규칙 기반으로만 해석 · 판단")
    ap.add_argument("--detector", choices=["sam2_dinov3", "gdino", "external"], default=None,
                    help="(직접 모드) 물체 인식기 (기본: pickplace_sam2 의 config.DETECTOR)")
    ap.add_argument("--yes", action="store_true", help="(직접 모드) pickplace_sam2 의 위치를 티칭하지 않았어도 예시 좌표로 진행")
    ap.add_argument("--web", metavar="URL", default=None,
                    help="웹(pickup_web)을 거쳐 주문: 음성 주문이 웹 주문으로 기록되고 로봇은 robot_server.py 가 움직임")
    ap.add_argument("--ros", action="store_true", help="robot_server.py 에 ROS 로 바로 주문 (웹 없이 — 가상 sim/run_photo.sh 도)")
    ap.add_argument("--dry-run", action="store_true", help="끼어들기는 판단만 출력하고 로봇에는 보내지 않음")
    ap.add_argument("--priority", choices=["near_heavy", "weight", "llm"], default=None,
                    help="(직접 모드) 담는 순서: near_heavy(가까운→무거운) / weight(무거운→큰→가벼운) / llm(LLM 이 정함)")
    args = ap.parse_args()
    if args.web and args.ros:
        sys.exit("--web 과 --ros 중 하나만")

    api_key = None if args.rule else config.load_openai_key()
    if not api_key and not args.text:
        sys.exit(f"음성 인식(Whisper)에 OpenAI 키가 필요합니다. {config.ENV_PATH} 에 OPENAI_API_KEY=... (키보드로 하려면 --text)")
    if not api_key and not args.rule:
        print("⚠️ OpenAI 키가 없어 규칙 기반으로 해석 · 판단합니다")
    parser = CommandParser(api_key=api_key) if api_key else RuleParser()

    link = None
    if args.web or args.ros:                   # robot_server 가 움직임 → 끼어들기 (로봇 상태 · /robot_actions) 를 쓸 수 있음
        from logic.ros_link import RosBridge, RosLink
        link = RosLink()
    if args.web:
        bridge = WebBridge(args.web)
    elif args.ros:
        bridge = RosBridge(link)
    else:
        bridge = PickplaceBridge(gripper=args.gripper, detector=args.detector, yes=args.yes, priority=args.priority)
    planner = InterruptPlanner(api_key) if link else None
    try:
        bridge.start()                         # 로봇·카메라·인식기 준비 (직접 모드는 모델 로드 — 처음엔 오래 걸림)
        robot = StoreRobot(bridge)
        worker = OrderWorker(robot, parser)
        if args.text:
            lines = type_in()
        else:
            from voice.stt import STT
            lines = listen(STT(api_key))
        if link is None:
            print("ℹ️ 직접 모드: '멈춰' 같은 끼어들기는 robot_server 를 쓸 때만 (--ros 또는 --web)")

        def new_bag():
            bridge.new_bag()
            robot.in_bag.clear()
            print("  🛍 새 봉투 — 넣은 기록을 지웠습니다")

        def clear_returned():
            bridge.clear_returned()
            print("  🧹 내려놓는 곳을 비웠다고 기록했습니다")

        for text in lines:
            if args.text and text.lower() in ("n", "r"):            # (로봇이 하던 일 뒤에)
                worker.submit(new_bag if text.lower() == "n" else clear_returned)
                continue
            print(f"\n🗣  \"{text}\"")
            if link is not None and interrupt(text, link, planner, args.dry_run):
                continue
            if link is None and RuleInterruptPlanner().decide(text, IDLE_STATE) is not None and classify(text, IDLE_STATE) == "control":
                print("  🤖 끼어들기는 robot_server 를 쓸 때만 돼요 (--ros 또는 --web)")
                continue
            worker.submit(text)
    except KeyboardInterrupt:
        print("\n종료합니다.")
    finally:
        bridge.close()
        if link is not None:
            link.close()


if __name__ == "__main__":
    main()
