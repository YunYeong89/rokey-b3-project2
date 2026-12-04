"""Voice front-end of the product scan. It never moves the robot.

    python -m product_scan.voice_command --catalog config/products.toml --env-file ~/.env

It listens for the six-step phrases, speaks the agreed lines, asks and confirms the
product name, and sends `scan` commands to the supervisor (/supervisor/command,
rokey_interfaces/srv/RobotCommand). The supervisor owns the robot and runs each
step as a product_scan action job from HOME_J back to HOME_J; this program speaks
from the job feedback and results it publishes on /robot_state, and from the
processing status on /product_scan/status.

1. "자비스, 물건 스캔해줘" -> "물품을 정자세로 놓아주세요."
2-3. "자비스, 물건 올렸어" -> scan observe (observation pose, one picture, HOME_J).
   A zone problem -> "(이유). 제대로 올려주세요." and wait again. Found ->
   "제품 명칭이 뭔가요?" -> "○○, 맞나요?" -> scan up around the measured object:
   "경로 계산 중입니다." (planning feedback) -> "정자세 스캔 진행하겠습니다." (orbit starts).
   Real mode: a new plan waits for the person's approval first (rule A):
   "경로 계산이 끝났습니다. 스캔을 시작할까요?" -> "네" sends the goal again with
   approved_plan = that plan id; anything else ends the conversation.
4. "뒤집은 자세로 놓아주세요."
5. "자비스, 물건 뒤집어서 올렸어" -> observe as in 3 -> scan down (the upright plan
   is reused within 10 mm) -> "뒤집은 형상 스캔 진행하겠습니다."
6. "스캔 완료되었습니다." -> merge (scan node) -> "point cloud와 mesh가 형성 되었습니다."
   or a failure line.

Unlike the standalone voice scan, the robot is at HOME_J between the steps: the
name is asked after the observe job came back, and nothing moves in step 1.
"자비스, 취소" ends the conversation; "멈춰" during a robot job asks the supervisor
to cancel it (the scan node returns to HOME_J). Neither replaces the emergency stop.

Importing this module needs no ROS.
"""

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from . import naming
from .catalog import Product, add_alias, add_product, read_catalog
from .wake_match import find_wake_word

WAKE_WORD = "자비스"
COMMAND_WAIT_S = 8.0  # after a bare "자비스"
WAIT_TRIES = 10  # one minute each: how long to wait for "물건 올렸어"
NAME_TRIES = 3
SILENCE_LIMIT_S = 30.0  # no /robot_state message for this long during a job: lost
PROCESSING_LIMIT_S = 900.0
# A job (planning ~13 min + orbit) longer than this is lost: the supervisor stays
# busy if the scan node dies, so the voice gives up and says so.
JOB_LIMIT_S = 3600.0
# Zone problems a person fixes by putting the object down again.
PLACEMENT = ("empty", "several", "edge", "cut", "too_tall", "no_table", "zone")

# The agreed lines (keep them exactly).
SAY = dict(
    ready=f"스캔 준비가 됐어요. 스캔하려면 '{WAKE_WORD}, 물건 스캔해줘'라고 말씀해 주세요.",
    place_up="물품을 정자세로 놓아주세요.",
    again="{problem}. 제대로 올려주세요.",
    name="제품 명칭이 뭔가요?",
    name_again="제품 명칭을 다시 말씀해 주세요.",
    confirm="{name}, 맞나요?",
    confirm_new="새 상품 {name}(으)로 등록할게요. 맞나요?",
    yes_no="맞으면 '네', 아니면 '아니요'라고 말씀해 주세요.",
    planning="경로 계산 중입니다.",
    approve="경로 계산이 끝났습니다. 스캔을 시작할까요?",
    scan_up="정자세 스캔 진행하겠습니다.",
    place_down="뒤집은 자세로 놓아주세요.",
    scan_down="뒤집은 형상 스캔 진행하겠습니다.",
    finished="스캔 완료되었습니다.",
    merged="point cloud와 mesh가 형성 되었습니다.",
    merge_failed="병합에 실패했어요. 촬영 데이터는 저장돼 있어요.",
    no_merge_virtual="가상 로봇이라 촬영하지 않아서 병합은 하지 않아요.",
    no_merge_off="병합은 꺼져 있어요. 촬영 데이터는 저장돼 있어요.",
    listening="네, 말씀하세요.",
    say_like="'{wake}, {example}'라고 말씀해 주세요.",
    cancelled="스캔을 취소했어요.",
    stopped="멈춤 명령을 받아서 로봇을 홈으로 돌려보냈어요.",
    busy="로봇이 다른 작업 중이에요. 끝난 뒤 다시 말씀해 주세요.",
    no_supervisor="로봇 관리 프로그램에 연결하지 못했어요.",
    refused="로봇이 스캔을 시작하지 않았어요. 기록을 확인해 주세요.",
    robot_problem="문제가 생겨서 스캔을 멈췄어요. 로봇 상태를 확인해 주세요.",
    silent="물건을 올렸다는 말이 없어서 스캔을 멈췄어요.",
    no_name="제품 명칭을 알아듣지 못해서 스캔을 취소했어요.",
    no_answer="확인을 받지 못해서 스캔을 취소했어요.",
    kept=" 정자세 촬영 데이터는 저장돼 있어요.",
    catalog_failed="상품 사전에 등록하지 못해서 스캔을 멈췄어요.",
)


class Stop(Exception):
    """Ends one conversation; `speech` is said."""

    def __init__(self, speech, detail=""):
        super().__init__(detail or speech)
        self.speech = speech


class SupervisorError(RuntimeError):
    pass


class SupervisorClient:
    """Talks to the supervisor; no ROS here.

    `call(command, payload) -> (accepted, message)` calls /supervisor/command.
    `on_state(dict)` and `on_status(dict)` are fed from /robot_state and
    /product_scan/status (any thread).
    """

    def __init__(self, call, clock=time.monotonic, log=print):
        self.call, self.clock, self.log = call, clock, log
        self.states = queue.Queue()
        self.lock = threading.Condition()
        self.status = {}

    def on_state(self, data):
        self.states.put(data)

    def on_status(self, data):
        with self.lock:
            self.status = data
            self.lock.notify_all()

    def supervisor_state(self):
        accepted, message = self.call("status", {})
        if not accepted:
            raise SupervisorError(message)
        return json.loads(message)

    def mode(self):
        """'real' or 'virtual' of the scan node, None until it was heard."""
        with self.lock:
            return self.status.get("mode")

    def run_job(self, side, product_id="", observation="", feedback=lambda fb: None,
                stop=lambda: False, approved_plan=""):
        """Sends one scan job and waits for its result (dict of ProductScan.Result).

        `feedback(dict)` is called for each job feedback. `stop()` is asked between
        messages; True sends `cancel` once.
        """
        while not self.states.empty():  # older messages are not about this job
            self.states.get_nowait()
        payload = dict(product_id=product_id, side=side, observation=observation)
        if approved_plan:
            payload["approved_plan"] = approved_plan
        accepted, message = self.call("scan", payload)
        if not accepted:
            raise Stop(SAY["busy"] if message.startswith("busy") or "scan in progress" in message
                       else SAY["refused"], f"supervisor refused scan {side}: {message}")
        started, cancel_sent, heard = False, False, self.clock()
        began = heard
        while True:
            try:
                data = self.states.get(timeout=0.5)
            except queue.Empty:
                data = None
            if not cancel_sent and stop():
                cancel_sent = True
                ok, why = self.call("cancel", {})
                self.log(f"cancel: {ok} {why}")
            if self.clock() - began > JOB_LIMIT_S:
                raise SupervisorError(f"No result for scan {side} after {JOB_LIMIT_S:.0f} s")
            if data is None:
                if self.clock() - heard > SILENCE_LIMIT_S:
                    raise SupervisorError("No word from the supervisor during the job")
                continue
            heard = self.clock()
            job, event = data.get("job") or {}, data.get("event")
            if job.get("kind") == "scan":
                if event == "started":
                    started = True
                elif event == "feedback":
                    started = True
                    feedback(data.get("feedback") or {})
                elif event == "result":
                    result = dict(data.get("result") or {})
                    result["cancelled"] = cancel_sent
                    # The supervisor publishes the result first and turns idle (or
                    # error) just after: the next command must not find it busy.
                    self.wait_not_busy()
                    return result
            elif started and data.get("state") != "busy":
                raise SupervisorError(f"The scan job ended without a result ({data.get('state')})")

    def wait_not_busy(self, limit_s=10.0):
        end = self.clock() + limit_s
        while self.clock() < end:
            try:
                data = self.states.get(timeout=0.5)
            except queue.Empty:
                continue
            if data.get("state") != "busy":
                return
        state = self.supervisor_state().get("state")  # the topic may lag; ask
        if state == "busy":
            raise SupervisorError("The supervisor stayed busy after the scan result")

    def wait_processing(self, run, limit_s=PROCESSING_LIMIT_S):
        """Status of the background processing of `run` (ok, review, failed) or None."""
        end = self.clock() + limit_s
        with self.lock:
            while True:
                processing = self.status.get("processing") or {}
                if processing.get("run") == str(run) and processing.get("status") != "running":
                    return processing.get("status")
                left = end - self.clock()
                if left <= 0:
                    return None
                self.lock.wait(min(left, 1.0))


def measured(result):
    """What the observe result says about the object, like zone.Found."""
    return SimpleNamespace(
        centre_xy=(result.get("centre_x_m", 0.0), result.get("centre_y_m", 0.0)),
        height_m=result.get("height_m", 0.0),
        width_m=result.get("width_m", 0.0),
        depth_m=result.get("depth_m", 0.0),
        diameter_m=result.get("diameter_m", 0.0),
        shape=result.get("shape") or None,
    )


def estimated_product(res, seen):
    """Catalog entry from the camera estimate of the upright object, marked `estimated`."""
    r1 = lambda v: round(float(v) * 1e3, 1)
    width, depth, height = seen.width_m, seen.depth_m, seen.height_m
    common = dict(
        aliases=(res.spoken,) if naming.normalize(res.spoken) != naming.normalize(res.name) else (),
        estimated=True,
    )
    if res.family == "can":
        dims = {"diameter": r1((width + depth) / 2), "height": r1(height)}
        return Product(res.id, res.name, "can", dims, {}, **common)
    if res.family == "cup":
        dims = {"top_diameter": r1(width), "bottom_diameter": r1(0.7 * width), "height": r1(height)}
        return Product(res.id, res.name, "cup", dims, {}, **common)
    if res.family == "bag":
        slack = {"width": r1(0.1 * width), "depth": r1(0.2 * depth), "height": r1(0.1 * height)}
        # Keep the puff within what a film tube of this width can reach.
        limit = 0.6 * (r1(width) - slack["width"]) - slack["depth"]
        depth_mm = min(r1(depth), math.floor(limit * 10) / 10)  # rounding must not exceed it
        dims = {"width": r1(width), "depth": depth_mm, "height": r1(height)}
        return Product(res.id, res.name, "bag", dims, slack, seal_mm=10.0, **common)
    dims = {"width": r1(width), "depth": r1(depth), "height": r1(height)}
    return Product(res.id, res.name, "box", dims, {}, **common)


class VoiceCommand:
    """`voice` says and listens (voice_io); `llm` names; `supervisor` is a SupervisorClient."""

    def __init__(self, voice, llm, supervisor, catalog_path, log=print, wake_extra=()):
        self.voice, self.llm, self.supervisor = voice, llm, supervisor
        self.catalog_path = Path(catalog_path)
        self.log, self.wake_extra = log, tuple(wake_extra)

    def say(self, key, **values):
        self.voice.say(SAY[key].format(**values))

    # ------------------------------------------------------------------ loop
    def serve(self, once=False):
        self.say("ready")
        while True:
            text = self.voice.listen()
            if not text:
                continue
            self.log(f"heard: {text}")
            try:
                if not self.heard_command(text, naming.TRIGGER, "물건 스캔해줘"):
                    continue
            except Stop:  # "자비스, 취소" with nothing running
                continue
            self.handle()
            if once:
                return

    def heard_command(self, text, pattern, example):
        """True if the utterance calls the wake word and then says `pattern`.

        Without the wake word nothing happens, so talk in the store starts nothing.
        """
        found = find_wake_word(text, self.wake_extra)
        if found is None:
            return False
        rest = text[found[1]:].strip(" ,.!?~")
        if len(rest) < 2:  # just "자비스": ask for the command
            self.say("listening")
            rest = self.voice.listen(COMMAND_WAIT_S)
            self.log(f"heard: {rest!r}")
        if rest and "취소" in rest:
            raise Stop(SAY["cancelled"])
        if pattern.search(rest or ""):
            return True
        if rest:
            self.say("say_like", wake=WAKE_WORD, example=example)
        return False

    def handle(self):
        """One conversation. Returns a summary dict, or None if it stopped."""
        try:
            return self._handle()
        except Stop as exc:
            self.log(f"stopped: {exc}")
            self.voice.say(exc.speech)
        except SupervisorError as exc:
            self.log(f"supervisor: {exc}")
            self.say("no_supervisor")
        except Exception as exc:
            self.log(f"error: {type(exc).__name__}: {exc}")
            self.say("robot_problem")
        finally:
            try:  # the zone is the person's again: let the supervisor take other jobs
                self.supervisor.call("scan_end", {})
            except Exception as exc:
                self.log(f"scan_end failed: {exc}")
        return None

    # ------------------------------------------------------------------ steps
    def _handle(self):
        state = self.supervisor.supervisor_state()
        if state.get("state") != "idle":
            raise Stop(SAY["busy"], f"supervisor is {state.get('state')}")
        # 1. Nothing moves yet: the arm waits at HOME_J while the object is put down.
        self.say("place_up")
        # 2-3. "자비스, 물건 올렸어" -> observe; ask again until one object is there.
        up = self.wait_and_observe("물건 올렸어", "")
        res = self.ask_product(up.get("shape") or None)
        product_id = self.register(res, measured(up))
        self.scan("up", product_id, up["observation"], "scan_up")
        # 4-5. Flip, then the same steps.
        self.say("place_down")
        down = self.wait_and_observe("물건 뒤집어서 올렸어", SAY["kept"])
        result = self.scan("down", product_id, down["observation"], "scan_down")
        # 6. The scan node merges on its own.
        self.say("finished")
        summary = dict(product_id=product_id, up=up, down=down, result=result)
        if not result.get("processing"):
            self.say("no_merge_off" if result.get("session") else "no_merge_virtual")
            return summary
        run = Path(result["session"]).parent
        summary["merge"] = self.supervisor.wait_processing(run)
        self.log(f"processing {run}: {summary['merge']}")
        self.say("merged" if summary["merge"] in ("ok", "review") else "merge_failed")
        return summary

    def wait_and_observe(self, example, kept):
        """Waits for "자비스, <example>", then lets the robot look; repeats
        "제대로 올려주세요" until exactly one object fits. Returns the observe result."""
        for _ in range(WAIT_TRIES):
            text = self.voice.listen(60.0)
            if not text:
                continue
            self.log(f"heard: {text!r}")
            try:
                if not self.heard_command(text, naming.PLACED, example):
                    continue
            except Stop:
                raise Stop(SAY["cancelled"] + kept)
            result = self.robot_job("observe")
            if result.get("success") and result.get("observation"):
                self.log(f"observed {result['observation']}: {result.get('message', '')}")
                return result
            problem = result.get("zone_problem", "")
            if result.get("at_home") and problem in PLACEMENT:
                self.log(f"zone: {result.get('message', '')}")
                reason = (result.get("speech") or "").split(".")[0].strip()
                self.say("again", problem=reason or "물건이 잘 보이지 않아요")
                continue
            raise Stop((result.get("speech") or SAY["robot_problem"]) + kept,
                       f"observe failed: {result.get('message', '')}")
        raise Stop(SAY["silent"] + kept)

    def robot_job(self, side, product_id="", observation="", feedback=lambda fb: None,
                  approved_plan=""):
        stop = self.stop_listener()
        result = self.supervisor.run_job(side, product_id, observation, feedback, stop,
                                         approved_plan)
        self.log(f"{side}: {result.get('message', '')}")
        if result.get("cancelled"):
            raise Stop(SAY["stopped"] if result.get("at_home") else SAY["robot_problem"])
        if not result.get("at_home"):
            raise Stop(SAY["robot_problem"], f"{side} stopped away from HOME_J")
        if str(result.get("message", "")).startswith("Refused"):
            raise Stop(SAY["refused"], f"{side}: {result['message']}")
        return result

    def stop_listener(self):
        """stop() for a robot job: listens for "멈춰" when the voice can listen briefly."""
        if not getattr(self.voice, "listens_in_background", False):
            return lambda: False

        def stop():
            text = self.voice.listen(1.0)
            if text and naming.STOP.search(text):
                self.log(f"stop heard: {text!r}")
                return True
            return False

        return stop

    def scan(self, side, product_id, observation, announce):
        said = set()

        def feedback(fb):
            state = fb.get("state")
            if state == "planning" and "planning" not in said:
                said.add("planning")
                self.say("planning")
            elif state in ("to_start", "scanning") and announce not in said:
                said.add(announce)
                self.say(announce)

        result = self.robot_job(side, product_id, observation, feedback)
        if result.get("needs_approval"):
            # Real mode, approval rule A: the person starts each new plan by voice.
            plan_id = result.get("plan_id", "")
            self.log(f"{side}: plan {plan_id} waits for approval ({result.get('planned')} views)")
            self.confirm_start(SAY["kept"] if side == "down" else "")
            result = self.robot_job(side, product_id, observation, feedback, plan_id)
        if not result.get("success"):
            self.log(f"{side}: views missed {result.get('missed')}")
            # A few missed views still make a scan; nothing captured does not.
            if not result.get("captured"):
                raise Stop(SAY["robot_problem"] + (SAY["kept"] if side == "down" else ""),
                           f"{side} failed: {result.get('message', '')}")
        return result

    def confirm_start(self, kept):
        """"네" to the approval question, else Stop (nothing has moved)."""
        question = SAY["approve"]
        for _ in range(2):
            kind = naming.answer_kind(self.ask(question) or "")
            if kind == "yes":
                return
            if kind == "no":
                raise Stop(SAY["cancelled"] + kept)
            question = SAY["yes_no"]
        raise Stop(SAY["no_answer"] + kept)

    # ------------------------------------------------------------------ naming
    def ask(self, question, timeout_s=15.0):
        self.voice.say(question)
        text = self.voice.listen(timeout_s)
        self.log(f"heard: {text!r}")
        if text and "취소" in text:
            raise Stop(SAY["cancelled"])
        return text

    def ask_product(self, shape):
        catalog = read_catalog(self.catalog_path)
        question = SAY["name"]
        for _ in range(NAME_TRIES):
            spoken = self.ask(question)
            question = SAY["name_again"]
            if not spoken:
                continue
            res = naming.resolve(spoken, catalog, self.llm, shape)
            self.log(f"product: {res}")
            check = SAY["confirm" if res.existing else "confirm_new"].format(name=res.name)
            for _ in range(2):
                kind = naming.answer_kind(self.ask(check))
                if kind == "yes":
                    return res
                if kind == "no":
                    break
                check = SAY["yes_no"]
            else:
                raise Stop(SAY["no_answer"])
        raise Stop(SAY["no_name"])

    def register(self, res, seen):
        """The catalog id to scan. A new product is added with camera estimates
        (`estimated = true`) before the scan, so that the scan node can capture and
        merge it; a known product remembers a new spoken name. Nothing is written
        while the scan node runs a virtual robot."""
        if self.supervisor.mode() == "virtual":
            self.log(f"virtual scan node: {res.id} is not written to the catalog")
            return res.id
        try:
            if res.existing:
                if res.new_alias and add_alias(self.catalog_path, res.id, res.new_alias):
                    self.log(f"alias {res.new_alias!r} added to {res.id}")
                return res.id
            catalog = read_catalog(self.catalog_path)
            product = estimated_product(res, seen)
            if product.id in catalog:  # someone registered it meanwhile
                from dataclasses import replace

                product = replace(product, id=naming.free_id(product.id, catalog))
            add_product(self.catalog_path, product)
        except ValueError as exc:
            raise Stop(SAY["catalog_failed"], f"catalog: {exc}") from exc
        self.log(f"registered {product.id}: {product.dimensions_mm} (estimated)")
        return product.id


# ---------------------------------------------------------------------- ROS
class RosSupervisor:
    """ROS 2 side of SupervisorClient: the command service and two topics."""

    def __init__(self, log=print):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rokey_interfaces.srv import RobotCommand
        from std_msgs.msg import String

        rclpy.init()
        self.rclpy, self.RobotCommand = rclpy, RobotCommand
        self.node = rclpy.create_node("product_scan_voice")
        self.client = self.node.create_client(RobotCommand, "/supervisor/command")
        self.link = SupervisorClient(self.call, log=log)
        self.node.create_subscription(
            String, "/robot_state", lambda m: self.link.on_state(json.loads(m.data)), 50
        )
        self.node.create_subscription(
            String, "/product_scan/status", lambda m: self.link.on_status(json.loads(m.data)), 10
        )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def call(self, command, payload, timeout_s=10.0):
        if not self.client.wait_for_service(timeout_sec=5.0):
            raise SupervisorError("/supervisor/command is not available")
        request = self.RobotCommand.Request(
            command=command, order_id=0, payload=json.dumps(payload, ensure_ascii=False)
        )
        done = threading.Event()
        future = self.client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout_s) or future.result() is None:
            raise SupervisorError(f"No answer to {command}")
        reply = future.result()
        return reply.accepted, reply.message

    def close(self):
        self.rclpy.try_shutdown()  # wakes the spinning executor
        self.executor.shutdown(timeout_sec=2.0)
        self.thread.join(timeout=3.0)
        self.node.destroy_node()


def fixed_lines():
    """Agreed lines without blanks to fill (the others are made when said)."""
    return [text for text in SAY.values() if "{" not in text]


def no_language_model(system, user):
    raise ValueError("Not in the catalog, and no OpenAI key to understand a new name")


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--catalog", default="config/products.toml",
                   help="The scan node's catalog (same file as its settings)")
    p.add_argument("--env-file", help=".env file with OPENAI_API_KEY")
    p.add_argument("--text", action="store_true", help="Type instead of speaking (testing)")
    p.add_argument("--once", action="store_true", help="Stop after one conversation")
    p.add_argument("--speech-cache", default="data/voice/speech_cache")
    p.add_argument("--mic-threshold", type=float, default=500.0,
                   help="Speech loudness (int16 RMS); lower for a quiet microphone")
    p.add_argument("--wake-extra", nargs="*", default=[],
                   help="More spellings of 자비스 that Whisper writes and the rules miss")
    return p


def main(argv=None):
    from .voice_io import OpenAIVoice, TextVoice, load_api_key

    args = parser().parse_args(argv)
    ros = None
    try:
        try:
            key = load_api_key(args.env_file)
        except ValueError:
            if not args.text:
                raise
            key = None
            print("No OpenAI key: only names already in the catalog are understood")
        voice = TextVoice() if args.text else OpenAIVoice(
            key, Path(args.speech_cache), threshold=args.mic_threshold)
        if hasattr(voice, "prepare"):  # make every fixed line now, not at the first answer
            voice.prepare(fixed_lines())
        ros = RosSupervisor()
        talk = VoiceCommand(voice, naming.OpenAIChat(key) if key else no_language_model,
                            ros.link, args.catalog, wake_extra=args.wake_extra)
        talk.serve(once=args.once)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, SupervisorError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if ros is not None:
            ros.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
