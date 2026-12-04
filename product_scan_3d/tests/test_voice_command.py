"""Voice front-end: the six steps, spoken lines and supervisor commands, without ROS."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from product_scan import naming, voice_command
from product_scan.catalog import Product, add_alias, add_product, from_snapshot, read_catalog
from product_scan.voice_command import (
    SAY,
    Stop,
    SupervisorClient,
    SupervisorError,
    VoiceCommand,
    estimated_product,
)
from product_scan.voice_io import TextVoice, has_speech, wav_bytes

ROOT = Path(__file__).parents[1]


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "products.toml"
    shutil.copy(ROOT / "config/products.toml", path)
    return path


def no_llm(system, user):
    pytest.fail("asked the language model")


def new_can_llm(system, user):
    return {"match": None, "id": "sprite_can", "name": "스프라이트 캔", "family": "can"}


class Voice:
    """Scripted answers; records what is said."""

    def __init__(self, answers, background=False, stops=()):
        self.answers, self.said = list(answers), []
        self.listens_in_background = background
        self.stops = list(stops)  # heard in the 1 s windows during a robot job

    def say(self, text):
        self.said.append(text)

    def listen(self, timeout_s=None):
        if timeout_s == 1.0:
            return self.stops.pop(0) if self.stops else ""
        if not self.answers:
            return ""
        answer = self.answers.pop(0)
        return answer() if callable(answer) else answer


def found(x=0.42, y=0.03, ident="obs-20261204-120000-abcd"):
    return dict(success=True, at_home=True, observation=ident, zone_problem="", speech="",
                centre_x_m=x, centre_y_m=y, height_m=0.124, diameter_m=0.068,
                width_m=0.067, depth_m=0.066, yaw_deg=0.0, shape="round",
                message="Found ...")


def problem(code, speech):
    return dict(success=False, at_home=True, observation="", zone_problem=code, speech=speech,
                message=speech)


def scanned(side, session="", processing=False, planning=True, **values):
    result = dict(success=True, at_home=True, session=session, captured=36 if session else 0,
                  planned=36, missed=[], processing=processing, message="36/36 views",
                  plan_id="abcd1234", plan_reused=not planning)
    result.update(values)
    return result


class Robot:
    """Supervisor + scan node: answers commands and publishes /robot_state like them."""

    def __init__(self, jobs, mode="real", state="idle", processing="ok"):
        self.jobs, self.mode, self.state, self.processing = list(jobs), mode, state, processing
        self.commands, self.client = [], None

    def call(self, command, payload):
        self.commands.append((command, dict(payload)))
        client = self.client
        client.on_status(dict(state="idle", mode=self.mode, processing=None))
        if command == "status":
            return True, json.dumps(dict(state=self.state, message="", job=None))
        if command in ("cancel", "scan_end"):
            return True, command
        if command != "scan":
            return False, f"unknown command {command!r}"
        if self.state != "idle":
            return False, f"busy: robot {self.state}"
        side = payload["side"]
        reply = self.jobs.pop(0)
        if isinstance(reply, str):  # refused by the supervisor
            return False, reply
        job = dict(kind="scan", order_id=0, product_ids=[payload["product_id"]], side=side)
        client.on_state(dict(state="busy", job=job, event="started"))
        if side == "observe":
            states = ["to_observe", "observing", "to_home"]
        elif reply.get("needs_approval"):  # real mode: plans only, nothing moves
            states = ["planning"]
        else:
            states = (["planning"] if not reply.get("plan_reused") else []) + [
                "to_start", "scanning", "scanning", "to_home"]
        for s in states:
            client.on_state(dict(state="busy", job=job, event="feedback",
                                 feedback=dict(state=s, done=0, total=36)))
        client.on_state(dict(state="busy", job=job, event="result", result=reply))
        client.on_state(dict(state="idle", job=None, event=None))
        if reply.get("processing"):
            run = str(Path(reply["session"]).parent)
            client.on_status(dict(state="idle", mode=self.mode,
                                  processing=dict(run=run, status=self.processing)))
        return True, "scan"

    def sent(self):
        return [(c, p.get("side"), p.get("product_id"), p.get("observation"))
                for c, p in self.commands if c not in ("status",)]


def talk(answers, jobs, catalog, llm=no_llm, background=False, stops=(), **robot):
    voice, fake = Voice(answers, background, stops), Robot(jobs, **robot)
    client = SupervisorClient(fake.call, log=lambda text: None)
    fake.client = client
    return VoiceCommand(voice, llm, client, catalog, log=lambda text: None), voice, fake


UP_OBS, DOWN_OBS = "obs-20261204-120000-abcd", "obs-20261204-121500-beef"
SESSION = "/data/scans/sprite_can/run-20261204-120100/down"


def test_six_steps_for_a_new_product(catalog):
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "스프라이트 캔", "네", "자비스, 물건 뒤집어서 올렸어"],
        [found(), scanned("up", "/x/up"), found(ident=DOWN_OBS),
         scanned("down", SESSION, processing=True, planning=False)],
        catalog, new_can_llm)
    summary = command._handle()
    assert voice.said == [
        "물품을 정자세로 놓아주세요.",
        "제품 명칭이 뭔가요?",
        "새 상품 스프라이트 캔(으)로 등록할게요. 맞나요?",
        "경로 계산 중입니다.",
        "정자세 스캔 진행하겠습니다.",
        "뒤집은 자세로 놓아주세요.",
        "뒤집은 형상 스캔 진행하겠습니다.",
        "스캔 완료되었습니다.",
        "point cloud와 mesh가 형성 되었습니다.",
    ]
    assert robot.sent() == [
        ("scan", "observe", "", ""),
        ("scan", "up", "sprite_can", UP_OBS),
        ("scan", "observe", "", ""),
        ("scan", "down", "sprite_can", DOWN_OBS),
    ]
    assert summary["merge"] == "ok"
    product = read_catalog(catalog)["sprite_can"]
    assert product.estimated and product.family == "can"
    assert product.dimensions_mm == {"diameter": 66.5, "height": 124.0}
    assert product.aliases == ()  # the tidy name was said


def test_the_whole_conversation_ends_the_scan_hold(catalog):
    command, voice, robot = talk(
        ["자비스, 물건 스캔해줘", "자비스, 물건 올렸어", "스프라이트 캔", "네",
         "자비스, 물건 뒤집어서 올렸어"],
        [found(), scanned("up", "/x/up"), found(ident=DOWN_OBS),
         scanned("down", SESSION, processing=True, planning=False)],
        catalog, new_can_llm)
    command.serve(once=True)
    assert voice.said[0] == SAY["ready"] and voice.said[-1] == SAY["merged"]
    assert robot.commands[-1][0] == "scan_end"


def test_known_product_remembers_the_spoken_name(catalog):
    def llm(system, user):
        return {"match": "coke_bc", "id": "coke_bc", "name": "코카콜라 큰 캔", "family": "can"}

    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "코카콜라 뚱캔", "네", "자비스, 물건 뒤집어서 올렸어"],
        [found(), scanned("up", "/x/up"), found(ident=DOWN_OBS), scanned("down", SESSION, processing=True)],
        catalog, llm)
    command._handle()
    assert "코카콜라 큰 캔, 맞나요?" in voice.said
    assert ("scan", "up", "coke_bc", UP_OBS) in robot.sent()
    assert read_catalog(catalog)["coke_bc"].aliases == ("코카콜라 뚱캔",)


def test_zone_problem_asks_to_place_again(catalog):
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "자비스, 물건 올렸어", "코카콜라 큰 캔", "네", "자비스, 취소"],
        [problem("several", "스캔 영역에 물건이 여러 개 있어요. 하나만 놓아 주세요."),
         found(), scanned("up", "/x/up")],
        catalog)
    assert command.handle() is None
    assert "스캔 영역에 물건이 여러 개 있어요. 제대로 올려주세요." in voice.said
    assert voice.said[-1] == "스캔을 취소했어요. 정자세 촬영 데이터는 저장돼 있어요."
    assert [s for _, s, _, _ in robot.sent() if s] == ["observe", "observe", "up"]
    assert robot.commands[-1][0] == "scan_end"


def test_placing_needs_the_wake_word(catalog):
    command, voice, robot = talk(["물건 올렸어", "자비스", "물건 올렸어", "코카콜라 큰 캔", "아니요",
                                  "자비스, 취소"],
                                 [found()], catalog)
    command.handle()
    assert robot.sent()[0] == ("scan", "observe", "", "")
    assert len([c for c in robot.sent() if c[0] == "scan"]) == 1
    assert "네, 말씀하세요." in voice.said


def test_virtual_scan_node_writes_no_catalog_and_merges_nothing(catalog):
    before = catalog.read_text()
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "스프라이트 캔", "네", "자비스, 물건 뒤집어서 올렸어"],
        [found(), scanned("up"), found(ident=DOWN_OBS), scanned("down", planning=False)],
        catalog, new_can_llm, mode="virtual")
    command._handle()
    assert catalog.read_text() == before
    assert voice.said[-2:] == ["스캔 완료되었습니다.", SAY["no_merge_virtual"]]


def test_failed_merge_is_said(catalog):
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "코카콜라 큰 캔", "네", "자비스, 물건 뒤집어서 올렸어"],
        [found(), scanned("up", "/x/up"), found(ident=DOWN_OBS), scanned("down", SESSION, processing=True)],
        catalog, processing="failed")
    command._handle()
    assert voice.said[-1] == "병합에 실패했어요. 촬영 데이터는 저장돼 있어요."


def test_busy_robot_starts_nothing(catalog):
    command, voice, robot = talk([], [], catalog, state="busy")
    assert command.handle() is None
    assert voice.said == [SAY["busy"]]
    assert [c for c, _ in robot.commands] == ["status", "scan_end"]


def test_refused_scan_is_said_and_ends(catalog):
    refused = scanned("up", success=False, message="Refused, nothing moved: Real mode: plans "
                      "around a measured object are not approved yet")
    command, voice, robot = talk(["자비스, 물건 올렸어", "코카콜라 큰 캔", "네"],
                                 [found(), refused], catalog)
    command.handle()
    assert voice.said[-1] == SAY["refused"]
    assert robot.commands[-1][0] == "scan_end"


def test_stop_word_cancels_the_robot_job(catalog):
    stopped = scanned("up", success=False, message="Cancelled; back at HOME_J", captured=0)
    # observe: started, 3 feedbacks, result = 5 quiet windows; then up: started, planning, "멈춰"
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "코카콜라 큰 캔", "네"],
        [found(), stopped], catalog, background=True, stops=[""] * 7 + ["멈춰!"])
    command.handle()
    sent = [(c, s) for c, s, _, _ in robot.sent()]
    assert sent == [("scan", "observe"), ("scan", "up"), ("cancel", None), ("scan_end", None)]
    assert voice.said[-1] == SAY["stopped"]


def test_stopped_away_from_home_is_a_robot_problem(catalog):
    lost = scanned("up", success=False, at_home=False, message="Robot state changed to 5")
    command, voice, robot = talk(["자비스, 물건 올렸어", "코카콜라 큰 캔", "네"],
                                 [found(), lost], catalog)
    command.handle()
    assert voice.said[-1] == SAY["robot_problem"]


def test_no_placing_word_stops_after_ten_minutes(catalog):
    command, voice, robot = talk([], [], catalog)
    command.handle()
    assert voice.said == [SAY["place_up"], SAY["silent"]]
    assert [c for c, _ in robot.commands] == ["status", "scan_end"]


def test_no_means_ask_the_name_again(catalog):
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "칠성 사이다", "아니요", "코카콜라 큰 캔", "네", "자비스, 취소"],
        [found(), scanned("up", "/x/up")], catalog,
        llm=lambda s, u: {"match": None, "id": "chilsung", "name": "칠성 사이다", "family": "can"})
    command.handle()
    assert "제품 명칭을 다시 말씀해 주세요." in voice.said
    assert ("scan", "up", "coke_bc", UP_OBS) in robot.sent()


# ------------------------------------------------------------------ supervisor link
def test_a_job_without_result_is_lost():
    client = SupervisorClient(lambda c, p: (True, c), log=lambda t: None)

    def call(command, payload):
        if command == "scan":
            client.on_state(dict(state="busy", job=dict(kind="scan"), event="started"))
            client.on_state(dict(state="error", job=None, event=None))
        return True, command

    client.call = call
    with pytest.raises(SupervisorError, match="without a result"):
        client.run_job("observe")


def test_older_messages_are_not_taken_for_this_job():
    client = SupervisorClient(None, log=lambda t: None)
    client.on_state(dict(state="busy", job=dict(kind="scan"), event="result", result=dict(old=True)))

    def call(command, payload):
        client.on_state(dict(state="busy", job=dict(kind="scan"), event="result", result=dict(old=False)))
        client.on_state(dict(state="idle", job=None, event=None))
        return True, command

    client.call = call
    assert client.run_job("observe")["old"] is False


def test_supervisor_refusal_is_a_stop():
    client = SupervisorClient(lambda c, p: (False, "scan in progress: an object stands"), log=print)
    with pytest.raises(Stop) as error:
        client.run_job("up", "can", "obs-1")
    assert error.value.speech == SAY["busy"]


# ------------------------------------------------------------------ catalog and naming
@pytest.mark.parametrize("family", ["can", "cup", "box", "bag"])
def test_estimated_products_are_valid_for_every_family(catalog, family):
    res = naming.Resolution(f"new_{family}", "새 물건", family, False, "새 물건이요")
    seen = voice_command.measured(found())
    product = estimated_product(res, seen)
    add_product(catalog, product)
    stored = read_catalog(catalog)[f"new_{family}"]
    assert stored.estimated and stored.aliases == ("새 물건이요",)


def test_alias_is_added_once_and_keeps_other_entries(catalog):
    before = read_catalog(catalog)
    assert add_alias(catalog, "coke_bc", "코카콜라 뚱캔")
    assert not add_alias(catalog, "coke_bc", "코카콜라 뚱캔")
    after = read_catalog(catalog)
    assert after["coke_bc"].aliases == ("코카콜라 뚱캔",)
    assert {k: v for k, v in after.items() if k != "coke_bc"} == {
        k: v for k, v in before.items() if k != "coke_bc"}


def test_estimated_product_round_trip_and_snapshot_unchanged(catalog):
    p = Product("new_can", "새 캔", "can", {"diameter": 60.0, "height": 120.0}, {},
                aliases=("뉴캔",), estimated=True)
    add_product(catalog, p)
    stored = read_catalog(catalog)["new_can"]
    assert stored.aliases == ("뉴캔",) and stored.estimated
    assert from_snapshot(stored.snapshot()).snapshot() == stored.snapshot()
    assert "aliases" not in stored.snapshot() and "estimated" not in stored.snapshot()


def test_known_name_or_alias_needs_no_llm(catalog):
    add_alias(catalog, "coke_bc", "코카콜라 뚱캔")
    products = read_catalog(catalog)
    assert naming.resolve("코카콜라 큰 캔", products, no_llm).id == "coke_bc"
    res = naming.resolve("코카콜라  뚱캔!", products, no_llm)
    assert res.existing and res.id == "coke_bc" and res.new_alias == "코카콜라  뚱캔!"


def test_llm_answers_are_checked(catalog):
    products = read_catalog(catalog)
    bad = lambda s, u: {"match": "nope", "id": "코카!", "name": "", "family": "jar"}
    res = naming.resolve("이상한 물건", products, bad, "rect")
    assert not res.existing and res.id == "product" and res.family == "box"
    taken = lambda s, u: {"match": None, "id": "pepero", "name": "빼빼로 아몬드", "family": "box"}
    assert naming.resolve("빼빼로 아몬드", products, taken).id == "pepero_2"


@pytest.mark.parametrize("text, kind", [("네", "yes"), ("네 맞아요", "yes"), ("아니요", "no"),
                                        ("어... 글쎄", None), ("", None)])
def test_answers(text, kind):
    assert naming.answer_kind(text) == kind


def test_phrases_and_wake_word():
    from product_scan.wake_match import find_wake_word

    assert naming.TRIGGER.search("물건 스캔해줘")
    for text in ("물건 올렸어", "물건 뒤집어서 올렸어", "올려 놨어"):
        assert naming.PLACED.search(text)
    assert not naming.PLACED.search("물건 스캔해줘")
    assert naming.STOP.search("멈춰!")
    for text in ("자비스, 물건 스캔해줘", "자베스 물건 올렸어", "Jarvis, scan"):
        assert find_wake_word(text) is not None
    assert find_wake_word("물건 스캔해줘") is None


def test_silence_is_not_speech():
    assert not has_speech(np.zeros(16000, np.int16))
    tone = (3000 * np.sin(np.arange(16000) / 5)).astype(np.int16)
    assert has_speech(tone) and wav_bytes(tone)[:4] == b"RIFF"


def test_text_voice():
    out = []
    voice = TextVoice(read=lambda prompt: " 네 ", write=out.append)
    voice.say("안녕")
    assert voice.listen() == "네" and out == ["[robot] 안녕"]


def test_the_next_command_waits_until_the_supervisor_is_idle():
    client = SupervisorClient(None, log=lambda t: None)
    late = []

    def call(command, payload):
        if command == "scan":
            client.on_state(dict(state="busy", job=dict(kind="scan"), event="result", result={}))
            client.on_state(dict(state="busy", job=None, event=None))  # still finishing
            late.append(1)
            client.on_state(dict(state="idle", job=None, event=None))
        return True, command

    client.call = call
    client.run_job("observe")
    assert client.states.empty() and late


def test_real_mode_asks_before_each_new_plan(catalog):
    waiting = scanned("up", success=False, needs_approval=True, plan_id="abcd1234",
                      message="Plan abcd1234 ready (36 views): approve it to scan")
    command, voice, robot = talk(
        ["자비스, 물건 올렸어", "코카콜라 큰 캔", "네", "네", "자비스, 물건 뒤집어서 올렸어"],
        [found(), waiting, scanned("up", "/x/up", planning=False), found(ident=DOWN_OBS),
         scanned("down", SESSION, processing=True, planning=False)], catalog)
    command._handle()
    assert voice.said[:6] == [
        "물품을 정자세로 놓아주세요.", "제품 명칭이 뭔가요?", "코카콜라 큰 캔, 맞나요?",
        "경로 계산 중입니다.", "경로 계산이 끝났습니다. 스캔을 시작할까요?", "정자세 스캔 진행하겠습니다."]
    ups = [p for c, p in robot.commands if c == "scan" and p["side"] == "up"]
    assert [u.get("approved_plan") for u in ups] == [None, "abcd1234"]
    assert all(u["observation"] == UP_OBS for u in ups)


def test_no_to_the_plan_moves_nothing_and_ends(catalog):
    waiting = scanned("up", success=False, needs_approval=True, plan_id="abcd1234")
    command, voice, robot = talk(["자비스, 물건 올렸어", "코카콜라 큰 캔", "네", "아니요"],
                                 [found(), waiting], catalog)
    command.handle()
    assert voice.said[-1] == SAY["cancelled"]
    assert [p["side"] for c, p in robot.commands if c == "scan"] == ["observe", "up"]
    assert robot.commands[-1][0] == "scan_end"


# ------------------------------------------------------------------ the team's TTS
def tone_wav(path, rate=24000):
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((1000 * np.sin(np.arange(rate // 10) / 3)).astype(np.int16).tobytes())


def engine(name, made, fails_to_start=False, fails=False):
    class Engine:
        settings = "s"

        def __init__(self):
            if fails_to_start:
                raise ImportError(f"no {name}")

        def synth(self, text, path):
            if fails:
                raise RuntimeError("offline")
            made.append((name, text))
            tone_wav(path)

    Engine.name = name
    return Engine


def test_team_tts_uses_edge_first_and_caches(tmp_path):
    from product_scan.voice_io import TeamTTS

    made = []
    tts = TeamTTS(tmp_path, (engine("edge", made), engine("espeak", made)), log=lambda t: None)
    first = tts.path("물품을 정자세로 놓아주세요.")
    assert first.name.startswith("edge_") and tts.wav("물품을 정자세로 놓아주세요.")[:4] == b"RIFF"
    assert made == [("edge", "물품을 정자세로 놓아주세요.")]  # the second time from the cache


@pytest.mark.parametrize("edge", [dict(fails_to_start=True), dict(fails=True)])
def test_team_tts_falls_back_to_espeak(tmp_path, edge):
    from product_scan.voice_io import TeamTTS

    made = []
    tts = TeamTTS(tmp_path, (engine("edge", made, **edge), engine("espeak", made)), log=lambda t: None)
    assert tts.path("스캔 완료되었습니다.").name.startswith("espeak_")
    assert made == [("espeak", "스캔 완료되었습니다.")]
    assert not list(tmp_path.glob("edge_*"))  # no half-made file is kept


def test_no_engine_keeps_the_robot_talking_in_text(tmp_path, capsys):
    from product_scan.voice_io import OpenAIVoice, TeamTTS

    voice = OpenAIVoice.__new__(OpenAIVoice)
    voice.tts = TeamTTS(tmp_path, (engine("edge", [], fails=True),), log=lambda t: None)
    voice.say("스캔 완료되었습니다.")
    out = capsys.readouterr().out
    assert "[robot] 스캔 완료되었습니다." in out and "speech failed" in out


def test_fixed_lines_are_the_agreed_lines_without_blanks():
    lines = voice_command.fixed_lines()
    for line in ("물품을 정자세로 놓아주세요.", "경로 계산 중입니다.", "정자세 스캔 진행하겠습니다.",
                 "뒤집은 자세로 놓아주세요.", "뒤집은 형상 스캔 진행하겠습니다.", "스캔 완료되었습니다.",
                 "point cloud와 mesh가 형성 되었습니다.", "제품 명칭이 뭔가요?"):
        assert line in lines
    assert not any("{" in line for line in lines)


def test_espeak_makes_korean_speech(tmp_path):
    import ctypes.util
    import wave

    from product_scan.voice_io import EspeakTTS

    try:
        engine = EspeakTTS()
    except OSError:
        pytest.skip("libespeak-ng is not installed")
    path = tmp_path / "line.wav"
    engine.synth("물품을 정자세로 놓아주세요.", path)
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        assert w.getnframes() / w.getframerate() > 0.5
    assert EspeakTTS.readable("1번 장바구니") == "일 번, 장바구니"
