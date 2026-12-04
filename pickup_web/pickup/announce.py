"""키오스크 안내 음성 — 문구 · mp3 만들기 · 키오스크에 보낼 이벤트

원칙: 판단은 웹(서버)이 하고, 키오스크는 "무엇을 재생하라"만 받아서 재생한다.

  문구    세진 음성 코드 config(pickplace_LLM/LLM_sam2/config.py)의 VOICE_MESSAGES · WARNING_MESSAGES · TTS_VOICE 를
          ast 로 읽음 (import 하지 않음 — dotenv 등 의존성). 파일이 없거나 깨지면 웹 config 의 같은 기본 문구.
          웹 전용 문구(칸 번호 없는 수령 안내)는 config.ANNOUNCE_WEB_MESSAGES.
  mp3     edge-tts (세진과 같은 목소리)로 키마다 하나, {basket} 문구는 칸(ANNOUNCE_BASKETS)마다 하나.
          RUNTIME/announce_cache/{키}[_{칸}]-{문구·목소리 해시}.mp3 — 문구가 바뀌면 이름이 바뀌어 새로 만듦.
          edge-tts 가 없거나 인터넷이 안 되면 경고만 (서버는 그대로, 키오스크가 브라우저 speechSynthesis 로 대신 말함)
  이벤트  announce(key, **params) → 키오스크 SSE (/api/announce/stream). 다른 코드(CCTV 등)는 이 함수만 부르면 됨:
              from pickup.announce import announce
              announce("warn_no_qr")

수동으로 만들기:  cd pickup_web && python3 -m pickup.announce build [--force]
목록 보기:        python3 -m pickup.announce list
"""
import ast
import asyncio
import hashlib
import itertools
import os
import threading
import time
from collections import deque
from pathlib import Path

from . import config

EVENTS_KEEP = 50          # 기억해 둘 최근 이벤트 수 (재연결 때 다시 보낼 후보)
SYNTH_TIMEOUT = 20        # mp3 하나 만들기 최대 시간(초)


# ------------------------------------------------------------ 문구 읽기
def read_source(path):
    """세진 config 에서 VOICE_MESSAGES · WARNING_MESSAGES · TTS_VOICE · TTS_RATE · TTS_PITCH 만 ast 로 읽음.
    → {이름: 값} (찾은 것만). 파일이 없거나 문법 오류면 예외"""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    want = {"VOICE_MESSAGES", "WARNING_MESSAGES", "TTS_VOICE", "TTS_RATE", "TTS_PITCH"}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id in want:
                try:
                    found[t.id] = ast.literal_eval(value)   # 상수(문자열 · dict · tuple)만, 코드는 실행 안 함
                except ValueError:
                    pass
    return found


def load_messages(path=None):
    """→ {"messages": {키: 문구}, "warnings": set, "voice": {...}, "source": "sejin"|"sejin+default"|"default",
          "problem": 못 읽은 이유 또는 None}
    키오스크가 쓰는 키(ANNOUNCE_KEYS)만, 세진 파일에 없거나 문자열이 아닌 키는 기본 문구로 채움"""
    path = Path(path or config.ANNOUNCE_SOURCE)
    defaults = config.ANNOUNCE_DEFAULT_MESSAGES
    messages, warnings = dict(defaults), set(config.ANNOUNCE_DEFAULT_WARNINGS)
    voice, problem, source = dict(config.ANNOUNCE_DEFAULT_VOICE), None, "default"
    try:
        found = read_source(path)
    except FileNotFoundError:
        problem = f"파일 없음: {path}"
    except (SyntaxError, UnicodeDecodeError, OSError) as e:
        problem = f"읽기 실패: {path} ({type(e).__name__}: {e})"
    else:
        vm = found.get("VOICE_MESSAGES")
        if not isinstance(vm, dict):
            problem = f"VOICE_MESSAGES 없음: {path}"
        else:
            used = [k for k in config.ANNOUNCE_KEYS if isinstance(vm.get(k), str) and vm[k].strip()]
            for k in used:
                messages[k] = vm[k].strip()
            source = "sejin" if len(used) == len(config.ANNOUNCE_KEYS) else "sejin+default"
            if source == "sejin+default":
                problem = "세진 문구에 없는 키는 기본 문구: " + ", ".join(k for k in config.ANNOUNCE_KEYS if k not in used)
            wm = found.get("WARNING_MESSAGES")
            if isinstance(wm, (list, tuple, set)) and all(isinstance(k, str) for k in wm):
                warnings = set(wm)
            for name, key in (("TTS_VOICE", "voice"), ("TTS_RATE", "rate"), ("TTS_PITCH", "pitch")):
                if isinstance(found.get(name), str) and found[name].strip():
                    voice[key] = found[name].strip()
    messages = {k: messages[k] for k in config.ANNOUNCE_KEYS if k in messages}
    messages.update(config.ANNOUNCE_WEB_MESSAGES)
    return {"messages": messages, "warnings": warnings & set(messages), "voice": voice,
            "source": source, "problem": problem}


def needs_basket(text):
    return "{basket}" in text


def audio_name(key, basket, text, voice):
    """캐시 파일 이름: 문구 · 목소리 · 속도 · 높이 중 하나라도 바뀌면 다른 이름"""
    digest = hashlib.sha1(f"{voice['voice']}|{voice['rate']}|{voice['pitch']}|{text}".encode()).hexdigest()[:12]
    return f"{key}{'' if basket is None else f'_{basket}'}-{digest}.mp3"


# ------------------------------------------------------------ edge-tts
def edge_synth(text, path, voice):
    """edge-tts 로 mp3 하나 (없으면 ImportError, 인터넷이 안 되면 다른 예외)"""
    import edge_tts

    async def run():
        com = edge_tts.Communicate(text, voice["voice"], rate=voice["rate"], pitch=voice["pitch"])
        await asyncio.wait_for(com.save(str(path)), SYNTH_TIMEOUT)
    asyncio.run(run())


# ------------------------------------------------------------ 안내 허브
class Announcer:
    def __init__(self, source=None, cache_dir=None, enabled=None, synth=None, baskets=None,
                 ttl=None, clock=time.time, log=print):
        self.source = source or config.ANNOUNCE_SOURCE
        self.cache_dir = Path(cache_dir or config.ANNOUNCE_CACHE)
        self.enabled = config.ANNOUNCE_ENABLED if enabled is None else enabled
        self.synth = synth or edge_synth
        self.baskets = tuple(baskets or config.ANNOUNCE_BASKETS)
        self.ttl = config.ANNOUNCE_EVENT_TTL if ttl is None else ttl
        self.clock, self.log = clock, log
        self.lock = threading.Lock()
        self.events = deque(maxlen=EVENTS_KEEP)
        self.ids = itertools.count(1)
        self.last_id = 0
        self._info = None
        self.building = False
        self.last_build = None

    # ---------------- 문구
    @property
    def info(self):
        if self._info is None:
            self._info = load_messages(self.source)
            if self._info["problem"]:
                self.log(f"[announce] ⚠️ {self._info['problem']}")
        return self._info

    def reload(self):
        self._info = None
        return self.info

    def text(self, key, basket=None):
        """재생할 문구 (키가 없거나 칸이 필요한데 없으면 None)"""
        t = self.info["messages"].get(key)
        if t is None:
            return None
        if needs_basket(t):
            if basket is None:
                return None
            return t.replace("{basket}", str(basket))
        return t

    def variants(self):
        """미리 만들 (키, 칸 또는 None, 문구) 목록"""
        out = []
        for key, t in self.info["messages"].items():
            for b in (self.baskets if needs_basket(t) else (None,)):
                out.append((key, b, self.text(key, b)))
        return out

    def audio_path(self, key, basket=None):
        """만들어 둔 mp3 경로 (없으면 None). 칸이 필요 없는 문구에 칸을 주면 칸은 무시"""
        if not self.enabled:
            return None
        t = self.info["messages"].get(key)
        if t is None:
            return None
        if not needs_basket(t):
            basket = None
        elif basket not in self.baskets:
            return None
        p = self.cache_dir / audio_name(key, basket, self.text(key, basket), self.info["voice"])
        return p if p.is_file() and p.stat().st_size > 0 else None

    def public_messages(self):
        """GET /api/announce/messages: 키오스크 자막 · 오프라인 대체(speechSynthesis)용"""
        info = self.info
        msgs = {}
        for key, t in info["messages"].items():
            nb = needs_basket(t)
            ready = [b for b in self.baskets if self.audio_path(key, b)] if nb else bool(self.audio_path(key))
            msgs[key] = {"text": t, "warning": key in info["warnings"], "basket": nb, "audio": ready}
        return {"enabled": self.enabled, "messages": msgs, "baskets": list(self.baskets),
                "voice": info["voice"], "source": info["source"], "building": self.building}

    # ---------------- mp3 만들기
    def build(self, force=False):
        """mp3 를 모두 만듦 (있으면 건너뜀). → {"made", "kept", "failed", "removed", "error"}
        edge-tts 가 없으면 error 만 남기고 끝 (서버는 그대로). 연달아 2번 실패하면 인터넷 문제로 보고 멈춤"""
        result = {"made": 0, "kept": 0, "failed": 0, "removed": 0, "error": None}
        if not self.enabled:
            result["error"] = "꺼짐 (PICKUP_ANNOUNCE=0)"
            return result
        info = self.reload()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        wanted, streak = set(), 0
        for key, basket, text in self.variants():
            name = audio_name(key, basket, text, info["voice"])
            wanted.add(name)
            path = self.cache_dir / name
            if path.is_file() and path.stat().st_size > 0 and not force:
                result["kept"] += 1
                continue
            tmp = path.with_suffix(".part")
            try:
                self.synth(text, tmp, info["voice"])
                if not tmp.is_file() or tmp.stat().st_size == 0:
                    raise RuntimeError("빈 파일")
                os.replace(tmp, path)
                result["made"] += 1
                streak = 0
            except ImportError:
                tmp.unlink(missing_ok=True)
                result["error"] = "edge-tts 없음 (pip install edge-tts) — 키오스크는 브라우저 음성으로 대신 말함"
                return result
            except Exception as e:
                tmp.unlink(missing_ok=True)
                result["failed"] += 1
                streak += 1
                self.log(f"[announce] ⚠️ {key}{'' if basket is None else f'(칸 {basket})'} 만들기 실패: "
                         f"{type(e).__name__}: {e}")
                if streak >= 2:
                    result["error"] = "연달아 실패 (인터넷 연결 확인) — 키오스크는 브라우저 음성으로 대신 말함"
                    return result
        for p in self.cache_dir.glob("*.mp3"):          # 문구가 바뀌어 안 쓰는 파일
            if p.name not in wanted:
                p.unlink(missing_ok=True)
                result["removed"] += 1
        return result

    def build_report(self, result):
        items = self.variants()
        total, ready = len(items), sum(1 for k, b, _ in items if self.audio_path(k, b))
        msg = (f"[announce] 안내 음성 {ready}/{total} 준비 (새로 {result['made']}, 있던 것 {result['kept']}"
               f"{', 지운 것 ' + str(result['removed']) if result['removed'] else ''}) "
               f"· 문구 {self.info['source']} · {self.info['voice']['voice']} · {self.cache_dir}")
        if result["error"]:
            msg += f"\n[announce] ⚠️ {result['error']}"
        return msg

    def start_build(self):
        """서버 시작 때: 백그라운드로 미리 만들기 (서버 시작을 막지 않음)"""
        if not self.enabled:
            self.log("[announce] 키오스크 안내 음성 꺼짐 (PICKUP_ANNOUNCE=0)")
            return None

        def run():
            self.building = True
            try:
                self.last_build = self.build()
                self.log(self.build_report(self.last_build))
            except Exception as e:                       # 무엇이 잘못돼도 서버는 그대로
                self.log(f"[announce] ⚠️ 음성 만들기 오류: {type(e).__name__}: {e}")
            finally:
                self.building = False
        th = threading.Thread(target=run, name="announce-build", daemon=True)
        th.start()
        return th

    # ---------------- 이벤트 (키오스크 SSE)
    def announce(self, key, **params):
        """키오스크에 '이 안내를 재생하라'를 보냄. → 이벤트 dict, 꺼짐 · 모르는 키 · 칸이 필요한데 없으면 None
        params: basket=칸 번호 (문구에 {basket} 이 있을 때). 어느 스레드에서 불러도 됨"""
        if not self.enabled:
            return None
        info = self.info
        if key not in info["messages"]:
            self.log(f"[announce] ⚠️ 모르는 안내 키: {key}")
            return None
        basket = params.get("basket")
        if needs_basket(info["messages"][key]):
            try:
                basket = int(basket)
            except (TypeError, ValueError):
                self.log(f"[announce] ⚠️ {key} 는 칸 번호(basket)가 필요해요")
                return None
            params = {**params, "basket": basket}
        with self.lock:
            eid = next(self.ids)
            ev = {"id": eid, "key": key, "params": params, "at": self.clock(),
                  "warning": key in info["warnings"], "text": self.text(key, basket)}
            self.events.append(ev)
            self.last_id = eid
        return ev

    def pending(self, after_id):
        """after_id 다음 이벤트들 중 ttl 안의 것 (재연결 때 오래된 안내는 다시 보내지 않음)"""
        now = self.clock()
        with self.lock:
            return [e for e in self.events if e["id"] > after_id and now - e["at"] <= self.ttl]


HUB = Announcer()


def announce(key, **params):
    """다른 모듈용: from pickup.announce import announce; announce("warn_no_qr")"""
    return HUB.announce(key, **params)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python3 -m pickup.announce", description="키오스크 안내 음성 mp3 만들기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="mp3 만들기 (있는 것은 건너뜀)")
    b.add_argument("--force", action="store_true", help="있어도 다시 만들기")
    sub.add_parser("list", help="문구와 파일 상태 보기")
    args = ap.parse_args(argv)
    hub = Announcer(enabled=True)
    if args.cmd == "build":
        print(hub.build_report(hub.build(force=args.force)))
    else:
        info = hub.info
        print(f"문구: {info['source']} ({hub.source}) · 목소리 {info['voice']} · 폴더 {hub.cache_dir}")
        for key, basket, text in hub.variants():
            mark = "✅" if hub.audio_path(key, basket) else "  "
            warn = "⚠️경고" if key in info["warnings"] else ""
            print(f"{mark} {key}{'' if basket is None else f'_{basket}'} {warn} {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
