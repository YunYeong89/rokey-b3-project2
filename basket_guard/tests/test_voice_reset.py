"""음성 경보 해제 — 받아 적은 말에서 해제 명령 찾기 (마이크 · API 불필요)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice_reset import is_reset_command  # noqa: E402


def test_reset_phrases():
    for t in ("경보 해제해줘", "경보해제 해 줘", "알람 꺼", "경보 좀 멈춰", "사이렌 그만", "경보 중지해"):
        assert is_reset_command(t), t


def test_not_reset():
    for t in ("", "장바구니 들고 가세요", "해제해줘", "경보가 울렸어", "QR 인증이 확인되었습니다"):
        assert not is_reset_command(t), t
