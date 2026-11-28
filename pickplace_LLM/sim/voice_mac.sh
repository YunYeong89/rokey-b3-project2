#!/bin/bash
# 맥북에서 음성 주문 시험 (키보드로 문장 입력) — 웹을 거쳐 robot_server(가상)로. 먼저 sim/run_mac.sh 를 띄워 두기
#   pickplace_LLM/sim/voice_mac.sh               # 예: "콜라 두 개랑 참치 하나 넣어줘" / "콜라 하나 빼줘" / n(새 봉투) / q
#   pickplace_LLM/sim/voice_mac.sh --rule        # OpenAI 없이 규칙으로 해석
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM="$(cd "$HERE/.." && pwd)"
cd "$LLM/LLM_sam3"
exec "$LLM/.sim_venv/bin/python" -u main.py --web "http://localhost:${PORT:-8000}" --text "$@"
