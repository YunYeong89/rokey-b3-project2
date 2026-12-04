#!/usr/bin/env bash
# 반출 감시 상시 실행 (systemd 사용자 서비스 basket-guard): 로그인하면 자동으로 켜지고, 꺼지거나 오류가 나면 3초 뒤 다시 켬
#   ./install_service.sh           설치 + 지금 켜기
#   ./install_service.sh remove    끄고 삭제
# 상태: systemctl --user status basket-guard     로그: journalctl --user -u basket-guard -f
# 끄기/켜기: 웹 관리자 🛒 반출 감시 탭의 ■ 감시 끄기 / ▶ 감시 시작 (또는 systemctl --user stop|start basket-guard)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
UNIT=basket-guard.service
DEST="$HOME/.config/systemd/user/$UNIT"

if [ "${1:-}" = "remove" ]; then
    systemctl --user disable --now "$UNIT" 2>/dev/null || true
    rm -f "$DEST"
    systemctl --user daemon-reload
    echo "basket-guard 서비스를 삭제했습니다"
    exit 0
fi

PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
    echo ".venv 가 없습니다. 먼저: python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt"
    exit 1
fi

mkdir -p "$(dirname "$DEST")"
cat > "$DEST" <<UNIT_EOF
[Unit]
Description=장바구니 반출 감시 (basket_guard · C270)
After=pipewire.service pipewire-pulse.service
StartLimitIntervalSec=0

[Service]
WorkingDirectory=$HERE
ExecStart=$PY main.py --headless
Environment=PYTHONUNBUFFERED=1
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
UNIT_EOF

systemctl --user daemon-reload
systemctl --user enable --now "$UNIT"
echo "설치 완료 — 로그인하면 자동으로 켜집니다"
echo "  상태: systemctl --user status basket-guard"
echo "  로그: journalctl --user -u basket-guard -f"
