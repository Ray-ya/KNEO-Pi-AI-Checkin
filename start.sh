#!/bin/bash
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
systemctl stop nnm-usb-companion.service 2>/dev/null || true
systemctl start nnm-usb-loopback.service 2>/dev/null || true
sleep 1
pkill -f "${APP_DIR}/main.py" 2>/dev/null || true
export DISPLAY=:0
cd "${APP_DIR}"
exec python3 -u "${APP_DIR}/main.py"
