#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "========================================"
echo "  SAM3 Auto-Label 一键启动"
echo "========================================"
python3 launch_webui.py "$@"
