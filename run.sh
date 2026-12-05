#!/bin/sh
# Build (if needed) and start the Qwen4-35B-A3B server on http://127.0.0.1:8080
cd "$(dirname "$0")" || exit 1
make qwen4-server >/dev/null || exit 1
exec ./qwen4-server "$@"
