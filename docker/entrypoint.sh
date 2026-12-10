#!/bin/sh
set -eu

exec /opt/workbench/bin/python /app/workbench.py \
    --host 0.0.0.0 --device "${WORKBENCH_DEVICE:-cpu}" "$@"
