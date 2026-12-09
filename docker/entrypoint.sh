#!/bin/sh
set -eu

if [ -x /opt/visual/bin/python ]; then
    set -- --visual-python /opt/visual/bin/python "$@"
fi

exec /opt/workbench/bin/python /app/workbench.py \
    --host 0.0.0.0 --device "${WORKBENCH_DEVICE:-cpu}" \
    --profile /data/workbench-profile.json "$@"
