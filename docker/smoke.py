"""Build and smoke-test an isolated CPU Compose station."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
PROBE = """
from urllib.request import urlopen
import cv2
import numpy as np

for path in ("/health/live", "/health/ready", "/api/frame"):
    with urlopen("http://127.0.0.1:8765" + path, timeout=2) as response:
        if path == "/api/frame":
            payload = response.read()
            if (response.headers.get_content_type() != "image/jpeg"
                    or not payload.startswith(b"\\xff\\xd8")
                    or cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) is None):
                raise RuntimeError("Preview is not a decodable JPEG.")
"""


def wait_ready(compose):
    deadline = time.monotonic() + 60
    while True:
        result = compose("exec", "-T", "workbench", "/opt/workbench/bin/python", "-c", PROBE,
                         check=False, capture_output=True, text=True, timeout=12)
        if result.returncode == 0:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Station failed health, readiness or preview checks:\n{result.stderr}")
        time.sleep(1)


def smoke():
    project = f"vision-smoke-{uuid4().hex}"
    env = dict(os.environ, WORKBENCH_CPU_TARGET="cpu", WORKBENCH_PORT="0")
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True, timeout=15)
    with tempfile.TemporaryDirectory() as directory:
        overlay = Path(directory) / "smoke.yaml"
        overlay.write_text(f"services:\n  workbench:\n    image: {project}:cpu\n", encoding="utf-8")
        command = ["docker", "compose", "-p", project, "-f", str(ROOT / "compose.yaml"),
                   "-f", str(overlay)]

        def compose(*args, check=True, timeout=90, **kwargs):
            return subprocess.run([*command, *args], cwd=ROOT, env=env, check=check,
                                  timeout=timeout, **kwargs)

        compose("config", "--quiet")
        try:
            compose("up", "-d", "--build", timeout=900)
            wait_ready(compose)
            compose("exec", "-T", "workbench", "sh", "-c",
                    'printf "%s" "$1" > /data/.smoke', "sh", project)
            # Replace the container to rule out persistence in its writable layer.
            compose("up", "-d", "--no-build", "--force-recreate")
            wait_ready(compose)
            compose("exec", "-T", "workbench", "sh", "-c",
                    'test "$(cat /data/.smoke)" = "$1"', "sh", project)
        finally:
            compose("down", "--volumes", "--rmi", "all")
    print("CPU Compose smoke passed: health, JPEG preview and volume persistence.")


if __name__ == "__main__":
    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        smoke()
    except (OSError, subprocess.SubprocessError, RuntimeError, KeyboardInterrupt) as error:
        sys.exit(f"CPU Compose smoke failed: {error}")
