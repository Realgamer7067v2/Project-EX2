import json
from pathlib import Path
import subprocess
import sys

import cv2
import pytest

from workbench import demo_frame


@pytest.mark.parametrize("valid", [True, False])
def test_preflight_video_launcher(tmp_path, valid):
    video = tmp_path / "test.avi"
    if valid:
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (640, 360))
        assert writer.isOpened()
        try:
            writer.write(demo_frame(0))
        finally:
            writer.release()
    launcher = Path(__file__).resolve().parents[1] / "workbench.py"
    result = subprocess.run(
        [sys.executable, str(launcher), "--preflight", "--device", "cpu",
         "--video", str(video)],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == (0 if valid else 1)
    checks = json.loads(result.stdout)
    assert checks["provider"]["ok"]
    assert checks["source"]["ok"] is valid
    assert list(tmp_path.iterdir()) == ([video] if valid else [])
