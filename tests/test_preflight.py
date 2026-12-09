import json
from pathlib import Path
import subprocess
import sys

import cv2
import pytest

from vision import factory_frame


@pytest.mark.parametrize("valid", [True, False])
def test_preflight_video_launcher(tmp_path, valid):
    profile = tmp_path / "station.json" if valid else tmp_path / "missing" / "station.json"
    video = tmp_path / "test.avi"
    if valid:
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (800, 450))
        assert writer.isOpened()
        try:
            writer.write(factory_frame(0))
        finally:
            writer.release()
    launcher = Path(__file__).resolve().parents[1] / "workbench.py"
    result = subprocess.run(
        [sys.executable, str(launcher), "--preflight", "--device", "cpu",
         "--video", str(video), "--profile", str(profile)],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == (0 if valid else 1)
    checks = json.loads(result.stdout)
    assert checks["provider"]["ok"]
    assert checks["profile_format"]["ok"]
    assert checks["profile_storage"]["ok"] is valid
    assert checks["source"]["ok"] is valid
    assert not profile.exists()
    assert list(tmp_path.iterdir()) == ([video] if valid else [])
