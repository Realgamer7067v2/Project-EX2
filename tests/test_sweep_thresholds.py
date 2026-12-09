import json
from pathlib import Path
import subprocess
import sys

import pytest

from compare import demo_setup
from profiles import Profile
from sweep_thresholds import sweep
from test_wrong_part_holdout import make_holdout


def test_cli_threshold_comparison_and_separate_validation(tmp_path):
    groups, roi, line = demo_setup()
    profile_path = tmp_path / "profile.json"
    Profile(profile_path).save({group.name: group for group in groups}, roi, line)
    original = profile_path.read_bytes()
    cli = Path(__file__).resolve().parents[1] / "sweep_thresholds.py"
    for scene, thresholds, expected in (
        ("reflection", ("0.80", "0.76"), 2),
        ("opposite_holes", ("0.80",), 2),
        ("negative_only", ("0.76", "0.80"), 0),
    ):
        video, labels = tmp_path / f"{scene}.avi", tmp_path / f"{scene}.json"
        truth = make_holdout(video, scene)
        labels.write_text(json.dumps({"frames": {
            index: [{"id": obj.ident, "class": obj.label,
                     "box": [obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2]} for obj in objects]
            for index, objects in truth.items()
        }}))
        command = [sys.executable, str(cli), "--profile", str(profile_path), "--video", str(video),
                   "--labels", str(labels), "--class", "Mounting plate", "--frames", "150"]
        for threshold in thresholds:
            command += ["--threshold", threshold]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        rows = json.loads(result.stdout)["candidates"]
        assert [row["threshold"] for row in rows] == sorted(map(float, thresholds))
        for row in rows:
            assert row["correct_crossings"] == row["expected_crossings"] == expected
            assert row["missed_crossings"] == row["duplicate_crossings"] == 0
            expected_false = int(row["threshold"] == 0.76 or scene == "opposite_holes")
            assert row["false_crossings"] == expected_false, (scene, row)
            assert row["crossing_recall"] == (1.0 if expected else None)
        assert profile_path.read_bytes() == original

    # One explicitly labeled negative frame cannot stand in for an entire clip.
    labels.write_text('{"frames":{"0":[]}}')
    incomplete = subprocess.run(command, capture_output=True, text=True)
    assert incomplete.returncode == 2
    assert "Label every decoded frame" in incomplete.stderr
    assert profile_path.read_bytes() == original


def test_sweep_rejects_missing_labels_and_excess_work(tmp_path):
    groups, roi, line = demo_setup()
    profile = Profile(tmp_path / "profile.json")
    profile.save({group.name: group for group in groups}, roi, line)
    with pytest.raises(ValueError, match="1,800"):
        sweep(profile, None, {}, groups[0].name, [0.76, 0.80], 901, 2)
    with pytest.raises(ValueError, match="Provide labeled frames"):
        sweep(profile, None, {}, groups[0].name, [0.76], 120, 2)
