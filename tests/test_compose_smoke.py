from pathlib import Path
import runpy
import subprocess

import pytest


@pytest.mark.parametrize("fail_start", [False, True])
def test_smoke_runs_only_in_its_project(monkeypatch, fail_start):
    script = Path(__file__).resolve().parents[1] / "docker" / "smoke.py"
    smoke = runpy.run_path(str(script))["smoke"]
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "compose":
            project = command[3]
            assert project.startswith("vision-smoke-")
            assert kwargs["env"]["WORKBENCH_PORT"] == "0"
            assert kwargs["env"]["WORKBENCH_CPU_TARGET"] == "cpu"
            assert Path(command[7]).read_text().endswith(f"image: {project}:cpu\n")
            if fail_start and command[8] == "up":
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    if fail_start:
        with pytest.raises(subprocess.CalledProcessError):
            smoke()
    else:
        smoke()

    assert calls[0][:2] == ["docker", "info"]
    compose_calls = calls[1:]
    assert all(command[:8] == compose_calls[0][:8] for command in compose_calls)
    assert compose_calls[0][8:] == ["config", "--quiet"]
    assert compose_calls[-1][8:] == ["down", "--volumes", "--rmi", "all"]
    if not fail_start:
        assert [command[8] for command in compose_calls] == [
            "config", "up", "exec", "exec", "up", "exec", "exec", "down",
        ]
        assert "--force-recreate" in compose_calls[4]
        assert "/health/ready" in compose_calls[2][-1]
        assert "/api/frame" in compose_calls[5][-1]
        assert "> /data/.smoke" in compose_calls[3][-3]
        assert "cat /data/.smoke" in compose_calls[6][-3]
