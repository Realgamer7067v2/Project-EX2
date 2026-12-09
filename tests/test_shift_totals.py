import csv
import io
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from shift_totals import ShiftTotals
from workbench import Source, Workbench, arguments


def test_shift_boundary_and_persistence(tmp_path):
    time_zone = ZoneInfo("Asia/Kolkata")
    path = tmp_path / "shift.sqlite3"
    before = datetime(2026, 12, 8, 7, 59, tzinfo=time_zone).timestamp()
    after = before + 60
    totals = ShiftTotals(path, time_zone)
    totals.crossing(before, "=bad", "forward")
    workers = [threading.Thread(target=totals.crossing, args=(after, "Part", "forward"))
               for _ in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    rows = list(csv.DictReader(io.StringIO(ShiftTotals(path, time_zone).csv())))
    assert [(row["shift_start"][11:16], row["class"], row["count"]) for row in rows] == [
        ("08:00", "Part", "6"), ("00:00", "'=bad", "1"),
    ]


def test_only_configured_camera_crossings_are_persisted(tmp_path):
    studio = Workbench(arguments(["--device", "cpu", "--camera", "0", "--profile",
                                  str(tmp_path / "profile.json"), "--shift-db",
                                  str(tmp_path / "shift.sqlite3")]), tmp_path)
    event = {"label": "Part", "direction": "forward"}
    studio.event(0, "plate", plate="NOT_PERSISTED")
    studio.event(0, "crossing", **event)
    studio.set_source(Source("live", 0, "Camera reconnected"))
    studio.event(0, "crossing", **event)
    studio.event(1, "crossing", **event)
    studio.set_source(Source("demo", None, "Demo"))
    studio.event(2, "crossing", **event)
    studio.set_source(Source("live", 1, "Different camera"))
    studio.event(3, "crossing", **event)
    assert [row[1:] for row in studio.totals.rows()] == [("Part", "forward", 2)]
    assert "NOT_PERSISTED" not in studio.totals.csv()
