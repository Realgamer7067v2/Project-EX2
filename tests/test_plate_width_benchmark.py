from plate_width_benchmark import Case, benchmark


def test_width_sweep_retains_voting_and_reports_case_level_errors():
    fixtures = [
        Case(1, 60, 19, "clean", "FCT123", 4),
        Case(2, 40, 13, "clean", "FCT123", 4),
        Case(3, 32, 12, "clean", "REF222", 4),
        Case(4, 60, 11, "short", "FCT123", 4),
        Case(5, 40, 14, "one_frame", "FCT123", 1),
        Case(6, 40, 14, "distractor", None, 4),
        Case(7, 40, 14, "no_box", None, 0),
        Case(8, 28, 12, "clean", "FCT123", 4),
    ]
    calls = []

    def recognize(crops):
        calls.extend(crop.shape for crop in crops)
        return [("FCT123", 0.94)] * len(crops)

    report = benchmark(recognize, fixtures)
    summary = report["summary"]
    assert [summary[g]["exact"] for g in ("48", "40", "32")] == [1, 2, 2]
    assert [summary[g]["wrong_nonempty"] for g in ("48", "40", "32")] == [0, 0, 1]
    assert [summary[g]["false_confirmation"] for g in ("48", "40", "32")] == [0, 1, 1]
    assert [summary[g]["abstained"] for g in ("48", "40", "32")] == [7, 5, 4]
    assert [summary[g]["ocr_attempts"] for g in ("48", "40", "32")] == [2, 7, 9]
    assert len(calls) == 18
    for row in report["cases"]:
        for result in row["gates"].values():
            assert result["observations_assessed"] == (
                result["too_small"] + result["rejected_quality"] + result["ocr_attempts"]
            )
    assert report["comparisons_to_48"]["40"] == {
        "net_exact_gain": 1, "new_errors": 1, "lost_exact": 0,
        "control_regressions": 1, "clears_gate": False,
    }
    assert report["comparisons_to_48"]["32"]["new_errors"] == 2
    assert not report["comparisons_to_48"]["32"]["clears_gate"]


def test_pure_exact_gain_can_clear_synthetic_gate():
    report = benchmark(lambda crops: [("FCT123", 0.94)] * len(crops),
                       [Case(9, 40, 13, "clean", "FCT123", 4)])
    assert report["comparisons_to_48"]["40"]["clears_gate"]
