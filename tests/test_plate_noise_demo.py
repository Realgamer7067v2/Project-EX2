import plate_noise_demo


def test_noise_ablations_score_all_conditions_and_preserve_severe_abstention(monkeypatch):
    monkeypatch.setattr(plate_noise_demo, "ocr", lambda image, **kwargs: "")
    rows = plate_noise_demo.evaluate(seed=80329, count=1)
    summary = plate_noise_demo.summarize(rows)
    assert set(summary) == set(plate_noise_demo.CONDITIONS)
    assert len({row["truth"] for row in rows}) == 1
    for condition, result in summary.items():
        assert result["accepted_frames"] == 7
        assert result["scores"]["clean"] == {"exact": 0, "cer": 1.0}
        if condition == "severe":
            assert result["abstentions"] == 1
            assert set(result["scores"]) == {"clean", "best", "mean"}
        else:
            assert result["abstentions"] == 0
            assert set(result["scores"]) == {"clean", "best", "mean", "baseline",
                                             "regularization", "threshold"}
