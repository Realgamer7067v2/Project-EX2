import plate_review_burst_demo as demo


def test_review_burst_respects_byte_and_count_caps():
    for seed, cap_counts in ((demo.SEEDS[0], [4, 8, 12]), (demo.SEEDS[-1], [4, 6, 6])):
        _, _, crops = demo.fixture(seed, "pose_and_gain", min_width=48)
        assert len(crops) == 12
        for limit, count in zip(demo.LIMITS, cap_counts):
            selected, used = demo.bounded_crops(crops, limit)
            assert len(selected) == count
            assert used == sum(crop.image.nbytes for crop in selected) <= demo.CAP_BYTES
            assert [crop.quality for crop in selected] == sorted(
                (crop.quality for crop in crops), reverse=True)[:count]


def test_review_threshold_keeps_raw_wrong_reads_out_of_candidates(monkeypatch):
    monkeypatch.setattr(demo, "SEEDS", demo.SEEDS[:1])
    monkeypatch.setattr(demo, "CONDITIONS", ("steady",))
    monkeypatch.setattr(demo, "read_crop", lambda *args: ("ZZZZZZ", 0.5))
    rows = demo.evaluate(None)
    assert all(row["fused"] for row in rows)
    assert all(row["raw_ocr"] == "ZZZZZZ" and row["review_candidate"] == "" for row in rows)
    for summary in demo.summarize(rows):
        assert summary["raw_ocr"] == {"exact": 0, "wrong": 1, "blank": 0}
        assert summary["review_candidate"] == {"exact": 0, "wrong": 0, "blank": 1}
