"""Generate the two-case measured replay bundle from a fresh pinned CPU CCT run."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from measured_plate_replay import BASE_COMMIT, CASE_SPECS, METHODS, asset_ids, load_replay
from plate_long_burst_demo import WorkbenchCCT, evaluate, fixture, render_burst


def export(output, model_dir=None):
    reader = WorkbenchCCT.from_cache() if model_dir is None else WorkbenchCCT.from_directory(model_dir)
    rows, _ = evaluate(reader)
    scores = {(row["seed"], row["condition"], row["method"]): row
              for row in rows if row["frames"] == 36 and row["method"] in METHODS}
    pairs = [(seed, condition) for seed, condition, method in scores
             if condition != "severe" and method == "first7"]
    improvements = sum(scores[seed, condition, "first7"]["read"] != scores[seed, condition, "first7"]["truth"]
                       and scores[seed, condition, "offline_all"]["read"] == scores[seed, condition, "offline_all"]["truth"]
                       for seed, condition in pairs)
    if len(pairs) != 9:
        raise ValueError("Unexpected benchmark corpus.")
    output.mkdir(parents=True)
    hashes = {}

    def write_image(asset, image):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Could not encode replay image.")
        payload = encoded.tobytes()
        (output / f"{asset}.png").write_bytes(payload)
        hashes[asset] = hashlib.sha256(payload).hexdigest()

    cases = {}
    for key, (seed, condition) in CASE_SPECS.items():
        truth, _, crops = fixture(seed, condition)
        raw_ids = asset_ids(key)
        for asset, crop in zip(raw_ids, crops, strict=True):
            write_image(asset, crop)
        methods = {}
        for method in METHODS:
            row = scores[seed, condition, method]
            _, image = render_burst(crops, row["indices"], method, condition)
            if reader(image) != row["read"]:
                raise RuntimeError("OCR did not reproduce the measured result.")
            asset = f"{key}-{method}"
            write_image(asset, image)
            methods[method] = dict(asset=asset, ocr=row["read"], indices=row["indices"])
        cases[key] = dict(seed=seed, condition=condition, truth=truth, raw_crops=raw_ids, methods=methods,
                          verdict="review_only" if key == "recovery" else "unreadable", accepted_id=None)
    report = dict(schema_version=1, fixture="plate_long_burst_demo", backend_commit=BASE_COMMIT,
                  supported_cases_searched=len(pairs), supported_improvements=improvements,
                  ocr=reader.metadata, cases=cases, images=hashes)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    load_replay(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local directory outside the web assets folder")
    parser.add_argument("--model-dir", type=Path, help="Directory containing both official pinned CCT files")
    args = parser.parse_args()
    try:
        export(args.output, args.model_dir)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
