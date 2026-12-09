"""Compare source-width gates with fixed synthetic boxes and the pinned CPU OCR."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from plate_long_burst_demo import WorkbenchCCT
from plate_poc import Box, Detection, Pipeline, parse_args


GATES = (48, 40, 32)
WIDTHS = (28, 32, 39, 40, 47, 48, 60)
SEEDS = (19217, 31981, 47041, 51239, 69457, 78691, 82757, 97553)
FPS = 30


@dataclass(frozen=True)
class Case:
    seed: int
    width: int
    height: int
    condition: str
    truth: str | None
    observations: int


def cases():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        truth = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 3))
        truth += "".join(rng.choice(list("0123456789"), 3))
        for width in WIDTHS:
            for condition in ("clean", "degraded"):
                yield Case(seed, width, max(12, round(width / 3.1)), condition, truth, 4)
        yield Case(seed, 60, 11, "short", truth, 4)
        yield Case(seed, 40, 14, "one_frame", truth, 1)
        yield Case(seed, 40, 14, "distractor", None, 4)
        yield Case(seed, 40, 14, "no_box", None, 0)


def observations(case):
    """Generate moving low-resolution source frames once per paired comparison."""
    rng = np.random.default_rng(case.seed)
    for index in range(4):
        x, y = 22 + 3 * index, 26 + index % 2
        frame = np.full((96, 144), 92, dtype=np.uint8)
        box = None
        if index < case.observations:
            patch = np.full((72, 224), 211 + 4 * index, dtype=np.uint8)
            if case.truth:
                font, scale, stroke = cv2.FONT_HERSHEY_SIMPLEX, 1.62, 4
                (text_width, _), _ = cv2.getTextSize(case.truth, font, scale, stroke)
                cv2.putText(patch, case.truth, ((224 - text_width) // 2 + index - 1, 55),
                            font, scale, 25, stroke, cv2.LINE_AA)
            else:
                for column in range(12, 218, 17):
                    cv2.rectangle(patch, (column + index, 15), (column + 5 + index, 57), 38, -1)
            if case.condition == "degraded":
                warp = np.float32([[1, 0.10, -3], [0.022, 1, -2]])
                patch = cv2.warpAffine(patch, warp, (224, 72), borderMode=cv2.BORDER_REPLICATE)
                patch = cv2.blur(patch, (9 + 4 * (index % 3), 1))
            patch = cv2.resize(patch, (case.width, case.height), interpolation=cv2.INTER_AREA)
            frame[y:y + case.height, x:x + case.width] = patch
            box = (x, y, x + case.width, y + case.height)
        if case.condition == "degraded":
            frame = np.clip(frame.astype(np.int16) + rng.integers(-5, 6, frame.shape), 0, 255).astype(np.uint8)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 59 + 3 * index])
            if not ok:
                raise ValueError("Synthetic JPEG encoding failed.")
            frame = cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)
        yield cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), box


class OracleBoxes:
    def __init__(self, recognize):
        self.recognize = recognize
        self.box = None

    def detect(self, _frame, vehicles=False):
        return [Detection(Box(*self.box), 1.0, "plate")] if self.box else []


class MeasuredPipeline(Pipeline):
    def __init__(self, args, models, emit):
        super().__init__(args, models, emit)
        self.stages = Counter()

    def finish(self, track, *args, **kwargs):
        if not track.emitted and track.diagnostics is not None:
            self.stages.update(track.diagnostics)
        super().finish(track, *args, **kwargs)


def replay(case, frames, args, recognize):
    models = OracleBoxes(recognize)
    events = []
    pipeline = MeasuredPipeline(args, models, events.append)
    start = perf_counter()
    for index, (frame, box) in enumerate(frames):
        models.box = box
        pipeline.step(frame, index / FPS, index, 0, None)
    pipeline.flush(index / FPS, index, 0, None)
    elapsed = (perf_counter() - start) * 1000
    if len(events) != int(case.observations > 0):
        raise ValueError("Expected exactly one track for each boxed fixture.")
    read = events[0]["plate"] if events else None
    if read is None:
        outcome = "abstained"
    elif case.truth is None:
        outcome = "false_confirmation"
    elif read == case.truth:
        outcome = "exact"
    else:
        outcome = "wrong_nonempty"
    return {
        "read": read,
        "outcome": outcome,
        "size_eligible_boxes": sum(box is not None and case.width >= args.min_plate_width
                                   and case.height >= 12 for _, box in frames),
        **{key: pipeline.stages[key] for key in
           ("observations_assessed", "too_small", "rejected_quality", "ocr_attempts")},
        "elapsed_ms": round(elapsed, 3),
    }


def summarize(rows, gate):
    selected = [row["gates"][str(gate)] for row in rows]
    counts = Counter(row["outcome"] for row in selected)
    return {
        "targets": sum(row["truth"] is not None for row in rows),
        "negatives": sum(row["truth"] is None for row in rows),
        **{key: counts[key] for key in ("exact", "wrong_nonempty", "false_confirmation", "abstained")},
        **{key: sum(row[key] for row in selected) for key in
           ("size_eligible_boxes", "observations_assessed", "too_small", "rejected_quality",
            "ocr_attempts", "elapsed_ms")},
    }


def benchmark(recognize, fixtures=None):
    policies = {str(gate): parse_args(["--video", "synthetic", "--device", "cpu", "--plates-only",
                                      "--no-fusion", "--layout", "single", "--plate-diagnostics",
                                      "--min-plate-width", str(gate)]) for gate in GATES}
    rows = []
    for case in cases() if fixtures is None else fixtures:
        frames = tuple(observations(case))
        rows.append({**vars(case), "gates": {gate: replay(case, frames, args, recognize)
                                             for gate, args in policies.items()}})
    summary = {str(gate): summarize(rows, gate) for gate in GATES}
    comparisons = {}
    bad = {"wrong_nonempty", "false_confirmation"}
    for gate in ("40", "32"):
        errors = sum(row["gates"][gate]["outcome"] in bad and
                     row["gates"]["48"]["outcome"] not in bad for row in rows)
        losses = sum(row["gates"]["48"]["outcome"] == "exact" and
                     row["gates"][gate]["outcome"] != "exact" for row in rows)
        control_regressions = sum(row["condition"] in ("short", "one_frame", "distractor", "no_box")
                                  and row["gates"][gate]["outcome"] != row["gates"]["48"]["outcome"]
                                  for row in rows)
        gain = summary[gate]["exact"] - summary["48"]["exact"]
        comparisons[gate] = {"net_exact_gain": gain, "new_errors": errors, "lost_exact": losses,
                             "control_regressions": control_regressions,
                             "clears_gate": gain > 0 and not (errors or losses or control_regressions)}
    return {"schema_version": 1, "suite": "synthetic_source_width_v1", "fps": FPS,
            "summary": summary, "comparisons_to_48": comparisons, "cases": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local pinned CCT model and config.")
    args = parser.parse_args(argv)
    try:
        reader = WorkbenchCCT.from_directory(args.model_dir)
        report = benchmark(reader.recognize)
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    report["ocr"] = reader.metadata
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
