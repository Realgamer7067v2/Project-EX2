"""Replay both custom detectors on the same labeled frames."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from factory import CountingLine, FactoryPipeline
from plate_poc import Box
from profiles import Profile
from vision import CustomClass, Reference, demo_parts, factory_frame
from visual_backend import VisualExamples


@dataclass
class Truth:
    ident: str
    label: str
    box: Box


def load_labels(data):
    if data is None:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("frames"), dict):
        raise ValueError('Labels must contain a "frames" object keyed by zero-based frame number.')
    frames = {}
    for index, objects in data["frames"].items():
        if not isinstance(index, str) or not index.isdecimal() or not isinstance(objects, list):
            raise ValueError("Each labeled frame must contain a list of objects.")
        entries = []
        ids = set()
        for obj in objects:
            try:
                if not isinstance(obj, dict):
                    raise ValueError
                ident, label = str(obj["id"]), obj["class"]
                x1, y1, x2, y2 = obj["box"]
                if (not isinstance(label, str) or not label.strip() or ident in ids
                        or not all(type(n) is int for n in (x1, y1, x2, y2))
                        or not (0 <= x1 < x2 and 0 <= y1 < y2)):
                    raise ValueError
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"Invalid label in frame {index}. Use a unique id, class, and xyxy box.") from error
            ids.add(ident)
            entries.append(Truth(ident, label, Box(x1, y1, x2, y2)))
        if int(index) in frames:
            raise ValueError("Duplicate numeric frame index.")
        frames[int(index)] = entries
    return frames


def demo_labels(frame_number):
    truths = []
    for row, x, y in demo_parts(frame_number):
        if x - 38 >= 0 and x + 38 < 800:
            identity = f"{row}/{(x + 80 - frame_number * 3) // 960}"
            truths.append(Truth(identity, "Mounting plate", Box(x - 38, y - 27, x + 39, y + 28)))
    return truths


def demo_setup():
    image = factory_frame(0)
    group = CustomClass("Mounting plate", 0.76,
                        [Reference(image[146:202, 481:559].copy(), 800, image, (481, 146, 559, 202))])
    line = CountingLine((0.53, 0.20), (0.53, 0.80))
    return [group], None, line


def frames(video, max_frames):
    if video is None:
        for index in range(max_frames):
            yield index, index / 24, factory_frame(index)
        return
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the comparison video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        previous = -1
        for index in range(max_frames):
            ok, image = capture.read()
            if not ok:
                break
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(now) or now <= previous:
                now = max(index / fps, previous + 1 / fps)
            yield index, now, image
            previous = now
    finally:
        capture.release()


def match_boxes(tracks, truths):
    possibilities = []
    for ix, track in enumerate(tracks):
        for jx, truth in enumerate(truths):
            if track.detection.label == truth.label:
                overlap = track.detection.box.iou(truth.box)
                if overlap >= 0.5:
                    possibilities.append((overlap, ix, jx))
    matched = []
    used, taken = set(), set()
    for _, ix, jx in sorted(possibilities, reverse=True):
        if ix not in used and jx not in taken:
            matched.append((tracks[ix], truths[jx]))
            used.add(ix)
            taken.add(jx)
    return matched


def percentile(values):
    return round(float(np.percentile(values, 95)), 1) if values else None


def evaluate(mode, video, labels, groups, roi, line, visual, max_frames=120, every=2, cancelled=lambda: False):
    pipeline = FactoryPipeline(visual)
    pipeline.configure(groups, 0, mode, roi, line)
    if mode == "visual" and visual and pipeline.groups:
        visual.configure(pipeline.groups, 0)
    tp = fp = fn = processed = labeled_frames = 0
    seen, candidate_rejections = Counter(), 0
    first_truth, confirm_truth, crossed_truth = {}, {}, set()
    evaluations_by_track = defaultdict(Counter)
    crossing_ids, truth_previous = [], {}
    durations = []
    frame_errors = []
    for index, now, frame in frames(video, max_frames):
        if cancelled():
            raise RuntimeError("Comparison stopped.")
        processed += 1
        if index % every == 0:
            start = time.perf_counter()
            entries, crossings, rejected = pipeline.step(frame, now)
            durations.append(1000 * (time.perf_counter() - start))
            seen.update(item.detection.label for item in entries)
            candidate_rejections += rejected
            crossing_ids.extend((track.id, track.detection.label) for track, _, _ in crossings)

        if video is not None and (labels is None or index not in labels):
            continue
        labeled_frames += 1
        truths = demo_labels(index) if video is None else labels[index]
        for truth in truths:
            first_truth.setdefault(truth.ident, now)
            if line and truth.ident not in crossed_truth:
                cx, cy = truth.box.center
                point = cx / frame.shape[1], cy / frame.shape[0]
                prior = truth_previous.get(truth.ident)
                if abs(line.signed_distance(point)) >= 0.006:
                    if prior and line.crossing(prior, point):
                        crossed_truth.add(truth.ident)
                    truth_previous[truth.ident] = point
        tracks = pipeline.tracker.visible(now)
        matches = match_boxes(tracks, truths)
        if len(matches) != len(tracks) or len(matches) != len(truths):
            matched_tracks = {track.id for track, _ in matches}
            matched_truths = {truth.ident for _, truth in matches}
            frame_errors.append({
                "frame": index,
                "missed_ids": [truth.ident for truth in truths if truth.ident not in matched_truths],
                "unmatched_tracks": [
                    {"id": track.id, "class": track.detection.label, "box": [
                        track.detection.box.x1, track.detection.box.y1,
                        track.detection.box.x2, track.detection.box.y2,
                    ]}
                    for track in tracks if track.id not in matched_tracks
                ],
            })
        tp += len(matches)
        fp += len(tracks) - len(matches)
        fn += len(truths) - len(matches)
        for track, truth in matches:
            confirm_truth.setdefault(truth.ident, now)
            evaluations_by_track[track.id][truth.ident] += 1

    if processed == 0:
        raise ValueError("Comparison input has no decodable frames.")
    if labels is not None and video is not None and not labeled_frames:
        raise ValueError("No labeled frames overlap the decoded replay window.")
    result = {
        "mode": mode, "frames": processed, "detector_runs": len(durations), "every": every, "labeled_frames": labeled_frames,
        "processing_p95_ms": percentile(durations), "confirmed_tracks": dict(seen),
        "crossings": dict(pipeline.counter.totals), "rejected_by_reviews": candidate_rejections,
    }
    if labeled_frames:
        times = [1000 * (stamp - first_truth[key]) for key, stamp in confirm_truth.items()]
        result.update(frame_true_positives=tp, frame_wrong_matches=fp, frame_misses=fn,
                      objects_missed=len(first_truth) - len(confirm_truth), frame_errors=frame_errors,
                      first_visible_to_confirmed_p95_ms=percentile(times))
        if line:
            credited = set()
            duplicate = other = 0
            for track_id, _ in crossing_ids:
                candidates = evaluations_by_track[track_id]
                truth_id = candidates.most_common(1)[0][0] if candidates else None
                if truth_id not in crossed_truth:
                    other += 1
                elif truth_id in credited:
                    duplicate += 1
                else:
                    credited.add(truth_id)
            result.update(expected_crossings=len(crossed_truth), missed_crossings=len(crossed_truth - credited),
                          double_counts=duplicate, other_crossing_events=other)
    return result


def run_comparison(video, labels, groups, roi, line, visual, max_frames, every, cancelled=lambda: False):
    cv2.setNumThreads(1)
    if video is None:
        groups, roi, line = demo_setup()
    elif not any(g.references for g in groups):
        raise ValueError("Add a positive example before comparing your video.")
    output = {}
    for mode in (("template", "visual") if visual is not None else ("template",)):
        if cancelled():
            raise RuntimeError("Comparison stopped.")
        try:
            output[mode] = evaluate(mode, video, labels, groups, roi, line, visual, max_frames, every, cancelled)
        except RuntimeError as error:
            output[mode] = {"mode": mode, "error": str(error)}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("workbench-profile.json"))
    parser.add_argument("--visual-python", type=Path, help="Also evaluate the optional visual model.")
    parser.add_argument("--visual-weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args()
    if min(args.frames, args.every, args.threads) < 1 or not 320 <= args.size <= 1280 or args.size % 32:
        parser.error("Use positive counts and a visual size divisible by 32 from 320 to 1280.")
    profile = Profile(args.profile) if args.video else None
    labels = load_labels(json.loads(args.labels.read_text(encoding="utf-8"))) if args.labels else None
    model = VisualExamples(args.visual_python, args.device, args.threads, args.size, args.visual_weights) if args.visual_python else None
    try:
        output = run_comparison(args.video, labels, list(profile.groups.values()) if profile else [],
                                profile.roi if profile else None, profile.line if profile else None,
                                model, args.frames, args.every)
        print(json.dumps(output, indent=2))
        if any("error" in item for item in output.values()):
            raise SystemExit(1)
    finally:
        if model is not None:
            model.close()
