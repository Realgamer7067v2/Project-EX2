"""Offline replay of short, parent-gated plate motion links on fake detections."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import math

from plate_poc import Box, Detection, Tracker


@dataclass
class Observation:
    stamp: float
    box: Box


def motion_link(older, last, current):
    """Link short constant-velocity gaps, using two prior observations."""
    anchor_dt = last.stamp - older.stamp
    gap = current.stamp - last.stamp
    if not 0.01 <= anchor_dt <= 0.10 or not 0.01 <= gap <= min(0.10, 3.1 * anchor_dt):
        return False
    ratio = gap / anchor_dt
    x0, y0 = older.box.center
    x1, y1 = last.box.center
    x2, y2 = current.box.center
    expected_x = x1 + ratio * (x1 - x0)
    expected_y = y1 + ratio * (y1 - y0)
    return abs(x2 - expected_x) <= 0.25 * last.box.width and abs(y2 - expected_y) <= 0.25 * last.box.height


class ReviewReplayTracker:
    """Offline only. Each link requires one current and one prior plate for its parent."""

    def __init__(self):
        self.histories = {}
        self.next_id = 1
        self.previous_stamp = None

    def update(self, detections, now):
        if not math.isfinite(now):
            raise ValueError("Replay needs finite timestamps.")
        if self.previous_stamp is not None and now <= self.previous_stamp:
            self.histories.clear()
        self.previous_stamp = now
        counts = Counter(det.vehicle_id for det in detections)
        ids = []
        for det in detections:
            parent = det.vehicle_id
            if parent is None or counts[parent] != 1:
                self.histories.pop(parent, None)
                ids.append(self.next_id)
                self.next_id += 1
                continue

            tid, older, last = self.histories.get(parent, (None, None, None))
            observation = Observation(now, det.box)
            if last is None or not self.links(older, last, observation):
                tid, last = self.next_id, None
                self.next_id += 1
            self.histories[parent] = tid, last, observation
            ids.append(tid)
        self.histories = {parent: history for parent, history in self.histories.items()
                          if now - history[2].stamp <= 0.10}
        return ids

    @staticmethod
    def links(older, last, current):
        if not 0.01 <= current.stamp - last.stamp <= 0.10:
            return False
        if any(not 0.8 <= ratio <= 1.25 for ratio in (
                current.box.width / last.box.width, current.box.height / last.box.height)):
            return False
        # Once a velocity estimate exists, a short overlap alone cannot
        # override a contradictory trajectory.
        if older is not None:
            return motion_link(older, last, current)
        return last.box.iou(current.box) >= 0.18


def item(name, parent, x, y=0, width=40):
    return name, Detection(Box(x, y, x + width, y + 16), 1.0, "plate", parent)


def scenarios():
    for speed in (16, 24, 27):
        yield f"single-{speed}", [
            (i * 0.025, [item("A", 1, i * speed)]) for i in (0, 1, 2, 5, 6, 7)
        ]
    yield "opposing", [
        (i * 0.025, [item("A", 1, i * 22), item("B", 2, 154 - i * 22)])
        for i in (0, 1, 2, 5, 6, 7)
    ]
    yield "ambiguous-parent", [
        (0., [item("A", 1, 0)]), (0.025, [item("A", 1, 20)]),
        (0.075, [item("A", 1, 60), item("B", 1, 60)]),
    ]
    yield "abrupt-turn", [
        (0., [item("A", 1, 0)]), (0.025, [item("A", 1, 20)]),
        (0.075, [item("A", 1, 60, 20)]), (0.1, [item("A", 1, 60, 40)]),
    ]
    yield "stale-parent-reuse", [
        (0., [item("A", 1, 0)]), (0.025, [item("A", 1, 20)]),
        (0.15, [item("B", 1, 20)]),
    ]
    yield "timestamp-reset", [
        (0.05, [item("A", 1, 0)]), (0.075, [item("A", 1, 20)]),
        (0.02, [item("B", 1, 20)]),
    ]
    yield "missing-parent", [
        (0., [item("A", None, 0)]), (0.025, [item("A", None, 20)]),
        (0.075, [item("B", None, 20)]),
    ]
    yield "scale-jump", [
        (0., [item("A", 1, 0)]), (0.025, [item("A", 1, 20)]),
        (0.075, [item("B", 1, 50, width=65)]),
    ]


def measure(frames, motion):
    tracker = ReviewReplayTracker() if motion else Tracker(0.18)
    assignments = defaultdict(list)
    identities = defaultdict(set)
    for stamp, labeled in frames:
        # Tracker.update may associate a missing vehicle ID with a prior owner.
        detections = [replace(det) for _, det in labeled]
        if motion:
            ids = tracker.update(detections, stamp)
        else:
            tracker.expire(stamp, 0.70)
            by_detection = {id(track.detection): track.id for track in tracker.update(detections, stamp)}
            ids = [by_detection[id(det)] for det in detections]
        for (label, _), tid in zip(labeled, ids):
            assignments[label].append(tid)
            identities[tid].add(label)
    longest = 0
    for ids in assignments.values():
        previous, run = None, 0
        for tid in ids:
            run = run + 1 if tid == previous else 1
            longest = max(longest, run)
            previous = tid
    return {"fragments": sum(len(set(ids)) for ids in assignments.values()),
            "longest_same_id_crops": longest,
            "cross_car_ids": sum(len(labels) > 1 for labels in identities.values())}


if __name__ == "__main__":
    print(json.dumps({name: {"iou": measure(frames, False), "review_motion": measure(frames, True)}
                      for name, frames in scenarios()}, indent=2))
