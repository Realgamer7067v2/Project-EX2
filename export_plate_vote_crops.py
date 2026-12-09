"""Extract verified, unenhanced vote crops for one confirmed offline plate read."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil

import cv2

from plate_poc import MAX_VOTE_EVIDENCE, crop_pixel_sha256, read_video


MAX_EVENTS_BYTES = 64 * 1024 * 1024
MAX_LINE_BYTES = 64 * 1024
MAX_FRAME_INDEX = 99_999
MAX_CROP_PIXELS = 1_000_000
MAX_PNG_BYTES = 32 * 1024 * 1024
SHA256 = re.compile(r"[a-f0-9]{64}")


def unique_confirmed_event(events, track_id):
    if not events.is_file():
        raise ValueError("Use a local JSONL events file.")
    found = None
    total = 0
    with events.open("rb") as stream:
        while line := stream.readline(MAX_LINE_BYTES + 1):
            total += len(line)
            if len(line) > MAX_LINE_BYTES or total > MAX_EVENTS_BYTES:
                raise ValueError("Events JSONL exceeds the size limit.")
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("Every nonempty JSONL line must contain an event object.")
            if (type(event.get("plate_track_id")) is not int or event["plate_track_id"] != track_id
                    or event.get("status") != "confirmed"):
                continue
            if found is not None:
                raise ValueError("More than one confirmed event matches this track ID.")
            found = event
    if found is None:
        raise ValueError("No confirmed event matches this track ID.")
    return found


def verify_records(event):
    evidence = event.get("vote_evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Rerun plate_poc.py with --vote-evidence to capture crop digests.")
    votes, omitted = evidence.get("votes"), evidence.get("omitted")
    decision, agreeing = event.get("frame"), event.get("agreeing_frames")
    if (not isinstance(votes, list) or not 2 <= len(votes) <= MAX_VOTE_EVIDENCE
            or type(omitted) is not int or omitted < 0
            or type(agreeing) is not int or agreeing != len(votes) + omitted
            or type(decision) is not int or decision < 0):
        raise ValueError("Malformed vote evidence or omitted count.")
    records = {}
    for vote in votes:
        if not isinstance(vote, dict):
            raise ValueError("Malformed vote record.")
        digest = vote.get("crop_sha256")
        if digest is None:
            raise ValueError("Vote crop digest missing. Rerun plate_poc.py with --vote-evidence.")
        frame, box = vote.get("frame"), vote.get("crop_xyxy")
        stamp, score = vote.get("source_time_ms"), vote.get("ocr_score")
        if (type(stamp) not in (int, float) or not 0 <= stamp < math.inf
                or type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError("Invalid vote time or OCR score.")
        if (type(frame) is not int or not 0 <= frame <= min(decision, MAX_FRAME_INDEX)
                or frame in records):
            raise ValueError("Invalid, out-of-range or duplicate vote frame index.")
        if (not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box)
                or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
                or (box[2] - box[0]) * (box[3] - box[1]) > MAX_CROP_PIXELS):
            raise ValueError("Invalid or oversized vote crop rectangle.")
        if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
            raise ValueError("Malformed crop digest.")
        records[frame] = (box, digest)
    return records, omitted


def verified_crop(frame, index, box, digest):
    x1, y1, x2, y2 = box
    if x2 > frame.shape[1] or y2 > frame.shape[0]:
        raise ValueError(f"Vote crop bounds exceed decoded frame {index}.")
    crop = frame[y1:y2, x1:x2]
    if crop_pixel_sha256(crop) != digest:
        raise ValueError(f"Crop digest mismatch at frame {index}. Use the original video and decoder.")
    return crop


def verified_pngs(video, records):
    if not video.is_file():
        raise ValueError("Use the original local video file.")
    capture = cv2.VideoCapture(str(video.resolve()))
    encoded = []
    total_bytes = 0
    last = max(records)
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the local video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30
        for index, _, _, frame in read_video(capture, fps):
            if index not in records:
                continue
            box, digest = records[index]
            crop = verified_crop(frame, index, box, digest)
            ok, png = cv2.imencode(".png", crop)
            if not ok:
                raise ValueError(f"Could not encode the verified crop at frame {index}.")
            total_bytes += png.nbytes
            if total_bytes > MAX_PNG_BYTES:
                raise ValueError("Verified PNGs exceed the export size limit.")
            encoded.append(({"frame": index, "crop_xyxy": box, "crop_sha256": digest,
                             "png": f"vote-{len(encoded) + 1:02d}.png"}, png.tobytes()))
            if index == last:
                return encoded
    finally:
        capture.release()
    raise ValueError(f"Video ended before requested vote frame {last}.")


def export(video, events, track_id, output):
    if output.exists() or output.is_symlink():
        raise ValueError("Output directory already exists. Choose a new destination.")
    event = unique_confirmed_event(events, track_id)
    records, omitted = verify_records(event)
    # Validate the entire set before making any result visible.
    pngs = verified_pngs(video, records)
    manifest = {"schema_version": 1, "omitted": omitted, "votes": [row for row, _ in pngs]}
    output.mkdir(mode=0o700)
    try:
        for row, data in pngs:
            (output / row["png"]).write_bytes(data)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(output)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--track-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.track_id < 1:
        parser.error("Provide a positive plate track ID.")
    try:
        export(args.video, args.events, args.track_id, args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
