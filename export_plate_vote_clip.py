"""Render a short local review clip from one confirmed track's verified vote evidence."""

import argparse
import os
from pathlib import Path
import re
import tempfile
import time

import cv2
import numpy as np

from export_plate_vote_crops import unique_confirmed_event, verified_crop, verify_records
from plate_poc import read_video


FPS = 30
CONTEXT_FRAMES = 15
MAX_WINDOW_FRAMES = 180
MAX_RENDER_SECONDS = 120
CARD_FRAMES = 2 * FPS
HEADER = 64
BACKGROUND = (24, 28, 32)
VOTE = (100, 245, 120)


def label(image, text, x, y, color=(238, 242, 246), scale=0.65):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def source_view(frame, index, size, box):
    width, height = size
    view = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    h, w = frame.shape[:2]
    view[HEADER:HEADER + h, :w] = frame
    label(view, f"Decoded frame {index}  /  " + ("Supporting vote" if box else "Surrounding context"),
          16, 27, VOTE if box else (238, 242, 246))
    label(view, "Local review - video only - constant 30 fps", 16, 51, scale=0.53)
    if box:
        x1, y1, x2, y2 = box
        cv2.rectangle(view, (x1, HEADER + y1), (x2 - 1, HEADER + y2 - 1), VOTE, 2)
    return view


def evidence_card(size, plate, first_two):
    width, height = size
    view = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    label(view, f"Reported OCR  {plate}", 16, 35, VOTE, scale=0.90)
    label(view, "First two supporting crops - review visualization", 16, 63)
    label(view, "Original decoded crops enlarged for display", 16, 88, scale=0.54)
    tile_width = (width - 48) // 2
    for column, (index, crop) in enumerate(first_two):
        x = 16 + column * (tile_width + 16)
        label(view, f"Decoded frame {index}", x, 123)
        h, w = crop.shape[:2]
        scale = min(tile_width / w, (height - 163) / h)
        tile = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))),
                          interpolation=cv2.INTER_NEAREST if scale >= 1 else cv2.INTER_AREA)
        h, w = tile.shape[:2]
        view[139:139 + h, x:x + w] = tile
    return view


def check_deadline(deadline):
    if time.monotonic() > deadline:
        raise ValueError("Video review rendering exceeded the time budget.")


def render_temp(video, records, plate, temporary, start, end, deadline):
    capture = cv2.VideoCapture(str(video.resolve()))
    writer = None
    seen = set()
    first_two = []
    written = 0
    try:
        if not capture.isOpened():
            raise ValueError("Could not open the local video.")
        for index, _, _, frame in read_video(capture, FPS):
            check_deadline(deadline)
            if index < start:
                continue
            h, w = frame.shape[:2]
            if w > 1920 or h > 1080:
                raise ValueError("Review clips support input frames up to 1920×1080.")
            if writer is None:
                source_shape = frame.shape
                size = max(640, w + w % 2), max(360, h + h % 2 + HEADER)
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
                if not writer.isOpened():
                    raise ValueError("Could not open the local MP4 encoder.")
            if frame.shape != source_shape:
                raise ValueError("Source frame size changed during the selected window.")
            box = None
            if index in records:
                box, digest = records[index]
                crop = verified_crop(frame, index, box, digest)
                seen.add(index)
                if len(first_two) < 2:
                    first_two.append((index, crop.copy()))
            writer.write(source_view(frame, index, size, box))
            written += 1
            if index == end:
                break
        if seen != set(records):
            raise ValueError("Video ended before all requested votes could be verified.")
        card = evidence_card(size, plate, first_two)
        for _ in range(CARD_FRAMES):
            check_deadline(deadline)
            writer.write(card)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return written + CARD_FRAMES, size


def validate_encoded(temporary, expected, size, deadline):
    capture = cv2.VideoCapture(str(temporary))
    count = 0
    try:
        for _, _, _, frame in read_video(capture, FPS):
            check_deadline(deadline)
            count += 1
            if count > expected or frame.shape[:2] != size[::-1]:
                raise ValueError("Encoded MP4 has an unexpected frame count or size.")
        if count != expected:
            raise ValueError("The MP4 encoder did not produce a complete playable clip.")
    finally:
        capture.release()


def export(video, events, track_id, output):
    if output.suffix.lower() != ".mp4" or output.exists() or output.is_symlink():
        raise ValueError("Choose a new .mp4 output path.")
    if not video.is_file():
        raise ValueError("Use the original local video file.")
    event = unique_confirmed_event(events, track_id)
    plate = event.get("plate")
    if not isinstance(plate, str) or re.fullmatch(r"[A-Z0-9]{3,18}", plate) is None:
        raise ValueError("Confirmed event has an invalid OCR string.")
    records, _ = verify_records(event)
    start, end = max(0, min(records) - CONTEXT_FRAMES), max(records) + CONTEXT_FRAMES
    if end - start + 1 > MAX_WINDOW_FRAMES:
        raise ValueError("The requested votes span too many frames for a short review clip.")
    deadline = time.monotonic() + MAX_RENDER_SECONDS
    with tempfile.TemporaryDirectory(prefix=".plate-review-", dir=output.parent) as scratch:
        temporary = Path(scratch) / "review.mp4"
        count, size = render_temp(video, records, plate, temporary, start, end, deadline)
        validate_encoded(temporary, count, size, deadline)
        # Same-filesystem hard link publishes only a completed clip and cannot overwrite.
        temporary.chmod(0o600)
        os.link(temporary, output)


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
