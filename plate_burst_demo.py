"""Generate fictitious plate bursts, score Tesseract OCR and save a contact sheet."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np

from burst_recovery import deblur_horizontal, recover


def synthetic_burst(rng, truth, smear, noisy=False, identical=False):
    image = np.full((82, 290), 226, np.uint8)
    cv2.rectangle(image, (8, 7), (281, 74), 55, 2)
    font = cv2.FONT_HERSHEY_DUPLEX
    width, _ = cv2.getTextSize(truth, font, 1.4, 2)[0]
    cv2.putText(image, truth, ((290 - width) // 2, 55), font, 1.4, 25, 2, cv2.LINE_AA)
    blurred = cv2.blur(image, (smear, 1))
    samples = []
    for _ in range(7):
        dx, dy = (0, 0) if identical else rng.uniform([-5, -3], [5, 3])
        shifted = cv2.warpAffine(blurred, np.float32([[1, 0, dx], [0, 1, dy]]),
                                 (290, 82), borderMode=cv2.BORDER_REPLICATE)
        gain = rng.uniform(0.62, 1.14) if noisy else 1
        noise = 0 if identical else rng.normal(0, 9 if noisy else 3, shifted.shape)
        samples.append(np.clip(shifted * gain + noise, 0, 255).astype(np.uint8))
    return image, samples


def ocr(image, *, binarize=False):
    # Fixed central crop removes the drawn fixture border and keeps the text.
    enlarged = cv2.resize(image[15:-15, 18:-18], None, fx=2, fy=2,
                          interpolation=cv2.INTER_CUBIC)
    if binarize:
        _, enlarged = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ok, png = cv2.imencode(".png", enlarged)
    if not ok:
        raise RuntimeError("Could not encode an OCR sample.")
    output = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng",
         "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
        input=png.tobytes(), capture_output=True, check=True, timeout=15,
        env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    return re.sub(r"[^A-Z0-9]", "", output.stdout.decode())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        new = [i]
        for j, other in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (char != other)))
        row = new
    return row[-1]


def agreement(reads, mean_read, accepted):
    if accepted >= 3 and len(mean_read) == 6 and reads.count(mean_read) >= 4:
        return mean_read
    return None


def run(output):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7067)
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    rows = []
    tiles = []
    for i, smear in enumerate((5, 7, 9, 11, 9, 11, 13, 81)):
        truth = "".join(rng.choice(alphabet, 6))
        severe = i == 7
        original, frames = synthetic_burst(rng, truth, smear, noisy=i in (4, 5, 6), identical=severe)
        start = time.perf_counter()
        burst = recover(frames)
        registration_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        oracle = deblur_horizontal(burst.mean, smear)
        deblur_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        frame_reads = [ocr(frame) for frame in frames]
        mean_read, oracle_read = ocr(burst.mean), ocr(oracle)
        ocr_ms = (time.perf_counter() - start) * 1000
        votes = Counter(read for read in frame_reads if read)
        top_votes = votes.most_common(2)
        consensus = top_votes[0][0] if top_votes and (
            len(top_votes) == 1 or top_votes[0][1] > top_votes[1][1]) else ""
        reads = dict(best=frame_reads[burst.best_index], consensus=consensus,
                     mean=mean_read, oracle=oracle_read)
        agreed_read = agreement(frame_reads, mean_read, burst.accepted)
        rows.append(dict(truth=truth, smear=smear, severe=severe, exposure_noise=i in (4, 5, 6),
                         accepted=burst.accepted, best_index=burst.best_index,
                         sharpness=burst.sharpness, reads=reads, frame_reads=frame_reads,
                         agreed_read=agreed_read, registration_ms=round(registration_ms, 2),
                         deblur_ms=round(deblur_ms, 2), ocr_ms=round(ocr_ms, 2)))
        tiles.append((original, burst.best, burst.mean, oracle))

    print(json.dumps({
        "seed": 7067, "opencv_threads": 1, "ocr_engine": "Tesseract eng (one thread)",
        "positive_scores": {
            name: {
                "exact": sum(row["reads"][name] == row["truth"] for row in rows[:-1]),
                "total": len(rows) - 1,
                "cer": round(sum(distance(row["reads"][name], row["truth"]) for row in rows[:-1])
                             / sum(len(row["truth"]) for row in rows[:-1]), 4),
            } for name in ("best", "consensus", "mean", "oracle")
        },
        "cases": rows,
    }, indent=2))
    if output:
        sheet = np.full((144 * len(rows), 300 * 4), 248, np.uint8)
        for r, (row, images) in enumerate(zip(rows, tiles)):
            y = r * 144
            captions = [
                ("Synthetic original", f"Truth: {row['truth']}  Smear: {row['smear']} px"),
                ("Best input", f"OCR: {row['reads']['best'] or '(empty)'}"),
                ("Aligned mean", f"OCR: {row['reads']['mean'] or '(empty)'}"),
                ("Oracle deblur", f"OCR: {row['reads']['oracle'] or '(empty)'}"),
            ]
            for c, (img, (title, caption)) in enumerate(zip(images, captions)):
                x = c * 300 + 5
                sheet[y + 23:y + 105, x:x + 290] = img
                for text, offset in ((title, 16), (caption, 122)):
                    cv2.putText(sheet, text, (x, y + offset), cv2.FONT_HERSHEY_SIMPLEX,
                                0.48, 20, 1, cv2.LINE_AA)
            if row["severe"]:
                cv2.putText(sheet, "Identical severe blur control", (5, y + 139),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, 20, 1, cv2.LINE_AA)
        if not cv2.imwrite(str(output), sheet):
            raise OSError(f"Could not write {output}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path)
    run(parser.parse_args().sheet)
