"""Compare fixed-budget frame selection with a bounded offline full burst."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import time
import sys

import cv2
import numpy as np

from burst_recovery import deblur_horizontal, recover
from plate_burst_demo import distance, ocr, synthetic_burst
from plate_poc import CPU, Models, read_crop


CONDITIONS = ("shared", "mixed", "corrupted", "severe")
LENGTHS = (12, 24, 36)
SEEDS = (31051, 43907, 58043)


CCT_MODEL = "cct-s-v2-global-model"
CCT_HASHES = {
    "cct_s_v2_global.onnx": "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
    "cct_s_v2_global_plate_config.yaml": "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6",
}


class WorkbenchCCT:
    """Run the same single-line crop OCR path as Workbench, on CPU only."""

    @classmethod
    def from_cache(cls):
        from fast_plate_ocr.inference.hub import MODEL_CACHE_DIR

        return cls.from_directory(MODEL_CACHE_DIR / CCT_MODEL)

    @classmethod
    def from_directory(cls, directory):
        files = [directory / name for name in CCT_HASHES]
        missing = [path.name for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing pinned CCT file(s) in {directory}: {', '.join(missing)}.")
        return cls(*files)

    def __init__(self, model, config):
        from fast_plate_ocr import LicensePlateRecognizer
        import onnxruntime as ort

        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (model, config)}
        if hashes != CCT_HASHES:
            raise ValueError("CCT model or configuration differs from the pinned release.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.ocr = LicensePlateRecognizer(
            onnx_model_path=model, plate_config_path=config, providers=[CPU], sess_options=options)
        if self.ocr.model.get_providers() != [CPU]:
            raise RuntimeError("Expected only the CPU ONNX Runtime provider.")
        self.metadata = {
            "engine": "FastPlateOCR", "version": version("fast-plate-ocr"),
            "onnxruntime_version": version("onnxruntime"), "model": CCT_MODEL,
            "providers": self.ocr.model.get_providers(),
            "sha256": hashes,
        }

    recognize = Models.recognize

    def __call__(self, crop):
        value, _ = read_crop(self, cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), "single")
        return value


def select(crops, budget=7):
    """Prefer sharp, well-exposed crops within separate time bins."""
    selected = []
    thumbnails = []
    for bucket in np.array_split(np.arange(len(crops)), budget):
        candidates = []
        for index in bucket:
            img = crops[index]
            core = img[15:-15, 18:-18]
            lo, hi = np.percentile(core, [5, 95])
            contrast = max(float(hi - lo), 1)
            clipped = np.mean((core <= 3) | (core >= 252))
            smoothed = cv2.GaussianBlur(core.astype(np.float32), (5, 5), 0)
            sharp = cv2.Laplacian(smoothed, cv2.CV_32F).var() / contrast ** 2
            thumb = cv2.resize(core, (48, 12), interpolation=cv2.INTER_AREA).astype(float)
            thumb = (thumb - thumb.mean()) / max(thumb.std(), 1)
            difference = min((np.mean(abs(thumb - old)) for old in thumbnails), default=1)
            score = sharp * min(contrast / 75, 1) * (1 - clipped) ** 2
            score *= 0.5 + 0.5 * min(difference / 0.15, 1)
            candidates.append((score, int(index), thumb))
        _, index, thumb = max(candidates, key=lambda item: item[0])
        selected.append(index)
        thumbnails.append(thumb)
    return selected


def fixture(seed, condition):
    rng = np.random.default_rng(seed)
    truth = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 6))
    original, _ = synthetic_burst(rng, truth, 1, identical=True)
    height, width = original.shape
    frames = []
    for index in range(36):
        smear = 81 if condition == "severe" else 9
        if condition == "mixed":
            smear = (13, 15, 9, 5, 7, 3)[index // 6]
        if condition == "severe":
            frames.append(cv2.blur(original, (smear, 1)))
            continue
        shifted = cv2.blur(original, (smear, 1))
        dx, dy = rng.uniform([-4, -2], [4, 2])
        shear = 0.06 if condition == "corrupted" and index % 8 == 2 else 0
        shifted = cv2.warpAffine(shifted, np.float32([[1, shear, dx], [0, 1, dy]]),
                                 (width, height), borderMode=cv2.BORDER_REPLICATE)
        if condition == "corrupted" and index % 8 in (0, 1):
            shifted[18:65, 90:210] = 255 if index % 8 == 0 else 135
        frames.append(np.uint8(np.clip(shifted + rng.normal(0, 4, shifted.shape), 0, 255)))
    return truth, original, frames


def render_burst(crops, indices, method, condition):
    burst = recover([crops[i] for i in indices], offline=method == "offline_all")
    # Only the constant, moderate smear cases share a useful kernel.
    output = deblur_horizontal(burst.mean, 9) if condition == "shared" else burst.mean
    return burst, output


def evaluate(read_plate=ocr):
    cv2.setNumThreads(1)
    rows, illustrations = [], []
    for seed in SEEDS:
        for condition in CONDITIONS:
            truth, original, frames = fixture(seed, condition)
            clean_read = read_plate(original)
            for length in LENGTHS:
                crops = frames[:length]
                methods = {
                    "first7": list(range(7)), "first12": list(range(12)),
                    "even7": np.linspace(0, length - 1, 7, dtype=int).tolist(),
                    "quality7": None, "offline_all": list(range(length)),
                }
                tiles = {}
                for method, indices in methods.items():
                    start = time.perf_counter()
                    if indices is None:
                        indices = select(crops)
                    burst, output = render_burst(crops, indices, method, condition)
                    ms = 1000 * (time.perf_counter() - start)
                    read = read_plate(output)  # Diagnostic OCR only, including on the severe control.
                    rows.append(dict(seed=seed, condition=condition, frames=length, method=method,
                                     truth=truth, clean_read=clean_read, read=read, indices=indices,
                                     accepted_frames=burst.accepted, registrations=burst.registrations,
                                     image_processing_ms=round(ms, 3),
                                     buffered_bytes=sum(crop.nbytes for crop in crops),
                                     registration_input_bytes=sum(crops[i].nbytes for i in indices),
                                     severe_unsupported=condition == "severe"))
                    tiles[method] = (output, read)
                if seed == SEEDS[0] and length in (24, 36):
                    illustrations.append((truth, condition, length, (original, clean_read),
                                          tiles["first7"], tiles["quality7"]))
    return rows, illustrations


def summarize(rows):
    summary = []
    for condition in CONDITIONS:
        for length in LENGTHS:
            subset = [row for row in rows if row["condition"] == condition and row["frames"] == length]
            for method in dict.fromkeys(row["method"] for row in subset):
                cases = [row for row in subset if row["method"] == method]
                summary.append(dict(
                    condition=condition, frames=length, method=method,
                    exact=sum(row["read"] == row["truth"] for row in cases), cases=len(cases),
                    cer=round(sum(distance(row["read"], row["truth"]) for row in cases) / (6 * len(cases)), 4),
                    nonempty_wrong=sum(bool(row["read"]) and row["read"] != row["truth"] for row in cases),
                    blanks=sum(not row["read"] for row in cases),
                    clean_exact=sum(row["clean_read"] == row["truth"] for row in cases),
                    median_registrations=median(row["registrations"] for row in cases),
                    median_processing_ms=round(median(row["image_processing_ms"] for row in cases), 2),
                    accepted_frames=sum(row["accepted_frames"] for row in cases),
                    severe_abstentions=sum(row["severe_unsupported"] for row in cases),
                ))
    return summary


def save_sheet(path, illustrations):
    sheet = np.full((len(illustrations) * 129, 906), 246, np.uint8)
    for index, (truth, condition, length, *panels) in enumerate(illustrations):
        y = index * 129
        for column, ((image, read), title) in enumerate(zip(panels, (
                f"{condition} | {length} frames | {truth}", "First 7", "Quality-selected 7"))):
            x = 302 * column + 6
            sheet[y + 26:y + 108, x:x + 290] = image
            for text, offset in ((title, 18), (f"OCR: {read or '(empty)'}", 123)):
                cv2.putText(sheet, text, (x, y + offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, 20, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not write {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--engine", choices=("tesseract", "cct"), default="tesseract")
    args = parser.parse_args()
    read_plate = ocr
    metadata = {"engine": "Tesseract"}
    if args.engine == "cct":
        try:
            read_plate = WorkbenchCCT.from_cache()
        except (FileNotFoundError, ImportError, ValueError) as error:
            print(json.dumps({"engine": "FastPlateOCR", "model": CCT_MODEL,
                              "status": "unavailable", "reason": str(error), "summary": []}, indent=2))
            sys.exit(2)
        metadata = read_plate.metadata
    rows, illustrations = evaluate(read_plate)
    if args.sheet:
        save_sheet(args.sheet, illustrations)
    print(json.dumps(dict(status="scored", ocr=metadata, seeds=SEEDS, summary=summarize(rows), cases=rows), indent=2))
