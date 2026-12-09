#!/usr/bin/env python3
"""Run the optional YOLOE model in its own Python environment."""

import argparse
import base64
from collections import OrderedDict
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt"
WEIGHTS_HASH = "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654"


def weight_path():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vision-workbench"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "yoloe-26s-seg.pt"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_HASH:
        return path
    with urlopen(WEIGHTS_URL, timeout=30) as response:
        weights = response.read(36 * 1024 * 1024)
    if hashlib.sha256(weights).hexdigest() != WEIGHTS_HASH:
        raise RuntimeError("YOLOE checkpoint checksum failed.")
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
        file.write(weights)
        temp = Path(file.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def serve(args, output):
    try:
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLOE
    except ImportError as error:
        print(json.dumps({"error": f"Install the optional visual runtime. {error}"}), file=output, flush=True)
        return
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = None
    cache = OrderedDict()
    options = {"device": args.device, "imgsz": args.size, "conf": 0.10,
               "verbose": False, "save": False, "max_det": 120, "agnostic_nms": False}

    def image_from(payload):
        image = cv2.imdecode(np.frombuffer(base64.b64decode(payload), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Visual worker received an invalid image.")
        return image

    for line in sys.stdin:
        try:
            data = json.loads(line)
            if model is None:
                if args.device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("This visual Python environment has no working CUDA PyTorch.")
                model = YOLOE(args.weights or weight_path(), verbose=False)
            if data["op"] == "configure":
                features = [[] for _ in range(data["classes"])]
                for example in data["examples"]:
                    key = example["id"]
                    if key not in cache:
                        image = image_from(example["image"])
                        prompts = {"bboxes": np.asarray([example["box"]], dtype=np.float32),
                                   "cls": np.asarray([0], dtype=int)}
                        model.predict(image, refer_image=image, visual_prompts=prompts, **options)
                        embedding = model.model.pe[0, 0].detach().float()
                        cache[key] = torch.nn.functional.normalize(embedding, dim=0)
                    cache.move_to_end(key)
                    features[example["class"]].append(cache[key])
                while len(cache) > 96:
                    cache.popitem(last=False)
                means = torch.stack([torch.stack(group).mean(dim=0) for group in features])
                embeddings = torch.nn.functional.normalize(means, dim=-1).unsqueeze(0)
                model.set_classes([f"object{i}" for i in range(len(features))], embeddings)
                reply = {"ready": True}
            elif data["op"] == "detect":
                boxes = model.predict(image_from(data["image"]), **options)[0].boxes
                classes = boxes.cls.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                coords = boxes.xyxy.cpu().tolist()
                reply = {"detections": [[int(label), float(score), *coord]
                                        for label, score, coord in zip(classes, scores, coords)]}
            else:
                raise ValueError("Unknown visual worker operation.")
        except Exception as error:
            reply = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--weights", type=Path)
    options = parser.parse_args()
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(options, protocol)
