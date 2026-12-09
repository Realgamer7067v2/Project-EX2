"""On-disk station profiles with compatibility for the first Workbench."""

import json
import tempfile
from dataclasses import asdict, replace

import cv2
import numpy as np

from factory import CountingLine
from vision import CustomClass, Reference


def decode_image(payload):
    data = np.frombuffer(bytes.fromhex(payload), np.uint8)
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("A saved example crop is invalid.")
    return decoded


def encode_image(image):
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Could not encode the selected example.")
    return jpeg.tobytes().hex()


def decode_references(items):
    return [
        Reference(decode_image(item["jpeg_hex"]), item["frame_width"],
                  decode_image(item["context_hex"]) if "context_hex" in item else None,
                  tuple(item["prompt_box"]) if "prompt_box" in item else None)
        for item in items
    ]


def encode_references(references):
    items = []
    for reference in references:
        item = {"frame_width": reference.frame_width, "jpeg_hex": encode_image(reference.crop)}
        if reference.context is not None and reference.prompt_box is not None:
            item.update(context_hex=encode_image(reference.context), prompt_box=reference.prompt_box)
        items.append(item)
    return items


class Profile:
    def __init__(self, path):
        self.path = path
        self.groups = {}
        self.revision = 0
        self.roi = None
        self.line = None
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for group in data["classes"]:
                self.groups[group["name"]] = CustomClass(
                    group["name"], group["threshold"], decode_references(group["references"]),
                    decode_references(group.get("negatives", [])), group.get("visual_threshold", 0.30))
            if data.get("roi") is not None:
                self.roi = tuple(data["roi"])
            if data.get("line") is not None:
                line = data["line"]
                self.line = CountingLine(tuple(line["a"]), tuple(line["b"]), line["direction"])

    def save(self, groups, roi, line):
        entries = [{"name": group.name, "threshold": group.threshold,
                    "visual_threshold": group.visual_threshold,
                    "references": encode_references(group.references),
                    "negatives": encode_references(group.negatives)}
                   for group in groups.values()]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                         delete=False) as file:
            temp = self.path.parent / file.name
            json.dump({"classes": entries, "roi": roi, "line": asdict(line) if line else None}, file)
        try:
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
        self.groups, self.roi, self.line = groups, roi, line
        self.revision += 1

    def add(self, name, reference, negative=False):
        if negative and name not in self.groups:
            raise ValueError("Choose an existing class for a wrong-part example.")
        group = self.groups.get(name, CustomClass(name, 0.76, []))
        samples = group.negatives if negative else group.references
        if len(samples) >= 5 or (name not in self.groups and len(self.groups) >= 8):
            raise ValueError("Use up to eight classes and five examples of each kind per class.")
        field = "negatives" if negative else "references"
        new = replace(group, **{field: samples + [reference]})
        self.save({**self.groups, name: new}, self.roi, self.line)

    def update_threshold(self, name, threshold, mode):
        field = "visual_threshold" if mode == "visual" else "threshold"
        group = replace(self.groups[name], **{field: threshold})
        self.save({**self.groups, name: group}, self.roi, self.line)

    def remove(self, name):
        self.save({key: value for key, value in self.groups.items() if key != name}, self.roi, self.line)

    def describe(self):
        return [{"name": g.name, "examples": len(g.references), "negatives": len(g.negatives),
                 "threshold": g.threshold, "visual_threshold": g.visual_threshold}
                for g in self.groups.values()]
