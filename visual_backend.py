"""Local subprocess adapter for the optional visual-prompt runtime."""

import base64
import hashlib
import json
import selectors
import subprocess
import time
from pathlib import Path

import cv2

from plate_poc import Box, Detection


class VisualExamples:
    def __init__(self, python, device, threads=2, size=640, weights=None, cancelled=lambda: False):
        self.command = [str(Path(python).absolute()), "-u", str(Path(__file__).with_name("visual_worker.py")),
                        "--device", device, "--threads", str(threads), "--size", str(size)]
        if weights is not None:
            self.command.extend(["--weights", str(weights)])
        self.process = None
        self.revision = None
        self.signature = None
        self.size = size
        self.cancelled = cancelled

    def request(self, payload, timeout):
        try:
            if self.process is None:
                self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                text=True, bufsize=1)
            process = self.process
            process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                deadline = time.monotonic() + timeout
                while not selector.select(min(0.20, max(0, deadline - time.monotonic()))):
                    if self.cancelled():
                        raise RuntimeError("Visual example processing stopped.")
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Visual examples timed out. Check the local model runtime.")
                reply = process.stdout.readline()
            if not reply:
                raise RuntimeError("The visual runtime exited. See the terminal for its error.")
            result = json.loads(reply)
            if "error" in result:
                raise RuntimeError(result["error"])
            return result
        except (OSError, ValueError, RuntimeError) as error:
            self.close()
            raise RuntimeError(str(error)) from error

    def configure(self, groups, revision):
        if self.revision == revision and self.process is not None:
            return
        signature = tuple((group.name, tuple(example_digest(ref) for ref in group.references))
                          for group in groups)
        if self.signature != signature or self.process is None:
            examples = []
            for index, group in enumerate(groups):
                for reference, digest in zip(group.references, signature[index][1]):
                    image, box = prompt_image(reference)
                    examples.append({"class": index, "id": digest, "box": box,
                                     "image": encode_image(image)})
            self.request({"op": "configure", "examples": examples, "classes": len(groups)}, 150)
            self.signature = signature
            self.names = [g.name for g in groups]
        self.revision = revision

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.size / max(width, height))
        canvas = (cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                             interpolation=cv2.INTER_LINEAR) if scale < 1 else frame)
        sx, sy = width / canvas.shape[1], height / canvas.shape[0]
        reply = self.request({"op": "detect", "image": encode_image(canvas)}, 45)
        found = []
        for index, score, x1, y1, x2, y2 in reply["detections"]:
            box = Box(round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)).clip(width, height)
            if box.width > 0 and box.height > 0 and 0 <= index < len(self.names):
                found.append(Detection(box, score, self.names[index]))
        return found

    def close(self):
        process, self.process = self.process, None
        self.revision = self.signature = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdin.close()
        process.stdout.close()


def prompt_image(reference):
    if reference.context is not None and reference.prompt_box is not None:
        return reference.context, reference.prompt_box
    height, width = reference.crop.shape[:2]
    pad = max(10, round(max(width, height) * 0.2))
    image = cv2.copyMakeBorder(reference.crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                               value=(114, 114, 114))
    return image, (pad, pad, pad + width, pad + height)


def example_digest(reference):
    image, box = prompt_image(reference)
    return hashlib.sha256(str((image.shape, box)).encode() + image.tobytes()).hexdigest()


def encode_image(frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not pass this frame to the visual model.")
    return base64.b64encode(data).decode("ascii")
