"""Bounded background recovery of unreadable plate crops."""

import logging
from queue import Empty, Full, Queue
import threading

from plate_poc import CPU, Models, fuse_crops, read_crop


class CPUReader:
    recognize = Models.recognize

    def __init__(self, model):
        from fast_plate_ocr import LicensePlateRecognizer
        from fast_plate_ocr.inference.hub import AVAILABLE_ONNX_MODELS, MODEL_CACHE_DIR
        import onnxruntime as ort

        directory = MODEL_CACHE_DIR / model
        weights, config = (directory / url.rsplit("/", 1)[-1] for url in AVAILABLE_ONNX_MODELS[model])
        if not weights.is_file() or not config.is_file():
            raise FileNotFoundError("Recovery requires the existing local OCR model cache.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.ocr = LicensePlateRecognizer(
            onnx_model_path=weights, plate_config_path=config, providers=[CPU], sess_options=options)
        if self.ocr.model.get_providers() != [CPU]:
            raise RuntimeError("Expected only the CPU ONNX Runtime provider.")


class PlateReview:
    def __init__(self, reader_factory, current, publish):
        self.reader_factory = reader_factory
        self.current = current
        self.publish = publish
        self.jobs = Queue(maxsize=2)
        self.stopped = threading.Event()
        self.handoff = threading.Lock()
        self.thread = threading.Thread(target=self.run, daemon=True, name="plate-review")
        self.thread.start()

    def submit(self, session, track_id, crops, layout, min_confidence):
        if not 2 <= len(crops) <= 4 or sum(crop.image.nbytes for crop in crops) > 512 * 1024:
            return False
        with self.handoff:
            if self.stopped.is_set():
                return False
            try:
                self.jobs.put_nowait((session, track_id, crops, layout, min_confidence))
            except Full:
                return False
        return True

    def run(self):
        reader = None
        while not self.stopped.is_set():
            try:
                job = self.jobs.get(timeout=0.1)
            except Empty:
                continue
            try:
                session, track_id, crops, layout, min_confidence = job
                if self.stopped.is_set() or not self.current(session):
                    continue
                image = fuse_crops(crops)
                if image is None:
                    continue
                if reader is None:
                    reader = self.reader_factory()
                value, score = read_crop(reader, image, layout)
                if not self.stopped.is_set() and 3 <= len(value) <= 18 and score >= min_confidence:
                    self.publish(session, track_id, value, score)
            except Exception:
                logging.getLogger(__name__).warning("Background plate recovery failed.", exc_info=False)
            finally:
                self.jobs.task_done()
                # Release the job's crop references before waiting for another.
                job = crops = image = None

    def close(self):
        with self.handoff:
            self.stopped.set()
        while True:
            try:
                self.jobs.get_nowait()
            except Empty:
                break
            self.jobs.task_done()
        self.thread.join(timeout=1)
