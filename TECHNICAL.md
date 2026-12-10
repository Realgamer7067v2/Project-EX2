# Plate pipeline and verification

Capture feeds a one-frame mailbox in the dashboard. The preview and
recognition consume the latest available frame, so a busy machine can
skip frames. The offline CLI decodes sequentially and is the appropriate
path for frame-index evidence. A camera reconnect starts a new tracking
session. The CLI also supports optional vehicle association as context
for plates. The dashboard processes plate boxes only.

**Analyze every frame** bypasses the mailbox for one uploaded file.
The existing worker runs the same sequential decoder, timestamps, plate
pipeline and evidence recording as the offline CLI. Its preview is
throttled independently of inference. Source switches and cancellation
fence publication. The temporary upload is removed when analysis exits.
Frame totals are decoder estimates and may be absent. When OpenCV reports
end of input without a usable frame count, it cannot always distinguish
clean EOF from a damaged tail. Limits and recognizable early stops do
not flush unfinished tracks. Analysis uses the offline fusion behavior
and never promotes a review candidate.

The detector provides candidate boxes. The tracker groups overlapping
observations. Crops below 48 pixels wide or 12 pixels high are skipped by
default, and a contrast/sharpness gate rejects weak crops before OCR.
FastPlateOCR scores eligible crops. The default requires two distinct
qualifying frames with the same text, no conflicting qualified text, and
a 450 ms decision deadline after the first eligible crop. A confirmed
event remains a model decision. An unresolved track can produce a fusion
candidate for review. The optional bounded CPU review worker remains
source-session fenced and never promotes candidates.

Offline diagnostics count assessed boxes, size/quality rejects, OCR
attempts and qualified votes. A separate finish trigger records why the
decision ended. This reports detected tracks and cannot diagnose
vehicles that never produced a box.

## Reproduce tests and benchmarks

```sh
.venv/bin/python -m pip install pytest httpx
VISION_REPLAY_TEST_MODEL_DIR=/path/to/cct-files .venv/bin/python -m pytest -q
.venv/bin/python plate_width_benchmark.py --model-dir /path/to/cct-files
.venv/bin/python plate_late_review_benchmark.py --model-dir /path/to/cct-files
.venv/bin/python plate_vehicle_context_benchmark.py --model-dir /path/to/cct-files
```

Some OCR tests optionally use Tesseract. The measured replay browser smoke
requires Playwright and sandboxed Chromium installed separately:

```sh
PYTHONPATH=. .venv/bin/python tests/replay_browser_smoke.py ./replay-bundle --replay-only
PYTHONPATH=. .venv/bin/python tests/replay_browser_smoke.py ./replay-bundle
```

The generated measured replay shows a selected improvement (2 of 9
supported 36-frame cases improved in that run) and an unreadable
identical-smear control. The width sweep on 128 synthetic target cases
found 29 exact at 48 px, 55 at 40 px, and 71 at 32 px with one wrong
confirmation at 32 px. The 48 px default is unchanged. The late review
experiment recovered 12 exact candidates while returning the foreign
string in all six simulated continuous-geometry takeovers. Synthetic
fixture results do not estimate field accuracy, tracking reliability,
or throughput. The body-context veto and burst experiments stay offline.

Docker users can run `python docker/smoke.py` to check the CPU container,
health, JPEG preview and cache volume when a Docker engine is available.
