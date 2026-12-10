# Vision Workbench

Local vehicle number plate recognition from a recorded video or camera.
Inspect previews and plate decisions in a browser, export JSONL, or trace a
confirmed offline read to the original frames that contributed to it.

## Five-minute CPU setup

Use Python 3.12 and FFmpeg-compatible video files. From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt onnxruntime==1.24.4
.venv/bin/python workbench.py --device cpu
```

Open **http://127.0.0.1:8765/**. The synthetic plate preview works without
model files. It shows generated pixels with OCR off. Choose **Open video**
to read a recording, or enter a USB camera index such as `0` or an
authorized RTSP/HTTP stream and choose **Connect camera**. A browser upload
runs once unless **Loop video** is selected. **Freeze preview** holds a
local image and **Resume preview** returns to the latest frame. Export
recent raw decisions as JSONL. Review candidates appear separately from
confirmed reads and background candidates stay out of the raw event export.

Select **Analyze every frame** before opening a recording when a plate
is only clear for a few frames. Analysis runs once at inference pace,
shows the number of processed frames, and records vote indices and crop
digests on confirmed reads. Keep the original recording if you need to
export that evidence later. Camera and ordinary uploads still prioritize
a current preview. Cancel analysis or switch sources to abandon it.

Analysis is limited to 250 MiB per upload, 3,600 frames, 120 seconds of
source time, about two megapixels per frame, and 180 seconds elapsed.
Cancellation takes effect after the current native decode or inference
call returns. A limit or early decode failure is shown separately from
completion. The JSONL retains the latest 200 decisions.

The first real recognition run can download its detection and OCR models.
See the [Open Image Models detector reference](https://ankandrew.github.io/open-image-models/latest/reference/)
and [FastPlateOCR model zoo](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/).
Check the package and selected checkpoint licenses for your use and any
redistribution. The repository includes no weights.

## Measured plate replay

The replay presents two deterministic generated cases with recorded CPU
OCR, exact crop stepping, seeking and slow playback. Use the case buttons
to switch directly between recovery and severe smear. It works without
camera access, a model cache, or inference once the bundle exists.

To prepare the bundle, place the official CCT ONNX and YAML files together.
The exporter verifies both pinned file hashes before using them.

```sh
.venv/bin/python export_measured_plate_replay.py ./replay-bundle --model-dir /path/to/cct-files
.venv/bin/python workbench.py --replay-only --measured-plate-replay ./replay-bundle
```

Open **http://127.0.0.1:8765/**. The replay-only form requires loopback and
does not start station routes. An invalid or missing bundle reports
unavailable. For a station with a replay link, omit `--replay-only`.

## Trace the votes behind a confirmed replay read

Run the offline CLI for sequential decoding and reproducible evidence:

```sh
.venv/bin/python plate_poc.py --video clip.mp4 --device cpu --plates-only \
  --vote-evidence --plate-diagnostics > events.jsonl
.venv/bin/python export_plate_vote_crops.py --video clip.mp4 --events events.jsonl \
  --track-id 1 --output ./vote-crops
.venv/bin/python export_plate_vote_clip.py --video clip.mp4 --events events.jsonl \
  --track-id 1 --output ./review.mp4
```

Replace `1` with the confirmed `plate_track_id` to inspect. The exporters
require the original video and new destinations. They verify recorded
BGR pixel digests before producing output. The MP4 is video-only at fixed
30 fps and boxes only the frames that voted. Digest agreement covers listed
crop pixels. OCR correctness and source authenticity still need independent review.
Ordinary dashboard JSONL does not carry vote evidence. JSONL from
**Analyze every frame** also works with the offline evidence exporters.

## NVIDIA and Docker

The CPU workflow and localhost browser were tested. The Compose targets
are provided for CPU and NVIDIA with hardware validation pending.

```sh
docker compose up --build
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

Use the first command for CPU. The second needs a compatible NVIDIA driver,
Docker Compose and the NVIDIA Container Toolkit. The host publishes port
8765 on loopback. The named volume holds model caches. The USB override in
`compose.usb.yaml` requires the camera device and its host group ID. For a
host CUDA environment, install the matching `onnxruntime-gpu[cuda,cudnn]`
runtime in place of the CPU wheel and run the device check first.

## Troubleshooting and privacy

- Run `.venv/bin/python workbench.py --preflight --device cpu --video clip.mp4`
  to probe the ONNX provider and first video frame.
- For a decode error, try an H.264 MP4 or check camera permissions and
  reachability. Switch back to the test preview to isolate source problems.
- For replay unavailable, regenerate the bundle and restart. A moved,
  modified, or incomplete bundle can fail validation.
- Use authorized sources and keep the server on loopback. Uploaded clips
  are temporary. **Clear inactive uploads** keeps the current or in-use
  clip, and normal shutdown removes the app's temporary directory. Local
  source files are left in place. Saved exports can contain plate strings
  and original pixels.

See [technical notes and tests](TECHNICAL.md) and [exhibition slides](ppt.md).
