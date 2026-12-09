# Vision Workbench

A local dashboard for one video source. Run general object tracking, factory exemplar tracking, and license plate OCR together or switch any layer off for a particular job. The included factory demo works offline once the Python dependencies are installed.

## Run with Docker Compose

Run these commands from the extracted folder that contains `compose.yaml` and the Dockerfile. Make sure Docker Engine is running and `docker compose version` works.

On Arch, install and start Docker first if needed:

```bash
sudo pacman -S docker docker-compose
sudo systemctl start docker
```

If your account lacks access to the Docker daemon, run the Compose commands with `sudo`.

### CPU demo

```bash
docker compose up -d --build
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The conveyor demo opens automatically. Click **Add example**, draw around one orange part, and save it. General tracking and plate OCR use CPU when enabled. The first use of each model downloads its weights.

### RTX 5060 with Visual Examples

The Linux host needs a working NVIDIA driver and [NVIDIA Container Toolkit configured for Docker](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuration). On Arch, install it if needed with `sudo pacman -S nvidia-container-toolkit`. For a standard, system-managed Docker setup, the one-time configuration is:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Then start Workbench:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

This builds the image with CUDA support and YOLOE. Open the same local URL and select **Visual examples** in the **Custom detector** menu. For a smaller CUDA image that includes general tracking, plate OCR, and Template mode, use:

```bash
WORKBENCH_GPU_TARGET=gpu docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

With a supported CPU host, `WORKBENCH_CPU_TARGET=cpu-visual docker compose up -d --build` also exposes Visual Examples.

### Video sources and persistent data

- **Open video** uploads a recorded clip through the dashboard. For an RTSP camera, choose **Connect camera** and enter a URL the host can reach. Use the camera's network IP if it has its own address.
- For a Linux USB webcam, add the optional device override. The command below uses `/dev/video0` on the host and makes it available as camera index `0` in Workbench. Set `WORKBENCH_VIDEO_DEVICE` and obtain the group ID from that device if you use a different camera node.

  ```bash
  WORKBENCH_VIDEO_GID="$(stat -c %g /dev/video0)" \
    docker compose -f compose.yaml -f compose.gpu.yaml -f compose.usb.yaml up -d --build
  ```

  Omit `-f compose.gpu.yaml` for the CPU image.
- The named `workbench-data` volume keeps the profile and downloaded models when the container is replaced. `docker compose down` preserves it. The container publishes the dashboard to the host's loopback interface. Use `WORKBENCH_PORT=8766 docker compose up -d` to publish it on a different local port.
- Check startup with `docker compose ps` and `docker compose logs -f workbench`. Use `docker compose down` to stop it.

## Start directly on the RTX 5060

Open a terminal in this folder. Use CPython 3.12 and a working NVIDIA driver. The GPU runtime below is the CUDA 12 build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'onnxruntime-gpu[cuda,cudnn]==1.24.4'
python workbench.py
```

If Arch only has a newer system Python, create the environment with `uv venv --python 3.12 --seed .venv` instead. Open **http://127.0.0.1:8765**. The app listens on loopback. The first use of each AI layer downloads its model to the local cache. The browser reports a layer error if a model or its CUDA provider cannot load. Turn that layer off and on to retry.

For CPU testing, use a separate virtual environment. Install the requirements and `onnxruntime==1.24.4` instead of the GPU wheel, then run `python workbench.py --device cpu`. Install one ONNX Runtime distribution per environment.

## Track a factory part

1. Try the built-in moving demo. Click **Add example** and drag tightly around one orange part. Avoid selecting a neighbouring part or a large area of conveyor.
2. Give it a name, such as **Mounting plate**, and choose **Save example**. Copies across the frame should receive separate IDs after they appear in two detections.
3. Add other classes with new names. Add another viewing angle or variant to a class by saving an example under its existing name. The profile supports eight custom classes and five crops per class.
4. Tune the class's match threshold if similar-looking parts are confused. Raising it is stricter. Lowering it can catch weaker matches and increase false positives.

A frozen preview lets you draw on an exact frame while capture continues. Your saved examples are written to `workbench-profile.json` in the working directory. Use `--profile path/to/another-profile.json` for a different station. The file includes the example crops. Keep the camera angle, magnification, and lighting as consistent as practical for a saved profile.

## Use a camera or clip

- **Open video** loops a local clip so you can add examples during review. The dashboard accepts files up to 250 MiB. To open a larger file directly, start with `python workbench.py --video /path/to/clip.mp4`.
- **Connect camera** accepts a USB camera index such as `0`, or a stream URL such as an RTSP URL. The laptop must be able to reach the camera.
- **General objects** detects the 80 COCO classes. Select a focus class to highlight it and optionally hide other general overlays. Those classes continue to be tracked in the background while the general layer is on.
- **Custom classes** searches for multiple copies of each saved visual example using multi-scale OpenCV matching. It suits repeatable views of parts, packaging, and fixtures. Strong pose changes, occlusion, lighting variation, or different-looking members of the same category generally need extra examples or a trained detector.
- **Plate OCR** runs the existing plate detector, multi-frame OCR agreement, and optional recovered candidate for review. The dashboard assigns plate tracks independently of general vehicle tracks. The previous standalone `plate_poc.py` still handles CLI plate tracking, including its vehicle association and optional dry-run allowlist.

**Visible** counts the currently tracked objects. A class's **seen** count increments when a new track is confirmed. An object can receive a new ID after leaving the scene or after a long occlusion, so the count represents track appearances. **Export JSONL** downloads the latest 200 events from the current source session. Video frames and event history are held in memory during tracking. Uploaded clips are temporary files removed when the app exits.

## Tune for the hardware

The default scans for general objects every three source frames, custom objects every two, and plates on every frame the plate worker can process with those layers enabled. The preview shows its own render time and the custom detector’s rolling average processing time. Use `--custom-every 1` for fast-moving parts and benchmark on the actual belt. Increase the interval or disable an unused layer if the laptop falls behind.

The Galaxy A50 experiment can start with the demo or a saved clip under ARM64 Linux using the CPU runtime. Enable one layer at a time. For plate tests, the lightweight options are `--plate-model yolo-v9-t-256-license-plate-end2end --ocr-model cct-xs-v2-global-model`. Phone camera support and performance require testing on the device.

## Upstream

- [YOLOX Nano and COCO classes](https://github.com/Megvii-BaseDetection/YOLOX)
- [Plate detection models](https://ankandrew.github.io/open-image-models/latest/reference/)
- [FastPlateOCR models](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/)
- [OpenCV multi-instance template matching](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html)

## Visual examples on the RTX 5060

Template mode still works with the base installation. For the visual model, create a separate Python environment. This keeps the dashboard's ONNX Runtime dependencies independent of the model's PyTorch dependencies.

```bash
python3.12 -m venv .venv-visual
.venv-visual/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
.venv-visual/bin/python -m pip install -r requirements-visual.txt
.venv/bin/python workbench.py --visual-python .venv-visual/bin/python
```

Use the PyTorch CPU index instead of `cu128` and pass `--visual-device cpu` to test the optional model on CPU. Then choose **Visual examples** under **Custom detector**. The first use downloads and verifies a YOLOE-S checkpoint. Visual inference runs in a separate local process and uses the saved positive crops to create prompts. The app keeps a downscaled reference frame with each positive crop. The model encodes the boxed region in context, caches the embeddings, and combines them by class. No training job is required. Use `--visual-size 480` to try a smaller detector input. The board remains usable in **Template** mode with the optional environment turned off.

The upstream checkpoint is governed by the [Ultralytics model license](https://www.ultralytics.com/license).

## Review and count parts

- **Add example** freezes a frame for you to draw a positive crop. Select the same class name for additional viewing angles.
- **Wrong part** saves a crop that should be rejected for an existing class. It adds a per-class appearance check after detection in both modes. Tight crops help it compare the same details for the positive and wrong-part examples.
- **Search region** limits only the custom detector to a rectangle, while the preview, general tracking, and plates continue to use the whole camera view.
- **Counting line** accepts a directed segment and lets you count both directions, from **− to +**, or from **+ to −**. Line crossings are counted once per confirmed custom track. Clear or redraw the line to reset the count. The display marks the two sides of the saved line.
- The tracker checks weaker detections in a second pass to recover existing IDs. Only stronger matches create tracks. Full occlusion and indistinguishable parts can still cause ID switches. The crossing total counts tracks, which can differ from the physical total when tracks fragment.

The existing profile file can be opened in either detector mode. The version here adds saved review crops, a search region, and the counting line to that file. Back up your existing profile if you plan to edit it with the previous release as well.

## Compare the same recorded clip

Choose **Run benchmark** on the dashboard. A CPU-only station runs the template detector. Starting Workbench with the optional visual environment adds a second result column. The built-in demo has generated ground truth. For your own clip, add a labels JSON file keyed by zero-based frame number. Boxes use original video pixels in `[x1, y1, x2, y2]` order. Use one persistent ID per physical object across frames.

```json
{
  "frames": {
    "0": [{"id": "part-1", "class": "Mounting plate", "box": [120, 180, 205, 245]}],
    "1": [{"id": "part-1", "class": "Mounting plate", "box": [127, 180, 212, 245]}],
    "2": []
  }
}
```

Label every relevant part on each labeled frame. Use an empty list when a labeled frame contains no relevant part. Unlisted frames still run through the tracker but do not contribute to detection accuracy. Label densely around the counting line to measure misses and double counts. For a factory decision, record a separate test clip from the one used to capture your examples.

Freeze the profile, counting line and thresholds before opening the held-out clip. Keep the profile, labels, clip checksum, frame limit and detector interval with the result. Use the same environment for timing comparisons. To save a scored CPU replay locally, run the following command from the project directory.

```bash
.venv/bin/python compare.py --video belt.mp4 --labels truth.json --profile workbench-profile.json --frames 300 --every 2 > scored.json
```

To compare both detectors, supply the visual interpreter.

```bash
.venv/bin/python compare.py --demo --visual-python .venv-visual/bin/python --frames 120
.venv/bin/python compare.py --video belt.mp4 --labels truth.json \
  --profile workbench-profile.json --visual-python .venv-visual/bin/python --frames 300
```

Scored JSON includes a `frame_errors` list with zero-based replay frames, missed label IDs and unmatched confirmed track boxes. Use these frames to check the annotations and preview around the reported error. The comparison reports per-frame misses and wrong matches at box IoU 0.5, distinct objects missed, count errors when a line and labels are available, and p95 processing time. **First visible to confirmed** uses the clip timeline and is limited by annotation spacing. **Detector p95** uses the machine's elapsed time and excludes the initial model load. For GPU timing, run the comparison on the laptop with representative video and the intended CUDA configuration.

Capture, general/plate inference, custom inference, and preview run independently using the newest available frame. The comparison temporarily pauses live inference while the preview continues. Uploaded videos and crops stay on the local workstation.

### Pilot service checks

`/health/live` reports whether the dashboard's source worker is alive.
`/health/ready` reports whether frames are arriving (or a recorded clip
completed normally); it returns 503 during a camera interruption. Layer
failures are reported separately. A live source is retried automatically with
bounded backoff. Each reconnect starts a fresh session: counts reset and no
crossing is credited across a gap in the feed.

See [Pilot acceptance](PRODUCT.md) for the regression tests and field checks.

### Durable shift totals (opt-in, one camera)

Start with a known camera and a station-specific database:

```sh
python workbench.py --device cpu --camera 0 \
    --shift-db station-a.sqlite3 --shift-timezone Asia/Kolkata
```

In Docker, pass the same flags to the Workbench entry point and keep the
database under the persistent volume (for example, `/data/station-a.sqlite3`).
Use one database per station. Shift boundaries are midnight, 08:00 and 16:00
in the configured timezone. **Shift totals CSV** exports up to 5,000 most
recent aggregate rows. Temporary clips, demo runs, other cameras, images and
plate identifiers don't enter the shift database. A reconnect preserves
earlier totals but cannot recover parts that crossed while the camera was down.

### Reproduce the synthetic holdout score

Run `.venv/bin/python -m pytest -q tests/test_cpu_benchmark.py` from this directory. The test calibrates on generated frame 0, encodes frames 30–89 as a 24 fps MJPEG clip, and replays it through the CLI and dashboard upload API. The saved [CPU score](tests/cpu_holdout_score.json) records one measured run. The test checks accuracy against that report and allows elapsed detector time to vary by host. Partial objects at the edge of this fixture are excluded from its ground truth. A confirmed box at that edge can therefore contribute to the per-frame wrong-match total even when the line count is correct.

### Station preflight

Before starting a station, run the launcher with `--preflight` and the same
device, source, profile and shift database arguments you intend to deploy.
For example, run `.venv/bin/python workbench.py --preflight --device cpu --camera 0`
with the dashboard stopped so the camera is available. Omit the source for a
demo check. The command prints JSON and exits with status 1 if any check fails.
It probes existing storage directories with temporary files and reads a single
source frame. It does not launch the dashboard, download models, or initialize
the shift database. A listed ONNX Runtime provider still needs to be verified
with actual inference on the station.

For a Compose deployment, check the Docker engine with `docker info`, then
run `docker compose run --rm workbench --preflight` using the same Compose
overlays and source arguments as the station. Create and mount any required
storage directories before running the check.

### CPU Compose smoke test

Run `python docker/smoke.py` on a workstation with Docker and the Compose
plugin. It validates the production Compose file with a temporary CPU override,
builds and starts a uniquely named project, and checks liveness, readiness and
JPEG decoding before and after container replacement. It writes a marker to
the mounted volume and reads it back from the replacement container. It
uses a dynamically assigned loopback port and removes its own containers,
volume, network and image tag on exit. Docker may retain shared build cache.

### CPU dashboard soak diagnostic

Run `PYTHONPATH=. .venv/bin/python tests/dashboard_soak.py` from the project
directory with the test dependencies installed. The default run spends 20
seconds each on the demo conveyor, a simulated camera that fails its first
open and reconnects, and a return to the demo. It runs template detection
and samples dashboard health, state and JPEG responses about 10 times per
second through the in-process HTTP test client. It uses generated frames and
a temporary profile.

The report includes time to the first sampled preview, maximum preview age,
p95 source-to-preview latency, frame counts, cache sizes, Linux process RSS
and thread counts. The number of source frames absent from the preview covers
both deliberate preview rate limiting and overwritten frames in the single
frame mailbox. It does not measure camera transport loss or browser rendering.

Workbench keeps uploaded source copies in session storage so replay and
benchmarks can finish across source changes. Each Workbench process accepts
up to 32 retained clips or 1 GiB total, with a 250 MiB limit per clip. If
session storage fills, wait for any active benchmark to finish and choose
**Clear inactive uploads**. The selected clip and clips still being decoded
are retained. Switch to the demo and allow playback to stop before clearing
if you need to release the currently selected upload.

### Lighting and lookalike holdout

Run `.venv/bin/python -m pytest -q -s tests/test_lighting_holdout.py` to
reproduce two 150-frame, 24 fps CPU template replays. Calibration uses
generated frame 0. The encoded holdouts vary brightness, apply a moving-belt
reflection in a fixed vertical strip at two intensities, and send a
two-missing-hole plate past the counting line. All clips are generated
temporarily by the test.

Each report excludes unmatched boxes overlapping a known, partially visible
edge part at IoU 0.5 from its adjusted box precision. It reports those boxes
separately. Recall uses fully visible positive labels. Crossing precision and
recall use credited ground-truth crossings, with other events and duplicates
reported separately.

The baseline counted three crossings for two true crossings in both variants
(66.7% precision, 100% recall). It matched the wrong part on 140 frames per
variant. Edge-adjusted box precision and recall were 70.89% and 96.06% with
the reflection and 70.53% and 94.37% with saturation. The stronger reflection
doubled misses during the glare interval from 6 to 12, with 8 misses outside
that interval in each run.

### Experimental CPU plate burst demo

With the base Python environment and Tesseract with English language data
available, run:

```bash
.venv/bin/python plate_burst_demo.py --sheet /tmp/plate-burst-contact-sheet.png > /tmp/plate-burst-results.json
.venv/bin/python -m pytest -q tests/test_burst_recovery.py
```

This offline prototype uses seeded, fictitious crops only. It keeps the raw
crop with the highest smoothed Laplacian variance and separately builds an
exposure-normalized, ECC-registered mean. Translation registration corrects
crop motion between frames. It does not estimate the smear that occurs
during an exposure. The oracle comparison gives a regularized horizontal
inverse filter the generator's actual smear width. Its numbers therefore
require independently known blur support and do not establish automatic
deblurring performance.

The JSON reports exact match and edit-distance CER across seven positive
bursts and includes an eighth case with identical severe blur as a control.
OCR runs on every original in time order for the vote baseline, the aligned
mean and the oracle reconstruction. The agreement field abstains without
support from both raw votes and the mean. Even agreement can be wrong, so
the experiment does not promote any string to an accepted plate ID. The
prototype runs as a separate command and has no live dashboard or worker
integration.

### Calibrated exposure experiment

Run `.venv/bin/python plate_motion_demo.py > /tmp/plate-motion-results.json`
with Tesseract installed. The generated exposures integrate 41 substeps of
the same trajectory used for the noisy timestamped center observations.
The estimator fits velocity in original-frame coordinates, then multiplies
by calibrated exposure seconds and the crop-to-source pixel ratio. It uses
the fitted direction and stability, timestamp ordering, and agreement with
separate per-frame exposure metadata to decide whether to produce an
experimental horizontal reconstruction. A consistent error in both exposure
inputs is undetectable by that metadata check.

On seed 49121, Tesseract 5.5.0 scored 0/6 exact on the best single crop
(61.11% CER) and 0/6 on the aligned mean (50.00% CER). Estimated and
oracle deblur both scored 3/6 exact (11.11% CER). The three brightness/noise
cases still yielded incorrect candidate strings. All seven unsupported
controls abstained from estimated reconstruction. This is a synthetic
calibration result. Live timestamps, exposure metadata, crop scale, and
plate-ID acceptance remain unvalidated.

### Gain and noise ablation

With Tesseract available, run both fixed splits:

```bash
.venv/bin/python plate_noise_demo.py development
.venv/bin/python plate_noise_demo.py holdout
```

Each split uses the same fictitious strings across independently generated
gain/noise conditions. The JSON includes clean unblurred OCR controls,
accepted frame counts, abstentions, and exact-match and character error rate
(CER) per condition. The two experimental comparisons are noise-adaptive
inverse regularization and explicit Otsu thresholding before OCR. They are
scored separately and are never used to choose a plate string.

On the six-string holdout with Tesseract 5.5.0, clean crops scored 5/6
exact (2.78% CER) and registration accepted all 42 frames per condition.
All six severe controls abstained from reconstruction. In the noise-only
condition, baseline, adaptive regularization and thresholding scored
25.00%, 30.56% and 30.56% CER, respectively. With gain and noise combined
they scored 11.11%, 8.33% and 16.67%. No candidate met the improvement
criterion. The adaptive option improved one combined-condition character
but introduced two additional errors in the noise-only cases. The existing
recovery settings are unchanged.

### Longer synthetic plate bursts

Run `.venv/bin/python plate_long_burst_demo.py --sheet /tmp/plate-long-burst-comparison.png > /tmp/plate-long-burst-results.json`.
The experiment keeps the OCR and inverse settings from the gain/noise baseline.
It uses three fixed seeds and 12-, 24- and 36-frame prefixes. It compares
first 7, first 12, evenly sampled 7, and seven chosen by image quality and
temporal coverage. The offline full-buffer control tries at most three
guide images. Only the shared moderate smear fixture uses deblurring with
a disclosed known kernel. The varying-smear and corrupted fixtures use the
registered mean. The identical severe-smear control is designated unsupported
by the fixture and receives diagnostic OCR only, without issuing a plate ID.

Over nine moderate cases per length, first 7 and first 12 both scored 2/9
exact (70.37% CER) at every length. Even sampling scored 3/9 at 24 and 36
frames (59.26% CER). Quality selection scored 2/9 at 24 (70.37% CER) and 4/9
at 36 (38.89% CER). At 36, it matched the full buffer's aggregate score but
produced two additional nonempty wrong reads compared with first 7. All
methods read the identical severe crops as empty. Every shared-smear method
scored 2/3 exact, while the offline full buffer alone got an exact read on
the corrupted set. These results leave frame selection experimental.

The JSON reports registration attempts, image-processing wall time excluding
OCR, retained raw crop bytes and registration input bytes. These byte counts
exclude OpenCV working memory and process overhead. Thirty-six 290×82 byte
crops occupy 836 KiB; a seven-crop registration input occupies 163 KiB.
Add frames when they provide distinct, usable observations. Repeating
the same severe smear provided no additional text evidence in this trial.

### Workbench CCT comparison

Use the project-pinned FastPlateOCR 1.1.0 environment and populate its cache
with the official global model. The benchmark checks both release file
hashes, uses exactly the CPU ONNX provider, and prints provenance in JSON.

```bash
.venv/bin/python -c 'from fast_plate_ocr.inference.hub import download_model; download_model("cct-s-v2-global-model")'
.venv/bin/python plate_long_burst_demo.py --engine cct > /tmp/plate-cct.json
.venv/bin/python plate_long_burst_demo.py --engine tesseract > /tmp/plate-tesseract.json
```

Both engines receive the same generated crops. CCT runs Workbench's
single-line crop recognition, including its polarity fallback. The report
has separate exact, nonempty wrong and blank counts. A missing or unpinned
CCT artifact produces an unavailable report and exits with status 2.

On the 36-frame synthetic window, CCT scored 6/9 exact for both first 7 and
quality-selected 7, versus 8/9 for the offline full buffer. Quality selection
improved mixed smear from 1/3 to 3/3 but reduced the corrupted set from 3/3
to 1/3. The three clean originals all read correctly. Each of the three
methods produced a wrong nonempty string on one severe control; those
controls are unsupported and all report no accepted ID. These generated
arbitrary strings do not establish accuracy on any real plate format.

### Background plate review

Run Workbench with `--background-plate-review` to move the existing
four-crop unreadable-plate fusion to a separate CPU worker. An unreadable
event appears immediately. Any later **Needs review** candidate is linked
to its source session and plate track. Review candidates are in-memory
dashboard entries and are excluded from event exports, confirmed reads
and allowlists.

The worker uses an independent one-thread OCR session from the local model
cache. At most two jobs wait behind the active job, with up to 512 KiB of
crop data per job. New jobs are dropped when the queue is full. Source
changes and shutdown discard old results. An in-progress native inference
may finish while the worker shuts down. With the flag omitted, the
existing inline recovery path is used.

### Offline plate track continuity replay

Run `.venv/bin/python plate_track_replay.py` to compare the default IoU
tracker with a short-gap motion link on generated detections. No OCR,
plate images, or live tracking paths are involved.

The offline linker requires a unique parent vehicle ID on every linked
detection. It uses two overlapping observations to establish motion,
limits the predicted gap to 100 ms, checks box size and center residual,
and starts fresh after a timestamp reset. When the parent is missing or
ambiguous, the observation is given its own ID. The replay reports separate
track fragments per synthetic car, longest uninterrupted run of same-ID
observations per car, and track IDs shared by different cars.

For each of three simulated speeds, motion linking reduced two fragments
to one and increased the longest run from three crops to six. It also
retained both opposing cars through the crossing, with zero mixed-car IDs
in the replay. Stale, missing and ambiguous parent evidence, timestamp
resets, abrupt turns, and scale jumps break the link. These controls do
not establish how often live detections supply reliable parent vehicle IDs,
or distinguish plausible motion when an ID is incorrectly reused inside the
short gate. The dashboard currently uses plates-only detection. This
experiment is isolated from confirmation votes and background recovery.

### Synthetic crop budget

Run `.venv/bin/python plate_crop_budget.py` for the 24/30/60 fps report.
The replay passes generated images and simulated box detections to the
existing plate pipeline with blank OCR and fusion disabled. Blank OCR
measures the unreadable path up to its 450 ms decision limit, so an early
confirmation could leave fewer raw calls. A separate diagnostic tracker
reuses the crop eligibility rule to count opportunities after that deadline
until the existing track ends. It excludes a simulated track if its ground
truth mixes cars. No frame pixels or synthetic car IDs appear in the report.

| FPS | Ideal crops in 450 ms | Long clean before deadline / exit | Fast pass before deadline / exit | Degraded before deadline / exit |
|---:|---:|---:|---:|---:|
| 24 | 11 | 11 / 34 | 1 / 1 | 6 / 6 |
| 30 | 14 | 14 / 42 | 1 / 1 | 7 / 20 |
| 60 | 27 | 27 / 84 | 20 / 20 | 17 / 51 |

The report counts generated decoded frames before simulated mailbox drops.
It separately counts processed frames, eligible crops and rejected small or
flat crops. The shadow total before the deadline matches the real pipeline's
raw OCR calls in each replay. These are opportunities for distinct crops,
while the existing recovery path retains at most four. A 36-crop sequence
at 30 fps needs at least 1.167 seconds from first crop to last with no skips.
The replay uses nominal timestamps and injects failures. It does not measure
camera decode, detector misses, field OCR, or real vehicle speeds.

### Wider review bursts with production fusion

With the pinned CCT model cached as described above, run
`.venv/bin/python plate_review_burst_demo.py > /tmp/plate-review-bursts.json`.
This offline experiment assumes a stable track with twelve crops available
at 30 fps before the existing deadline. It uses production color crop
quality ranking, ECC fusion and CCT reading, plus the existing 0.75 review
score threshold. It trims the weakest crops from each experimental job
until it fits the same 512 KiB cap. The four synthetic seeds cover both
140 px and 290 px plates.

Across 24 cases per cutoff, all three cutoffs yielded 16 correct review
candidates, zero wrong candidates and eight blanks. Raw OCR gave four
wrong, below-threshold reads in heavy mixed smear and four blanks in
identical severe smear at every cutoff. The remaining steady, mixed-smear,
pose/gain and corrupted cases were all correct with four crops. The heavy
mixed-smear stress condition was added after those readable cases reached
the accuracy ceiling. It did not establish a gain from collecting more.

Four crops fit every case. Both wider caps fit their full count in
12 of 24 cases; the larger crops fit six. Median fusion wall time was
2.84, 5.42 and 5.65 ms for the three cutoffs, with about 30 ms of
single-threaded CPU CCT OCR per fused crop. The synthetic corpus supplies no
evidence for widening the live worker or changing its raw decision window.

### Calibrate against lookalike parts

Freeze a separate calibration frame, draw tightly around a true part and
save it with **Add example**. Then choose **Wrong part**, draw around the
lookalike, and select the same class. Freeze an independent profile before
scoring held-out clips. Include examples of genuinely different wrong
parts if the first example fails to cover them. Compare a modest threshold
adjustment on the same labeled clips and check missed true crossings as
well as false and duplicate crossings before using the setting at a station.

Run `.venv/bin/python -m pytest -q -s tests/test_wrong_part_holdout.py`
to reproduce the generated comparison. The test calibrates through the
dashboard API, reloads the saved profiles, and evaluates five separate clips.
At the default 0.76 threshold the profile made four extra crossings. One
**Wrong part** example removed the extras in reflection, saturation and the
negative-only control, but missed a plate with the opposite holes removed.
A threshold of 0.80 alone removed all four extras in this fixture. All three
profiles credited every true crossing with zero duplicates. The one-example
result does not establish that every lookalike will be rejected. The 0.80
value is specific to these fixtures and the shipped default is unchanged.

### Compare thresholds before changing a station profile

Use the saved profile and a labeled calibration recording to compare explicit
template thresholds for one class. The command changes that class in memory
for each candidate and scores crossings across all classes in the profile.
Label every decoded frame in the comparison window, including empty lists
where no target is present, and use consistent IDs for the same physical part.

```bash
.venv/bin/python sweep_thresholds.py --profile station.json --class "Mounting plate" \
  --video calibration.mp4 --labels calibration.json --frames 150 --every 2 \
  --threshold 0.76 --threshold 0.80 > calibration-sweep.json
```

Compare the correct, false, missed and duplicate crossing counts. If a
candidate meets the station's tradeoff, run the same command on a separate
labeled validation recording with only that candidate's threshold. Values
shown here reproduce the generated comparison. With the demo setup crop, 0.80 cleared the reflection replay but still
counted one false crossing on the separate opposite-hole clip. The tool
returns results in ascending threshold order and does not rank candidates or write to the
profile. A negative-only clip can measure false crossings; its recall is
`null` because it contains no true crossings.

The limit is six candidates and 1,800 requested frames total across the
candidates. Keep the frame limit and detector interval consistent when
comparing runs on the same clip.

### Measured plate replay

Generate the versioned demonstration from the pinned CPU CCT model cache,
then opt in to serving it alongside the dashboard:

```bash
.venv/bin/python export_measured_plate_replay.py /tmp/measured-plate-replay-v1
.venv/bin/python workbench.py --device cpu --measured-plate-replay /tmp/measured-plate-replay-v1
```

Use a new output directory outside `web/`. The exporter performs a fresh
benchmarked run, verifies the OCR from the exact rendered pixels, and saves
the 72 raw crops, four computed images and checksum manifest. Open
**Measured plate replay** from the local dashboard. The gallery reads the
validated bundle without running OCR or requesting external resources.
Play steps through raw crops at the slow inspection pace of one crop every
550 ms when ready. This pacing is independent of capture time. Playback
stops at the final crop and pauses when you seek, switch cases, or hide the
tab. The seek slider, Previous/Next, the recorded-index selector, and
thumbnail buttons all reach the same exact crop. The frame label follows
the decoded image. The comparison panels are computed from the first 7 and all 36
crops respectively. The raw views are generated input crops with no OCR
measurement for individual images.

The shown mixed-smear case is seed 31051. First 7 read `FAB11DD` and full 36
read `FABIBD`, the synthetic truth. Two of nine supported 36-frame cases
improved, and this view is a chosen demonstration. The severe control is
seed 58043. Both methods returned diagnostic `7111` for truth `CJV0UU`.
It remains unreadable. Both shown cases use fusion without an oracle blur
kernel, and neither has an accepted plate ID.

To verify the gallery in a browser, install Playwright and its Chromium
runtime in the test environment, then run:

```bash
PYTHONPATH=. .venv/bin/python tests/replay_browser_smoke.py /tmp/measured-plate-replay-v1
```

The test uses sandboxed Chromium on loopback at 1440 px and 390 px. Pass
`--chromium /path/to/chromium` to use an existing executable and
`--screenshots /path/outside/the/repo` to capture the two views.

For a portable offline export, place the official `cct_s_v2_global.onnx`
and `cct_s_v2_global_plate_config.yaml` files together and pass their
directory explicitly:

```bash
.venv/bin/python export_measured_plate_replay.py /tmp/measured-plate-replay-v1 --model-dir /path/to/cct-files
```

The exporter checks both pinned hashes before starting OCR. Without the
option, it uses the existing FastPlateOCR cache. The local viewer needs
only the generated replay bundle.

### Offline affine registration experiment

With the pinned CPU CCT files available, run the fixed splits:

```bash
.venv/bin/python plate_affine_demo.py development --model-dir /path/to/cct-files
.venv/bin/python plate_affine_demo.py holdout --model-dir /path/to/cct-files
```

Existing shared, mixed, corrupted and severe controls use the full 36
crops. Shared smear retains the baseline's known 9-pixel kernel. The
mild-pose set samples 12 mixed-smear crops with signed rotation, scale
and shear. The affine candidate starts from translation ECC, allows up
to 20 additional iterations and falls back to the translation when the
refinement fails its geometry or existing residual bounds. All methods
use the same guide-selection policy. Residuals are measured against the
selected guide on valid pixels and reported only for accepted samples.

The held-out mild-pose set improved from 4/8 to 8/8 exact and from
8.33% to 0% CER. Accepted non-guide registrations rose from 32/88 to
88/88. Shared, mixed, corrupted and severe controls retained their
exact, wrong and blank totals. The severe controls still had one wrong
nonempty read and two blanks. Aggregate control CER and wrong counts did
not worsen, meeting the synthetic comparison gate. The affine candidate
remains experimental and is only invoked by this command. Replay export,
live behavior and acceptance policy use their existing paths.

### Offline plate identity contamination experiment

Run the fixed synthetic cases with the pinned CPU CCT files:

```bash
.venv/bin/python plate_contamination_demo.py --model-dir /path/to/cct-files
```

Each burst contains 12 crops. The fixture substitutes one or three
isolated crops, three consecutive tail crops, or a six-crop tail from a
different fictitious plate. Both identities use identical geometry and
matched perturbations. Two pairs differ by only one glyph. Registration
receives no identity labels. The report uses the known indices afterward to
count foreign crops admitted to the selected guide and to the blend.
Every OCR output is diagnostic, including exact reads.

Both methods read all eight clean references correctly. Each admitted
2/4 foreign crops with one isolated substitution, 6/12 with three isolated
substitutions, 6/12 with a three-crop takeover, and 18/24 with a balanced
six-crop takeover, counting any foreign guide. Each method read the
foreign plate exactly in one of four balanced takeovers. Both returned
blank on all four identical severe-blur controls. This small synthetic
experiment shows that the existing alignment checks can blend crops from
different plates even when the resulting OCR still reads the target.
It does not measure the frequency of real tracker identity switches.

### Offline temporal continuity veto

Compare the frozen four-pair development set and independent eight-pair
holdout using the same pinned CPU model:

```bash
.venv/bin/python plate_continuity_demo.py development --model-dir /path/to/cct-files
.venv/bin/python plate_continuity_demo.py holdout --model-dir /path/to/cct-files
```

The experiment reconstructs each six-crop half independently with the
bounded affine method and aligns the two results. It abstains when
registration, coverage or horizontal detail is insufficient. Otherwise it
measures the largest mean absolute difference in a 25×19 tile of the
central glyph area. The 0.12 threshold was fixed after the development
cases and before scoring the holdout. Crop metadata and OCR strings do
not enter the veto.

All eight balanced holdout takeovers abstained, including four foreign
exact reads and four correct-looking reads from mixed bursts. All 32 correct
single-identity outputs survived gain and pose controls. All eight isolated
substitution bursts passed the veto and read the target, so this method
does not verify identity continuity. All eight severe controls abstained
for insufficient detail. Median veto cost was about 65 ms on balanced
takeovers, excluding full-burst fusion and OCR. This is an offline
diagnostic. A passing veto never accepts a plate ID.

### Trace the votes behind a confirmed replay read

Enable metadata on an offline replay with `--vote-evidence`:

```bash
.venv/bin/python plate_poc.py --video clip.mp4 --device cpu --plates-only --vote-evidence > events.jsonl
```

The existing event `frame` is the decision frame. In a confirmed event,
`vote_evidence.votes` lists the actual confidence-qualified reads of the
confirmed string. Each record gives the zero-based decoded frame index,
effective replay time in milliseconds, OCR score and original-frame
`crop_xyxy` rectangle before any resizing. The rectangle includes crop
padding and clipping to the lane ROI. Coordinates are pixel edges with
right and bottom excluded, so the same source crop is
`frame[y1:y2, x1:x2]`. Decode sequentially and use the recorded index to
locate it. The time may be derived from the replay fallback and is not
a verified camera timestamp.

The first 32 vote records per track are retained. `agreeing_frames`
still reports the full vote count, and `vote_evidence.omitted` reports
how many supporting records were omitted. This feature records
metadata only. It adds nothing to unreadable or review-only results
and does not establish that the OCR string is correct. Without the
flag, the existing JSON schema is used. The flag requires `--video`.

To extract the original vote crops for one confirmed track, use the
`plate_track_id` from its event and the same original local video:

```bash
.venv/bin/python export_plate_vote_crops.py --video clip.mp4 --events events.jsonl \
  --track-id 1 --output /tmp/vote-crops
```

The exporter decodes sequentially to the last requested frame, checks each
unresized BGR crop against its recorded SHA-256, and writes only the
verified PNG crops and a manifest containing the frame indices, coordinates,
digest and omission count. It runs no OCR and saves no full frames.
Choose a new output directory. Older events without crop digests require
a fresh replay with `--vote-evidence`. A changed video or decoding backend
can fail the pixel check. Crop agreement does not authenticate the entire
video. The exporter is bounded to 32 crops, frame indices below 100,000,
1 million pixels per crop, 32 MiB of encoded PNGs and 64 MiB of JSONL.

For a short review video of the same confirmed track, run:

```bash
.venv/bin/python export_plate_vote_clip.py --video clip.mp4 --events events.jsonl \
  --track-id 1 --output /tmp/plate-review.mp4
```

The renderer uses up to 15 decoded frames before the first recorded vote
and after the last, clipped to the source boundaries. It adds boxes only
on verified vote frames, then holds the first two verified original crops
side by side for two seconds. The source frames are presented at 30 fps
in decode order without audio. This is a constant-rate review visualization
of the recorded OCR, without camera timing or whole-video authentication.
Small frames are padded without resizing the source view. The card resizes
its crops for display. Use the PNG exporter for lossless copies.

The clip allows up to 180 context-window frames and 1920×1080 source
resolution, with a 120-second processing budget checked between decoded
frames. It uses the local OpenCV MP4 encoder and publishes a complete,
playable result only after every requested crop has passed verification.
Use a new output path on a local filesystem that supports hard links.

### Diagnose unreadable plate tracks offline

Add `--plate-diagnostics` to a plate replay:

```bash
.venv/bin/python plate_poc.py --video clip.mp4 --device cpu --plates-only \
  --plate-diagnostics > diagnostic-events.jsonl
```

An unreadable plate track includes a `plate_diagnostics` object (schema
version 1). Its `finish_trigger` records the actual branch that ended the
track's decision: `deadline`, `track_expiry`, `replay_end` (including a
frame limit), or `vehicle_conflict`. The rest describes the observations
assessed before that decision:

- `too_small`, `rejected_quality`, and `ocr_attempts` add up to
  `observations_assessed`. A detection arriving at the decision deadline
  can finish a track before that observation is assessed.
- `qualifying_votes` counts frame reads that passed the existing score and
  length requirements. `distinct_qualifying_strings` counts how many
  different strings those votes supported. Recovery OCR does not vote.

Size rejects can guide a closer capture or a tighter camera view. Quality
rejects can guide a check of lighting and focus. Eligible crops with few
or conflicting votes can guide inspection of track duration and OCR
inputs. Multiple causes can occur within one track. The counters contain
no candidate text or crop pixels and apply only to tracks with detected
plate boxes. They do not identify distinct vehicles, diagnose a blur
mechanism, or establish whether any detection or OCR result was correct.

### Compare source-width gates offline

Run the paired synthetic benchmark with the pinned local CCT model and
config used by measured replay:

```bash
.venv/bin/python plate_width_benchmark.py --model-dir /path/to/pinned-cct \
  > /tmp/plate-width-report.json
```

The sweep gives the same generated frames, 30 fps timestamps and scripted
plate boxes to each policy. It tests widths of 28, 32, 39, 40, 47, 48 and
60 pixels across eight fictitious strings. Each string is reused across
widths and conditions, so the 128 target cases are not 128 independent
identities. The degraded cases combine shear, horizontal smear, sensor
noise and JPEG compression. Controls include 11 px height, one-frame
tracks, boxed distractors and scenes without boxes. The benchmark uses
the real Pipeline and single-line CPU OCR, with two matching votes, the
standard confidence and deadline, and fusion disabled.

| Minimum width | Exact / 128 targets | Wrong / 128 targets | False / 16 negatives | Abstained / 144 | Size-eligible boxes | OCR attempts | Pipeline elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 px | 29 | 0 | 0 | 115 | 128 | 75 | 3.1 s |
| 40 px | 55 | 0 | 0 | 89 | 296 | 201 | 8.1 s |
| 32 px | 71 | 1 | 0 | 72 | 424 | 307 | 12.4 s |

This run used FastPlateOCR 1.1.0 and ONNX Runtime 1.24.4. Exact reads
in clean/degraded cases were 16/13, 32/23 and 43/28 respectively
(out of 56 cases per condition). Full fixture eligibility counts all
scripted boxes at the relevant size. OCR attempts count only assessed
frames and stop once the Pipeline emits. Elapsed wall time excludes
fixture generation and model loading.

The predeclared comparison requires more exact reads, no lost exact
reads, no new incorrect confirmations and no control regressions.
40 px met that criterion on this fixture. 32 px failed it with a wrong
read on a clean 32 px crop. Zero false confirmations on this small
negative set cannot estimate field risk. The scripted boxes isolate the
crop gate and provide no evidence about detector recall, real track
continuity, or road footage performance. Production settings are unchanged.

### Evaluate later crops for offline plate review

```bash
.venv/bin/python plate_late_review_benchmark.py --model-dir /path/to/pinned-cct \
  > /tmp/plate-late-review-report.json
```

The experiment runs the normal offline plate pipeline on synthetic
frames with scripted boxes and the pinned CPU CCT. It compares the
actual decision-time fusion candidate with a separate candidate from
later frames of the same unreadable track. It leaves existing decisions
authoritative. Confirmed tracks never enter the later review path.

The 900 ms horizon gives an approaching plate time to clear the existing
48×12 px size gate while keeping the observation window finite. The first
four eligible later frames cap OCR work. The review stops at a gap over
100 ms, or if consecutive boxes change width or height outside 0.8–1.25×,
have IoU below 0.45, or move by more than a quarter of the previous width
or 35% of its height. A continuity break discards the collected evidence.
Two distinct frames must agree, with no conflicting qualified reads in
the window. These are geometric heuristics and cannot establish identity.
The horizon is an experimental observation budget, independent of the
existing decision deadline.

With six fixed fictitious strings across ten scenarios, six clear cases
confirmed normally. The remaining 54 were unreadable at decision time:

| Review method | Exact | Foreign identity | Other wrong | Abstained |
| --- | ---: | ---: | ---: | ---: |
| Decision-time fusion | 0 | 0 | 0 | 54 |
| Later direct votes | 12 | 6 | 0 | 36 |

The 12 exact candidates came from clearer late frames and gradual
approach. All six continuous-geometry one-character takeovers yielded
the foreign string. All six isolated foreign crops abstained, as did
the gap, box-jump, past-horizon, one-frame and no-detail controls.
The same identity seeds are reused across conditions. These cases expose
a specific failure mode and cannot estimate road accuracy.

The run used 54 decision-time fusion model inputs and 102 late crop
attempts. The median late observation window was 200 ms (maximum 900 ms).
Median process CPU was 54 ms for the normal finish path including fusion,
and 48 ms for late gating and OCR (maximum 313 ms). Timing excludes
synthetic frame generation and normal tracking from the late cost.
The experiment remains offline and does not promote review candidates
to confirmed results.

### Test a body-appearance veto for offline late review

```bash
.venv/bin/python plate_vehicle_context_benchmark.py --model-dir /path/to/pinned-cct \
  > /tmp/plate-vehicle-context-report.json
```

This paired synthetic experiment reuses the 48 px late-review benchmark
and pinned CPU CCT. It compares the geometry-only candidate with the
same candidate after a body-only appearance veto. The descriptor
uses an interior body patch outside an expanded plate rectangle. It
normalizes a 12×6 grid of grayscale cell averages and compares RMS
distance to the first three available reference patches at fixed fixture
indices. No plate pixels or OCR text enter this comparison. Missing,
low-contrast or unstable context causes abstention. A similar-looking
patch does not establish vehicle identity.

The threshold (0.4301 in this run) is the midpoint between the largest
same-body and smallest distinct-body distances on four calibration body
seeds. The six disjoint evaluation body seeds use the same nominal paint
and geometry, with trim differences independent of plate strings. The
approach condition adds body-patch exposure, scale and pose changes.
The indistinguishable takeover uses exactly the same body appearance
with and without a switch. Body and plate rectangles are scripted,
so this experiment provides no field evidence about body detection,
occlusion, season, lighting, or changes in viewpoint.

| Cases | Geometry-only | With appearance veto |
| --- | --- | --- |
| Same car, including exposure and pose (12) | 12 exact | 12 exact |
| Distinguishable lookalike takeover (6) | 6 foreign | 6 abstained |
| Indistinguishable takeover (6) | 6 foreign | 6 foreign |
| Missing or flat context (12) | 12 exact | 12 abstained |
| Gap or geometry break (12) | 12 abstained | 12 abstained |

Overall this was 24 exact, 12 foreign and 12 abstentions before the veto,
versus 12 exact, six foreign and 30 abstentions afterward. Neither method
produced other wrong reads on this set. The guard passed 18 cases, rejected
six for appearance mismatch and had insufficient context on 24.
Median added CPU was 1.53 ms per case (maximum 3.67 ms), including
synthetic panel construction and excluding the paired baseline OCR.
The veto is applied after OCR for this experiment, so no OCR savings
were measured. It cleared the synthetic retention target of 9/12 on
comparable positives while reducing distinguishable wrong-vehicle reads.
All indistinguishable foreign candidates survived. The experiment stays
offline and review-only.
