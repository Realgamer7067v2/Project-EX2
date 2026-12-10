"use strict";

const get = (id) => document.getElementById(id);
const caseButtons = document.querySelectorAll("[data-case]");
let selectedCase = "recovery";
const framePicker = get("frame");
const imageURL = (id) => `/api/measured-replay/image/${encodeURIComponent(id)}`;
const seek = get("seek");
const play = get("play");
const previous = get("previous");
const next = get("next");
const thumbnails = get("thumbnails");
const inspectionInterval = 550;
let report;
let displayed = null;
let pending = null;
let playing = false;
let timer;

function frames() {
  return report.cases[selectedCase].raw_crops;
}

function syncControls(index, committed = true) {
  const last = frames().length - 1;
  framePicker.value = String(index);
  seek.value = String(index);
  seek.setAttribute("aria-valuetext", `Frame ${index + 1} of ${last + 1}, recorded index ${index}`);
  if (committed) {
    previous.disabled = index === 0;
    next.disabled = index === last;
  }
  play.setAttribute("aria-disabled", String(!playing && (displayed === null || displayed === last)));
}

function discardPending() {
  const request = pending;
  pending = null;
  request?.image.removeAttribute("src");
}

function setPlaying(value) {
  playing = value;
  clearTimeout(timer);
  play.textContent = value ? "Pause" : "Play";
  play.setAttribute("aria-disabled", String(!value && (displayed === null || displayed === frames().length - 1)));
}

function pause() {
  if (!playing) return;
  setPlaying(false);
  discardPending();
  syncControls(displayed);
}

const tiles = Array.from({length: 3}, () => {
  const button = document.createElement("button");
  button.type = "button";
  const image = document.createElement("img");
  image.alt = "";
  const number = document.createElement("span");
  button.append(image, number);
  button.addEventListener("click", () => {
    manualSeek(Number(button.dataset.index));
    framePicker.focus();
  });
  return {button, image, number};
});
thumbnails.append(...tiles.map(({button}) => button));
thumbnails.addEventListener("focusin", pause);

function showThumbnails(index) {
  const assets = frames();
  const start = Math.min(Math.max(index - 1, 0), assets.length - tiles.length);
  tiles.forEach(({button, image, number}, offset) => {
    const i = start + offset;
    button.dataset.index = String(i);
    button.setAttribute("aria-label", `Inspect raw crop ${i}`);
    button.setAttribute("aria-current", String(i === index));
    const src = imageURL(assets[i]);
    if (image.getAttribute("src") !== src) image.src = src;
    number.textContent = String(i);
  });
  thumbnails.hidden = false;
}

function schedule() {
  if (displayed === frames().length - 1) {
    setPlaying(false);
    return;
  }
  timer = setTimeout(() => loadFrame(displayed + 1), inspectionInterval);
}

async function loadFrame(index, focusAtBoundary = false) {
  discardPending();
  syncControls(index, false);
  get("frame-error").textContent = "";
  if (index === displayed) return;

  const image = new Image(290, 82);
  const request = {image, index};
  pending = request;
  image.src = imageURL(frames()[index]);
  try {
    await image.decode();
  } catch {
    if (pending !== request) return;
    pending = null;
    setPlaying(false);
    syncControls(displayed ?? 0);
    get("frame-error").textContent = `Recorded index ${index} could not load. Choose a frame to retry.`;
    return;
  }
  if (pending !== request) return;

  pending = null;
  const focused = document.activeElement;
  image.id = "raw";
  image.className = "raw-inspector";
  image.alt = `Generated raw crop at recorded index ${index}`;
  get("raw").replaceWith(image);
  displayed = index;
  get("frame-position").textContent = `Frame ${index + 1} of ${frames().length} · recorded index ${index}`;
  showThumbnails(index);
  syncControls(index);
  if (focusAtBoundary && ((focused === previous && previous.disabled) || (focused === next && next.disabled))) {
    framePicker.focus();
  }
  if (playing) schedule();
}

function manualSeek(index, focusAtBoundary = false) {
  pause();
  loadFrame(index, focusAtBoundary);
}

function step(offset) {
  const current = playing ? displayed : (pending?.index ?? displayed);
  const target = Math.max(0, Math.min((current ?? 0) + offset, frames().length - 1));
  manualSeek(target, true);
}

function showCase() {
  setPlaying(false);
  discardPending();
  displayed = null;
  get("raw").hidden = true;
  thumbnails.hidden = true;
  get("frame-position").textContent = "";
  const current = report.cases[selectedCase];
  get("truth").textContent = current.truth;
  const recovery = current.verdict === "review_only";
  get("verdict").textContent = recovery ? "Needs review" : "Unreadable";
  get("reason").textContent = recovery
    ? "The offline OCR matched synthetic truth. No plate ID was accepted."
    : "Every input has the same severe smear. Any OCR text is diagnostic. No plate ID was accepted.";
  for (const method of ["first7", "offline_all"]) {
    const entry = current.methods[method];
    get(method).src = imageURL(entry.asset);
    get(`${method}-ocr-label`).textContent = recovery ? "OCR candidate" : "Diagnostic OCR";
    get(`${method}-ocr`).textContent = entry.ocr || "Blank";
  }
  framePicker.replaceChildren(...current.raw_crops.map((_, index) => new Option(String(index), String(index))));
  seek.max = String(current.raw_crops.length - 1);
  loadFrame(0);
  get("selection").textContent = `Selected synthetic examples. In this run, ${report.supported_improvements} of ${report.supported_cases_searched} supported cases improved from 7 to 36 crops. This is not a real-world accuracy estimate.`;
  const fields = [
    ["Fixture and seed", `${report.fixture} · ${current.condition} · ${current.seed}`],
    ["Backend commit", report.backend_commit],
    ["OCR", `${report.ocr.engine} ${report.ocr.version} · ${report.ocr.model} · CPU ONNX Runtime ${report.ocr.onnxruntime_version}`],
    ["First 7 input indices", current.methods.first7.indices.join(", ")],
    ["Full 36 input indices", current.methods.offline_all.indices.join(", ")],
    ...Object.entries(report.ocr.sha256),
  ];
  get("provenance").replaceChildren(...fields.flatMap(([label, value]) => {
    const term = document.createElement("dt"), definition = document.createElement("dd");
    term.textContent = label;
    definition.textContent = value;
    return [term, definition];
  }));
}

for (const button of caseButtons) {
  button.addEventListener("click", () => {
    const nextCase = button.dataset.case;
    if (nextCase === selectedCase) return;
    selectedCase = nextCase;
    for (const item of caseButtons) {
      item.setAttribute("aria-pressed", String(item === button));
    }
    showCase();
  });
}
framePicker.addEventListener("change", () => manualSeek(Number(framePicker.value)));
seek.addEventListener("input", () => manualSeek(Number(seek.value)));
play.addEventListener("click", () => {
  if (playing) {
    pause();
  } else if (play.getAttribute("aria-disabled") !== "true") {
    discardPending();
    syncControls(displayed);
    setPlaying(true);
    schedule();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
previous.addEventListener("click", () => step(-1));
next.addEventListener("click", () => step(1));
previous.addEventListener("focus", pause);
next.addEventListener("focus", pause);

async function load() {
  try {
    const response = await fetch("/api/measured-replay", {cache: "no-store"});
    if (!response.ok) throw new Error("Replay unavailable");
    report = await response.json();
    if (report.schema_version !== 1) throw new Error("Unsupported replay schema");
    showCase();
    get("replay").hidden = false;
    get("status").textContent = "";
  } catch {
    get("status").textContent = "Measured replay unavailable. Generate a valid bundle and restart Workbench.";
  }
}

load();
