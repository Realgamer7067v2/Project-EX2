"use strict";

const el = (id) => document.getElementById(id);
const preview = el("preview");
const freeze = el("freeze");
let session;
let frame = -1;
let frozen = false;
let busy = false;
let imageURL;
let revision = 0;

async function request(path, method = "GET", data) {
  const options = {method, cache: "no-store"};
  if (data instanceof FormData) options.body = data;
  else if (data !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Request failed.");
  }
  return response;
}

function render(state) {
  if (session !== state.session) {
    session = state.session;
    frame = -1;
    frozen = false;
    preview.hidden = true;
  }
  const status = `${state.source} · ${state.status}`;
  if (el("source-status").textContent !== status) el("source-status").textContent = status;
  const ocrStatus = {
    off: "Generated preview. OCR is off until you open a video or connect a camera.",
    loading: "Loading detector and OCR…",
    ready: "Plate OCR ready.",
    unavailable: `Plate OCR unavailable. ${state.layer_errors.plates} Check the local models and device, then reopen the video or reconnect the camera to retry.`,
  }[state.ocr_status] ?? "";
  if (el("ocr-status").textContent !== ocrStatus) el("ocr-status").textContent = ocrStatus;
  el("message").textContent = state.message;
  const analysis = state.kind === "analysis";
  const total = state.stats.estimated_total;
  const count = state.stats.frame ?? 0;
  el("analysis-controls").hidden = !analysis;
  el("analysis-progress").textContent = total
    ? `${count} frames analyzed · estimated ${total} total`
    : `${count} frames analyzed`;
  el("cancel-analysis").disabled = !["Starting", "Running"].includes(state.status);
  const items = [...state.events].reverse().map((event) => {
    const row = document.createElement("li");
    const review = event.recovery_candidate;
    const label = event.status === "confirmed" ? `Confirmed read · ${event.plate}`
      : review ? `Needs review · ${review}` : "Unreadable";
    row.textContent = `${label} · track ${event.plate_track_id}`;
    return row;
  });
  el("empty").hidden = items.length > 0;
  el("events").replaceChildren(...items);
}

async function showImage(response, expectedSession, expectedRevision = revision) {
  const blob = await response.blob();
  if (session !== expectedSession || revision !== expectedRevision) return false;
  if (imageURL) URL.revokeObjectURL(imageURL);
  imageURL = URL.createObjectURL(blob);
  preview.src = imageURL;
  preview.hidden = false;
  return true;
}

async function poll() {
  if (!busy) {
    const currentRevision = revision;
    try {
      const state = await (await request("/api/state")).json();
      if (currentRevision === revision) render(state);
      if (!frozen && !busy && currentRevision === revision) {
        const current = session;
        const response = await request(`/api/frame?after=${frame}`);
        if (response.status !== 204 && !busy && session === current && currentRevision === revision) {
          if (await showImage(response, current, currentRevision)) frame = Number(response.headers.get("X-Frame-Id"));
        }
      }
    } catch (error) {
      el("message").textContent = error.message;
    }
    freeze.disabled = frame < 0;
    freeze.textContent = frozen ? "Resume preview" : "Freeze preview";
  }
  setTimeout(poll, 180);
}

async function action(operation) {
  if (busy) return;
  busy = true;
  revision++;
  el("action-status").textContent = "";
  try {
    await operation();
  } catch (error) {
    el("action-status").textContent = error.message;
  } finally {
    busy = false;
  }
}

function selectSource(mode, value = "") {
  return action(async () => render(await (await request("/api/source", "POST", {mode, value})).json()));
}

el("demo").addEventListener("click", () => selectSource("demo"));
el("camera").addEventListener("submit", (event) => {
  event.preventDefault();
  selectSource("camera", el("camera-source").value);
});
el("analyze").addEventListener("change", () => {
  const analyze = el("analyze").checked;
  if (analyze) el("loop").checked = false;
  el("loop").disabled = analyze;
});
el("cancel-analysis").addEventListener("click", () => action(async () => {
  render(await (await request(`/api/analysis?session=${session}`, "DELETE")).json());
}));
el("upload").addEventListener("submit", (event) => {
  event.preventDefault();
  action(async () => {
    const params = new URLSearchParams({loop: el("loop").checked, analyze: el("analyze").checked});
    const response = await request(`/api/upload?${params}`, "POST", new FormData(el("upload")));
    render(await response.json());
  });
});
el("clear").addEventListener("click", () => action(async () => {
  const result = await (await request("/api/uploads/inactive", "DELETE")).json();
  el("action-status").textContent = `Removed ${result.removed} inactive uploads.`;
}));
freeze.addEventListener("click", () => action(async () => {
  if (frozen) {
    await request("/api/freeze", "DELETE");
    frame = -1;
    frozen = false;
  } else {
    const result = await (await request("/api/freeze", "POST", {frame, session})).json();
    await showImage(await request(`/api/frozen?frame=${result.frame}`), session);
    frozen = true;
  }
  freeze.textContent = frozen ? "Resume preview" : "Freeze preview";
}));
poll();
