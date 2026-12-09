"use strict";

const byId = (id) => document.getElementById(id);
const img = byId("frame");
const box = byId("selection");
const imageLayer = byId("image-layer");
const exampleForm = byId("example-form");
let state = null;
let session = -1;
let shown = -1;
let imageUrl = null;
let editing = false;
let tool = "match";
let benchmarkSignature = "";
let freezing = false;
let start = null;
let roi = null;
let signature = "";
let knownStatus = "";
let pendingNotice;

async function request(url, method = "GET", data = undefined) {
  const init = {method, cache: "no-store"};
  if (data instanceof FormData) {
    init.body = data;
  } else if (data !== undefined) {
    init.headers = {"Content-Type": "application/json"};
    init.body = JSON.stringify(data);
  }
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The request could not be completed.");
  }
  return response.status === 204 ? null : response.json();
}

function tell(text) {
  clearTimeout(pendingNotice);
  const notice = byId("notice");
  notice.textContent = text;
  notice.hidden = false;
  pendingNotice = setTimeout(() => { notice.hidden = true; }, 5200);
}

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function renderGroups(groups, mode) {
  const key = JSON.stringify([groups, mode]);
  if (key === signature) return;
  signature = key;
  const container = byId("classes");
  const suggestions = byId("class-names");
  byId("class-total").textContent = groups.length;
  container.replaceChildren();
  suggestions.replaceChildren();

  if (!groups.length) {
    const empty = node("p", undefined, "empty");
    empty.append("Use ", node("strong", "Add example"), " to name an object and find others that look like it.");
    container.append(empty);
  }
  for (const group of groups) {
    const option = node("option");
    option.value = group.name;
    suggestions.append(option);
    const card = node("div", undefined, "class-item");
    const main = node("div", undefined, "class-head");
    const count = node("small");
    count.dataset.visibleClass = group.name;
    main.append(node("span", group.name, "class-name"), count);
    const examples = node("p", `${group.examples} match · ${group.negatives} wrong`, "class-meta");
    const controls = node("div", undefined, "class-controls");
    const threshold = mode === "visual" ? group.visual_threshold : group.threshold;
    const label = node("label", `Match ${Math.round(threshold * 100)}%`);
    const slider = node("input");
    slider.type = "range"; slider.min = mode === "visual" ? 0.10 : 0.55;
    slider.max = 0.98; slider.step = 0.01;
    slider.value = threshold;
    slider.setAttribute("aria-label", `Match threshold for ${group.name}`);
    const remove = node("button", "Remove");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${group.name}`);
    slider.addEventListener("input", () => { label.textContent = `Match ${Math.round(slider.value * 100)}%`; });
    slider.addEventListener("change", () => mutate(`/api/classes/${encodeURIComponent(group.name)}`, "PATCH", {value: Number(slider.value), mode}));
    remove.addEventListener("click", () => {
      if (window.confirm(`Remove ${group.name} and its saved examples?`)) {
        mutate(`/api/classes/${encodeURIComponent(group.name)}`, "DELETE");
      }
    });
    controls.append(label, slider, remove);
    card.append(main, examples, controls);
    container.append(card);
  }
}

function renderEvents() {
  if (!state) return;
  const source = state.events;
  const filter = byId("event-filter").value;
  const key = `${session}/${filter}/${source.length}/${source.at(-1)?.at ?? 0}`;
  if (byId("events").dataset.key === key) return;
  byId("events").dataset.key = key;
  const body = byId("events");
  const matches = source.filter((item) => !filter || item.kind === filter || (filter === "plate" && item.kind === "plate_review")).slice().reverse();
  body.replaceChildren();
  if (!matches.length) {
    body.append(node("p", "Events appear when tracking confirms an object or plate.", "empty"));
    return;
  }
  for (const item of matches) {
    const row = node("div", undefined, "event-row");
    const marker = node("span", "", `event-mark ${item.kind}`);
    const label = item.kind === "plate_review"
      ? `Needs review · ${item.recovery_candidate} (#${item.plate_track_id})`
      : item.kind === "plate"
      ? (item.plate || (item.recovery_candidate ? `Needs review · ${item.recovery_candidate}` : "Unreadable plate"))
      : `${item.label} #${item.track_id}${item.kind === "crossing" ? ` · crossing ${item.count}` : ""}`;
    const stamp = node("time", new Date(item.at * 1000).toLocaleTimeString());
    row.append(marker, node("span", label), stamp);
    body.append(row);
  }
}

function renderBenchmark(data) {
  const job = data.comparison;
  byId("benchmark-start").disabled = data.kind === "live" || job.status === "running";
  byId("benchmark-labels").disabled = data.kind !== "video" || job.status === "running";
  byId("benchmark-cancel").hidden = job.status !== "running";
  byId("benchmark-cancel").disabled = Boolean(job.cancelling);
  const key = JSON.stringify([job, data.kind, data.visual_available]);
  if (key === benchmarkSignature) return;
  benchmarkSignature = key;
  const notes = {
    idle: data.kind === "live" ? "Open a recorded clip to benchmark the detector."
      : data.kind === "demo" ? "Compare on the built-in conveyor with known parts and counts."
      : "Add ground-truth labels to score misses and wrong matches.",
    running: job.cancelling ? "Stopping benchmark…" : `Comparing ${job.source}. Inference is paused while the preview stays active.`,
    cancelled: "Benchmark cancelled.",
    done: `Compared ${job.source}.`,
    error: job.message,
  };
  byId("benchmark-status").textContent = notes[job.status] || "";
  const result = byId("benchmark-results");
  result.replaceChildren();
  if (job.status !== "done") return;
  const modes = Object.values(job.results);
  for (const mode of modes) {
    if (mode.error) result.append(node("p", `${mode.mode}: ${mode.error}`, "empty"));
  }
  const fields = [
    ["Frames replayed", "frames"], ["Detector p95", "processing_p95_ms", " ms"],
    ["Confirmed tracks", "confirmed_tracks"], ["Counted crossings", "crossings"],
    ["Per-frame misses", "frame_misses"], ["Per-frame wrong matches", "frame_wrong_matches"],
    ["Distinct objects missed", "objects_missed"], ["First visible to confirmed p95", "first_visible_to_confirmed_p95_ms", " ms"],
    ["Expected crossings", "expected_crossings"], ["Missed crossings", "missed_crossings"],
    ["Double counts", "double_counts"], ["Other crossing events", "other_crossing_events"],
  ];
  const table = node("table");
  const head = node("thead"), columns = node("tr");
  for (const name of ["Metric", ...modes.map(mode => mode.mode === "template" ? "Template" : "Visual examples")]) {
    const heading = node("th", name);
    heading.scope = "col";
    columns.append(heading);
  }
  head.append(columns);
  const body = node("tbody");
  for (const [label, field, suffix = ""] of fields) {
    if (!modes.some(mode => field in mode)) continue;
    const row = node("tr");
    const heading = node("th", label);
    heading.scope = "row";
    row.append(heading);
    for (const mode of modes) {
      const value = mode[field];
      const display = value == null ? "—" : typeof value === "object"
        ? Object.values(value).reduce((a, b) => a + b, 0) : `${value}${suffix}`;
      row.append(node("td", display));
    }
    body.append(row);
  }
  table.append(head, body);
  result.append(table);
}

function syncAnnotationButtons() {
  const locked = shown < 0 || editing || freezing;
  for (const id of ["freeze", "set-roi", "set-line"]) byId(id).disabled = locked;
  byId("wrong").disabled = locked || !state?.classes.length;
}

function sync(data) {
  if (!data || data.session < session) return;
  if (data.session !== session) {
    session = data.session;
    shown = -1;
    img.hidden = true;
    byId("frame-placeholder").hidden = false;
    byId("freeze").disabled = true;
    stopEditing();
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = null;
  }
  state = data;
  byId("source-name").textContent = data.source;
  const detail = data.message ? `${data.status} · ${data.message}` : data.status;
  if (knownStatus !== detail) byId("source-status").textContent = detail;
  knownStatus = detail;
  byId("source-dot").classList.toggle("running", data.status === "Running");
  byId("source-dot").classList.toggle("error", data.status === "Source error");
  byId("device").textContent = data.device === "cuda" ? "CUDA · local" : "CPU · local";
  for (const layer of ["general", "custom", "plates"]) byId(`layer-${layer}`).checked = data.settings[layer];
  byId("show-other").checked = data.settings.other;
  byId("show-other").disabled = !data.settings.focus || !data.settings.general;
  byId("focus-class").value = data.settings.focus;
  byId("focus-class").disabled = !data.settings.general;
  const errors = Object.entries(data.layer_errors).map(([layer, message]) => `${layer}: ${message}`);
  byId("shift-export").hidden = !data.shift_totals_enabled;
  if (data.shift_totals_error) errors.push(data.shift_totals_error);
  byId("layer-errors").hidden = errors.length === 0;
  byId("layer-errors").textContent = errors.join(" · ");

  const stats = data.stats;
  const sum = (counts) => Object.values(counts || {}).reduce((a, b) => a + b, 0);
  byId("count-general").textContent = sum(stats.active_general);
  byId("count-custom").textContent = sum(stats.active_custom);
  byId("count-plates").textContent = stats.plate_count ?? 0;
  byId("frame-metrics").textContent = stats.frame
    ? `Preview ${stats.preview_ms} ms${stats.custom_ms == null ? "" : ` · Custom ${stats.custom_ms} ms`}`
    : "—";
  byId("line-count").textContent = sum(stats.crossings);
  byId("line-detail").textContent = data.line
    ? Object.entries(stats.crossings || {}).map(([name, count]) => `${name} ${count}`).join(" · ") || "Waiting for a part to cross."
    : "Draw a line across the belt to count passing parts.";
  byId("clear-line").hidden = !data.line;
  byId("clear-roi").hidden = !data.roi;
  byId("custom-mode").value = data.settings.custom_mode;
  byId("custom-mode").options[1].disabled = !data.visual_available;
  byId("visual-setup").hidden = data.visual_available;
  syncAnnotationButtons();
  renderGroups(data.classes, data.settings.custom_mode);
  renderBenchmark(data);
  for (const target of document.querySelectorAll("[data-visible-class]")) {
    const name = target.dataset.visibleClass;
    target.textContent = `${stats.active_custom?.[name] || 0} visible · ${stats.seen_custom?.[name] || 0} seen`;
  }
  renderEvents();
}

async function mutate(url, method, data) {
  try {
    const response = await request(url, method, data);
    sync(response);
    return response;
  } catch (error) {
    tell(error.message);
    return null;
  }
}

function stopEditing() {
  editing = false;
  start = roi = null;
  box.hidden = true;
  exampleForm.hidden = true;
  byId("viewport").classList.remove("selecting");
  byId("save-example").disabled = true;
  syncAnnotationButtons();
}

async function beginAnnotation(mode) {
  if (shown < 0 || freezing || editing) return;
  freezing = true;
  const frameAtClick = shown;
  const sessionAtClick = session;
  syncAnnotationButtons();
  try {
    const pinned = await request("/api/freeze", "POST", {frame: frameAtClick, session: sessionAtClick});
    const response = await fetch(`/api/frozen?frame=${pinned.frame}`, {cache: "no-store"});
    if (!response.ok) throw new Error("Could not load the frozen frame. Try again.");
    const url = URL.createObjectURL(await response.blob());
    if (sessionAtClick !== session) {
      URL.revokeObjectURL(url);
      return;
    }
    const previousUrl = imageUrl;
    img.src = url;
    imageUrl = url;
    shown = pinned.frame;
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    await img.decode();
    if (sessionAtClick !== session) return;
    tool = mode;
    editing = true;
    exampleForm.hidden = false;
    byId("viewport").classList.add("selecting");
    const useName = mode === "match" || mode === "wrong";
    byId("example-name").hidden = !useName;
    byId("example-name").required = useName;
    byId("line-direction").hidden = mode !== "line";
    const guidance = {
      match: "Box one matching part and name its class.",
      wrong: "Box the look-alike and enter the class it should be rejected from.",
      roi: "Draw a box around the area to search for custom parts.",
      line: "Draw across the conveyor. After saving, the line marks its − and + sides.",
    };
    byId("selection-help").textContent = guidance[mode];
    byId("save-example").textContent = useName ? "Save example" : mode === "line" ? "Save line" : "Save region";
  } catch (error) {
    tell(error.message);
  } finally {
    freezing = false;
    syncAnnotationButtons();
  }
}

for (const [id, mode] of Object.entries({"freeze": "match", "wrong": "wrong", "set-roi": "roi", "set-line": "line"})) {
  byId(id).addEventListener("click", () => beginAnnotation(mode));
}

byId("cancel-example").addEventListener("click", () => {
  stopEditing();
  request("/api/freeze", "DELETE").catch(() => {});
});

function point(event) {
  const rect = img.getBoundingClientRect();
  const clamp = (value) => Math.max(0, Math.min(1, value));
  return [clamp((event.clientX - rect.left) / rect.width),
          clamp((event.clientY - rect.top) / rect.height)];
}

function drawSelection(end) {
  box.classList.toggle("is-line", tool === "line");
  if (tool === "line") {
    const dx = (end[0] - start[0]) * img.clientWidth;
    const dy = (end[1] - start[1]) * img.clientHeight;
    Object.assign(box.style, {left: `${100 * start[0]}%`, top: `${100 * start[1]}%`,
      width: `${Math.hypot(dx, dy)}px`, transform: `rotate(${Math.atan2(dy, dx)}rad)`});
    box.hidden = false;
    return [...start, ...end];
  }
  box.style.transform = "none";
  const x = Math.min(start[0], end[0]);
  const y = Math.min(start[1], end[1]);
  const width = Math.abs(start[0] - end[0]);
  const height = Math.abs(start[1] - end[1]);
  Object.assign(box.style, {left: `${100 * x}%`, top: `${100 * y}%`, width: `${100 * width}%`, height: `${100 * height}%`});
  box.hidden = false;
  return [x, y, x + width, y + height];
}

imageLayer.addEventListener("pointerdown", (event) => {
  if (!editing || event.button !== 0) return;
  event.preventDefault();
  start = point(event);
  roi = null;
  byId("save-example").disabled = true;
  imageLayer.setPointerCapture(event.pointerId);
  drawSelection(start);
});
imageLayer.addEventListener("pointermove", (event) => {
  if (editing && start) drawSelection(point(event));
});
imageLayer.addEventListener("pointerup", (event) => {
  if (!editing || !start) return;
  const result = drawSelection(point(event));
  start = null;
  const width = (result[2] - result[0]) * img.naturalWidth;
  const height = (result[3] - result[1]) * img.naturalHeight;
  if (tool === "line" ? Math.hypot(width, height) < 22 : width < 22 || height < 22) {
    box.hidden = true;
    return;
  }
  roi = result;
  byId("save-example").disabled = false;
  if (tool === "match" || tool === "wrong") byId("example-name").focus();
});
imageLayer.addEventListener("pointercancel", () => {
  start = null;
  if (!roi) box.hidden = true;
});
exampleForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!editing || !roi) return;
  const name = byId("example-name").value.trim();
  const useName = tool === "match" || tool === "wrong";
  if (useName && !name) return;
  const submit = byId("save-example");
  submit.disabled = true;
  const response = useName
    ? await mutate("/api/examples", "POST", {name, frame: shown, roi, negative: tool === "wrong"})
    : await mutate("/api/geometry", "POST", {kind: tool, frame: shown, points: roi, direction: byId("line-direction").value});
  if (response) {
    const message = useName ? `Saved ${tool === "wrong" ? "wrong-part" : "matching"} example for ${name}.`
      : tool === "line" ? "Counting line saved." : "Search region saved.";
    byId("example-name").value = "";
    stopEditing();
    tell(message);
  } else {
    submit.disabled = false;
  }
});

byId("clear-line").addEventListener("click", () => mutate("/api/geometry/line", "DELETE"));
byId("clear-roi").addEventListener("click", () => mutate("/api/geometry/roi", "DELETE"));
byId("custom-mode").addEventListener("change", (event) => mutate("/api/settings", "PATCH", {custom_mode: event.target.value}));
byId("benchmark-cancel").addEventListener("click", () => {
  mutate("/api/benchmark", "DELETE");
});
byId("benchmark-start").addEventListener("click", async () => {
  const maxFrames = Number(byId("benchmark-frames").value);
  const file = state?.kind === "video" ? byId("benchmark-labels").files[0] : null;
  let labels = null;
  if (file) {
    if (file.size > 4 * 1024 * 1024) return tell("Use a labels file under 4 MiB.");
    try {
      labels = JSON.parse(await file.text());
    } catch {
      return tell("Could not read the labels JSON.");
    }
  }
  if (!Number.isInteger(maxFrames) || maxFrames < 12 || maxFrames > 1800) {
    return tell("Choose between 12 and 1800 frames.");
  }
  const result = await mutate("/api/benchmark", "POST", {max_frames: maxFrames, labels});
  if (result) byId("benchmark-status").scrollIntoView({block: "nearest"});
});

byId("demo").addEventListener("click", () => mutate("/api/source", "POST", {mode: "demo"}));
byId("camera").addEventListener("click", () => {
  byId("camera-form").hidden = false;
  byId("camera-address").focus();
});
byId("close-camera").addEventListener("click", () => { byId("camera-form").hidden = true; });
byId("camera-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const result = await mutate("/api/source", "POST", {mode: "camera", value: byId("camera-address").value});
  if (result) byId("camera-form").hidden = true;
});
byId("clear-uploads").addEventListener("click", async () => {
  try {
    const {removed} = await request("/api/uploads/inactive", "DELETE");
    tell(removed ? `Cleared ${removed} inactive upload(s).` : "No inactive uploads to clear.");
  } catch (error) {
    tell(error.message);
  }
});
byId("video-file").addEventListener("change", async (event) => {
  const selected = event.target.files[0];
  if (!selected) return;
  const body = new FormData();
  body.append("file", selected);
  tell(`Opening ${selected.name}…`);
  const result = await mutate("/api/upload", "POST", body);
  if (result) byId("notice").hidden = true;
  event.target.value = "";
});
for (const layer of ["general", "custom", "plates"]) {
  byId(`layer-${layer}`).addEventListener("change", (event) => {
    mutate("/api/settings", "PATCH", {[layer]: event.target.checked});
  });
}
byId("focus-class").addEventListener("change", (event) => mutate("/api/settings", "PATCH", {focus: event.target.value}));
byId("show-other").addEventListener("change", (event) => mutate("/api/settings", "PATCH", {other: event.target.checked}));
byId("event-filter").addEventListener("change", renderEvents);
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && editing) byId("cancel-example").click();
});

async function pollState() {
  try {
    sync(await request("/api/state"));
  } catch {
    byId("source-status").textContent = "Reconnecting";
  } finally {
    setTimeout(pollState, 350);
  }
}

async function pollFrame() {
  try {
    if (editing || freezing || session < 0) return;
    const currentSession = session;
    const response = await fetch(`/api/frame?after=${shown}`, {cache: "no-store"});
    if (response.status !== 200) return;
    const id = Number(response.headers.get("X-Frame-Id"));
    const blob = await response.blob();
    if (editing || freezing || currentSession !== session) return;
    const url = URL.createObjectURL(blob);
    const prepared = new Image();
    prepared.src = url;
    try {
      await prepared.decode();
    } catch {
      URL.revokeObjectURL(url);
      return;
    }
    if (editing || freezing || currentSession !== session) {
      URL.revokeObjectURL(url);
      return;
    }
    img.src = url;
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = url;
    shown = id;
    img.hidden = false;
    byId("frame-placeholder").hidden = true;
    syncAnnotationButtons();
  } catch {
    // The state poll surfaces connection errors while the image retries.
  } finally {
    setTimeout(pollFrame, editing ? 120 : 45);
  }
}

request("/api/labels").then((labels) => {
  for (const label of labels) {
    const option = node("option", label);
    option.value = label;
    byId("focus-class").append(option);
  }
}).catch(() => {});
pollState();
pollFrame();
