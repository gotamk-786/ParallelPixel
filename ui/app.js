"use strict";

const element = (id) => document.getElementById(id);
const control = {
  form: element("controls"),
  upload: element("upload"),
  drop: element("drop"),
  sample: element("sample"),
  filter: element("filter"),
  ranks: element("ranks"),
  threads: element("threads"),
  run: element("run"),
  benchmark: element("benchmark-run"),
};
const filterInfo = {
  blur: "Smooths details by averaging neighboring pixels.",
  edge: "Highlights outlines where brightness changes sharply.",
  sharpen: "Makes edges and fine details more pronounced.",
};
const state = { source: null, sourceUrl: null, result: null, cpus: 0, busy: false };
const modeButtons = document.querySelectorAll(".view-switch button");

function showStatus(message = "", error = false) {
  const status = element("status");
  status.hidden = !message;
  status.textContent = message;
  status.dataset.error = String(error);
}

function updateControls() {
  control.run.disabled = state.busy || !state.source;
  control.benchmark.disabled = control.run.disabled;
  for (const input of [control.upload, control.sample, control.filter, control.ranks, control.threads]) {
    input.disabled = state.busy;
  }
  control.run.textContent = state.busy ? "Working…" : "Run comparison";
}

function setBusy(busy) {
  state.busy = busy;
  updateControls();
}

function clearResult() {
  state.result = null;
  element("partition-results").hidden = true;
  element("timing-results").hidden = true;
  element("match").hidden = true;
  element("processed").hidden = true;
  element("processed").removeAttribute("src");
  element("output-empty").hidden = false;
  element("output-empty").textContent = "Run a comparison to see the result.";
  element("preview-actions").hidden = true;
  element("download").removeAttribute("href");
  element("output-filter").textContent = "";
  for (const id of ["sequential-time", "hybrid-time", "speedup"]) element(id).textContent = "—";
  element("hybrid-workers").textContent = "MPI + OpenMP";
  element("speedup-note").textContent = "Sequential time ÷ hybrid time";
}

function refreshWorkers() {
  const workers = Number(control.ranks.value) * Number(control.threads.value);
  const note = element("worker-note");
  const cpuText = state.cpus ? " · " + state.cpus + " logical CPUs available" : "";
  note.textContent = workers + " requested workers" + cpuText;
  note.dataset.shared = String(state.cpus > 0 && workers > state.cpus);
}

function selectSource(blob, label) {
  const original = element("original");
  const previous = state.sourceUrl;
  state.source = blob;
  state.sourceUrl = URL.createObjectURL(blob);
  clearResult();
  element("benchmark-results").hidden = true;
  element("original-size").textContent = "";
  element("filename").textContent = label;
  element("filename").title = label;
  original.src = state.sourceUrl;
  original.hidden = false;
  element("original-empty").hidden = true;
  if (previous) URL.revokeObjectURL(previous);
  showStatus();
  updateControls();
}

element("original").addEventListener("load", (event) => {
  const image = event.target;
  element("original-size").textContent = image.naturalWidth + " × " + image.naturalHeight;
});
element("original").addEventListener("error", () => {
  state.source = null;
  element("filename").textContent = "No image selected";
  element("original").hidden = true;
  element("original-empty").hidden = false;
  showStatus("This image could not be previewed. Try a valid JPG or PNG file.", true);
  updateControls();
});

async function loadSample() {
  const option = control.sample.selectedOptions[0];
  if (state.busy || !option?.value) return;
  setBusy(true);
  try {
    const response = await fetch(option.value);
    if (!response.ok) throw new Error("The demo image could not be loaded.");
    const image = await response.blob();
    control.filter.value = option.dataset.filter;
    element("filter-detail").textContent = filterInfo[control.filter.value];
    selectSource(image, option.dataset.title);
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

function uploadImage(file) {
  if (!file || state.busy) return;
  if (!/\.(jpe?g|png)$/i.test(file.name) || !file.size) {
    showStatus("Choose a JPG or PNG image.", true);
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showStatus("Choose an image file up to 16 MiB.", true);
    return;
  }
  control.sample.value = "";
  selectSource(file, file.name);
}

function formatTime(seconds) {
  return seconds >= 1 ? seconds.toFixed(3) + " s" : (seconds * 1000).toFixed(2) + " ms";
}

function showOutput(mode) {
  if (!state.result) return;
  const result = state.result;
  const png = mode === "sequential" && result.sequential_png ? result.sequential_png : result.hybrid_png;
  const image = element("processed");
  image.src = "data:image/png;base64," + png;
  image.hidden = false;
  element("output-empty").hidden = true;
  element("download").href = image.src;
  element("download").download = "parallelpixel-" + result.filter + "-" + mode + ".png";
  modeButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.mode === mode)));
}

function showResult(result) {
  state.result = result;
  const match = element("match");
  match.textContent = result.matches ? "Outputs match" : "Outputs differ";
  match.dataset.match = String(result.matches);
  match.hidden = false;
  element("output-filter").textContent = control.filter.selectedOptions[0].text;
  element("preview-actions").hidden = false;
  showOutput("hybrid");
  showPartitions(result);
  showTimingBreakdown(result.hybrid);

  element("sequential-time").textContent = formatTime(result.sequential.elapsed_sec);
  element("hybrid-time").textContent = formatTime(result.hybrid.elapsed_sec);
  element("speedup").textContent = result.speedup.toFixed(2) + "×";
  const { ranks, threads_min: min, threads_max: max } = result.hybrid;
  const teams = min === max ? String(min) : min + "–" + max;
  element("hybrid-workers").textContent = ranks + " MPI " + (ranks === 1 ? "rank" : "ranks") +
    " · " + teams + " " + (min === 1 && max === 1 ? "thread" : "threads") + "/rank";
  element("speedup-note").textContent = result.speedup === 1 ? "Both times were equal" :
    result.speedup > 1 ? "Hybrid was faster on this run" : "Sequential was faster on this run";
}

function showTimingBreakdown({elapsed_sec: total, phase_rank: rank, phases_sec: phases}) {
  if (!phases) return;
  const labels = {
    setup: "Prepare buffers and rank layout",
    scatter: "Distribute image rows",
    halo: "Exchange halo rows and handle edges",
    filter: "Filter pixels with OpenMP",
    gather: "Gather processed rows",
  };
  element("timing-summary").textContent = "Single run · Rank " + rank +
    " took the longest overall · " + formatTime(total) + " total";
  const list = element("timing-phases");
  list.replaceChildren();
  for (const [phase, label] of Object.entries(labels)) {
    const seconds = phases[phase];
    const share = Math.min(100, 100 * seconds / total);
    const row = document.createElement("div");
    const name = document.createElement("dt");
    name.textContent = label;
    const value = document.createElement("dd");
    value.textContent = formatTime(seconds) + " · " + share.toFixed(1) + "%";
    const bar = document.createElement("span");
    bar.className = "timing-bar";
    bar.setAttribute("aria-hidden", "true");
    bar.style.setProperty("--phase-share", share + "%");
    row.append(name, value, bar);
    list.append(row);
  }
  element("timing-results").hidden = false;
}

function showPartitions({height, partitions, hybrid_png: image}) {
  const colors = ["#aebcff", "#b3e5d3", "#f8ce8d", "#f4bedd"];
  const map = element("partition-map");
  const legend = element("partition-legend");
  map.replaceChildren();
  legend.replaceChildren();
  const preview = document.createElement("img");
  preview.alt = "";
  preview.src = "data:image/png;base64," + image;
  map.append(preview);
  for (const {rank, start, end, halo_above: above, halo_below: below} of partitions) {
    const band = document.createElement("div");
    band.className = "rank-band";
    band.style.setProperty("--rank-color", colors[rank]);
    band.style.top = (100 * start / height) + "%";
    band.style.height = (100 * (end + 1 - start) / height) + "%";
    map.append(band);
    if (start > 0) {
      const boundary = document.createElement("div");
      boundary.className = "halo-boundary";
      boundary.style.top = band.style.top;
      map.append(boundary);
    }
    const halos = [above, below].filter((row) => row !== null);
    const item = document.createElement("li");
    item.style.setProperty("--rank-color", colors[rank]);
    item.textContent = "Rank " + rank + " · owns rows " + (start === end ? start : start + "–" + end) +
      (halos.length ? " · receives " + (halos.length === 1 ? "halo row " : "halo rows ") + halos.join(", ") : "");
    legend.append(item);
  }
  element("partition-summary").textContent = height + " image rows · row numbering starts at 0";
  element("partition-note").textContent = partitions.length === 1
    ? "A single MPI rank owns the whole image. There are no exchanges between ranks."
    : "Dashed lines mark rank boundaries. Neighbors exchange one original pixel row in each direction.";
  element("partition-results").hidden = false;
}

function showBenchmark(result) {
  element("benchmark-summary").textContent = result.width + " × " + result.height + " · " +
    control.filter.selectedOptions[0].text + " · sequential median " + formatTime(result.sequential_sec) +
    " · " + result.logical_cpus + " logical CPUs available";
  const rows = element("benchmark-rows");
  rows.replaceChildren();
  for (const config of result.configs) {
    const row = rows.insertRow();
    const workers = config.ranks * config.threads;
    const label = row.insertCell();
    label.textContent = config.ranks + " × " + config.threads;
    if (config.oversubscribed) {
      const shared = document.createElement("small");
      shared.textContent = workers + " workers sharing " + result.logical_cpus + " logical CPUs";
      label.append(shared);
    }
    row.insertCell().textContent = formatTime(config.elapsed_sec);
    row.insertCell().textContent = config.speedup.toFixed(2) + "×";
    row.insertCell().textContent = (100 * config.efficiency).toFixed(1) + "%";
    row.insertCell().textContent = config.matches ? "Exact match" : "Outputs differ";
  }
  element("benchmark-results").hidden = false;
}

control.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.busy || !state.source) return;
  const benchmarking = event.submitter === control.benchmark;
  if (benchmarking) {
    element("benchmark-results").hidden = true;
  } else {
    clearResult();
    element("output-empty").textContent = "Processing your image…";
  }
  setBusy(true);
  showStatus(benchmarking
    ? "Running five trials for each configuration. This can take a minute."
    : "Running sequential and hybrid processing…");
  const options = new URLSearchParams({
    filter: control.filter.value, ranks: control.ranks.value, threads: control.threads.value,
  });
  try {
    const endpoint = benchmarking ? "/api/benchmark?" : "/api/compare?";
    const response = await fetch(endpoint + options, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: state.source,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Comparison failed.");
    if (benchmarking) {
      showBenchmark(result);
      showStatus("Benchmark complete. See the results panel.");
    } else {
      showResult(result);
      showStatus();
    }
  } catch (error) {
    if (!benchmarking) element("output-empty").textContent = "Run a comparison to see the result.";
    showStatus(error.message, true);
  } finally {
    setBusy(false);
  }
});

control.upload.addEventListener("change", () => {
  uploadImage(control.upload.files[0]);
  control.upload.value = "";
});
control.sample.addEventListener("change", loadSample);
for (const eventName of ["dragover", "dragleave", "drop"]) {
  control.drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    control.drop.classList.toggle("dragging", eventName === "dragover" && !state.busy);
    if (eventName === "drop") uploadImage(event.dataTransfer.files[0]);
  });
}
for (const field of [control.filter, control.ranks, control.threads]) {
  field.addEventListener("change", () => {
    element("filter-detail").textContent = filterInfo[control.filter.value];
    refreshWorkers();
    clearResult();
    if (field === control.filter) element("benchmark-results").hidden = true;
    showStatus();
  });
}
modeButtons.forEach((button) => button.addEventListener("click", () => showOutput(button.dataset.mode)));

fetch("/api/info").then((response) => response.json()).then((info) => {
  state.cpus = info.logical_cpus || 0;
  refreshWorkers();
}).catch(() => refreshWorkers());

loadSample();
