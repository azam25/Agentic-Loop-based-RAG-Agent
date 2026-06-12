"use strict";

// ---------- Helpers ----------
const $ = (sel) => document.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

let toastTimer = null;
function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("err", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 3600);
}

function setLoading(btn, loading) {
  const label = btn.querySelector(".btn-label");
  const spinner = btn.querySelector(".spinner");
  btn.disabled = loading;
  if (spinner) spinner.hidden = !loading;
  if (label) label.style.opacity = loading ? "0.7" : "1";
}

// Append one step to a <ol> with a staggered reveal.
function addStep(listEl, { index, name, detail, meta = [], state = "done" }, delayIndex = 0) {
  const li = document.createElement("li");
  li.className = "step" + (state === "iter" ? " is-iter" : state === "done" ? " is-done" : "");
  li.style.animationDelay = `${delayIndex * 90}ms`;

  const dot = state === "done" ? "✓" : index != null ? index : "•";
  const metaHtml = meta.length
    ? `<div class="step-meta">${meta
        .map((m) => `<span class="chip ${m.cls || ""}">${m.html}</span>`)
        .join("")}</div>`
    : "";

  li.innerHTML = `
    <span class="step-dot">${dot}</span>
    <div class="step-name">${escapeHtml(name)}</div>
    ${detail ? `<div class="step-detail">${detail}</div>` : ""}
    ${metaHtml}
  `;
  listEl.appendChild(li);
}

// ======================================================
//  STEP 1 — Knowledge base ingestion
// ======================================================
const fileInput = $("#fileInput");
const dropZone = $("#dropZone");
const fileListEl = $("#fileList");
let selectedFiles = [];

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  addFiles(e.dataTransfer.files);
});
fileInput.addEventListener("change", () => addFiles(fileInput.files));

const ALLOWED = [".txt", ".md", ".pdf"];
function addFiles(fileList) {
  for (const f of fileList) {
    const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED.includes(ext)) {
      toast(`Unsupported file type: ${f.name}`, true);
      continue;
    }
    if (!selectedFiles.some((s) => s.name === f.name && s.size === f.size)) {
      selectedFiles.push(f);
    }
  }
  renderFileList();
}

function renderFileList() {
  fileListEl.innerHTML = "";
  selectedFiles.forEach((f, i) => {
    const ext = f.name.slice(f.name.lastIndexOf(".") + 1).toUpperCase();
    const kb = (f.size / 1024).toFixed(1);
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="file-name">
        <span class="file-ext">${ext}</span>
        <span>${escapeHtml(f.name)}</span>
      </span>
      <span class="file-name">
        <span class="muted small">${kb} KB</span>
        <button class="file-remove" data-i="${i}" title="Remove">×</button>
      </span>`;
    fileListEl.appendChild(li);
  });
  fileListEl.querySelectorAll(".file-remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedFiles.splice(Number(btn.dataset.i), 1);
      renderFileList();
    });
  });
}

$("#ingestBtn").addEventListener("click", runIngest);

async function runIngest() {
  const btn = $("#ingestBtn");
  const pipeline = $("#ingestPipeline");
  const stepsEl = $("#ingestSteps");
  const resultEl = $("#ingestResult");

  setLoading(btn, true);
  pipeline.hidden = false;
  stepsEl.innerHTML = "";
  resultEl.hidden = true;
  resultEl.className = "result-banner";

  // Show a live "uploading" placeholder.
  addStep(stepsEl, {
    name: selectedFiles.length
      ? `Uploading ${selectedFiles.length} file(s)`
      : "Re-indexing existing documents",
    detail: "Sending request to the server…",
    state: "pending",
  });

  try {
    const form = new FormData();
    selectedFiles.forEach((f) => form.append("files", f));

    const res = await fetch("/ingest", { method: "POST", body: form });
    const data = await res.json();

    stepsEl.innerHTML = ""; // clear placeholder

    if (!res.ok) {
      const msg = data.error || data.message || "Ingestion failed.";
      addStep(stepsEl, { name: "Request failed", detail: escapeHtml(msg), state: "pending" });
      if (data.hint) addStep(stepsEl, { name: "Hint", detail: escapeHtml(data.hint), state: "pending" }, 1);
      resultEl.classList.add("err");
      resultEl.textContent = "⚠ " + msg;
      resultEl.hidden = false;
      toast(msg, true);
      return;
    }

    // Render each backend pipeline step with a stagger.
    const steps = data.steps || [];
    for (let i = 0; i < steps.length; i++) {
      addStep(
        stepsEl,
        { name: steps[i].name, detail: escapeHtml(steps[i].detail), state: "done" },
        i
      );
      await sleep(160);
    }

    if (data.status === "ok") {
      resultEl.classList.add("ok");
      resultEl.textContent = `✓ Index ready — ${data.chunks} chunks from ${data.files.length} file(s).`;
      resultEl.hidden = false;
      selectedFiles = [];
      renderFileList();
      toast("Knowledge base built successfully.");
    } else {
      resultEl.classList.add("err");
      resultEl.textContent = "⚠ " + (data.message || "No documents found.");
      resultEl.hidden = false;
    }
  } catch (err) {
    stepsEl.innerHTML = "";
    addStep(stepsEl, { name: "Network error", detail: escapeHtml(err.message), state: "pending" });
    toast("Could not reach the server.", true);
  } finally {
    setLoading(btn, false);
  }
}

// ======================================================
//  STEP 2 — Ask (agentic loop)
// ======================================================
$("#askBtn").addEventListener("click", runAsk);
$("#questionInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runAsk();
});

async function runAsk() {
  const query = $("#questionInput").value.trim();
  if (!query) {
    toast("Please type a question first.", true);
    return;
  }

  const btn = $("#askBtn");
  const pipeline = $("#askPipeline");
  const stepsEl = $("#askSteps");
  const answerBlock = $("#answerBlock");

  setLoading(btn, true);
  pipeline.hidden = false;
  stepsEl.innerHTML = "";
  answerBlock.hidden = true;

  addStep(stepsEl, {
    name: "Running agentic loop",
    detail: "Transforming the query and retrieving context…",
    state: "pending",
  });

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();

    stepsEl.innerHTML = "";

    if (!res.ok) {
      const msg = data.error || data.message || "Request failed.";
      addStep(stepsEl, { name: "Request failed", detail: escapeHtml(msg), state: "pending" });
      if (data.hint) addStep(stepsEl, { name: "Hint", detail: escapeHtml(data.hint), state: "pending" }, 1);
      toast(msg, true);
      return;
    }

    // Step 0: the original question.
    let d = 0;
    addStep(stepsEl, {
      name: "Receive question",
      detail: `<code>${escapeHtml(data.query)}</code>`,
      state: "done",
    }, d++);
    await sleep(160);

    // Render each loop iteration with its sub-stages.
    for (const t of data.trace || []) {
      const meta = [
        { html: `Specific matches <strong>${t.specific_relevant ?? "–"}</strong>` },
        { html: `Broader matches <strong>${t.broad_relevant ?? "–"}</strong>` },
        { html: `Added <strong>${t.relevant_chunks_added}</strong>` },
        { html: `Context pool <strong>${t.context_pool_size}</strong>` },
        t.sufficient
          ? { html: "Sufficient ✓", cls: "ok" }
          : { html: "Need more — stepping back", cls: "wait" },
      ];
      addStep(
        stepsEl,
        {
          index: t.iteration,
          name: `Iteration ${t.iteration} · transform → retrieve → grade → reflect`,
          detail: `Step-back question: <code>${escapeHtml(t.step_back_question)}</code>`,
          meta,
          state: "iter",
        },
        d++
      );
      await sleep(220);
    }

    // Final generation step.
    addStep(stepsEl, {
      name: "Generate grounded answer",
      detail: `Synthesised from ${data.sources.length} source(s) over ${data.iterations} iteration(s).`,
      state: "done",
    }, d++);
    await sleep(180);

    // Render the answer.
    $("#answerText").textContent = data.answer || "(no answer produced)";
    const srcEl = $("#answerSources");
    srcEl.innerHTML = data.sources && data.sources.length
      ? `<span class="src-label">Sources</span>` +
        data.sources.map((s) => `<span class="src-tag">${escapeHtml(s)}</span>`).join("")
      : `<span class="src-label">No sources cited</span>`;
    answerBlock.hidden = false;
    answerBlock.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    stepsEl.innerHTML = "";
    addStep(stepsEl, { name: "Network error", detail: escapeHtml(err.message), state: "pending" });
    toast("Could not reach the server.", true);
  } finally {
    setLoading(btn, false);
  }
}
