const els = {
  apiPill: document.getElementById("api-status-pill"),
  btnViewSkill: document.getElementById("btn-view-skill"),
  btnReassess: document.getElementById("btn-reassess"),
  skillDialog: document.getElementById("skill-dialog"),
  btnCloseSkill: document.getElementById("btn-close-skill"),
  skillPre: document.getElementById("skill-pre"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  btnBrowse: document.getElementById("btn-browse"),
  specsPills: document.getElementById("specs-pills"),
  reqList: document.getElementById("req-list"),
  progressWrap: document.getElementById("progress-wrap"),
  progressFill: document.getElementById("progress-fill"),
  progressStage: document.getElementById("progress-stage"),
  progressPct: document.getElementById("progress-pct"),
  errorBox: document.getElementById("error-box"),
  resultsSection: document.getElementById("results-section"),
  warningsContainer: document.getElementById("warnings-container"),
  videoStage: document.getElementById("video-stage"),
  video: document.getElementById("video-player"),
  canvas: document.getElementById("overlay-canvas"),
  frameHud: document.getElementById("frame-hud"),
  tapBanner: document.getElementById("tap-banner"),
  btnTapBar: document.getElementById("btn-tap-bar"),
  btnCancelTap: document.getElementById("btn-cancel-tap"),
  repTimeline: document.getElementById("rep-timeline"),
  qualityStats: document.getElementById("quality-stats"),
  sumConsistent: document.getElementById("sum-consistent"),
  sumIssues: document.getElementById("sum-issues"),
  sumCa: document.getElementById("sum-ca"),
  disclosuresBox: document.getElementById("disclosures-box"),
  filterRep: document.getElementById("filter-rep"),
  filterResult: document.getElementById("filter-result"),
  findingsList: document.getElementById("findings-list"),
  nonAssessableList: document.getElementById("non-assessable-list"),
};

const state = {
  jobId: null,
  evidence: null,
  report: null,
  pollTimer: null,
  rafId: null,
  tappingBar: false,
  layers: {
    skeleton: true,
    bar: true,
    midfoot: true,
    depth: true,
  },
};

function showError(msg) {
  els.errorBox.textContent = msg;
  els.errorBox.classList.remove("hidden");
}

function clearError() {
  els.errorBox.textContent = "";
  els.errorBox.classList.add("hidden");
}

function setProgress(pct, stage) {
  els.progressWrap.classList.remove("hidden");
  els.progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  els.progressPct.textContent = `${Math.round(pct)}%`;
  els.progressStage.textContent = stage;
}

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    if (cfg.anthropic_api_configured) {
      els.apiPill.textContent = "Claude Assessor: Active";
      els.apiPill.className = "pill green";
    } else {
      els.apiPill.textContent = "Claude API Key Missing (Deterministic Fallback)";
      els.apiPill.className = "pill amber";
    }
    els.specsPills.innerHTML = `
      <span class="pill">Formats: ${cfg.supported_formats.join(", ")}</span>
      <span class="pill">Max size: ${cfg.max_upload_mb} MB</span>
      <span class="pill">Max duration: ${cfg.max_duration_s} s</span>
    `;
    if (cfg.recording_requirements?.length) {
      els.reqList.innerHTML = cfg.recording_requirements.map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    }
  } catch {
    els.apiPill.textContent = "Backend unreachable";
    els.apiPill.className = "pill red";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Skill modal
els.btnViewSkill.addEventListener("click", async () => {
  els.skillDialog.showModal();
  try {
    const res = await fetch("/api/skill");
    const data = await res.json();
    els.skillPre.textContent = JSON.stringify(data.criteria, null, 2);
  } catch (e) {
    els.skillPre.textContent = "Failed to load skill: " + e;
  }
});
els.btnCloseSkill.addEventListener("click", () => els.skillDialog.close());

// Upload handling
els.btnBrowse.addEventListener("click", (e) => {
  e.stopPropagation();
  els.fileInput.click();
});
els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.length) {
    uploadVideo(e.dataTransfer.files[0]);
  }
});
els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files?.length) {
    uploadVideo(els.fileInput.files[0]);
    els.fileInput.value = "";
  }
});

function uploadVideo(file) {
  clearError();
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  const form = new FormData();
  form.append("file", file);

  setProgress(1, `Uploading ${file.name}...`);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/analyze");
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.min(10, Math.round((ev.loaded / ev.total) * 10));
      setProgress(pct, `Uploading ${file.name} (${(ev.loaded / 1048576).toFixed(1)} MB)...`);
    }
  };
  xhr.onload = () => {
    try {
      const body = JSON.parse(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300 && body.job_id) {
        state.jobId = body.job_id;
        pollJob(body.job_id);
      } else {
        showError(body.detail || `Upload error (${xhr.status})`);
        els.progressWrap.classList.add("hidden");
      }
    } catch {
      showError(`Unexpected server response (${xhr.status})`);
      els.progressWrap.classList.add("hidden");
    }
  };
  xhr.onerror = () => {
    showError("Network error while uploading video.");
    els.progressWrap.classList.add("hidden");
  };
  xhr.send(form);
}

async function runBrowserPipeline(file, manualTap) {
  try {
    const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
    const allowed = [".mp4", ".mov", ".webm", ".mkv", ".avi"];
    if (!allowed.includes(ext)) {
      throw new Error(`Unsupported file format '${ext}'. Supported: ${allowed.join(", ")}`);
    }
    if (file.size > 100 * 1024 * 1024) {
      throw new Error("File exceeds maximum size of 100 MB.");
    }
    setProgress(5, `Loading ${file.name} in browser...`);
    const { analyzeVideoInBrowser } = await import("/static/browser_cv.js");
    const { evidence, objectUrl, visionLlmUsage } = await analyzeVideoInBrowser(file, {
      progressCb: setProgress,
      manualTap,
      anthropicConfigured: state.anthropicConfigured,
    });

    setProgress(93, "Assessing against skill/criteria.yaml...");
    const res = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ evidence, vision_llm_usage: visionLlmUsage }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Assessment failed");

    if (state.localVideoUrl && state.localVideoUrl !== objectUrl) {
      URL.revokeObjectURL(state.localVideoUrl);
    }
    state.jobId = "browser-local";
    state.localVideoUrl = objectUrl;
    state.evidence = data.evidence;
    state.report = data.report;
    setProgress(100, "Analysis complete.");
    renderResults("browser-local", objectUrl);
  } catch (e) {
    showError(`Analysis failed: ${e.message || e}`);
    els.progressWrap.classList.add("hidden");
  }
}

function pollJob(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);

  const check = async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Status error (${res.status})`);
      }
      const data = await res.json();
      setProgress(data.progress ?? 15, data.stage ?? "Processing...");

      if (data.status === "completed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.evidence = data.evidence;
        state.report = data.report;
        renderResults(jobId);
      } else if (data.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        showError(`Analysis failed: ${data.error || "Unknown processing error"}`);
      }
    } catch (e) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      showError(e.message || "Polling failed.");
    }
  };

  check();
  state.pollTimer = setInterval(check, 700);
}

els.btnReassess.addEventListener("click", async () => {
  if (!state.jobId) return;
  els.btnReassess.disabled = true;
  els.btnReassess.textContent = "Re-evaluating...";
  try {
    let res;
    if (state.serverCv) {
      res = await fetch(`/api/jobs/${state.jobId}/reassess`, { method: "POST" });
    } else {
      res = await fetch("/api/assess", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ evidence: state.evidence }),
      });
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Re-evaluation failed");
    state.report = data.report;
    renderSummaryAndFindings();
  } catch (e) {
    showError(e.message);
  } finally {
    els.btnReassess.disabled = false;
    els.btnReassess.textContent = "Re-evaluate";
  }
});

// Layer toggles
document.querySelectorAll("[data-layer]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const k = btn.getAttribute("data-layer");
    state.layers[k] = !state.layers[k];
    btn.classList.toggle("active", state.layers[k]);
    drawCurrentFrame();
  });
});

// Tap-to-locate-bar fallback
els.btnTapBar.addEventListener("click", () => {
  if (!state.jobId) return;
  state.tappingBar = true;
  els.video.pause();
  els.videoStage.classList.add("tapping");
  els.tapBanner.classList.remove("hidden");
});

els.btnCancelTap.addEventListener("click", () => {
  state.tappingBar = false;
  els.videoStage.classList.remove("tapping");
  els.tapBanner.classList.add("hidden");
});

els.canvas.addEventListener("click", async (ev) => {
  if (!state.tappingBar || !state.jobId) return;
  const box = getRenderedVideoBox();
  if (!box) return;
  const rect = els.canvas.getBoundingClientRect();
  const cx = ev.clientX - rect.left;
  const cy = ev.clientY - rect.top;
  const xNorm = (cx - box.offsetX) / box.drawW;
  const yNorm = (cy - box.offsetY) / box.drawH;
  if (xNorm < 0 || xNorm > 1 || yNorm < 0 || yNorm > 1) return;

  const nearest = findNearestOverlay(els.video.currentTime);
  const frameNum = nearest ? nearest.frame : 0;

  state.tappingBar = false;
  els.videoStage.classList.remove("tapping");
  els.tapBanner.classList.add("hidden");

  setProgress(10, "Re-tracking barbell from manual tap...");
  if (!state.serverCv && state.lastFile) {
    await runBrowserPipeline(state.lastFile, { x_norm: xNorm, y_norm: yNorm, frame: frameNum });
    return;
  }
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/retrack-bar`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x_norm: xNorm, y_norm: yNorm, frame: frameNum }),
    });
    if (!res.ok) throw new Error("Failed to start re-tracking");
    pollJob(state.jobId);
  } catch (e) {
    showError(e.message);
  }
});

function renderResults(jobId, overrideVideoUrl = null) {
  els.resultsSection.classList.remove("hidden");
  els.btnReassess.classList.remove("hidden");

  // Load video source cleanly
  const videoUrl = overrideVideoUrl || `/api/jobs/${jobId}/video?t=${Date.now()}`;
  els.video.src = videoUrl;
  els.video.setAttribute("data-job", jobId);

  renderWarningsAndStats();
  renderRepTimeline();
  renderSummaryAndFindings();
  renderNonAssessable();
  startRenderLoop();
}

function renderWarningsAndStats() {
  const q = state.evidence.quality;
  const v = state.evidence.video;
  const meta = state.report.metadata;

  const warnHtml = (q.warnings || [])
    .map((w) => `<div class="alert warn"><strong>Notice:</strong> ${escapeHtml(w)}</div>`)
    .join("");
  els.warningsContainer.innerHTML = warnHtml;

  const svClass = q.side_view_confidence >= 0.65 ? "green" : "red";
  const barClass = q.bar_track_coverage >= 0.65 ? "green" : "amber";
  els.qualityStats.innerHTML = `
    <div class="stat-box">
      <div class="label">Reps Detected</div>
      <div class="val">${state.evidence.reps.length}</div>
    </div>
    <div class="stat-box">
      <div class="label">Side-View Conf.</div>
      <div class="val"><span class="pill ${svClass}">${(q.side_view_confidence * 100).toFixed(0)}%</span></div>
    </div>
    <div class="stat-box">
      <div class="label">Landmark Vis.</div>
      <div class="val">${(q.mean_landmark_visibility * 100).toFixed(0)}%</div>
    </div>
    <div class="stat-box">
      <div class="label">Bar Coverage</div>
      <div class="val"><span class="pill ${barClass}">${(q.bar_track_coverage * 100).toFixed(0)}%</span></div>
    </div>
    <div class="stat-box">
      <div class="label">Bar Init</div>
      <div class="val" style="font-size:0.82rem;">${escapeHtml(q.bar_init_method)}</div>
    </div>
    <div class="stat-box">
      <div class="label">Assessor / Cost</div>
      <div class="val" style="font-size:0.8rem;">${escapeHtml(meta.assessor_mode)} ($${(meta.estimated_cost_usd || 0).toFixed(4)})</div>
    </div>
  `;
}

function renderRepTimeline() {
  const reps = state.evidence.reps || [];
  if (!reps.length) {
    els.repTimeline.innerHTML = `<span class="muted" style="font-size:0.84rem;">No complete reps detected.</span>`;
    els.filterRep.innerHTML = `<option value="all">All Reps</option>`;
    return;
  }

  els.repTimeline.innerHTML = reps
    .map(
      (r) => `
      <button class="rep-chip" onclick="seekToTime(${r.bottom_s})">
        <strong>Rep ${r.rep}</strong> · Bottom ${r.bottom_s.toFixed(2)}s (frame ${r.bottom_frame})
      </button>
    `
    )
    .join("");

  els.filterRep.innerHTML =
    `<option value="all">All Reps</option>` +
    reps.map((r) => `<option value="${r.rep}">Rep ${r.rep}</option>`).join("");
}

window.seekToTime = function seekToTime(t) {
  els.video.currentTime = Math.max(0, t);
  els.video.pause();
  drawCurrentFrame();
  els.videoStage.scrollIntoView({ behavior: "smooth", block: "nearest" });
};

function renderSummaryAndFindings() {
  const rep = state.report;
  const s = rep.summary;
  els.sumConsistent.textContent = s.consistent_across_reps;
  els.sumIssues.innerHTML = (s.top_issues || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("");
  els.sumCa.textContent = s.cannot_assess_overview || "";

  const discs = rep.metadata?.disclosures || [];
  els.disclosuresBox.innerHTML = discs.length
    ? `<strong>Disclosures:</strong> ${discs.map(escapeHtml).join(" · ")}`
    : "";

  renderFilteredFindings();
}

els.filterRep.addEventListener("change", renderFilteredFindings);
els.filterResult.addEventListener("change", renderFilteredFindings);

function renderFilteredFindings() {
  const repFilter = els.filterRep.value;
  const resFilter = els.filterResult.value;
  const all = state.report?.findings || [];
  const filtered = all.filter((f) => {
    if (repFilter !== "all" && String(f.rep) !== repFilter) return false;
    if (resFilter !== "all" && f.result !== resFilter) return false;
    return true;
  });

  if (!filtered.length) {
    els.findingsList.innerHTML = `<p class="muted">No findings match the current filter.</p>`;
    return;
  }

  const labelMap = {
    meets_standard: ["Meets Standard", "green"],
    does_not_meet_standard: ["Does Not Meet", "red"],
    cannot_assess: ["Cannot Assess", "amber"],
  };

  els.findingsList.innerHTML = filtered
    .map((f) => {
      const [rLabel, rClass] = labelMap[f.result] || [f.result, ""];
      const originLabel =
        f.threshold_origin === "document"
          ? "Document Threshold"
          : f.threshold_origin === "app_defined"
          ? "App-Defined Tolerance"
          : "No Threshold in Doc";
      const kindClass = f.evidence.kind === "observed" ? "cyan" : "";

      return `
        <div class="finding-card ${escapeHtml(f.result)}">
          <div class="finding-head">
            <div>
              <div class="finding-title">Rep ${f.rep} · ${escapeHtml(f.criterion_id)}</div>
              <div class="finding-source">Source: ${escapeHtml(f.source)}</div>
            </div>
            <div class="finding-badges">
              <span class="pill ${rClass}">${rLabel}</span>
              <span class="pill ${kindClass}">${escapeHtml(f.evidence.kind)}</span>
              <span class="pill">${originLabel}</span>
            </div>
          </div>
          <div class="finding-body">
            <p>${escapeHtml(f.explanation)}</p>
            <p><strong>Feedback:</strong> ${escapeHtml(f.feedback)}</p>
            <p class="muted" style="font-size:0.8rem;"><strong>Uncertainty:</strong> ${escapeHtml(f.uncertainty)}</p>
            <div class="evidence-row">
              <button class="btn" style="padding:4px 9px; font-size:0.78rem;" onclick="seekToTime(${f.evidence.timestamp_s})">
                Seek Frame #${f.evidence.frame} (${Number(f.evidence.timestamp_s).toFixed(2)}s)
              </button>
              <span class="mono muted">${escapeHtml(f.evidence.measurement)}</span>
            </div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderNonAssessable() {
  const items = state.report?.non_assessable_from_side_view || [];
  els.nonAssessableList.innerHTML = items
    .map(
      (item) => `
      <div class="finding-card cannot_assess" style="margin-bottom:8px; padding:10px 12px;">
        <div class="finding-head">
          <div>
            <div class="finding-title" style="font-size:0.9rem;">${escapeHtml(item.id)} — ${escapeHtml(item.name)}</div>
            <div class="finding-source">${escapeHtml(item.source)}</div>
          </div>
          <span class="pill amber">Side-View Limit</span>
        </div>
        <p style="margin:6px 0 0; font-size:0.84rem;" class="muted">${escapeHtml(item.reason)}</p>
      </div>
    `
    )
    .join("");
}

// Overlay rendering synchronized with <video>
function getRenderedVideoBox() {
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (!vw || !vh) return null;
  const rect = els.video.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const scale = Math.min(rect.width / vw, rect.height / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const offsetX = (rect.width - drawW) / 2;
  const offsetY = (rect.height - drawH) / 2;
  return { rect, drawW, drawH, offsetX, offsetY };
}

function findNearestOverlay(timeSec) {
  const frames = state.evidence?.frames;
  if (!frames || !frames.length) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].timestamp_s < timeSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].timestamp_s - timeSec) < Math.abs(frames[lo].timestamp_s - timeSec)) {
    return frames[lo - 1];
  }
  return frames[lo];
}

function drawCurrentFrame() {
  if (!state.evidence) return;
  const box = getRenderedVideoBox();
  if (!box) return;

  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.round(box.rect.width * dpr);
  const targetH = Math.round(box.rect.height * dpr);
  if (els.canvas.width !== targetW || els.canvas.height !== targetH) {
    els.canvas.width = targetW;
    els.canvas.height = targetH;
  }

  const ctx = els.canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, box.rect.width, box.rect.height);

  const curTime = els.video.currentTime || 0;
  const ov = findNearestOverlay(curTime);
  if (!ov) return;

  const toPx = (nx, ny) => [box.offsetX + nx * box.drawW, box.offsetY + ny * box.drawH];

  els.frameHud.textContent =
    `Frame ${ov.frame} | ${ov.timestamp_s.toFixed(2)}s` +
    (ov.rep ? ` | Rep ${ov.rep}` : "") +
    (ov.is_bottom ? " [BOTTOM]" : "");

  // 1. Midfoot plumb line
  if (state.layers.midfoot && ov.midfoot_x != null) {
    const [mx, myBot] = toPx(ov.midfoot_x, ov.landmarks.heel?.y ?? 0.92);
    const [, myTop] = toPx(ov.midfoot_x, 0.08);
    ctx.save();
    ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(mx, myBot);
    ctx.lineTo(mx, myTop);
    ctx.stroke();
    ctx.restore();
  }

  // 2. Depth reference plane (knee horizontal line + hip marker)
  if (state.layers.depth && ov.landmarks.hip && ov.landmarks.knee) {
    const [kx, ky] = toPx(ov.landmarks.knee.x, ov.landmarks.knee.y);
    const [hx, hy] = toPx(ov.landmarks.hip.x, ov.landmarks.hip.y);
    const below = hy > ky;
    ctx.save();
    ctx.strokeStyle = below ? "rgba(16, 185, 129, 0.85)" : "rgba(245, 158, 11, 0.85)";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(Math.min(kx, hx) - 45, ky);
    ctx.lineTo(Math.max(kx, hx) + 45, ky);
    ctx.stroke();
    ctx.restore();
  }

  // 3. Skeleton & Landmarks
  if (state.layers.skeleton && ov.landmarks) {
    const pairs = [
      ["ear", "nose"],
      ["ear", "shoulder"],
      ["shoulder", "elbow"],
      ["elbow", "wrist"],
      ["shoulder", "hip"],
      ["hip", "knee"],
      ["knee", "ankle"],
      ["ankle", "heel"],
      ["heel", "foot_index"],
      ["ankle", "foot_index"],
    ];
    ctx.save();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(59, 130, 246, 0.88)";
    for (const [a, b] of pairs) {
      const pa = ov.landmarks[a];
      const pb = ov.landmarks[b];
      if (!pa || !pb || pa.visibility < 0.35 || pb.visibility < 0.35) continue;
      const [ax, ay] = toPx(pa.x, pa.y);
      const [bx, by] = toPx(pb.x, pb.y);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }

    for (const [name, pt] of Object.entries(ov.landmarks)) {
      if (pt.visibility < 0.35) continue;
      const [px, py] = toPx(pt.x, pt.y);
      ctx.fillStyle = pt.visibility >= 0.6 ? "#60a5fa" : "#f59e0b";
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0b0f17";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  }

  // 4. Barbell path trail & current marker
  if (state.layers.bar) {
    const frames = state.evidence.frames;
    ctx.save();
    ctx.strokeStyle = "rgba(250, 204, 21, 0.88)";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    let started = false;
    for (const f of frames) {
      if (f.timestamp_s > curTime + 0.04) break;
      if (!f.bar || f.bar.confidence < 0.5) {
        started = false;
        continue;
      }
      const [bx, by] = toPx(f.bar.x, f.bar.y);
      if (!started) {
        ctx.moveTo(bx, by);
        started = true;
      } else {
        ctx.lineTo(bx, by);
      }
    }
    ctx.stroke();

    if (ov.bar && ov.bar.confidence >= 0.5) {
      const [bx, by] = toPx(ov.bar.x, ov.bar.y);
      ctx.fillStyle = "#facc15";
      ctx.beginPath();
      ctx.arc(bx, by, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0b0f17";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();
  }

  // 5. Compact on-canvas angle HUD
  ctx.save();
  ctx.fillStyle = "rgba(11, 15, 23, 0.78)";
  ctx.fillRect(box.offsetX + 8, box.offsetY + 8, 195, 44);
  ctx.fillStyle = "#e7edf7";
  ctx.font = "600 12px ui-monospace, SFMono-Regular, monospace";
  ctx.fillText(`Back angle (est): ${ov.back_angle_deg ?? "--"}°`, box.offsetX + 16, box.offsetY + 26);
  ctx.fillText(`Hip vs knee: ${ov.hip_below_knee_norm != null ? ov.hip_below_knee_norm.toFixed(2) : "--"}`, box.offsetX + 16, box.offsetY + 44);
  ctx.restore();
}

function startRenderLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  const tick = () => {
    drawCurrentFrame();
    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

els.video.addEventListener("loadedmetadata", drawCurrentFrame);
els.video.addEventListener("seeked", drawCurrentFrame);
window.addEventListener("resize", drawCurrentFrame);

loadConfig();
