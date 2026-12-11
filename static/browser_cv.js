// Browser-side CV fallback for serverless deployments (e.g. Vercel)
// Runs MediaPipe Pose Landmarker (heavy) + barbell plate tracking in the browser
// and returns the exact EvidencePayload contract expected by POST /api/assess.

const MP_VISION_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const MP_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task";

const MP_IDX = {
  nose: 0,
  left_ear: 7,
  right_ear: 8,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
  left_knee: 25,
  right_knee: 26,
  left_ankle: 27,
  right_ankle: 28,
  left_heel: 29,
  right_heel: 30,
  left_foot_index: 31,
  right_foot_index: 32,
};

const SIDE_KEYS = ["ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"];

let cachedLandmarker = null;

async function getLandmarker() {
  if (cachedLandmarker) return cachedLandmarker;
  const vision = await import(MP_VISION_URL);
  const fileset = await vision.FilesetResolver.forVisionTasks(MP_WASM_URL);
  try {
    cachedLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "GPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  } catch {
    cachedLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "CPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  }
  return cachedLandmarker;
}

function smoothMovingAvg(values, validMask, win = 5) {
  const n = values.length;
  if (n < 3) return [...values];
  // Linear interpolation over invalid gaps
  const interp = [...values];
  const validIdx = [];
  for (let i = 0; i < n; i++) if (validMask[i]) validIdx.push(i);
  if (validIdx.length >= 2) {
    for (let i = 0; i < validIdx[0]; i++) interp[i] = values[validIdx[0]];
    for (let i = validIdx[validIdx.length - 1] + 1; i < n; i++) interp[i] = values[validIdx[validIdx.length - 1]];
    for (let k = 0; k < validIdx.length - 1; k++) {
      const a = validIdx[k], b = validIdx[k + 1];
      for (let i = a + 1; i < b; i++) {
        const t = (i - a) / (b - a);
        interp[i] = values[a] * (1 - t) + values[b] * t;
      }
    }
  }
  const half = Math.floor(win / 2);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0, cnt = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(n - 1, i + half); j++) {
      sum += interp[j];
      cnt++;
    }
    out[i] = sum / cnt;
  }
  return out;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  if (lo === hi) return s[lo];
  return s[lo] * (1 - (idx - lo)) + s[hi] * (idx - lo);
}

function median(arr) {
  return percentile(arr, 50);
}

function findPeaksWithProminence(signal, minProm, minDist) {
  const n = signal.length;
  const cands = [];
  for (let i = 1; i < n - 1; i++) {
    if (signal[i] > signal[i - 1] && signal[i] >= signal[i + 1]) {
      let leftMin = signal[i];
      for (let j = i - 1; j >= 0; j--) {
        if (signal[j] < leftMin) leftMin = signal[j];
        if (signal[j] > signal[i]) break;
      }
      let rightMin = signal[i];
      for (let j = i + 1; j < n; j++) {
        if (signal[j] < rightMin) rightMin = signal[j];
        if (signal[j] > signal[i]) break;
      }
      const prom = signal[i] - Math.max(leftMin, rightMin);
      if (prom >= minProm) cands.push({ idx: i, val: signal[i] });
    }
  }
  // Enforce minDist by keeping taller peaks first
  cands.sort((a, b) => b.val - a.val);
  const kept = [];
  for (const c of cands) {
    if (kept.every((k) => Math.abs(k - c.idx) >= minDist)) kept.push(c.idx);
  }
  return kept.sort((a, b) => a - b);
}

function locateDarkPlateBrowser(gray, w, h, shXY, torsoPx) {
  if (!shXY) return null;
  const sx = shXY[0] * w;
  const sy = shXY[1] * h;
  const roiR = Math.round(Math.max(32, Math.min(Math.max(w, h) * 0.4, torsoPx * 0.85)));
  const x1 = Math.max(0, Math.floor(sx - roiR));
  const y1 = Math.max(0, Math.floor(sy - roiR));
  const x2 = Math.min(w - 1, Math.ceil(sx + roiR));
  const y2 = Math.min(h - 1, Math.ceil(sy + roiR));

  // Coarse grid search for a dark circular bumper-plate region centered near shoulder
  let best = null;
  let bestScore = -1e9;
  const rTest = Math.max(10, Math.round(torsoPx * 0.28));
  for (let cy = y1 + rTest; cy <= y2 - rTest; cy += 4) {
    for (let cx = x1 + rTest; cx <= x2 - rTest; cx += 4) {
      const distSh = Math.hypot(cx - sx, cy - sy);
      if (distSh > torsoPx * 0.55) continue;
      let darkCnt = 0, totalCnt = 0;
      for (let dy = -rTest; dy <= rTest; dy += 4) {
        for (let dx = -rTest; dx <= rTest; dx += 4) {
          if (dx * dx + dy * dy <= rTest * rTest) {
            totalCnt++;
            if (gray[(cy + dy) * w + (cx + dx)] < 60) darkCnt++;
          }
        }
      }
      const darkFrac = totalCnt ? darkCnt / totalCnt : 0;
      if (darkFrac < 0.65) continue;
      const score = darkFrac * 2.0 - distSh / Math.max(1, torsoPx);
      if (score > bestScore) {
        bestScore = score;
        best = { cx, cy, r: rTest };
      }
    }
  }
  if (!best) return null;

  // Refine toward bright metallic hub inside dark plate
  const sr = Math.max(8, Math.round(best.r * 0.7));
  let sumX = 0, sumY = 0, cnt = 0;
  for (let py = Math.max(1, best.cy - sr); py <= Math.min(h - 2, best.cy + sr); py++) {
    for (let px = Math.max(1, best.cx - sr); px <= Math.min(w - 2, best.cx + sr); px++) {
      if (gray[py * w + px] >= 145) {
        sumX += px;
        sumY += py;
        cnt++;
      }
    }
  }
  const fx = cnt >= 4 && cnt < sr * sr * 0.35 ? sumX / cnt : best.cx;
  const fy = cnt >= 4 && cnt < sr * sr * 0.35 ? sumY / cnt : best.cy;
  return { xNorm: fx / w, yNorm: fy / h };
}

function trackBarTemplateBrowser(grayFrames, w, h, seedIdx, seedXNorm, seedYNorm, shoulderSeries, torsoPx, sourceLabel) {
  const n = grayFrames.length;
  const out = new Array(n).fill(null);
  const halfPatch = Math.max(12, Math.min(28, Math.round(torsoPx * 0.22)));
  const searchRad = Math.max(18, Math.round(torsoPx * 0.3));

  function extractPatch(gray, cx, cy) {
    const size = 2 * halfPatch + 1;
    const p = new Float32Array(size * size);
    let mean = 0;
    for (let dy = -halfPatch; dy <= halfPatch; dy++) {
      const py = Math.max(0, Math.min(h - 1, cy + dy));
      for (let dx = -halfPatch; dx <= halfPatch; dx++) {
        const px = Math.max(0, Math.min(w - 1, cx + dx));
        const v = gray[py * w + px];
        p[(dy + halfPatch) * size + (dx + halfPatch)] = v;
        mean += v;
      }
    }
    mean /= p.length;
    let norm = 0;
    for (let i = 0; i < p.length; i++) {
      p[i] -= mean;
      norm += p[i] * p[i];
    }
    return { p, norm: Math.sqrt(norm) + 1e-6, size };
  }

  function matchStep(gray, prevX, prevY, tmpl) {
    let bestCorr = -1;
    let bestX = prevX;
    let bestY = prevY;
    for (let sy = prevY - searchRad; sy <= prevY + searchRad; sy += 3) {
      if (sy < halfPatch || sy >= h - halfPatch) continue;
      for (let sx = prevX - searchRad; sx <= prevX + searchRad; sx += 3) {
        if (sx < halfPatch || sx >= w - halfPatch) continue;
        const cand = extractPatch(gray, sx, sy);
        let dot = 0;
        for (let i = 0; i < tmpl.p.length; i++) dot += tmpl.p[i] * cand.p[i];
        const corr = dot / (tmpl.norm * cand.norm);
        if (corr > bestCorr) {
          bestCorr = corr;
          bestX = sx;
          bestY = sy;
        }
      }
    }
    return { x: bestX, y: bestY, corr: bestCorr };
  }

  function makePoint(idx, px, py, corr) {
    const xN = px / w;
    const yN = py / h;
    let conf = corr >= 0.45 ? 0.88 : 0.4;
    const sh = shoulderSeries[idx];
    if (sh && torsoPx > 20) {
      const d = Math.hypot((xN - sh[0]) * w, (yN - sh[1]) * h) / torsoPx;
      if (d > 0.75) conf = 0.0;
      else if (d > 0.5) conf = Math.min(conf, 0.45);
    }
    return { x: Number(xN.toFixed(5)), y: Number(yN.toFixed(5)), confidence: Number(conf.toFixed(3)), source: sourceLabel, kind: "estimate" };
  }

  const sx0 = Math.round(seedXNorm * w);
  const sy0 = Math.round(seedYNorm * h);
  const seedTmpl = extractPatch(grayFrames[seedIdx], sx0, sy0);
  out[seedIdx] = makePoint(seedIdx, sx0, sy0, 1.0);

  let curX = sx0, curY = sy0;
  for (let i = seedIdx + 1; i < n; i++) {
    const m = matchStep(grayFrames[i], curX, curY, seedTmpl);
    curX = m.x; curY = m.y;
    out[i] = makePoint(i, curX, curY, m.corr);
  }
  curX = sx0; curY = sy0;
  for (let i = seedIdx - 1; i >= 0; i--) {
    const m = matchStep(grayFrames[i], curX, curY, seedTmpl);
    curX = m.x; curY = m.y;
    out[i] = makePoint(i, curX, curY, m.corr);
  }
  return out;
}

export async function analyzeVideoInBrowser(file, options = {}) {
  const { progressCb, manualTap, anthropicConfigured } = options;
  const objectUrl = URL.createObjectURL(file);

  const probeVideo = document.createElement("video");
  probeVideo.muted = true;
  probeVideo.playsInline = true;
  probeVideo.preload = "auto";
  probeVideo.src = objectUrl;

  await new Promise((resolve, reject) => {
    probeVideo.onloadedmetadata = resolve;
    probeVideo.onerror = () => reject(new Error("Browser could not decode this video format. Try MP4 (H.264) or WebM."));
  });

  const duration = probeVideo.duration;
  if (!Number.isFinite(duration) || duration <= 0.3) {
    throw new Error("Video is too short or unreadable.");
  }
  if (duration > 90.0) {
    throw new Error(`Video duration (${duration.toFixed(1)}s) exceeds the 90s limit.`);
  }

  const origW = probeVideo.videoWidth;
  const origH = probeVideo.videoHeight;
  const maxDim = Math.max(origW, origH);
  const scale = maxDim > 640 ? 640 / maxDim : 1.0;
  const procW = Math.round(origW * scale);
  const procH = Math.round(origH * scale);

  const assumedFps = 30.0;
  const sampleFps = 12.0;
  const totalSamples = Math.max(10, Math.floor(duration * sampleFps));
  const dt = duration / totalSamples;

  if (progressCb) progressCb(12, "Loading MediaPipe Pose Landmarker (heavy)...");
  const landmarker = await getLandmarker();

  const offCanvas = document.createElement("canvas");
  offCanvas.width = procW;
  offCanvas.height = procH;
  const offCtx = offCanvas.getContext("2d", { willReadFrequently: true });

  const rawPoses = [];
  const grayFrames = [];
  const timestampsS = [];
  const frameIndices = [];
  const sampleCanvasesB64 = [];

  for (let i = 0; i < totalSamples; i++) {
    const t = Math.min(duration - 0.01, i * dt);
    probeVideo.currentTime = t;
    await new Promise((res) => {
      probeVideo.onseeked = res;
    });
    offCtx.drawImage(probeVideo, 0, 0, procW, procH);
    const imgData = offCtx.getImageData(0, 0, procW, procH);
    const rgba = imgData.data;
    const gray = new Uint8Array(procW * procH);
    for (let p = 0, q = 0; p < rgba.length; p += 4, q++) {
      gray[q] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
    }
    grayFrames.push(gray);

    const res = landmarker.detectForVideo(offCanvas, Math.round(t * 1000) + 1);
    rawPoses.push(res.landmarks && res.landmarks.length ? res.landmarks[0] : null);
    timestampsS.push(Number(t.toFixed(3)));
    frameIndices.push(Math.round(t * assumedFps));

    if (i < 15) {
      sampleCanvasesB64.push(null); // filled lazily only if needed
    }

    if (progressCb && i % Math.max(1, Math.floor(totalSamples / 8)) === 0) {
      progressCb(18 + Math.round((44 * (i + 1)) / totalSamples), `Extracting pose landmarks (${i + 1}/${totalSamples} frames)...`);
    }
  }

  const detected = rawPoses.filter(Boolean).length;
  if (detected < Math.max(5, Math.floor(0.3 * totalSamples))) {
    throw new Error(`Pose landmarks detected in only ${detected}/${totalSamples} frames. Ensure one full lifter is clearly visible from the side.`);
  }

  // Side selection & 4-joint side-view confidence
  const leftVis = [], rightVis = [], lrSep = [], faceDx = [];
  for (const lm of rawPoses) {
    if (!lm) continue;
    leftVis.push((lm[MP_IDX.left_shoulder].visibility + lm[MP_IDX.left_hip].visibility + lm[MP_IDX.left_knee].visibility + lm[MP_IDX.left_ankle].visibility) / 4);
    rightVis.push((lm[MP_IDX.right_shoulder].visibility + lm[MP_IDX.right_hip].visibility + lm[MP_IDX.right_knee].visibility + lm[MP_IDX.right_ankle].visibility) / 4);

    const ls = lm[MP_IDX.left_shoulder], rs = lm[MP_IDX.right_shoulder];
    const lh = lm[MP_IDX.left_hip], rh = lm[MP_IDX.right_hip];
    const lk = lm[MP_IDX.left_knee], rk = lm[MP_IDX.right_knee];
    const la = lm[MP_IDX.left_ankle], ra = lm[MP_IDX.right_ankle];
    const torsoPx = Math.hypot((0.5 * (ls.x + rs.x) - 0.5 * (lh.x + rh.x)) * procW, (0.5 * (ls.y + rs.y) - 0.5 * (lh.y + rh.y)) * procH);
    if (torsoPx > 20) {
      const shS = Math.abs(ls.x - rs.x) * procW / torsoPx;
      const hpS = Math.abs(lh.x - rh.x) * procW / torsoPx;
      const knS = Math.abs(lk.x - rk.x) * procW / torsoPx;
      const akS = Math.abs(la.x - ra.x) * procW / torsoPx;
      lrSep.push(0.2 * shS + 0.3 * hpS + 0.25 * knS + 0.25 * akS);
    }
    const mh = 0.5 * (lm[MP_IDX.left_heel].x + lm[MP_IDX.right_heel].x);
    const mt = 0.5 * (lm[MP_IDX.left_foot_index].x + lm[MP_IDX.right_foot_index].x);
    faceDx.push(mt - mh);
  }

  const meanL = leftVis.reduce((a, b) => a + b, 0) / Math.max(1, leftVis.length);
  const meanR = rightVis.reduce((a, b) => a + b, 0) / Math.max(1, rightVis.length);
  const nearSide = meanL >= meanR ? "left" : "right";
  const medFace = median(faceDx);
  const facing = medFace > 0.01 ? "right" : medFace < -0.01 ? "left" : "unknown";

  const medSep = lrSep.length ? median(lrSep) : 0.5;
  let sideViewConf = 0.94;
  if (medSep > 0.13 && medSep <= 0.20) {
    sideViewConf = 0.94 - (medSep - 0.13) * (0.39 / 0.07);
  } else if (medSep > 0.20) {
    sideViewConf = Math.max(0.1, 0.55 - (medSep - 0.20) * 1.4);
  }
  sideViewConf = Number(sideViewConf.toFixed(3));

  const nProc = totalSamples;
  const trackedNames = [...SIDE_KEYS, "nose"];
  const sx = {}, sy = {}, sv = {};
  for (const name of trackedNames) {
    const kidx = name === "nose" ? MP_IDX.nose : MP_IDX[`${nearSide}_${name}`];
    const xs = new Array(nProc).fill(0);
    const ys = new Array(nProc).fill(0);
    const vs = new Array(nProc).fill(0);
    const mask = new Array(nProc).fill(false);
    for (let i = 0; i < nProc; i++) {
      if (rawPoses[i]) {
        const pt = rawPoses[i][kidx];
        xs[i] = pt.x; ys[i] = pt.y; vs[i] = pt.visibility ?? 0.8;
        mask[i] = vs[i] >= 0.35;
      }
    }
    sx[name] = smoothMovingAvg(xs, mask, 5);
    sy[name] = smoothMovingAvg(ys, mask, 5);
    sv[name] = vs;
  }

  const torsoLens = [];
  const footLens = [];
  for (let i = 0; i < nProc; i++) {
    torsoLens.push(Math.hypot((sx.shoulder[i] - sx.hip[i]) * procW, (sy.shoulder[i] - sy.hip[i]) * procH));
    footLens.push(Math.abs(sx.foot_index[i] - sx.heel[i]) * procW);
  }
  const standingTorsoPx = Math.max(30, percentile(torsoLens, 85));
  const standingFootPx = Math.max(18, percentile(footLens, 80));

  const hipYPx = sy.hip.map((v) => v * procH);
  const standHipY = percentile(hipYPx, 12);
  const hipDrop = hipYPx.map((y) => (y - standHipY) / standingTorsoPx);
  const standHeels = [];
  for (let i = 0; i < nProc; i++) if (hipDrop[i] < 0.15) standHeels.push(sy.heel[i] * procH);
  const heelBaselineY = standHeels.length >= 3 ? median(standHeels) : percentile(sy.heel.map((v) => v * procH), 85);

  if (progressCb) progressCb(68, "Segmenting squat repetitions...");
  const minRepDist = Math.max(4, Math.round(0.9 * sampleFps));
  const peaks = findPeaksWithProminence(hipDrop, 0.28, minRepDist);

  const repBounds = [];
  for (let p = 0; p < peaks.length; p++) {
    const bIdx = peaks[p];
    const prevLim = p > 0 ? peaks[p - 1] : 0;
    let sIdx = bIdx;
    while (sIdx > prevLim) {
      if (hipDrop[sIdx] <= 0.10) break;
      if (sIdx > prevLim + 1 && hipDrop[sIdx - 1] > hipDrop[sIdx] && hipDrop[sIdx] < 0.22) break;
      sIdx--;
    }
    const nextLim = p < peaks.length - 1 ? peaks[p + 1] : nProc - 1;
    let eIdx = bIdx;
    while (eIdx < nextLim) {
      if (hipDrop[eIdx] <= 0.10) break;
      if (eIdx < nextLim - 1 && hipDrop[eIdx + 1] > hipDrop[eIdx] && hipDrop[eIdx] < 0.22) break;
      eIdx++;
    }
    if (eIdx - sIdx >= Math.max(4, Math.round(0.6 * sampleFps))) {
      repBounds.push([sIdx, bIdx, eIdx]);
    }
  }

  if (progressCb) progressCb(76, "Locating and tracking barbell...");
  const shoulderSeries = [];
  const standCands = [];
  for (let i = 0; i < nProc; i++) {
    shoulderSeries.push(sv.shoulder[i] >= 0.4 ? [sx.shoulder[i], sy.shoulder[i]] : null);
    if (hipDrop[i] < 0.18 && sv.shoulder[i] >= 0.6) standCands.push(i);
  }
  let seedIdx = standCands.length ? standCands[Math.floor(standCands.length / 5)] : 0;

  let barInitMethod = "unavailable";
  let barSourceLabel = "none";
  let barInitBox = null;
  let barPoints = new Array(nProc).fill(null);
  let visionLlmUsage = { used: false };

  if (manualTap) {
    let bestI = 0, bestD = 1e9;
    for (let i = 0; i < nProc; i++) {
      const d = Math.abs(frameIndices[i] - (manualTap.frame || 0));
      if (d < bestD) { bestD = d; bestI = i; }
    }
    seedIdx = bestI;
    barInitMethod = "manual_tap";
    barSourceLabel = "manual_tap_csrt";
    barInitBox = [manualTap.x_norm, manualTap.y_norm, 0.08, 0.08];
    barPoints = trackBarTemplateBrowser(grayFrames, procW, procH, seedIdx, manualTap.x_norm, manualTap.y_norm, shoulderSeries, standingTorsoPx, barSourceLabel);
  } else {
    let seeded = false;
    if (anthropicConfigured) {
      try {
        probeVideo.currentTime = timestampsS[seedIdx];
        await new Promise((res) => { probeVideo.onseeked = res; });
        offCtx.drawImage(probeVideo, 0, 0, procW, procH);
        const jpegB64 = offCanvas.toDataURL("image/jpeg", 0.85).split(",")[1];
        const locRes = await fetch("/api/locate-bar", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_b64: jpegB64, shoulder_xy_norm: shoulderSeries[seedIdx] }),
        });
        if (locRes.ok) {
          const loc = await locRes.json();
          visionLlmUsage = loc.usage || { used: true };
          if (loc.found) {
            seeded = true;
            barInitMethod = "claude_vision";
            barSourceLabel = "claude_vision_csrt";
            barInitBox = [loc.x_norm, loc.y_norm, loc.box_size_norm, loc.box_size_norm];
            barPoints = trackBarTemplateBrowser(grayFrames, procW, procH, seedIdx, loc.x_norm, loc.y_norm, shoulderSeries, standingTorsoPx, barSourceLabel);
          }
        }
      } catch { /* fallback to heuristic */ }
    }
    if (!seeded) {
      const hRes = locateDarkPlateBrowser(grayFrames[seedIdx], procW, procH, shoulderSeries[seedIdx], standingTorsoPx);
      if (hRes) {
        barInitMethod = "plate_heuristic";
        barSourceLabel = "heuristic_csrt";
        barInitBox = [Number(hRes.xNorm.toFixed(4)), Number(hRes.yNorm.toFixed(4)), 0.14, 0.14];
        barPoints = trackBarTemplateBrowser(grayFrames, procW, procH, seedIdx, hRes.xNorm, hRes.yNorm, shoulderSeries, standingTorsoPx, barSourceLabel);
      }
    }
  }

  // Build overlays
  const frameToRep = {};
  const bottomSet = new Set(repBounds.map((r) => r[1]));
  repBounds.forEach(([sI, , eI], idx) => {
    for (let i = sI; i <= eI; i++) frameToRep[i] = idx + 1;
  });

  const overlays = [];
  for (let i = 0; i < nProc; i++) {
    const lms = {};
    for (const k of trackedNames) {
      lms[k] = {
        x: Number(sx[k][i].toFixed(5)),
        y: Number(sy[k][i].toFixed(5)),
        visibility: Number(sv[k][i].toFixed(3)),
        kind: "observed",
      };
    }
    const dxT = (sx.shoulder[i] - sx.hip[i]) * procW;
    const dyT = (sy.hip[i] - sy.shoulder[i]) * procH;
    const backAng = (Math.atan2(Math.max(1e-6, dyT), Math.max(1e-6, Math.abs(dxT))) * 180) / Math.PI;
    const hbk = ((sy.hip[i] - sy.knee[i]) * procH) / standingTorsoPx;
    const midfootX = sv.heel[i] >= 0.4 && sv.foot_index[i] >= 0.4 ? Number((0.5 * (sx.heel[i] + sx.foot_index[i])).toFixed(5)) : null;

    overlays.push({
      frame: frameIndices[i],
      timestamp_s: timestampsS[i],
      landmarks: lms,
      bar: barPoints[i],
      midfoot_x: midfootX,
      back_angle_deg: Number(backAng.toFixed(2)),
      hip_below_knee_norm: Number(hbk.toFixed(4)),
      rep: frameToRep[i] || null,
      is_bottom: bottomSet.has(i),
    });
  }

  // Per-rep metrics
  if (progressCb) progressCb(88, "Computing per-rep metrics...");
  const repsEvidence = repBounds.map(([sI, bI, eI], rIdx) => {
    const core = ["shoulder", "hip", "knee", "ankle", "heel", "foot_index"];
    const visMeans = core.map((k) => {
      let s = 0;
      for (let i = sI; i <= eI; i++) s += sv[k][i];
      return s / (eI - sI + 1);
    });
    const minVis = Math.min(...visMeans);
    const meanVis = visMeans.reduce((a, b) => a + b, 0) / visMeans.length;

    const repBars = barPoints.slice(sI, eI + 1);
    const validBars = repBars.filter((bp) => bp && bp.confidence >= 0.5);
    const barCov = validBars.length / Math.max(1, repBars.length);

    const hbkBot = overlays[bI].hip_below_knee_norm || 0;
    const depthVis = Math.min(sv.hip[bI], sv.knee[bI]);
    const backBot = overlays[bI].back_angle_deg || 0;
    const torsoVis = Math.min(sv.shoulder[bI], sv.hip[bI]);

    const ascentLen = Math.max(2, eI - bI);
    const earlyEnd = Math.min(eI, bI + Math.max(2, Math.round(0.4 * ascentLen)));
    const ascentChg = (overlays[earlyEnd].back_angle_deg || backBot) - backBot;

    let footVisSum = 0;
    for (let i = sI; i <= eI; i++) footVisSum += Math.min(sv.heel[i], sv.foot_index[i]);
    const footVis = footVisSum / (eI - sI + 1);

    let barMidfootVal = null, barMidfootConf = barCov;
    if (barCov >= 0.5 && footVis >= 0.4) {
      const offs = [];
      for (let i = sI; i <= eI; i++) {
        const bp = barPoints[i];
        const mf = overlays[i].midfoot_x;
        if (bp && bp.confidence >= 0.5 && mf != null) {
          offs.push((Math.abs(bp.x - mf) * procW) / standingFootPx);
        }
      }
      if (offs.length) {
        barMidfootVal = Number((offs.reduce((a, b) => a + b, 0) / offs.length).toFixed(3));
        barMidfootConf = Number(Math.min(barCov, footVis, sideViewConf).toFixed(3));
      }
    }

    let barRangeNorm = null, barPathConf = barCov;
    if (barCov >= 0.5 && validBars.length) {
      const bxs = validBars.map((b) => b.x * procW);
      barRangeNorm = Number(((Math.max(...bxs) - Math.min(...bxs)) / standingTorsoPx).toFixed(3));
      barPathConf = Number(Math.min(barCov, sideViewConf).toFixed(3));
    }

    let maxHeelLift = 0;
    for (let i = sI; i <= eI; i++) {
      const lift = (heelBaselineY - sy.heel[i] * procH) / standingFootPx;
      if (lift > maxHeelLift) maxHeelLift = lift;
    }

    const botHipNorm = hipDrop[bI];
    let nearBot = 0;
    for (let i = sI; i <= eI; i++) if (hipDrop[i] >= botHipNorm - 0.03) nearBot++;
    const dwellS = Number((nearBot / sampleFps).toFixed(2));

    let kPastT = 0;
    if (facing === "right") kPastT = ((sx.knee[bI] - sx.foot_index[bI]) * procW) / standingFootPx;
    else if (facing === "left") kPastT = ((sx.foot_index[bI] - sx.knee[bI]) * procW) / standingFootPx;
    else kPastT = (Math.abs(sx.knee[bI] - sx.foot_index[bI]) * procW) / standingFootPx;

    const headVis = Math.min(sv.ear[bI], sv.nose[bI]);
    const headPitch = (Math.atan2((sy.ear[bI] - sy.nose[bI]) * procH, Math.max(1e-6, Math.abs(sx.nose[bI] - sx.ear[bI]) * procW)) * 180) / Math.PI;

    const bpBot = barPoints[bI];
    const barShY = bpBot && bpBot.confidence >= 0.5 ? Number((((bpBot.y - sy.shoulder[bI]) * procH) / standingTorsoPx).toFixed(3)) : null;

    let heelVisSum = 0;
    for (let i = sI; i <= eI; i++) heelVisSum += sv.heel[i];

    return {
      rep: rIdx + 1,
      start_frame: frameIndices[sI],
      bottom_frame: frameIndices[bI],
      end_frame: frameIndices[eI],
      start_s: Number(timestampsS[sI].toFixed(2)),
      bottom_s: Number(timestampsS[bI].toFixed(2)),
      end_s: Number(timestampsS[eI].toFixed(2)),
      min_landmark_visibility: Number(minVis.toFixed(3)),
      mean_landmark_visibility: Number(meanVis.toFixed(3)),
      bar_track_coverage: Number(barCov.toFixed(3)),
      metrics: {
        hip_below_knee_norm: { value: Number(hbkBot.toFixed(3)), unit: "torso_lengths", kind: "estimate", confidence: Number(Math.min(depthVis, sideViewConf).toFixed(3)) },
        back_angle_bottom_deg: { value: Number(backBot.toFixed(1)), unit: "degrees", kind: "estimate", confidence: Number(Math.min(torsoVis, sideViewConf).toFixed(3)) },
        ascent_back_angle_change_deg: { value: Number(ascentChg.toFixed(1)), unit: "degrees", kind: "estimate", confidence: Number((Math.min(torsoVis, sideViewConf) * 0.85).toFixed(3)) },
        bar_midfoot_mean_abs_offset_foot_frac: { value: barMidfootVal, unit: "foot_lengths", kind: "estimate", confidence: Number(barMidfootConf.toFixed(3)) },
        bar_path_horizontal_range_norm: { value: barRangeNorm, unit: "torso_lengths", kind: "estimate", confidence: Number(barPathConf.toFixed(3)) },
        max_heel_lift_foot_frac: { value: Number(maxHeelLift.toFixed(3)), unit: "foot_lengths", kind: "estimate", confidence: Number((heelVisSum / (eI - sI + 1)).toFixed(3)) },
        bottom_dwell_s: { value: dwellS, unit: "seconds", kind: "estimate", confidence: Number(depthVis.toFixed(3)) },
        knee_past_toe_foot_frac: { value: Number(kPastT.toFixed(3)), unit: "foot_lengths", kind: "estimate", confidence: Number((Math.min(sv.knee[bI], sv.foot_index[bI], sideViewConf) * 0.8).toFixed(3)) },
        head_pitch_deg: { value: Number(headPitch.toFixed(1)), unit: "degrees", kind: "estimate", confidence: Number((Math.min(headVis, sideViewConf) * 0.6).toFixed(3)) },
        bar_to_shoulder_y_norm: { value: barShY, unit: "torso_lengths", kind: "estimate", confidence: barShY != null ? 0.25 : 0.0 },
        walkout_observed: { value: false, unit: "boolean", kind: "observed", confidence: 0.2 },
        rack_visible: { value: false, unit: "boolean", kind: "observed", confidence: 0.2 },
      },
    };
  });

  const meanLmVis = Number((["shoulder", "hip", "knee", "ankle", "heel", "foot_index"].reduce((acc, k) => acc + sv[k].reduce((a, b) => a + b, 0) / nProc, 0) / 6).toFixed(3));
  const validTotalBars = barPoints.filter((bp) => bp && bp.confidence >= 0.5).length;
  const overallBarCov = Number((validTotalBars / Math.max(1, nProc)).toFixed(3));

  const warnings = [];
  if (sideViewConf < 0.65) {
    warnings.push(`Camera does not appear to be side-on (side_view_confidence=${sideViewConf.toFixed(2)}). Side-view angles and depth are downgraded to cannot_assess.`);
  }
  if (!repsEvidence.length) warnings.push("No complete squat repetitions were detected in the hip trajectory.");
  if (barInitMethod === "unavailable") {
    warnings.push("Barbell/plate could not be located automatically. Barbell criteria are marked cannot_assess unless you click the barbell in the video to seed tracking.");
  } else if (overallBarCov < 0.65) {
    warnings.push(`Barbell tracker coverage was low (${Math.round(overallBarCov * 100)}%). Click the bar end in the player to re-seed tracking.`);
  }

  const evidence = {
    video: {
      filename: file.name,
      width: procW,
      height: procH,
      fps: assumedFps,
      duration_s: Number(duration.toFixed(2)),
      frames: Math.round(duration * assumedFps),
      processed_frames: nProc,
      frame_stride: Math.round(assumedFps / sampleFps),
    },
    quality: {
      side_view_confidence: sideViewConf,
      facing_direction: facing,
      mean_landmark_visibility: meanLmVis,
      bar_track_coverage: overallBarCov,
      bar_init_method: barInitMethod,
      bar_init_box_norm: barInitBox,
      warnings,
    },
    reps: repsEvidence,
    frames: overlays,
  };

  return { evidence, objectUrl, visionLlmUsage };
}
