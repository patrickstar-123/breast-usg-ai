(() => {
  "use strict";

  const MEANING = {
    normal: "No lesion detected.",
    benign: "Non-cancerous appearance.",
    malignant: "Suspicious lesion. Follow up urgently.",
  };

  const JET_LUT = buildJetLut();

  const state = {
    scanImg: null,
    maskCanvas: null,
    gradcamCanvas: null,
    gtCanvas: null,
    result: null,
    gtLabel: null,
    showLesion: true,
    showGradcam: true,
    showGt: false,
    mode: "overlay",
    opacity: 0.4,
  };

  const els = {
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    sampleBtn: document.getElementById("sample-btn"),
    fileInput: document.getElementById("file-input"),
    uploadLabel: document.getElementById("upload-label"),
    lightbox: document.getElementById("lightbox"),
    dropPrompt: document.getElementById("drop-prompt"),
    scanCanvas: document.getElementById("scan-canvas"),
    splitView: document.getElementById("split-view"),
    canvasOrig: document.getElementById("canvas-orig"),
    canvasLesion: document.getElementById("canvas-lesion"),
    canvasGradcam: document.getElementById("canvas-gradcam"),
    splitGradcamPane: document.getElementById("split-gradcam-pane"),
    loadingScrim: document.getElementById("loading-scrim"),
    toggleLesion: document.getElementById("toggle-lesion"),
    toggleGradcam: document.getElementById("toggle-gradcam"),
    toggleGt: document.getElementById("toggle-gt"),
    modeOverlay: document.getElementById("mode-overlay"),
    modeSplit: document.getElementById("mode-split"),
    opacitySlider: document.getElementById("opacity-slider"),
    errorBanner: document.getElementById("error-banner"),
    resultEmpty: document.getElementById("result-empty"),
    resultBody: document.getElementById("result-body"),
    classBadge: document.getElementById("class-badge"),
    confidenceReadout: document.getElementById("confidence-readout"),
    diagnosisMeaning: document.getElementById("diagnosis-meaning"),
    reviewBanner: document.getElementById("review-banner"),
    probsCard: document.getElementById("probs-card"),
    metaCard: document.getElementById("meta-card"),
    metaArea: document.getElementById("meta-area"),
    metaTime: document.getElementById("meta-time"),
    metaGtRow: document.getElementById("meta-gt-row"),
    metaGtLabel: document.getElementById("meta-gt-label"),
  };

  function buildJetLut() {
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const v = i / 255.0;
      const r = clamp01(1.5 - Math.abs(4 * v - 3));
      const g = clamp01(1.5 - Math.abs(4 * v - 2));
      const b = clamp01(1.5 - Math.abs(4 * v - 1));
      lut[i * 3] = Math.round(r * 255);
      lut[i * 3 + 1] = Math.round(g * 255);
      lut[i * 3 + 2] = Math.round(b * 255);
    }
    return lut;
  }

  function clamp01(x) {
    return Math.max(0, Math.min(1, x));
  }

  function decodeBase64Image(b64, mime = "image/png") {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode image."));
      img.src = `data:${mime};base64,${b64}`;
    });
  }

  function loadFileImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Unsupported or unreadable image file."));
      };
      img.src = url;
    });
  }

  function buildContourMaskLayer(maskImg, width, height, rgb, fillAlpha) {
    const off = document.createElement("canvas");
    off.width = width;
    off.height = height;
    const ctx = off.getContext("2d");
    ctx.drawImage(maskImg, 0, 0, width, height);

    const src = ctx.getImageData(0, 0, width, height).data;
    const bin = new Uint8Array(width * height);
    for (let i = 0; i < width * height; i++) {
      bin[i] = src[i * 4] > 127 ? 1 : 0;
    }

    const out = ctx.createImageData(width, height);
    const dst = out.data;
    const strokePx = Math.max(1, Math.round(Math.max(width, height) / 250));
    const fillA = Math.round(fillAlpha * 255);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (!bin[idx]) continue;

        let isEdge = false;
        for (let dy = -strokePx; dy <= strokePx && !isEdge; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) {
            isEdge = true;
            break;
          }
          for (let dx = -strokePx; dx <= strokePx; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= width || !bin[ny * width + nx]) {
              isEdge = true;
              break;
            }
          }
        }

        const p = idx * 4;
        dst[p] = rgb[0];
        dst[p + 1] = rgb[1];
        dst[p + 2] = rgb[2];
        dst[p + 3] = isEdge ? 245 : fillA;
      }
    }
    ctx.putImageData(out, 0, 0);
    return off;
  }

  function buildJetHeatmapLayer(gradImg, width, height) {
    const off = document.createElement("canvas");
    off.width = width;
    off.height = height;
    const ctx = off.getContext("2d");
    ctx.drawImage(gradImg, 0, 0, width, height);

    const imgData = ctx.getImageData(0, 0, width, height);
    const data = imgData.data;
    for (let i = 0; i < data.length; i += 4) {
      const val = data[i];
      const base = val * 3;
      data[i] = JET_LUT[base];
      data[i + 1] = JET_LUT[base + 1];
      data[i + 2] = JET_LUT[base + 2];
      data[i + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return off;
  }

  function drawComposite(canvas, { lesion, gradcam, gt }) {
    if (!state.scanImg) return;
    const w = state.scanImg.naturalWidth || state.scanImg.width;
    const h = state.scanImg.naturalHeight || state.scanImg.height;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(state.scanImg, 0, 0, w, h);

    if (gradcam && state.gradcamCanvas) {
      ctx.save();
      ctx.globalAlpha = state.opacity;
      ctx.drawImage(state.gradcamCanvas, 0, 0, w, h);
      ctx.restore();
    }
    if (lesion && state.maskCanvas) {
      ctx.save();
      ctx.globalAlpha = Math.min(1, state.opacity + 0.35);
      ctx.drawImage(state.maskCanvas, 0, 0, w, h);
      ctx.restore();
    }
    if (gt && state.gtCanvas) {
      ctx.save();
      ctx.globalAlpha = 0.85;
      ctx.drawImage(state.gtCanvas, 0, 0, w, h);
      ctx.restore();
    }
  }

  function renderViewer() {
    if (!state.scanImg) {
      els.dropPrompt.hidden = false;
      els.scanCanvas.hidden = true;
      els.splitView.hidden = true;
      return;
    }

    els.dropPrompt.hidden = true;
    const isSplit = state.mode === "split";
    els.scanCanvas.hidden = isSplit;
    els.splitView.hidden = !isSplit;

    if (!isSplit) {
      drawComposite(els.scanCanvas, {
        lesion: state.showLesion,
        gradcam: state.showGradcam,
        gt: state.showGt,
      });
    } else {
      drawComposite(els.canvasOrig, { lesion: false, gradcam: false, gt: false });
      drawComposite(els.canvasLesion, { lesion: true, gradcam: false, gt: state.showGt });
      const hasCam = Boolean(state.gradcamCanvas);
      els.splitGradcamPane.hidden = !hasCam;
      if (hasCam) {
        drawComposite(els.canvasGradcam, { lesion: false, gradcam: true, gt: false });
      }
    }
  }

  function showError(msg) {
    if (!msg) {
      els.errorBanner.hidden = true;
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.hidden = false;
  }

  function renderResults() {
    const res = state.result;
    if (!res) return;

    els.resultEmpty.hidden = true;
    els.resultBody.hidden = false;
    els.probsCard.hidden = false;
    els.metaCard.hidden = false;

    const label = res.label;
    els.classBadge.textContent = label;
    els.classBadge.className = `class-badge ${label}`;

    const confPct = Math.round((res.confidence || 0) * 100);
    const calSuffix = res.calibrated ? "calibrated" : "uncalibrated";
    els.confidenceReadout.textContent = `${confPct}% ${calSuffix}`;
    els.diagnosisMeaning.textContent = MEANING[label] || "";

    if (res.note) {
      els.reviewBanner.textContent = res.note;
      els.reviewBanner.hidden = false;
    } else {
      els.reviewBanner.hidden = true;
    }

    for (const cls of ["normal", "benign", "malignant"]) {
      const p = (res.probabilities && res.probabilities[cls]) || 0;
      const pctStr = `${(p * 100).toFixed(1)}%`;
      document.getElementById(`prob-val-${cls}`).textContent = pctStr;
      document.getElementById(`prob-bar-${cls}`).style.width = `${clamp01(p) * 100}%`;
    }

    els.metaArea.textContent = `${Number(res.lesion_area_pct || 0).toFixed(1)}%`;
    els.metaTime.textContent =
      typeof res.inference_ms === "number" ? `${Math.round(res.inference_ms)} ms` : "-";

    if (state.gtLabel) {
      els.metaGtRow.hidden = false;
      els.metaGtLabel.textContent = state.gtLabel;
    } else {
      els.metaGtRow.hidden = true;
    }
  }

  async function analyseBlob(blob, filename = "scan.png", { gtMaskB64 = null, gtLabel = null } = {}) {
    showError("");
    els.loadingScrim.hidden = false;

    try {
      const scanImg = await loadFileImage(blob);
      const w = scanImg.naturalWidth || scanImg.width;
      const h = scanImg.naturalHeight || scanImg.height;

      const form = new FormData();
      form.append("file", blob, filename);
      form.append("return_gradcam", "true");

      const resp = await fetch("/predict", { method: "POST", body: form });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Prediction request failed (${resp.status}).`);
      }

      const [maskImg, gradImg, gtImg] = await Promise.all([
        data.mask_png_b64 ? decodeBase64Image(data.mask_png_b64) : Promise.resolve(null),
        data.gradcam_png_b64 ? decodeBase64Image(data.gradcam_png_b64) : Promise.resolve(null),
        gtMaskB64 ? decodeBase64Image(gtMaskB64) : Promise.resolve(null),
      ]);

      state.scanImg = scanImg;
      state.maskCanvas = maskImg ? buildContourMaskLayer(maskImg, w, h, [230, 57, 70], 0.34) : null;
      state.gradcamCanvas = gradImg ? buildJetHeatmapLayer(gradImg, w, h) : null;
      state.gtCanvas = gtImg ? buildContourMaskLayer(gtImg, w, h, [22, 163, 74], 0.28) : null;
      state.gtLabel = gtLabel;
      state.result = data;

      const hasGt = Boolean(state.gtCanvas);
      els.toggleGt.hidden = !hasGt;
      if (!hasGt) {
        state.showGt = false;
        els.toggleGt.classList.remove("active");
        els.toggleGt.setAttribute("aria-pressed", "false");
      }

      els.toggleGradcam.disabled = !state.gradcamCanvas;
      renderViewer();
      renderResults();
    } catch (err) {
      showError(err && err.message ? err.message : "Could not analyse ultrasound image.");
    } finally {
      els.loadingScrim.hidden = true;
    }
  }

  async function checkHealth() {
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      if (resp.ok && data.models_loaded) {
        els.statusDot.className = "status-dot online";
        els.statusText.textContent = "API ready";
      } else {
        els.statusDot.className = "status-dot offline";
        els.statusText.textContent = "Models loading";
      }
    } catch {
      els.statusDot.className = "status-dot offline";
      els.statusText.textContent = "API offline";
    }

    try {
      const resp = await fetch("/demo-available");
      if (resp.ok) {
        const info = await resp.json();
        els.sampleBtn.hidden = !info.available;
      }
    } catch {
      els.sampleBtn.hidden = true;
    }
  }

  function wireControls() {
    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        analyseBlob(file, file.name);
        els.fileInput.value = "";
      }
    });

    els.uploadLabel.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });

    els.sampleBtn.addEventListener("click", async () => {
      showError("");
      els.loadingScrim.hidden = false;
      try {
        const resp = await fetch("/demo-sample");
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Could not load sample scan.");
        }
        const raw = atob(data.image_png_b64);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        const blob = new Blob([bytes], { type: "image/png" });
        await analyseBlob(blob, data.filename || "sample.png", {
          gtMaskB64: data.gt_mask_png_b64 || null,
          gtLabel: data.true_label || null,
        });
      } catch (err) {
        els.loadingScrim.hidden = true;
        showError(err && err.message ? err.message : "Could not load sample scan.");
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      els.lightbox.addEventListener(evt, (e) => {
        e.preventDefault();
        els.lightbox.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      els.lightbox.addEventListener(evt, (e) => {
        e.preventDefault();
        els.lightbox.classList.remove("drag-over");
      });
    });

    els.lightbox.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) analyseBlob(file, file.name);
    });

    document.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) analyseBlob(blob, "pasted.png");
          break;
        }
      }
    });

    const toggleChip = (btn, key) => {
      btn.addEventListener("click", () => {
        state[key] = !state[key];
        btn.classList.toggle("active", state[key]);
        btn.setAttribute("aria-pressed", String(state[key]));
        renderViewer();
      });
    };

    toggleChip(els.toggleLesion, "showLesion");
    toggleChip(els.toggleGradcam, "showGradcam");
    toggleChip(els.toggleGt, "showGt");

    const setMode = (mode) => {
      state.mode = mode;
      const isOverlay = mode === "overlay";
      els.modeOverlay.classList.toggle("active", isOverlay);
      els.modeOverlay.setAttribute("aria-pressed", String(isOverlay));
      els.modeSplit.classList.toggle("active", !isOverlay);
      els.modeSplit.setAttribute("aria-pressed", String(!isOverlay));
      renderViewer();
    };

    els.modeOverlay.addEventListener("click", () => setMode("overlay"));
    els.modeSplit.addEventListener("click", () => setMode("split"));

    els.opacitySlider.addEventListener("input", (e) => {
      state.opacity = Number(e.target.value) / 100;
      renderViewer();
    });
  }

  wireControls();
  checkHealth();
})();
