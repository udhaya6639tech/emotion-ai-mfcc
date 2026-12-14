/* EMOTION AI Frontend Controller */

const IS_STATIC_PAGES = window.location.hostname.endsWith("github.io");
const QUERY_API = new URLSearchParams(window.location.search).get("api");
if (QUERY_API) {
  localStorage.setItem("emotion_ai_api_base", QUERY_API.replace(/\/+$/, ""));
}

function getApiBase() {
  if (!IS_STATIC_PAGES) return "";
  return (localStorage.getItem("emotion_ai_api_base") || "").replace(/\/+$/, "");
}

function apiUrl(path) {
  const base = getApiBase();
  return base ? `${base}${path}` : path;
}

const EMOTION_COLORS = {
  Happy: "#FACC15",
  Sad: "#3B82F6",
  Angry: "#EF4444",
  Neutral: "#94A3B8",
  Fearful: "#A855F7",
  Disgust: "#22C55E",
  Surprised: "#F97316",
};

const SECTION_TITLES = {
  overview: "Overview",
  "speech-analysis": "Speech Analysis",
  "emotion-detection": "Emotion Detection",
  "mfcc-visualization": "MFCC Visualization",
  "analysis-history": "Analysis History",
  "model-performance": "Model Performance",
  "about-project": "About Project",
};

const state = {
  uploadedFileInfo: null,
  recordedBlob: null,
  mediaRecorder: null,
  mediaStream: null,
  audioChunks: [],
  analyser: null,
  audioCtx: null,
  animFrameId: null,
  recTimerId: null,
  recSeconds: 0,
  currentResult: null,
  charts: {
    overviewDist: null,
    emotionProb: null,
    classPerf: null,
  },
};

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initUploadHandlers();
  initMicrophoneHandlers();
  initHistoryHandlers();
  loadHealthAndOverview();
  loadModelPerformance();
  loadHistory();
  loadLatestVisualizations();
});

/* Navigation */
function initNavigation() {
  const navItems = document.querySelectorAll(".nav-item");
  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      switchSection(btn.dataset.section);
      document.getElementById("sidebar").classList.remove("open");
    });
  });

  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.jump));
  });

  document.getElementById("quickAnalyzeBtn").addEventListener("click", () => {
    switchSection("speech-analysis");
  });

  document.getElementById("mobileMenuBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });
}

function switchSection(sectionId) {
  document.querySelectorAll(".nav-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.section === sectionId);
  });
  document.querySelectorAll(".section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `section-${sectionId}`);
  });
  document.getElementById("pageHeading").textContent = SECTION_TITLES[sectionId] || "EMOTION AI";
}

/* Health & Overview */
async function loadHealthAndOverview() {
  if (IS_STATIC_PAGES && !getApiBase()) {
    document.getElementById("systemStatusPill").className = "status-pill";
    document.getElementById("systemStatusText").textContent = "Connect Backend";
    document.getElementById("sidebarModelLabel").textContent = "Static Frontend";
    const perfBody = document.getElementById("overviewPerfBody");
    if (perfBody) {
      perfBody.innerHTML = `
        <p class="muted">GitHub Pages hosts the static UI. Connect your deployed Flask backend URL (e.g. Render) to enable live MFCC extraction and ML predictions:</p>
        <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;">
          <input type="url" id="backendUrlInput" class="input-field" placeholder="https://your-backend.onrender.com" style="flex:1;min-width:220px;" />
          <button type="button" class="btn btn-primary btn-sm" onclick="saveBackendUrl()">Connect</button>
        </div>
      `;
    }
    renderOverviewDistributionChart({});
    return;
  }

  try {
    const [healthRes, overviewRes] = await Promise.all([
      fetch(apiUrl("/health")),
      fetch(apiUrl("/overview")),
    ]);
    const health = await healthRes.json();
    const overview = await overviewRes.json();

    const statusPill = document.getElementById("systemStatusPill");
    const statusText = document.getElementById("systemStatusText");
    const setupBanner = document.getElementById("setupBanner");
    const sidebarLabel = document.getElementById("sidebarModelLabel");

    if (health.model_trained) {
      statusPill.className = "status-pill ready";
      statusText.textContent = "Model Ready";
      setupBanner.classList.add("hidden");
      sidebarLabel.textContent = overview.model_status.model_name || "Trained ML Model";
    } else {
      statusPill.className = "status-pill";
      statusText.textContent = "Setup Required";
      setupBanner.classList.remove("hidden");
      sidebarLabel.textContent = "Model Not Trained";
    }

    renderOverview(overview);
  } catch (err) {
    document.getElementById("systemStatusPill").className = "status-pill error";
    document.getElementById("systemStatusText").textContent = "Backend Offline";
  }
}

function renderOverview(data) {
  const stats = data.stats || {};
  const modelStatus = data.model_status || {};
  const perf = data.performance_summary;

  document.getElementById("kpiTotalAnalyses").textContent = stats.total_analyses ?? 0;
  document.getElementById("kpiTopEmotion").textContent = stats.most_detected_emotion || "No data yet";
  document.getElementById("kpiLatestAnalysis").textContent = stats.latest_analysis
    ? `${stats.latest_analysis.predicted_emotion} (${stats.latest_analysis.confidence}%)`
    : "None yet";
  document.getElementById("kpiModelStatus").textContent = modelStatus.trained
    ? `Ready (${perf ? perf.accuracy + "%" : "Trained"})`
    : "Setup Required";

  renderOverviewDistributionChart(stats.emotion_distribution || {});

  const perfBody = document.getElementById("overviewPerfBody");
  if (!modelStatus.trained || !perf) {
    perfBody.innerHTML = `
      <p class="muted"><strong>Model training required – Please configure the RAVDESS dataset.</strong></p>
      <p class="muted">Metrics will appear automatically after running <code>python train_model.py</code>.</p>
    `;
  } else {
    perfBody.innerHTML = `
      <div class="feature-stats-grid">
        <div class="feature-pill"><span>Classifier</span><strong>${modelStatus.model_name}</strong></div>
        <div class="feature-pill"><span>Test Accuracy</span><strong>${perf.accuracy}%</strong></div>
        <div class="feature-pill"><span>Macro F1-Score</span><strong>${perf.f1_score}%</strong></div>
        <div class="feature-pill"><span>Macro Precision</span><strong>${perf.precision}%</strong></div>
      </div>
    `;
  }

  const tbody = document.getElementById("overviewRecentBody");
  const recent = stats.recent_analyses || [];
  if (!recent.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No analyses recorded yet.</td></tr>`;
  } else {
    tbody.innerHTML = recent
      .map(
        (r) => `
      <tr>
        <td>#${r.id}</td>
        <td>${escapeHtml(r.audio_filename)}</td>
        <td>${renderEmotionBadge(r.predicted_emotion)}</td>
        <td>${r.confidence}%</td>
        <td>${r.audio_duration}s</td>
        <td>${r.created_at}</td>
        <td><button class="btn btn-ghost btn-xs" onclick="viewAnalysisById(${r.id})">Inspect</button></td>
      </tr>`
      )
      .join("");
  }
}

function renderOverviewDistributionChart(dist) {
  const ctx = document.getElementById("overviewDistributionChart");
  if (state.charts.overviewDist) state.charts.overviewDist.destroy();

  const labels = Object.keys(EMOTION_COLORS);
  const values = labels.map((l) => dist[l] || 0);
  const colors = labels.map((l) => EMOTION_COLORS[l]);

  state.charts.overviewDist = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Analyses Count",
          data: values,
          backgroundColor: colors,
          borderRadius: 8,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#cbd5e1" }, grid: { display: false } },
        y: { beginAtZero: true, ticks: { stepSize: 1, color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
    },
  });
}

/* Upload Audio */
function initUploadHandlers() {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("audioFileInput");
  const browseBtn = document.getElementById("browseAudioBtn");
  const analyzeBtn = document.getElementById("analyzeSpeechBtn");

  browseBtn.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length) handleFileUpload(e.target.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });

  analyzeBtn.addEventListener("click", runAnalyzeUploadedOrRecorded);
}

async function handleFileUpload(file) {
  hideAnalysisError();
  const formData = new FormData();
  formData.append("audio", file);

  try {
    const res = await fetch(apiUrl("/upload"), { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");

    state.uploadedFileInfo = data;
    state.recordedBlob = null;

    document.getElementById("uploadedFileName").textContent = data.audio_filename;
    document.getElementById("uploadedFileDuration").textContent = `Duration: ${data.audio_duration}s`;
    const player = document.getElementById("uploadAudioPlayer");
    player.src = apiUrl(data.audio_url);
    document.getElementById("uploadPreviewCard").classList.remove("hidden");

    document.getElementById("analyzeSpeechBtn").disabled = false;
    document.getElementById("analyzeStatusText").textContent = `Ready to analyze "${data.audio_filename}".`;
  } catch (err) {
    showAnalysisError(err.message);
  }
}

async function runAnalyzeUploadedOrRecorded() {
  hideAnalysisError();
  if (state.uploadedFileInfo) {
    await executeAnalysisRequest(apiUrl("/analyze"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        stored_filename: state.uploadedFileInfo.stored_filename,
        audio_filename: state.uploadedFileInfo.audio_filename,
        source_type: "upload",
      }),
    });
  } else if (state.recordedBlob) {
    await analyzeRecordedBlob();
  }
}

/* Microphone Recording */
function initMicrophoneHandlers() {
  document.getElementById("startRecBtn").addEventListener("click", startRecording);
  document.getElementById("stopRecBtn").addEventListener("click", stopRecording);
  document.getElementById("analyzeMicBtn").addEventListener("click", analyzeRecordedBlob);
  drawIdleWaveform();
}

function drawIdleWaveform() {
  const canvas = document.getElementById("micWaveformCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, canvas.height / 2);
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
}

async function startRecording() {
  hideAnalysisError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showAnalysisError("Microphone recording is not supported in this browser.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.mediaStream = stream;
    state.audioChunks = [];
    state.recordedBlob = null;

    const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    state.mediaRecorder = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) state.audioChunks.push(e.data);
    };

    recorder.onstop = () => {
      const blob = new Blob(state.audioChunks, { type: recorder.mimeType || "audio/webm" });
      state.recordedBlob = blob;
      state.uploadedFileInfo = null;
      const url = URL.createObjectURL(blob);
      document.getElementById("micAudioPlayer").src = url;
      document.getElementById("micDurationText").textContent = `Duration: ${state.recSeconds}s`;
      document.getElementById("micPreviewCard").classList.remove("hidden");
      document.getElementById("analyzeSpeechBtn").disabled = false;
      document.getElementById("analyzeStatusText").textContent = "Recorded speech ready for MFCC analysis.";
    };

    // Live Waveform via Web Audio AnalyserNode
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    state.audioCtx = audioCtx;
    state.analyser = analyser;

    recorder.start();
    state.recSeconds = 0;
    document.getElementById("recTimer").textContent = "00:00";
    document.getElementById("recStateBadge").textContent = "Recording...";
    document.getElementById("startRecBtn").disabled = true;
    document.getElementById("stopRecBtn").disabled = false;

    state.recTimerId = setInterval(() => {
      state.recSeconds += 1;
      const mins = String(Math.floor(state.recSeconds / 60)).padStart(2, "0");
      const secs = String(state.recSeconds % 60).padStart(2, "0");
      document.getElementById("recTimer").textContent = `${mins}:${secs}`;
    }, 1000);

    drawLiveWaveform();
  } catch (err) {
    showAnalysisError(`Microphone access error: ${err.message}`);
  }
}

function drawLiveWaveform() {
  const canvas = document.getElementById("micWaveformCanvas");
  const ctx = canvas.getContext("2d");
  const bufferLen = state.analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLen);

  function render() {
    state.animFrameId = requestAnimationFrame(render);
    state.analyser.getByteTimeDomainData(dataArray);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#38bdf8";
    ctx.beginPath();

    const sliceWidth = canvas.width / bufferLen;
    let x = 0;
    for (let i = 0; i < bufferLen; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * canvas.height) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }
  render();
}

function stopRecording() {
  if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
    state.mediaRecorder.stop();
  }
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
  }
  if (state.animFrameId) cancelAnimationFrame(state.animFrameId);
  if (state.recTimerId) clearInterval(state.recTimerId);
  if (state.audioCtx) state.audioCtx.close().catch(() => {});

  document.getElementById("recStateBadge").textContent = "Recorded";
  document.getElementById("startRecBtn").disabled = false;
  document.getElementById("stopRecBtn").disabled = true;
}

async function analyzeRecordedBlob() {
  if (!state.recordedBlob) return;
  const formData = new FormData();
  formData.append("audio", state.recordedBlob, `mic_recording_${Date.now()}.webm`);
  await executeAnalysisRequest(apiUrl("/record"), { method: "POST", body: formData });
}

async function executeAnalysisRequest(url, options) {
  const processing = document.getElementById("processingBanner");
  processing.classList.remove("hidden");
  hideAnalysisError();

  try {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed");

    state.currentResult = data;
    renderEmotionResult(data);
    renderVisualizations(data);
    loadHealthAndOverview();
    loadHistory();
    switchSection("emotion-detection");
  } catch (err) {
    showAnalysisError(err.message);
  } finally {
    processing.classList.add("hidden");
  }
}

/* Render Emotion Detection Result */
function renderEmotionResult(data) {
  document.getElementById("emotionEmptyState").classList.add("hidden");
  document.getElementById("emotionResultContainer").classList.remove("hidden");

  const color = data.color || EMOTION_COLORS[data.predicted_emotion] || "#38BDF8";
  const iconWrap = document.getElementById("resultEmotionIconWrap");
  iconWrap.style.borderColor = color;
  iconWrap.style.background = `${color}22`;
  iconWrap.style.color = color;

  const iconEl = document.getElementById("resultEmotionIcon");
  iconEl.className = `fa-solid ${data.icon || "fa-wave-square"}`;

  const emoTitle = document.getElementById("resultEmotionName");
  emoTitle.textContent = data.predicted_emotion;
  emoTitle.style.color = color;

  document.getElementById("resultEmotionDesc").textContent = data.description || "";
  document.getElementById("resultConfidence").textContent = `${data.confidence}%`;
  document.getElementById("resultDuration").textContent = `${data.audio_duration}s`;
  document.getElementById("resultModelName").textContent = data.model_name || "Trained ML Model";
  document.getElementById("resultFeatureStatus").textContent = data.feature_extraction_status || "Completed";
  if (data.caveat) document.getElementById("resultCaveat").textContent = data.caveat;

  renderProbabilityChart(data.probabilities || {});

  const featuresGrid = document.getElementById("featureStatsGrid");
  const features = data.features || {};
  featuresGrid.innerHTML = Object.entries(features)
    .map(
      ([k, v]) => `
    <div class="feature-pill">
      <span>${escapeHtml(k.replace(/_/g, " ").toUpperCase())}</span>
      <strong>${escapeHtml(String(v))}</strong>
    </div>`
    )
    .join("");

  document.getElementById("viewResultPlotsBtn").onclick = () => switchSection("mfcc-visualization");
  document.getElementById("downloadResultPdfBtn").onclick = () => {
    window.location.href = apiUrl(`/report/${data.id}`);
  };
}

function renderProbabilityChart(probs) {
  const ctx = document.getElementById("emotionProbChart");
  if (state.charts.emotionProb) state.charts.emotionProb.destroy();

  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const labels = sorted.map(([k]) => k);
  const values = sorted.map(([, v]) => v);
  const colors = labels.map((l) => EMOTION_COLORS[l] || "#38BDF8");

  state.charts.emotionProb = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Probability (%)",
          data: values,
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, ticks: { color: "#cbd5e1", callback: (v) => v + "%" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y: { ticks: { color: "#f8fafc", font: { weight: "600" } }, grid: { display: false } },
      },
    },
  });
}

/* Visualizations */
async function loadLatestVisualizations() {
  if (IS_STATIC_PAGES && !getApiBase()) return;
  try {
    const res = await fetch(apiUrl("/visualizations"));
    const data = await res.json();
    if (data.available) renderVisualizations(data);
  } catch (_) {}
}

function renderVisualizations(data) {
  const plots = data.plots || {};
  const entries = [
    ["waveform", "1. Audio Waveform"],
    ["mfcc_heatmap", "2. MFCC Heatmap"],
    ["mel_spectrogram", "3. Mel Spectrogram"],
    ["spectral_centroid", "4. Spectral Centroid"],
    ["zero_crossing_rate", "5. Zero Crossing Rate"],
    ["rms_energy", "6. RMS Energy"],
    ["chroma", "7. Chroma STFT Features"],
  ].filter(([key]) => plots[key]);

  if (!entries.length) return;

  document.getElementById("vizEmptyState").classList.add("hidden");
  const grid = document.getElementById("plotsGrid");
  grid.classList.remove("hidden");
  document.getElementById("vizAnalysisBadge").textContent = `${data.analysis_uid || ""} – ${data.audio_filename || ""}`;

  grid.innerHTML = entries
    .map(
      ([key, title]) => `
    <div class="glass-card plot-card">
      <div class="card-header"><h3>${title}</h3></div>
      <img src="${apiUrl(plots[key])}?t=${Date.now()}" alt="${title}" loading="lazy" />
    </div>`
    )
    .join("");
}

/* History */
function initHistoryHandlers() {
  const searchInput = document.getElementById("historySearchInput");
  const emotionFilter = document.getElementById("historyEmotionFilter");
  const clearBtn = document.getElementById("clearHistoryBtn");
  const modal = document.getElementById("confirmModal");

  searchInput.addEventListener("input", loadHistory);
  emotionFilter.addEventListener("change", loadHistory);

  clearBtn.addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("cancelClearBtn").addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("confirmClearBtn").addEventListener("click", async () => {
    await fetch(apiUrl("/history"), { method: "DELETE" });
    modal.classList.add("hidden");
    loadHistory();
    loadHealthAndOverview();
  });
}

async function loadHistory() {
  if (IS_STATIC_PAGES && !getApiBase()) {
    document.getElementById("historyTableBody").innerHTML =
      `<tr><td colspan="9" class="empty-cell">Connect a Flask backend URL on the Overview page to load SQLite history.</td></tr>`;
    return;
  }
  const search = document.getElementById("historySearchInput").value.trim();
  const emotion = document.getElementById("historyEmotionFilter").value;
  const params = new URLSearchParams();
  if (search) params.set("search", search);
  if (emotion && emotion !== "All") params.set("emotion", emotion);

  const res = await fetch(apiUrl(`/history?${params.toString()}`));
  const data = await res.json();
  const tbody = document.getElementById("historyTableBody");

  if (!data.records || !data.records.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No matching analysis records found.</td></tr>`;
    return;
  }

  tbody.innerHTML = data.records
    .map(
      (r) => `
    <tr>
      <td>#${r.id}</td>
      <td>${escapeHtml(r.audio_filename)}</td>
      <td>${escapeHtml(r.source_type)}</td>
      <td>${renderEmotionBadge(r.predicted_emotion)}</td>
      <td>${r.confidence}%</td>
      <td>${r.audio_duration}s</td>
      <td>${escapeHtml(r.model_version)}</td>
      <td>${r.created_at}</td>
      <td>
        <div class="btn-group">
          <button class="btn btn-ghost btn-xs" onclick="viewAnalysisById(${r.id})">Details</button>
          <a class="btn btn-secondary btn-xs" href="${apiUrl(`/report/${r.id}`)}">PDF</a>
        </div>
      </td>
    </tr>`
    )
    .join("");
}

window.viewAnalysisById = async function (id) {
  const res = await fetch(apiUrl(`/history/${id}`));
  if (!res.ok) return;
  const data = await res.json();
  renderEmotionResult(data);
  renderVisualizations(data);
  switchSection("emotion-detection");
};

/* Model Performance */
async function loadModelPerformance() {
  if (IS_STATIC_PAGES && !getApiBase()) {
    document.getElementById("perfNotTrainedCard").classList.remove("hidden");
    document.getElementById("perfContentContainer").classList.add("hidden");
    return;
  }
  const res = await fetch(apiUrl("/model-performance"));
  const data = await res.json();

  const notTrainedCard = document.getElementById("perfNotTrainedCard");
  const content = document.getElementById("perfContentContainer");

  if (!data.trained) {
    notTrainedCard.classList.remove("hidden");
    content.classList.add("hidden");
    return;
  }

  notTrainedCard.classList.add("hidden");
  content.classList.remove("hidden");

  const m = data.metrics;
  document.getElementById("perfAccuracy").textContent = `${m.accuracy}%`;
  document.getElementById("perfPrecision").textContent = `${m.precision}%`;
  document.getElementById("perfRecall").textContent = `${m.recall}%`;
  document.getElementById("perfF1").textContent = `${m.f1_score}%`;
  document.getElementById("perfModelBadge").textContent = `${data.model_name} (v${data.model_version})`;

  const cmContainer = document.getElementById("confusionMatrixContainer");
  if (data.confusion_matrix_plot) {
    cmContainer.innerHTML = `<img src="${apiUrl(data.confusion_matrix_plot)}?t=${Date.now()}" alt="Confusion Matrix" />`;
  }

  const perClass = m.per_class_metrics || [];
  document.getElementById("classReportBody").innerHTML = perClass
    .map(
      (c) => `
    <tr>
      <td>${renderEmotionBadge(c.emotion)}</td>
      <td>${c.precision}%</td>
      <td>${c.recall}%</td>
      <td>${c.f1_score}%</td>
      <td>${c.support}</td>
    </tr>`
    )
    .join("");

  const ctx = document.getElementById("classPerfChart");
  if (state.charts.classPerf) state.charts.classPerf.destroy();
  state.charts.classPerf = new Chart(ctx, {
    type: "bar",
    data: {
      labels: perClass.map((c) => c.emotion),
      datasets: [
        { label: "Precision (%)", data: perClass.map((c) => c.precision), backgroundColor: "#38BDF8" },
        { label: "Recall (%)", data: perClass.map((c) => c.recall), backgroundColor: "#A855F7" },
        { label: "F1-Score (%)", data: perClass.map((c) => c.f1_score), backgroundColor: "#34D399" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: "#cbd5e1" }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
    },
  });
}

/* Helpers */
function renderEmotionBadge(emotion) {
  const color = EMOTION_COLORS[emotion] || "#38BDF8";
  return `<span class="emotion-tag" style="background:${color}22;color:${color};border:1px solid ${color}55;">${escapeHtml(emotion)}</span>`;
}

function showAnalysisError(msg) {
  document.getElementById("analysisErrorText").textContent = msg;
  document.getElementById("analysisErrorBanner").classList.remove("hidden");
}

function hideAnalysisError() {
  document.getElementById("analysisErrorBanner").classList.add("hidden");
}

window.saveBackendUrl = function () {
  const input = document.getElementById("backendUrlInput");
  if (!input) return;
  const val = input.value.trim().replace(/\/+$/, "");
  if (val) {
    localStorage.setItem("emotion_ai_api_base", val);
    loadHealthAndOverview();
    loadModelPerformance();
    loadHistory();
    loadLatestVisualizations();
  }
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
