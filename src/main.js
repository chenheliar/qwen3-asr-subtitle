// Tauri frontend. Uses the global Tauri API (withGlobalTauri: true),
// so no bundler / npm build step is needed.
//
// Layout: left navigation with three features plus settings.
//   f1 视频生成字幕 / f2 视频生成翻译字幕 / f3 字幕翻译
// Each feature keeps its own queue; jobs run one at a time globally
// (frontend scheduler) so they never fight over the GPU. The model
// stays resident in the backend from startup until exit.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { getCurrentWebview } = window.__TAURI__.webview;

const MEDIA_EXTENSIONS = new Set([
  "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v", "wmv",
  "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus",
]);
const SUBTITLE_EXTENSIONS = new Set(["srt", "vtt", "ass"]);
const BURNABLE_EXTENSIONS = new Set(["srt", "vtt", "ass"]);
const TARGET_LANGUAGES = [
  ["中文", "zh"], ["英语", "en"], ["日语", "ja"], ["韩语", "ko"],
  ["粤语", "yue"], ["法语", "fr"], ["德语", "de"], ["西班牙语", "es"],
  ["葡萄牙语", "pt"], ["意大利语", "it"], ["俄语", "ru"],
  ["泰语", "th"], ["越南语", "vi"],
];
const PROVIDER_NAMES = {
  openai: "OpenAI", gemini: "Gemini", deepseek: "DeepSeek", custom: "自定义",
};
const PROVIDER_DEFAULT_MODELS = {
  openai: "gpt-4o-mini",
  gemini: "gemini-2.5-flash",
  deepseek: "deepseek-chat",
  custom: "",
};
const JOB_KIND_TO_FEATURE = {
  transcribe: "f1",
  transcribe_translate: "f2",
  subtitle_translation: "f3",
};

const $ = (id) => document.getElementById(id);
const state = {
  page: "f1",
  language: localStorage.getItem("language") || "auto",
  format: localStorage.getItem("format") || "srt",
  overwrite: localStorage.getItem("overwrite") !== "0",
  modelReady: false,
  modelDescription: null,
  modelStatus: "unconfigured",
  translation: null,
  hasApiKey: false,
  defaultPrompt: "",
  recognition: { silence_profile: "standard", output_dir_mode: "beside", output_dir: null },
  bilingualOrder: "original_first",
  mode: { f2: "bilingual", f3: "bilingual", settings: "bilingual" },
  features: {
    f1: { items: new Map(), lastOutputDir: null },
    f2: { items: new Map(), lastOutputDir: null },
    f3: { items: new Map(), lastOutputDir: null },
  },
  jobQueue: [], // {feature, item, command, params, kind, startedAt}
  runningJob: null,
  editor: { path: null, format: "srt", dirty: false },
};

function log(message) {
  const el = $("log");
  el.textContent += message + "\n";
  el.scrollTop = el.scrollHeight;
}
function fileName(path) { return path.split(/[\\/]/).pop(); }
function dirName(path) {
  const idx = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  return idx > 0 ? path.slice(0, idx) : path;
}
function extension(path) { return (path.split(".").pop() || "").toLowerCase(); }
function setStatus(feature, message) { $(`status-${feature}`).textContent = message; }
function setProgress(feature, percent) {
  $(`progress-${feature}`).style.width = `${Math.max(0, Math.min(100, percent))}%`;
}
function formatEta(seconds) {
  if (!isFinite(seconds) || seconds < 0) return "";
  const total = Math.round(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
function etaText(job, percent) {
  if (!job || !job.startedAt || percent < 3 || percent >= 100) return "";
  const elapsed = (Date.now() - job.startedAt) / 1000;
  const eta = elapsed * (100 - percent) / percent;
  return ` · 预计剩余 ${formatEta(eta)}`;
}

// ------------------------------------------------------------ navigation ----
function showPage(page) {
  state.page = page;
  for (const p of ["f1", "f2", "f3", "settings"]) {
    $(`page-${p}`).classList.toggle("hidden", p !== page);
    $(`nav-${p}`).classList.toggle("on", p === page);
  }
}
function showSettings(tab) {
  showPage("settings");
  for (const t of ["model", "translation"]) {
    $(`settings-${t}`).classList.toggle("hidden", t !== tab);
    $(`tab-${t}`).classList.toggle("on", t === tab);
  }
}
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.page === "settings") showSettings("model");
    else showPage(btn.dataset.page);
  });
});
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => showSettings(btn.dataset.tab));
});

// ----------------------------------------------------------------- setup ----
function modelStatusText() {
  if (!state.modelDescription) return "模型：未配置";
  const suffix = {
    resident: "（已常驻）",
    loading: "（加载中…）",
    unconfigured: "",
  }[state.modelStatus] ||
    (state.modelStatus.startsWith("error:") ? "（加载失败）" : "");
  return `模型：${state.modelDescription}${suffix}`;
}
function refreshModelStatus() {
  $("nav-model").textContent = modelStatusText();
  if (state.modelStatus.startsWith("error:")) {
    $("model-status").textContent =
      `模型预加载失败：${state.modelStatus.slice(6)} 生成字幕时会重试。`;
  }
}
async function refreshSetup() {
  const info = await invoke("get_setup_state");
  state.modelReady = info.model_ready;
  state.modelDescription = info.model_description || null;
  if (info.model_status) state.modelStatus = info.model_status;
  $("model-path").textContent = info.model_path || "尚未配置";
  $("model-description").textContent =
    info.model_description || (info.model_path ? "找不到模型文件，请重新选择" : "未配置");
  refreshModelStatus();
  if (!info.ffmpeg_ready) {
    $("model-status").textContent = "安装包里缺少 ffmpeg，请重新安装应用。";
  } else if (info.model_ready && !state.modelStatus.startsWith("error:")) {
    $("model-status").textContent = "✅ 模型文件已配置好，启动后常驻显卡。";
  }
  return info.model_ready;
}

$("pick-model-button").addEventListener("click", async () => {
  try {
    const result = await invoke("pick_model_folder");
    if (!result) return;
    if (result.ok) {
      log(`模型已配置：${result.asr_model_path}`);
      await refreshSetup();
      showPage("f1");
    } else {
      $("model-status").textContent = result.message;
    }
  } catch (err) {
    $("model-status").textContent = `选择失败：${err}`;
  }
});

// -------------------------------------------------------------- language ----
function selectLanguage(language) {
  state.language = language;
  localStorage.setItem("language", language);
  for (const f of ["f1", "f2"]) {
    document.querySelectorAll(`#language-row-${f} .chip`).forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.language === language);
    });
    const more = $(`language-more-${f}`);
    more.value = [...more.options].some((o) => o.value === language) ? language : "";
  }
}
for (const f of ["f1", "f2"]) {
  document.querySelectorAll(`#language-row-${f} .chip`).forEach((btn) => {
    btn.addEventListener("click", () => selectLanguage(btn.dataset.language));
  });
  $(`language-more-${f}`).addEventListener("change", (e) => {
    if (e.target.value) selectLanguage(e.target.value);
  });
}

// ----------------------------------------------------------- output opts ----
function selectFormat(format) {
  state.format = format;
  localStorage.setItem("format", format);
  document.querySelectorAll("#format-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.format === format);
  });
}
document.querySelectorAll("#format-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => selectFormat(btn.dataset.format));
});
$("overwrite-check").addEventListener("change", (e) => {
  state.overwrite = e.target.checked;
  localStorage.setItem("overwrite", state.overwrite ? "1" : "0");
});

function selectMode(scope, mode) {
  state.mode[scope] = mode;
  document.querySelectorAll(`#mode-row-${scope} .chip`).forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.mode === mode);
  });
}
for (const scope of ["f2", "f3", "settings"]) {
  document.querySelectorAll(`#mode-row-${scope} .chip`).forEach((btn) => {
    btn.addEventListener("click", () => selectMode(scope, btn.dataset.mode));
  });
}

// ------------------------------------------------- recognition settings ----
async function saveRecognitionSettings() {
  try {
    await invoke("save_recognition_settings", { settings: state.recognition });
  } catch (err) {
    log(`保存识别设置失败：${err}`);
  }
}
function applyRecognitionSettings(settings) {
  state.recognition = {
    silence_profile: settings.silence_profile || "standard",
    output_dir_mode: settings.output_dir_mode || "beside",
    output_dir: settings.output_dir || null,
  };
  document.querySelectorAll("#silence-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.silence === state.recognition.silence_profile);
  });
  document.querySelectorAll("#output-dir-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.outputDir === state.recognition.output_dir_mode);
  });
  $("output-dir-path").textContent =
    state.recognition.output_dir_mode === "custom"
      ? (state.recognition.output_dir || "还没选择文件夹")
      : "";
}
document.querySelectorAll("#silence-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.recognition.silence_profile = btn.dataset.silence;
    applyRecognitionSettings(state.recognition);
    saveRecognitionSettings();
  });
});
document.querySelectorAll("#output-dir-row .chip").forEach((btn) => {
  btn.addEventListener("click", async () => {
    state.recognition.output_dir_mode = btn.dataset.outputDir;
    if (btn.dataset.outputDir === "custom" && !state.recognition.output_dir) {
      const picked = await invoke("pick_folder", { title: "选择字幕输出文件夹" });
      if (picked) state.recognition.output_dir = picked;
    }
    applyRecognitionSettings(state.recognition);
    saveRecognitionSettings();
  });
});
$("pick-output-dir").addEventListener("click", async () => {
  const picked = await invoke("pick_folder", { title: "选择字幕输出文件夹" });
  if (!picked) return;
  state.recognition.output_dir = picked;
  state.recognition.output_dir_mode = "custom";
  applyRecognitionSettings(state.recognition);
  saveRecognitionSettings();
});

// ----------------------------------------------------------- translation ----
function fillTargetSelects() {
  for (const id of ["target-f2", "target-f3", "target-language"]) {
    const select = $(id);
    select.innerHTML = "";
    for (const [name, code] of TARGET_LANGUAGES) {
      const option = document.createElement("option");
      option.value = name;
      option.dataset.code = code;
      option.textContent = name;
      select.appendChild(option);
    }
  }
}
function providerLabel() {
  if (!state.translation) return "翻译服务未配置";
  const name = PROVIDER_NAMES[state.translation.provider] || state.translation.provider;
  const model = state.translation.model || PROVIDER_DEFAULT_MODELS[state.translation.provider];
  return model ? `${name} · ${model}` : name;
}
function refreshProviderLabels() {
  for (const f of ["f2", "f3"]) $(`provider-${f}`).textContent = providerLabel();
}
$("provider-f2").addEventListener("click", () => showSettings("translation"));
$("provider-f3").addEventListener("click", () => showSettings("translation"));

function selectOrder(order) {
  state.bilingualOrder = order;
  document.querySelectorAll("#order-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.order === order);
  });
}
document.querySelectorAll("#order-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => selectOrder(btn.dataset.order));
});

function collectTranslationSettings() {
  const target = $("target-language");
  const option = target.options[target.selectedIndex];
  return {
    enabled: true,
    provider: $("provider").value,
    model: $("translation-model").value.trim(),
    base_url: $("base-url").value.trim(),
    target_language: target.value,
    target_code: option ? option.dataset.code : "",
    output_mode: state.mode.settings,
    prompt: $("translation-prompt").value,
    glossary: $("glossary").value,
    bilingual_order: state.bilingualOrder,
  };
}
function applyTranslationSettings(settings, hasApiKey) {
  state.translation = settings;
  state.hasApiKey = hasApiKey;
  $("provider").value = settings.provider || "openai";
  $("translation-model").value =
    settings.model || PROVIDER_DEFAULT_MODELS[$("provider").value] || "";
  $("base-url").value = settings.base_url || "";
  $("base-url-row").classList.toggle("hidden", $("provider").value !== "custom");
  $("target-language").value = settings.target_language || "中文";
  $("translation-prompt").value = settings.prompt || state.defaultPrompt;
  $("glossary").value = settings.glossary || "";
  selectOrder(settings.bilingual_order || "original_first");
  $("api-key-status").textContent = hasApiKey
    ? "API Key 已保存到系统凭据管理器，留空表示不修改。"
    : "API Key 会保存到系统凭据管理器，不会写进配置文件。";
  for (const f of ["f2", "f3"]) {
    $(`target-${f}`).value = settings.target_language || "中文";
    selectMode(f, settings.output_mode || "bilingual");
  }
  selectMode("settings", settings.output_mode || "bilingual");
  refreshProviderLabels();
}
async function loadTranslationSettings() {
  const view = await invoke("get_translation_settings");
  state.defaultPrompt = view.default_prompt || "";
  applyTranslationSettings(view.settings, view.has_api_key);
}
async function saveTranslationSettings() {
  const settings = collectTranslationSettings();
  const apiKey = $("api-key").value.trim();
  const hasApiKey = await invoke("save_translation_settings", {
    settings,
    apiKey: apiKey || null,
  });
  $("api-key").value = "";
  applyTranslationSettings(settings, hasApiKey);
  return settings;
}
$("provider").addEventListener("change", (e) => {
  const provider = e.target.value;
  $("base-url-row").classList.toggle("hidden", provider !== "custom");
  const modelInput = $("translation-model");
  const knownDefaults = Object.values(PROVIDER_DEFAULT_MODELS);
  if (!modelInput.value.trim() || knownDefaults.includes(modelInput.value.trim())) {
    modelInput.value = PROVIDER_DEFAULT_MODELS[provider] || "";
  }
  $("api-key-status").textContent =
    "切换服务后请确认 API Key 对应当前服务，填好后点保存。";
});
$("save-translation-button").addEventListener("click", async () => {
  try {
    await saveTranslationSettings();
    $("translation-status").textContent = "✅ 翻译设置已保存。";
  } catch (err) {
    $("translation-status").textContent = `保存失败：${err}`;
  }
});
$("test-translation-button").addEventListener("click", async () => {
  const button = $("test-translation-button");
  button.disabled = true;
  $("translation-status").textContent = "正在测试连接…";
  try {
    await saveTranslationSettings();
    const sample = await invoke("test_translation");
    $("translation-status").textContent = `✅ 连接成功，测试译文：${sample}`;
  } catch (err) {
    $("translation-status").textContent = `❌ 测试失败：${err}`;
  } finally {
    button.disabled = false;
  }
});
$("reset-prompt-button").addEventListener("click", () => {
  $("translation-prompt").value = state.defaultPrompt;
});

// ----------------------------------------------------------------- queue ----
function makeButton(text, className, onClick) {
  const btn = document.createElement("button");
  btn.className = `q-btn ${className || ""}`;
  btn.textContent = text;
  btn.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
  return btn;
}

function renderItemActions(item) {
  item.actionsEl.innerHTML = "";
  const { feature } = item;
  if (item.status === "waiting") {
    const select = document.createElement("select");
    select.className = "q-track-select";
    for (const track of item.tracks || []) {
      const option = document.createElement("option");
      option.value = track.index;
      option.textContent = track.label;
      select.appendChild(option);
    }
    select.value = String(item.audioTrack || 0);
    select.addEventListener("change", () => {
      item.audioTrack = Number(select.value);
    });
    item.trackSelect = select;
    item.actionsEl.append(
      select,
      makeButton("选择音轨后开始", "primary", () => {
        item.status = "queued";
        item.li.classList.remove("waiting");
        item.badge.textContent = "排队中";
        renderItemActions(item);
        enqueueItem(item);
      }),
    );
  }
  if (item.status === "done" && item.output && SUBTITLE_EXTENSIONS.has(extension(item.output))) {
    item.actionsEl.appendChild(
      makeButton("预览编辑", "", () => openEditor(item.output)));
  }
  if ((feature === "f1" || feature === "f2") && item.status === "done" &&
      item.output && BURNABLE_EXTENSIONS.has(extension(item.output))) {
    item.actionsEl.appendChild(
      makeButton("烧录到视频", "", () => enqueueBurn(item)));
  }
  if (item.status === "error" || item.status === "cancelled") {
    item.actionsEl.appendChild(makeButton("重试", "primary", () => retryItem(item)));
  }
  if (item.status !== "running") {
    item.actionsEl.appendChild(makeButton("移除", "", () => removeItem(item)));
  }
}

function addQueueItem(feature, path) {
  const existing = state.features[feature].items.get(path);
  if (existing) return null;
  const li = document.createElement("li");
  const main = document.createElement("div");
  main.className = "q-main";
  const name = document.createElement("span");
  name.className = "q-name";
  name.textContent = fileName(path);
  const sub = document.createElement("span");
  sub.className = "q-sub";
  main.append(name, sub);
  const badge = document.createElement("span");
  badge.className = "q-state";
  badge.textContent = "排队中";
  const actionsEl = document.createElement("span");
  actionsEl.className = "q-actions";
  li.append(main, badge, actionsEl);
  $(`queue-${feature}`).appendChild(li);
  const item = {
    feature, path, li, badge, sub, actionsEl,
    status: "queued", output: null, audioTrack: 0, tracks: null,
    snapshot: null,
  };
  state.features[feature].items.set(path, item);
  renderItemActions(item);
  return item;
}

function removeItem(item) {
  if (item.status === "running") return;
  state.jobQueue = state.jobQueue.filter((job) => job.item !== item);
  item.li.remove();
  state.features[item.feature].items.delete(item.path);
  refreshRunDots();
}

function retryItem(item) {
  item.status = "queued";
  item.li.classList.remove("error", "done");
  item.badge.textContent = "排队中";
  renderItemActions(item);
  enqueueItem(item, item.snapshot);
}

function refreshRunDots() {
  for (const f of ["f1", "f2", "f3"]) {
    const active =
      (state.runningJob && state.runningJob.feature === f) ||
      state.jobQueue.some((job) => job.feature === f);
    $(`dot-${f}`).classList.toggle("hidden", !active);
    $(`cancel-${f}`).disabled = !(state.runningJob && state.runningJob.feature === f);
  }
}

function buildJob(item, snapshot) {
  const { feature, path } = item;
  if (snapshot) return { feature, item, ...snapshot };
  if (feature === "f1" || feature === "f2") {
    return {
      feature, item, kind: feature === "f1" ? "transcribe" : "transcribe_translate",
      command: "start_transcription",
      params: {
        files: [path],
        language: state.language,
        format: state.format,
        overwrite: state.overwrite,
        jobKind: feature === "f1" ? "transcribe" : "transcribe_translate",
        targetLanguage: feature === "f2" ? $("target-f2").value : null,
        outputMode: feature === "f2" ? state.mode.f2 : null,
        audioTracks: { [path]: item.audioTrack || 0 },
      },
    };
  }
  return {
    feature, item, kind: "subtitle_translation",
    command: "start_subtitle_translation",
    params: {
      files: [path],
      targetLanguage: $("target-f3").value,
      outputMode: state.mode.f3,
      overwrite: state.overwrite,
    },
  };
}

function enqueueItem(item, snapshot) {
  const job = buildJob(item, snapshot);
  item.snapshot = { kind: job.kind, command: job.command, params: job.params };
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

function enqueueBurn(item) {
  const job = {
    feature: item.feature, item, kind: "burn_in",
    command: "start_burn_in",
    params: { video: item.path, subtitle: item.output, feature: item.feature },
  };
  item.status = "queued";
  item.badge.textContent = "烧录排队中";
  renderItemActions(item);
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

async function pumpQueue() {
  if (state.runningJob || !state.jobQueue.length) return;
  const job = state.jobQueue.shift();
  job.startedAt = Date.now();
  state.runningJob = job;
  job.item.status = "running";
  job.item.li.classList.add("running");
  job.item.badge.textContent = job.kind === "burn_in" ? "烧录中…" : "生成中…";
  renderItemActions(job.item);
  refreshRunDots();
  setProgress(job.feature, 0);
  $(`open-${job.feature}`).classList.remove("done-highlight");
  try {
    await invoke(job.command, job.params);
  } catch (err) {
    job.item.status = "error";
    job.item.li.classList.remove("running");
    job.item.li.classList.add("error");
    job.item.badge.textContent = "❌ 启动失败";
    renderItemActions(job.item);
    setStatus(job.feature, `启动失败：${err}`);
    log(`启动失败：${err}`);
    state.runningJob = null;
    refreshRunDots();
    pumpQueue();
  }
}

function finishRunningJob() {
  state.runningJob = null;
  refreshRunDots();
  pumpQueue();
}

// ------------------------------------------------------------- add files ----
function requireModel(feature) {
  if (state.modelReady) return true;
  setStatus(feature, "还没配置识别模型，先去设置里选择模型文件夹。");
  showSettings("model");
  return false;
}
function requireTranslation(feature) {
  if (state.hasApiKey) return true;
  setStatus(feature, "还没填写翻译服务的 API Key，先去设置「翻译」页填写并保存。");
  showSettings("translation");
  $("translation-status").textContent =
    "使用翻译功能前，请先填写 API Key 并保存。";
  return false;
}

async function addFiles(feature, paths) {
  let expanded = paths;
  try {
    expanded = await invoke("expand_paths", {
      paths,
      kind: feature === "f3" ? "subtitle" : "media",
    });
  } catch (_) { /* fall back to raw paths */ }
  const wanted = feature === "f3" ? SUBTITLE_EXTENSIONS : MEDIA_EXTENSIONS;
  const accepted = expanded.filter((p) => wanted.has(extension(p)));
  const skipped = expanded.length - accepted.length;
  if (skipped > 0) {
    const hint = feature === "f3"
      ? `跳过 ${skipped} 个文件：字幕翻译只接受 .srt / .vtt / .ass 字幕文件。`
      : `跳过 ${skipped} 个不支持的文件。`;
    setStatus(feature, hint);
    log(hint);
  }
  if (!accepted.length) {
    if (paths.length) setStatus(feature, "没有找到可处理的文件。");
    return;
  }
  if ((feature === "f1" || feature === "f2") && !requireModel(feature)) return;
  if ((feature === "f2" || feature === "f3") && !requireTranslation(feature)) return;
  for (const path of accepted) {
    const item = addQueueItem(feature, path);
    if (!item) continue;
    if (feature === "f1" || feature === "f2") {
      let tracks = [];
      try {
        tracks = await invoke("probe_audio_tracks", { path });
      } catch (_) { tracks = []; }
      if (tracks && tracks.length > 1) {
        item.tracks = tracks;
        item.status = "waiting";
        item.li.classList.add("waiting");
        item.badge.textContent = `有 ${tracks.length} 条音轨`;
        item.sub.textContent = "请选择要识别的音轨";
        renderItemActions(item);
        continue;
      }
    }
    enqueueItem(item);
  }
}

for (const f of ["f1", "f2", "f3"]) {
  $(`choose-${f}`).addEventListener("click", async () => {
    const files = await invoke(f === "f3" ? "pick_subtitle_files" : "pick_media_files");
    if (files && files.length) addFiles(f, files);
  });
  $(`choose-folder-${f}`).addEventListener("click", async () => {
    const folder = await invoke("pick_folder", {
      title: f === "f3" ? "选择字幕所在文件夹" : "选择视频所在文件夹",
    });
    if (folder) addFiles(f, [folder]);
  });
  $(`drop-${f}`).addEventListener("click", () => $(`choose-${f}`).click());
  $(`cancel-${f}`).addEventListener("click", async () => {
    await invoke("cancel_transcription");
    setStatus(f, "正在取消…");
    $(`cancel-${f}`).disabled = true;
  });
  $(`open-${f}`).addEventListener("click", async () => {
    const dir = state.features[f].lastOutputDir;
    if (dir) await invoke("open_folder", { path: dir });
    else setStatus(f, "还没有生成字幕，先拖一个文件进来吧。");
  });
  $(`clear-${f}`).addEventListener("click", () => {
    for (const item of [...state.features[f].items.values()]) {
      if (item.status === "done" || item.status === "error" || item.status === "cancelled") {
        removeItem(item);
      }
    }
  });
}

// -------------------------------------------------------- subtitle editor ----
function formatCueTime(seconds) {
  const ms = Math.round(Math.max(0, seconds) * 1000);
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  const milli = ms % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(milli).padStart(3, "0")}`;
}
function parseCueTime(value) {
  const parts = value.trim().replace(".", ",").split(/[:,]/).map(Number);
  if (parts.some((n) => isNaN(n))) return null;
  if (parts.length === 4) return parts[0] * 3600 + parts[1] * 60 + parts[2] + parts[3] / 1000;
  if (parts.length === 3) return parts[0] * 60 + parts[1] + parts[2] / 1000;
  return null;
}
async function openEditor(path) {
  if (state.editor.dirty && !confirm("编辑器里有未保存的修改，确定放弃并打开其他字幕吗？")) return;
  try {
    const view = await invoke("read_subtitle_file", { path });
    state.editor = { path: view.path, format: view.format, dirty: false };
    $("editor-title").textContent = `字幕预览 · ${fileName(view.path)}`;
    $("editor-path").textContent = view.path;
    $("editor-status").textContent = `共 ${view.cues.length} 条，改完点保存写回原文件。`;
    const list = $("editor-list");
    list.innerHTML = "";
    view.cues.forEach((cue, i) => {
      const row = document.createElement("div");
      row.className = "cue-row";
      const times = document.createElement("div");
      times.className = "cue-times";
      const index = document.createElement("span");
      index.className = "cue-index";
      index.textContent = `#${i + 1}`;
      const start = document.createElement("input");
      start.className = "cue-time cue-start";
      start.value = formatCueTime(cue.start);
      const arrow = document.createElement("span");
      arrow.textContent = "→";
      const end = document.createElement("input");
      end.className = "cue-time cue-end";
      end.value = formatCueTime(cue.end);
      times.append(index, start, arrow, end);
      const text = document.createElement("textarea");
      text.className = "cue-text";
      text.rows = Math.max(1, cue.text.split("\n").length);
      text.value = cue.text;
      for (const el of [start, end, text]) {
        el.addEventListener("input", () => { state.editor.dirty = true; });
      }
      row.append(times, text);
      list.appendChild(row);
    });
    $("editor").classList.remove("hidden");
  } catch (err) {
    log(`打开字幕预览失败：${err}`);
  }
}
$("editor-close").addEventListener("click", () => {
  if (state.editor.dirty && !confirm("有未保存的修改，确定关闭吗？")) return;
  state.editor.dirty = false;
  $("editor").classList.add("hidden");
});
$("editor-save").addEventListener("click", async () => {
  const cues = [];
  for (const row of $("editor-list").querySelectorAll(".cue-row")) {
    const start = parseCueTime(row.querySelector(".cue-start").value);
    const end = parseCueTime(row.querySelector(".cue-end").value);
    const text = row.querySelector(".cue-text").value;
    if (start === null || end === null || end <= start) {
      $("editor-status").textContent = "❌ 有一条字幕的时间格式不对（应为 00:00:01,000），请修正后再保存。";
      return;
    }
    cues.push({ start, end, text });
  }
  try {
    await invoke("save_subtitle_file", { path: state.editor.path, cues });
    state.editor.dirty = false;
    $("editor-status").textContent = "✅ 已保存到原字幕文件。";
  } catch (err) {
    $("editor-status").textContent = `❌ 保存失败：${err}`;
  }
});

// ---------------------------------------------------------------- events ----
async function initEvents() {
  await listen("model-status", (event) => {
    state.modelStatus = event.payload.status;
    refreshModelStatus();
  });
  await listen("transcription-event", (event) => {
    const data = event.payload;
    const feature = data.feature || JOB_KIND_TO_FEATURE[data.job_kind] ||
      (state.runningJob && state.runningJob.feature);
    if (data.type === "log") {
      log(data.message);
      if (feature) setStatus(feature, data.message);
    } else if (!feature) {
      return;
    } else if (data.type === "progress") {
      const eta = etaText(state.runningJob, data.percent);
      setProgress(feature, data.percent);
      setStatus(feature, data.message + eta);
      const item = state.features[feature].items.get(data.file);
      if (item) {
        item.li.classList.add("running");
        item.badge.textContent =
          `${data.job_kind === "burn_in" ? "烧录中" : "生成中"} ${data.percent}%${eta}`;
      }
    } else if (data.type === "file_done") {
      const item = state.features[feature].items.get(data.file);
      if (data.burned) {
        if (item) {
          item.status = "done";
          item.li.classList.remove("running");
          item.li.classList.add("done");
          item.badge.textContent = `✅ 烧录完成 · ${fileName(data.output)}`;
          item.sub.textContent = data.output;
          renderItemActions(item);
        }
        state.features[feature].lastOutputDir = dirName(data.output);
        setProgress(feature, 100);
        setStatus(feature, `✅ 带字幕视频生成好了：${fileName(data.output)}`);
        $(`open-${feature}`).classList.add("done-highlight");
        log(`烧录完成：${data.output}`);
        return;
      }
      const kind = data.translated
        ? (data.output_mode === "bilingual" ? "双语字幕" : `${data.target_language}字幕`)
        : "字幕";
      if (item) {
        item.status = "done";
        item.output = data.output;
        item.li.classList.remove("running");
        item.li.classList.add("done");
        item.badge.textContent = `✅ 完成 · ${fileName(data.output)}`;
        item.sub.textContent = data.output;
        renderItemActions(item);
      }
      state.features[feature].lastOutputDir = dirName(data.output);
      setProgress(feature, 100);
      setStatus(feature,
        `✅ ${kind}生成好了：${fileName(data.output)}（共 ${data.cues} 条）`);
      $(`open-${feature}`).classList.add("done-highlight");
      log(`字幕已生成：${data.output}`);
    } else if (data.type === "file_error") {
      const item = state.features[feature].items.get(data.file);
      if (item) {
        item.status = "error";
        item.li.classList.remove("running");
        item.li.classList.add("error");
        item.badge.textContent = "❌ 失败";
        renderItemActions(item);
      }
      setStatus(feature, `生成失败：${data.message}`);
      log(`失败 ${data.file}：${data.message}`);
    } else if (data.type === "cancelled") {
      setStatus(feature, "已取消。");
      const item = state.runningJob && state.runningJob.item;
      if (item && item.feature === feature) {
        item.status = "cancelled";
        item.li.classList.remove("running");
        item.badge.textContent = "已取消";
        renderItemActions(item);
      }
    } else if (data.type === "done") {
      finishRunningJob();
    }
  });

  await getCurrentWebview().onDragDropEvent((event) => {
    const feature = ["f1", "f2", "f3"].includes(state.page) ? state.page : null;
    if (!feature) return;
    const zone = $(`drop-${feature}`);
    if (event.payload.type === "over") {
      zone.classList.add("drag-over");
    } else if (event.payload.type === "drop") {
      zone.classList.remove("drag-over");
      addFiles(feature, event.payload.paths || []);
    } else {
      zone.classList.remove("drag-over");
    }
  });
}

// ------------------------------------------------------------------ init ----
(async () => {
  fillTargetSelects();
  selectLanguage(state.language);
  selectFormat(state.format);
  $("overwrite-check").checked = state.overwrite;
  selectMode("f2", "bilingual");
  selectMode("f3", "bilingual");
  selectMode("settings", "bilingual");
  selectOrder("original_first");
  applyRecognitionSettings(state.recognition);
  await initEvents();
  try {
    const gpu = await invoke("get_gpu_info");
    if (gpu) {
      $("nav-gpu").textContent = `显卡：${gpu}`;
      $("settings-gpu").textContent = gpu;
    } else {
      $("nav-gpu").textContent = "显卡：未检测到 NVIDIA 显卡";
      $("settings-gpu").textContent = "未检测到 NVIDIA 显卡（将使用 CPU，较慢）";
    }
  } catch (_) { /* nvidia-smi not available */ }
  try {
    await loadTranslationSettings();
  } catch (err) {
    log(`读取翻译设置失败：${err}`);
  }
  try {
    applyRecognitionSettings(await invoke("get_recognition_settings"));
  } catch (err) {
    log(`读取识别设置失败：${err}`);
  }
  const ready = await refreshSetup();
  if (ready) showPage("f1");
  else showSettings("model");
})();
