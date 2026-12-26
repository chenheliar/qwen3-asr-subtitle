// Tauri frontend. Uses the global Tauri API (withGlobalTauri: true),
// so no bundler / npm build step is needed.
//
// Layout: left navigation with three features plus settings.
//   f1 视频生成字幕 / f2 视频生成翻译字幕 / f3 字幕翻译
// Each feature keeps its own queue; jobs run one at a time globally
// (frontend scheduler) so they never fight over the GPU.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { getCurrentWebview } = window.__TAURI__.webview;

const MEDIA_EXTENSIONS = new Set([
  "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v", "wmv",
  "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus",
]);
const SUBTITLE_EXTENSIONS = new Set(["srt", "vtt"]);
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
  translation: null, // saved settings from backend
  hasApiKey: false,
  defaultPrompt: "",
  mode: { f2: "bilingual", f3: "bilingual", settings: "bilingual" },
  features: {
    f1: { items: new Map(), lastOutputDir: null },
    f2: { items: new Map(), lastOutputDir: null },
    f3: { items: new Map(), lastOutputDir: null },
  },
  jobQueue: [], // {feature, files, params} waiting to start
  runningJob: null, // job currently executing in the backend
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
function extension(path) {
  return (path.split(".").pop() || "").toLowerCase();
}
function setStatus(feature, message) { $(`status-${feature}`).textContent = message; }
function setProgress(feature, percent) {
  $(`progress-${feature}`).style.width =
    `${Math.max(0, Math.min(100, percent))}%`;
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
async function refreshSetup() {
  const info = await invoke("get_setup_state");
  state.modelReady = info.model_ready;
  $("model-path").textContent = info.model_path || "尚未配置";
  $("model-description").textContent =
    info.model_description || (info.model_path ? "找不到模型文件，请重新选择" : "未配置");
  $("nav-model").textContent = info.model_description
    ? `模型：${info.model_description}`
    : "模型：未配置";
  if (!info.ffmpeg_ready) {
    $("model-status").textContent = "安装包里缺少 ffmpeg，请重新安装应用。";
  } else if (info.model_ready) {
    $("model-status").textContent = "✅ 模型文件已配置好。";
  }
  return info.model_ready;
}

$("pick-model-button").addEventListener("click", async () => {
  try {
    const result = await invoke("pick_model_folder");
    if (!result) return; // user cancelled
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
  $("api-key-status").textContent = hasApiKey
    ? "API Key 已保存到系统凭据管理器，留空表示不修改。"
    : "API Key 会保存到系统凭据管理器，不会写进配置文件。";
  // Feature pages start from the saved defaults; temporary changes
  // there do not write back to settings.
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
function addQueueItems(feature, paths) {
  const fresh = [];
  for (const path of paths) {
    if (state.features[feature].items.has(path)) continue;
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "q-name";
    name.textContent = fileName(path);
    const badge = document.createElement("span");
    badge.className = "q-state";
    badge.textContent = "排队中";
    li.append(name, badge);
    $(`queue-${feature}`).appendChild(li);
    state.features[feature].items.set(path, { li, badge });
    fresh.push(path);
  }
  return fresh;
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

function enqueueJob(feature, files) {
  if (!files.length) return;
  const job = { feature, files };
  if (feature === "f1" || feature === "f2") {
    job.params = {
      files,
      language: state.language,
      format: state.format,
      overwrite: state.overwrite,
      jobKind: feature === "f1" ? "transcribe" : "transcribe_translate",
      targetLanguage: feature === "f2" ? $("target-f2").value : null,
      outputMode: feature === "f2" ? state.mode.f2 : null,
    };
    job.command = "start_transcription";
  } else {
    job.params = {
      files,
      targetLanguage: $("target-f3").value,
      outputMode: state.mode.f3,
      overwrite: state.overwrite,
    };
    job.command = "start_subtitle_translation";
  }
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

async function pumpQueue() {
  if (state.runningJob || !state.jobQueue.length) return;
  const job = state.jobQueue.shift();
  state.runningJob = job;
  refreshRunDots();
  setProgress(job.feature, 0);
  $(`open-${job.feature}`).classList.remove("done-highlight");
  try {
    await invoke(job.command, job.params);
  } catch (err) {
    for (const path of job.files) {
      const item = state.features[job.feature].items.get(path);
      if (item) {
        item.li.classList.add("error");
        item.badge.textContent = "启动失败";
      }
    }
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

function addFiles(feature, paths) {
  const wanted = feature === "f3" ? SUBTITLE_EXTENSIONS : MEDIA_EXTENSIONS;
  const accepted = paths.filter((p) => wanted.has(extension(p)));
  const skipped = paths.length - accepted.length;
  if (skipped > 0) {
    const hint = feature === "f3"
      ? `跳过 ${skipped} 个文件：字幕翻译只接受 .srt / .vtt 字幕文件。`
      : `跳过 ${skipped} 个不支持的文件。`;
    setStatus(feature, hint);
    log(hint);
  }
  if (!accepted.length) return;
  if ((feature === "f1" || feature === "f2") && !requireModel(feature)) return;
  if ((feature === "f2" || feature === "f3") && !requireTranslation(feature)) return;
  const fresh = addQueueItems(feature, accepted);
  if (fresh.length) enqueueJob(feature, fresh);
}

for (const f of ["f1", "f2", "f3"]) {
  $(`choose-${f}`).addEventListener("click", async () => {
    const files = await invoke(f === "f3" ? "pick_subtitle_files" : "pick_media_files");
    if (files && files.length) addFiles(f, files);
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
    for (const [path, item] of state.features[f].items) {
      if (!item.li.classList.contains("running")) {
        item.li.remove();
        state.features[f].items.delete(path);
      }
    }
  });
}

// ---------------------------------------------------------------- events ----
async function initEvents() {
  await listen("transcription-event", (event) => {
    const data = event.payload;
    const feature = JOB_KIND_TO_FEATURE[data.job_kind] ||
      (state.runningJob && state.runningJob.feature);
    if (data.type === "log") {
      log(data.message);
      if (feature) setStatus(feature, data.message);
    } else if (!feature) {
      return;
    } else if (data.type === "progress") {
      setProgress(feature, data.percent);
      setStatus(feature, data.message);
      const item = state.features[feature].items.get(data.file);
      if (item) {
        item.li.classList.add("running");
        item.badge.textContent = `生成中 ${data.percent}%`;
      }
    } else if (data.type === "file_done") {
      const item = state.features[feature].items.get(data.file);
      const kind = data.translated
        ? (data.output_mode === "bilingual" ? "双语字幕" : `${data.target_language}字幕`)
        : "字幕";
      if (item) {
        item.li.classList.remove("running");
        item.li.classList.add("done");
        item.badge.textContent = `✅ 完成 · ${fileName(data.output)}`;
      }
      state.features[feature].lastOutputDir = dirName(data.output);
      setProgress(feature, 100);
      setStatus(feature,
        `✅ ${kind}生成好了：${fileName(data.output)}（共 ${data.cues} 条，就在原文件旁边）`);
      $(`open-${feature}`).classList.add("done-highlight");
      log(`字幕已生成：${data.output}`);
    } else if (data.type === "file_error") {
      const item = state.features[feature].items.get(data.file);
      if (item) {
        item.li.classList.remove("running");
        item.li.classList.add("error");
        item.badge.textContent = "❌ 失败";
      }
      setStatus(feature, `生成失败：${data.message}`);
      log(`失败 ${data.file}：${data.message}`);
    } else if (data.type === "cancelled") {
      setStatus(feature, "已取消。");
      for (const item of state.features[feature].items.values()) {
        if (item.li.classList.contains("running")) {
          item.li.classList.remove("running");
          item.badge.textContent = "已取消";
        }
      }
    } else if (data.type === "done") {
      // Backend emits cancelled (if any) before done; done is the
      // signal to start the next queued job.
      finishRunningJob();
    }
  });

  // Native drag & drop with real file paths. Files land in whichever
  // feature page is currently open.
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
  const ready = await refreshSetup();
  // First run without a model: land on settings so the user
  // configures the model folder before anything else.
  if (ready) showPage("f1");
  else showSettings("model");
})();
