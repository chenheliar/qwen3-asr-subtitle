// Tauri frontend. Uses the global Tauri API (withGlobalTauri: true),
// so no bundler / npm build step is needed.
//
// Layout: left navigation with three features plus settings.
//   f1 视频生成字幕 / f2 视频生成翻译字幕 / f3 字幕翻译 / f4 字幕压进视频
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
  openai: "OpenAI", gemini: "Gemini", deepseek: "DeepSeek",
  opencode: "OpenCode Go", custom: "自定义",
};
const PROVIDER_DEFAULT_MODELS = {
  openai: "gpt-4o-mini",
  gemini: "gemini-2.5-flash",
  deepseek: "deepseek-chat",
  opencode: "deepseek-v4.1-flash",
  custom: "",
};
const MAX_CONCURRENCY_LIMIT = 8;
const JOB_KIND_TO_FEATURE = {
  transcribe: "f1",
  f2_recognize: "f2",
  f2_translate: "f2",
  subtitle_translation: "f3",
};
const LOG_LEVELS = { debug: 0, info: 1, warn: 2, error: 3 };
const LOG_LABELS = { debug: "调试", info: "信息", warn: "警告", error: "错误" };

const $ = (id) => document.getElementById(id);
const state = {
  page: "f1",
  language: "auto",
  format: "srt",
  overwrite: true,
  maxConcurrency: 1,
  modelReady: false,
  modelDescription: null,
  modelStatus: "unconfigured",
  translation: null,
  hasApiKey: false,
  defaultPrompt: "",
  recognition: {
    silence_profile: "standard",
    output_dir_mode: "beside",
    output_dir: null,
    diarization: false,
    diarization_speakers: 0,
  },
  bilingualOrder: "original_first",
  ui: { f2_target: null, f3_target: null, f2_mode: null, f3_mode: null, f2_model: null, f3_model: null },
  fetchedModels: [],
  runtime: null,
  gpuAvailable: null,
  modelPath: null,
  mode: { f2: "bilingual", f3: "bilingual", settings: "bilingual" },
  burn: { preset: "classic", fontSize: 48, color: "" },
  features: {
    f1: { items: new Map(), lastOutputDir: null },
    f2: { items: new Map(), lastOutputDir: null },
    f3: { items: new Map(), lastOutputDir: null },
    f4: { items: new Map(), lastOutputDir: null },
  },
  jobQueue: [], // pending jobs: {id, feature, item, command, params, kind}
  runningJobs: new Map(), // job id -> running job
  jobSeq: 0,
  prefsReady: false,
  translationReady: false,
  logLevel: "info",
  logs: [],
  editor: { path: null, format: "srt", dirty: false },
};

const SVG_NS = "http://www.w3.org/2000/svg";

function iconSvg(name) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.appendChild(use);
  return svg;
}

function showToast(message, kind) {
  const stack = $("toast-stack");
  if (!stack) return;
  const item = document.createElement("div");
  item.className = `toast${kind ? " toast-" + kind : ""}`;
  const text = document.createElement("span");
  text.textContent = message;
  item.appendChild(text);
  stack.appendChild(item);
  setTimeout(() => item.remove(), 3600);
}

function setDot(id, kind) {
  const el = $(id);
  if (!el) return;
  el.classList.remove("dot-ok", "dot-warn", "dot-error", "dot-info");
  if (kind) el.classList.add(`dot-${kind}`);
}

function showConfirmDialog(message, options) {
  const dialog = $("confirm-dialog");
  if (!dialog) return Promise.resolve(false);
  const ok = $("confirm-ok");
  const cancel = $("confirm-cancel");
  const opts = options || {};
  $("confirm-title").textContent = opts.title || "确认操作";
  $("confirm-message").textContent = message;
  ok.textContent = opts.confirmText || "确定";
  ok.className = `btn ${opts.danger ? "btn-danger" : "btn-primary"}`;
  return new Promise((resolve) => {
    let settled = false;
    const cleanup = () => {
      ok.removeEventListener("click", onOk);
      cancel.removeEventListener("click", onCancel);
      dialog.removeEventListener("cancel", onCancelEvent);
    };
    const finish = (result) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (dialog.open) dialog.close();
      resolve(result);
    };
    const onOk = () => finish(true);
    const onCancel = () => finish(false);
    const onCancelEvent = (event) => {
      event.preventDefault();
      finish(false);
    };
    ok.addEventListener("click", onOk);
    cancel.addEventListener("click", onCancel);
    dialog.addEventListener("cancel", onCancelEvent);
    if (!dialog.open) dialog.showModal();
    cancel.focus();
  });
}

function selectOptions(el) {
  return Array.from(el.querySelectorAll(".nselect-menu .nselect-option"));
}

function enhanceCustomSelect(el) {
  if (!el || el._nsSelect) return;
  const menu = el.querySelector(".nselect-menu");
  const label = el.querySelector(".nselect-label");
  if (!menu || !label) return;
  let value = el.dataset.value || "";
  const options = () => {
    const list = selectOptions(el);
    for (const option of list) {
      if (option.dataset.value !== undefined) option.value = option.dataset.value;
      option.tabIndex = -1;
    }
    return list;
  };
  const render = () => {
    const list = options();
    let selected = list.find((option) => option.value === value);
    if (!selected) selected = list[0] || null;
    if (selected) {
      value = selected.value;
      label.textContent = selected.textContent;
    } else {
      value = "";
    }
    for (const option of list) {
      const active = option === selected;
      option.classList.toggle("selected", active);
      option.setAttribute("aria-selected", active ? "true" : "false");
    }
  };
  const close = () => {
    el.classList.remove("open");
    el.setAttribute("aria-expanded", "false");
  };
  const open = () => {
    if (el.disabled) return;
    document.querySelectorAll(".nselect.open").forEach((other) => {
      if (other !== el && other._nsSelect) other._nsSelect.close();
    });
    el.classList.add("open");
    el.setAttribute("aria-expanded", "true");
  };
  const choose = (next) => {
    value = next;
    render();
    close();
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  el._nsSelect = { render, close };
  Object.defineProperty(el, "value", {
    configurable: true,
    get() { return value; },
    set(next) { value = next == null ? "" : String(next); render(); },
  });
  Object.defineProperty(el, "options", {
    configurable: true,
    get() { return options(); },
  });
  Object.defineProperty(el, "selectedIndex", {
    configurable: true,
    get() { return options().findIndex((option) => option.value === value); },
  });
  Object.defineProperty(el, "disabled", {
    configurable: true,
    get() { return el.classList.contains("disabled"); },
    set(next) {
      el.classList.toggle("disabled", Boolean(next));
      el.setAttribute("aria-disabled", String(Boolean(next)));
      if (next) close();
    },
  });
  el.addEventListener("click", (event) => {
    if (el.disabled) return;
    const option = event.target.closest(".nselect-option");
    if (option && el.contains(option)) {
      choose(option.dataset.value !== undefined ? option.dataset.value : option.value);
      return;
    }
    if (el.classList.contains("open")) close();
    else open();
  });
  el.addEventListener("keydown", (event) => {
    if (el.disabled) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (el.classList.contains("open")) close();
      else open();
    } else if (event.key === "Escape") {
      close();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const list = options();
      if (!list.length) return;
      const current = Math.max(0, list.findIndex((option) => option.value === value));
      const delta = event.key === "ArrowDown" ? 1 : -1;
      choose(list[(current + delta + list.length) % list.length].value);
    }
  });
  render();
  el.dataset.value = value;
}

function setSelectOptions(el, items, selected) {
  if (!el) return;
  if (!el._nsSelect) enhanceCustomSelect(el);
  const menu = el.querySelector(".nselect-menu");
  if (!menu) return;
  menu.innerHTML = "";
  for (const item of items) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "nselect-option";
    option.setAttribute("role", "option");
    option.dataset.value = String(item.value == null ? "" : item.value);
    if (item.code != null) option.dataset.code = item.code;
    option.value = option.dataset.value;
    option.textContent = item.label == null ? option.dataset.value : item.label;
    option.tabIndex = -1;
    menu.appendChild(option);
  }
  if (selected !== undefined) el.value = selected;
  else el._nsSelect.render();
}

function createSelect(className, items, initial) {
  const el = document.createElement("div");
  el.className = `nselect ${className || ""}`.trim();
  el.tabIndex = 0;
  el.setAttribute("role", "combobox");
  el.setAttribute("aria-haspopup", "listbox");
  el.setAttribute("aria-expanded", "false");
  const label = document.createElement("span");
  label.className = "nselect-label";
  label.textContent = "选择";
  const chevron = iconSvg("chevron-down");
  chevron.classList.add("nselect-chevron");
  const menu = document.createElement("div");
  menu.className = "nselect-menu";
  menu.setAttribute("role", "listbox");
  el.append(label, chevron, menu);
  enhanceCustomSelect(el);
  setSelectOptions(el, items, initial);
  return el;
}

document.addEventListener("click", (event) => {
  document.querySelectorAll(".nselect.open").forEach((el) => {
    if (!el.contains(event.target) && el._nsSelect) el._nsSelect.close();
  });
});

function initThemeToggle() {
  const btn = $("theme-toggle");
  if (!btn) return;
  const sync = () => {
    const dark = document.documentElement.dataset.theme === "dark";
    btn.title = dark ? "切换到浅色外观" : "切换到深色外观";
    btn.setAttribute("aria-label", btn.title);
  };
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    document.documentElement.classList.toggle("dark", next === "dark");
    try { localStorage.setItem("qwensub-theme", next); } catch (_) { /* ignore */ }
    sync();
  });
  sync();
}

function initNavDrawer() {
  const shell = $("app-shell");
  const trigger = $("nav-drawer-trigger");
  const scrim = $("nav-scrim");
  if (!shell || !trigger || !scrim) return;
  const setOpen = (open) => {
    shell.classList.toggle("nav-open", open);
    trigger.setAttribute("aria-expanded", String(open));
  };
  trigger.addEventListener("click", () => setOpen(!shell.classList.contains("nav-open")));
  scrim.addEventListener("click", () => setOpen(false));
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setOpen(false));
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setOpen(false);
  });
}

let uiSaveTimer = null;
function saveUiPrefs() {
  if (!state.prefsReady) return;
  clearTimeout(uiSaveTimer);
  uiSaveTimer = setTimeout(async () => {
    try {
      await invoke("save_ui_settings", {
        settings: {
          language: state.language,
          format: state.format,
          overwrite: state.overwrite,
          f2_target: state.ui.f2_target,
          f2_mode: state.ui.f2_mode,
          f3_target: state.ui.f3_target,
          f3_mode: state.ui.f3_mode,
          f2_model: state.ui.f2_model,
          f3_model: state.ui.f3_model,
          burn_preset: state.burn.preset,
          burn_font_size: state.burn.fontSize,
          burn_color: state.burn.color,
          max_concurrency: state.maxConcurrency,
          log_level: state.logLevel,
        },
      });
    } catch (err) {
      log(`保存界面设置失败：${err}`, "error");
    }
  }, 150);
}
async function loadUiSettings() {
  try {
    const ui = await invoke("get_ui_settings");
    if (ui.language) state.language = ui.language;
    if (ui.format) state.format = ui.format;
    if (typeof ui.overwrite === "boolean") state.overwrite = ui.overwrite;
    if (ui.f2_target) state.ui.f2_target = ui.f2_target;
    if (ui.f3_target) state.ui.f3_target = ui.f3_target;
    if (ui.f2_mode) state.ui.f2_mode = ui.f2_mode;
    if (ui.f3_mode) state.ui.f3_mode = ui.f3_mode;
    if (ui.f2_model) state.ui.f2_model = ui.f2_model;
    if (ui.f3_model) state.ui.f3_model = ui.f3_model;
    if (ui.burn_preset) state.burn.preset = ui.burn_preset;
    if (ui.burn_font_size) state.burn.fontSize = Number(ui.burn_font_size) || 48;
    if (ui.burn_color) state.burn.color = ui.burn_color;
    const conc = Number(ui.max_concurrency);
    if (Number.isFinite(conc) && conc >= 1) {
      state.maxConcurrency = Math.min(MAX_CONCURRENCY_LIMIT, Math.round(conc));
    }
    const lvl = String(ui.log_level || "").toLowerCase();
    if (LOG_LEVELS[lvl] !== undefined) state.logLevel = lvl;
  } catch (err) {
    log(`读取界面设置失败：${err}`, "error");
  }
}

function formatDuration(ms) {
  const seconds = Math.max(0, ms) / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} 秒`;
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h} 时 ${String(m).padStart(2, "0")} 分 ${String(s).padStart(2, "0")} 秒`;
  return `${m} 分 ${String(s).padStart(2, "0")} 秒`;
}
function renderLogs() {
  const el = $("log");
  if (!el) return;
  const threshold = LOG_LEVELS[state.logLevel] ?? LOG_LEVELS.info;
  const lines = [];
  for (const entry of state.logs) {
    if ((LOG_LEVELS[entry.level] ?? 1) < threshold) continue;
    const d = new Date(entry.time);
    const stamp = [d.getHours(), d.getMinutes(), d.getSeconds()]
      .map((n) => String(n).padStart(2, "0")).join(":");
    lines.push(`[${stamp}] [${LOG_LABELS[entry.level] || entry.level}] ${entry.message}`);
  }
  el.textContent = lines.length ? lines.join("\n") + "\n" : "";
  el.scrollTop = el.scrollHeight;
}
function log(message, level = "info", persist = true, time = 0) {
  const lvl = LOG_LEVELS[level] === undefined ? "info" : level;
  const text = String(message);
  const ts = Number(time) > 0 ? Number(time) : Date.now();
  if (time && state.logs.some((e) => e.time === ts && e.level === lvl && e.message === text)) {
    return;
  }
  state.logs.push({ time: ts, level: lvl, message: text });
  if (state.logs.length > 3000) state.logs.splice(0, state.logs.length - 3000);
  renderLogs();
  if (persist) invoke("write_log", { level: lvl, message: text }).catch(() => {});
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
  const titles = { f1: "视频生成字幕", f2: "视频生成翻译字幕", f3: "字幕翻译", f4: "字幕压进视频", settings: "设置" };
  for (const p of ["f1", "f2", "f3", "f4", "settings"]) {
    $(`page-${p}`).classList.toggle("hidden", p !== page);
    const nav = $(`nav-${p}`);
    nav.classList.toggle("on", p === page);
    nav.setAttribute("data-active", String(p === page));
  }
  const context = document.querySelector(".header-context");
  if (context) context.textContent = titles[page] || "字幕工作台";
}
function showSettings(tab) {
  showPage("settings");
  for (const t of ["model", "translation"]) {
    $(`settings-${t}`).classList.toggle("hidden", t !== tab);
    $(`tab-${t}`).classList.toggle("on", t === tab);
    $(`tab-${t}`).setAttribute("aria-selected", String(t === tab));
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
  let description = state.modelDescription;
  if (description.startsWith("GGUF 量化模型：")) {
    description = description.slice("GGUF 量化模型：".length).replace(/\.gguf$/i, "");
  }
  return `模型：${description}${suffix}`;
}
function refreshModelStatus() {
  $("nav-model").textContent = modelStatusText();
  const status = state.modelStatus;
  setDot("model-dot", status === "resident" ? "ok" : status === "loading" ? "info" : status.startsWith("error:") ? "error" : "warn");
  updateDownloadHints();
  if (state.modelStatus.startsWith("error:")) {
    $("model-status").textContent =
      `模型预加载失败：${state.modelStatus.slice(6)} 生成字幕时会重试。`;
  }
}
function updateDownloadHints() {
  const modelHint = $("model-missing-hint");
  if (modelHint) {
    const missing = !state.modelReady;
    modelHint.classList.toggle("hidden", !missing);
    if (missing) {
      $("model-missing-title").textContent = state.modelPath
        ? "找不到有效的模型文件"
        : "还没有可用的识别模型";
    }
  }
  const cudaHint = $("cuda-missing-hint");
  if (cudaHint) {
    const cudaProblem = state.gpuAvailable === false || state.modelStatus.startsWith("error:");
    cudaHint.classList.toggle("hidden", !cudaProblem);
  }
  const runtimeHint = $("runtime-missing-hint");
  if (runtimeHint && state.runtime) {
    const missing = [];
    if (!state.runtime.ffmpegReady) missing.push("ffmpeg");
    if (!state.runtime.llamaReady) missing.push("llama.cpp CUDA 推理引擎");
    if (!state.runtime.diarizerReady) missing.push("角色分离组件（sherpa-onnx）");
    runtimeHint.classList.toggle("hidden", missing.length === 0);
    if (missing.length) {
      $("runtime-missing-message").textContent =
        `安装包缺少：${missing.join("、")}。请重新安装应用；角色分离模型已内置在安装包中，无需单独下载。`;
    }
  }
}

async function openExternal(url) {
  try {
    await invoke("open_url", { url });
  } catch (err) {
    showToast(`无法打开链接：${err}`, "error");
  }
}

async function refreshSetup() {
  const info = await invoke("get_setup_state");
  state.modelReady = info.model_ready;
  state.modelDescription = info.model_description || null;
  state.modelPath = info.model_path || null;
  state.runtime = {
    ffmpegReady: Boolean(info.ffmpeg_ready),
    llamaReady: Boolean(info.llama_ready),
    diarizerReady: Boolean(info.diarizer_ready),
  };
  if (info.model_status) state.modelStatus = info.model_status;
  $("model-path").textContent = info.model_path || "尚未配置";
  $("model-description").textContent =
    info.model_description || (info.model_path ? "找不到模型文件，请重新选择" : "未配置");
  refreshModelStatus();
  updateDownloadHints();
  if (!state.runtime.ffmpegReady || !state.runtime.llamaReady) {
    $("model-status").textContent = "安装包缺少运行组件，请重新安装应用。";
  } else if (info.model_ready && !state.modelStatus.startsWith("error:")) {
    $("model-status").textContent = "模型文件已配置好，启动后常驻显卡。";
  } else if (!info.model_ready) {
    $("model-status").textContent = info.model_path
      ? "找不到有效的模型文件，请重新选择模型文件夹，或从上方下载。"
      : "还没有可用的识别模型，请先从上方下载模型，再点击「选择…」。";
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

$("open-gguf-download").addEventListener("click", () => openExternal("https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF"));
$("open-nvidia-driver").addEventListener("click", () => openExternal("https://www.nvidia.com/en-us/drivers/"));

// -------------------------------------------------------------- language ----
function selectLanguage(language) {
  state.language = language;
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
    btn.addEventListener("click", () => {
      selectLanguage(btn.dataset.language);
      saveUiPrefs();
    });
  });
  $(`language-more-${f}`).addEventListener("change", (e) => {
    if (e.target.value) {
      selectLanguage(e.target.value);
      saveUiPrefs();
    }
  });
}

// ----------------------------------------------------------- output opts ----
function selectFormat(format) {
  state.format = format;
  document.querySelectorAll("#format-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.format === format);
  });
}
document.querySelectorAll("#format-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    selectFormat(btn.dataset.format);
    saveUiPrefs();
  });
});
$("overwrite-check").addEventListener("change", (e) => {
  state.overwrite = e.target.checked;
  saveUiPrefs();
});
$("concurrency-select").addEventListener("change", (e) => {
  const value = Number(e.target.value) || 1;
  state.maxConcurrency = Math.max(1, Math.min(MAX_CONCURRENCY_LIMIT, value));
  saveUiPrefs();
  pumpQueue();
});

function selectMode(scope, mode, persist) {
  state.mode[scope] = mode;
  document.querySelectorAll(`#mode-row-${scope} .chip`).forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.mode === mode);
  });
  if (persist && scope === "f2") state.ui.f2_mode = mode;
  if (persist && scope === "f3") state.ui.f3_mode = mode;
  if (persist && (scope === "f2" || scope === "f3")) saveUiPrefs();
  if (persist && scope === "settings") schedulePersistTranslation();
}
for (const scope of ["f2", "f3", "settings"]) {
  document.querySelectorAll(`#mode-row-${scope} .chip`).forEach((btn) => {
    btn.addEventListener("click", () => selectMode(scope, btn.dataset.mode, true));
  });
}
for (const f of ["f2", "f3"]) {
  $(`target-${f}`).addEventListener("change", (e) => {
    if (f === "f2") state.ui.f2_target = e.target.value;
    else state.ui.f3_target = e.target.value;
    saveUiPrefs();
  });
  $(`model-${f}`).addEventListener("change", (e) => {
    if (f === "f2") state.ui.f2_model = e.target.value || null;
    else state.ui.f3_model = e.target.value || null;
    saveUiPrefs();
    refreshProviderLabels();
  });
}

// ------------------------------------------------- recognition settings ----
async function saveRecognitionSettings() {
  try {
    await invoke("save_recognition_settings", { settings: state.recognition });
  } catch (err) {
    log(`保存识别设置失败：${err}`, "error");
  }
}
function applyRecognitionSettings(settings) {
  state.recognition = {
    silence_profile: settings.silence_profile || "standard",
    output_dir_mode: settings.output_dir_mode || "beside",
    output_dir: settings.output_dir || null,
    diarization: Boolean(settings.diarization),
    diarization_speakers: Number(settings.diarization_speakers) || 0,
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
  $("diarization-check").checked = state.recognition.diarization;
  $("diarization-speakers").value = String(state.recognition.diarization_speakers);
  syncDiarizationControls();
}
function syncDiarizationControls() {
  $("diarization-speakers").disabled = !state.recognition.diarization;
}
$("diarization-check").addEventListener("change", (e) => {
  state.recognition.diarization = e.target.checked;
  syncDiarizationControls();
  saveRecognitionSettings();
});
$("diarization-speakers").addEventListener("change", (e) => {
  state.recognition.diarization_speakers = Number(e.target.value) || 0;
  saveRecognitionSettings();
});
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
  const items = TARGET_LANGUAGES.map(([label, code]) => ({ value: label, label, code }));
  for (const id of ["target-f2", "target-f3", "target-language"]) {
    setSelectOptions($(id), items);
  }
}
function providerLabel(feature) {
  if (!state.translation) return "翻译服务未配置";
  const name = PROVIDER_NAMES[state.translation.provider] || state.translation.provider;
  const select = feature ? $(`model-${feature}`) : null;
  const selected = select ? select.value : "";
  const model = selected || state.translation.model || PROVIDER_DEFAULT_MODELS[state.translation.provider];
  return model ? `${name} · ${model}` : name;
}
function refreshProviderLabels() {
  for (const f of ["f2", "f3"]) $(`provider-${f}`).textContent = providerLabel(f);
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
  btn.addEventListener("click", () => {
    selectOrder(btn.dataset.order);
    schedulePersistTranslation();
  });
});

function normalizeTranslationModels(models) {
  const list = Array.isArray(models) ? models.map((model) => String(model || "").trim()).filter(Boolean) : [];
  return [...new Set(list)];
}
function availableTranslationModels() {
  const configured = state.translation ? normalizeTranslationModels(state.translation.models) : [];
  if (configured.length) return configured;
  const fallback = state.translation && state.translation.model ? String(state.translation.model).trim() : "";
  return fallback ? [fallback] : [];
}
function refreshFeatureModelSelects() {
  const models = availableTranslationModels();
  const items = models.length
    ? models.map((id) => ({ value: id, label: id }))
    : [{ value: "", label: "未配置模型" }];
  for (const f of ["f2", "f3"]) {
    const select = $(`model-${f}`);
    if (!select) continue;
    const saved = f === "f2" ? state.ui.f2_model : state.ui.f3_model;
    const fallback = state.translation && state.translation.model ? String(state.translation.model).trim() : "";
    let chosen = "";
    if (saved && models.includes(saved)) chosen = saved;
    else if (fallback && models.includes(fallback)) chosen = fallback;
    else if (models.length) chosen = models[0];
    setSelectOptions(select, items, chosen);
  }
  refreshProviderLabels();
}
function renderModelChecklist(models, selectedIds) {
  const list = $("model-check-list");
  if (!list) return;
  const selected = new Set(normalizeTranslationModels(selectedIds));
  list.innerHTML = "";
  for (const model of models) {
    const label = document.createElement("label");
    label.className = "model-check";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = model.id;
    checkbox.checked = selected.has(model.id);
    const text = document.createElement("span");
    text.textContent = model.name && model.name !== model.id ? `${model.id} — ${model.name}` : model.id;
    label.append(checkbox, text);
    checkbox.addEventListener("change", () => {
      const checks = [...list.querySelectorAll(".model-check input")];
      const picked = checks.filter((item) => item.checked).map((item) => item.value);
      if (state.translation) state.translation.models = picked;
      if (picked.length && !picked.includes($("translation-model").value.trim())) {
        $("translation-model").value = picked[0];
      }
      refreshFeatureModelSelects();
      schedulePersistTranslation();
    });
    list.appendChild(label);
  }
  $("model-list-row").classList.remove("hidden");
}

function collectTranslationSettings() {
  const target = $("target-language");
  const option = target.options[target.selectedIndex];
  const checks = [...document.querySelectorAll("#model-check-list .model-check input")];
  const models = checks.length
    ? checks.filter((item) => item.checked).map((item) => item.value)
    : normalizeTranslationModels(state.translation && state.translation.models);
  const modelInput = $("translation-model");
  if (!modelInput.value.trim() && models.length) modelInput.value = models[0];
  return {
    enabled: true,
    provider: $("provider").value,
    model: modelInput.value.trim(),
    models,
    base_url: $("base-url").value.trim(),
    target_language: target.value,
    target_code: option ? option.dataset.code : "",
    output_mode: state.mode.settings,
    prompt: $("translation-prompt").value,
    glossary: $("glossary").value,
    bilingual_order: state.bilingualOrder,
    concurrency: Number($("translation-concurrency").value) || 4,
  };
}
function updateApiKeyStatus(hasApiKey) {
  $("api-key-status").textContent = hasApiKey
    ? "API Key 已保存到系统凭据管理器，留空表示不修改。"
    : "还没有填写 API Key，请先在翻译服务商控制台创建并粘贴到这里保存；API Key 只保存在系统凭据管理器。";
}
function applyTranslationSettings(settings, hasApiKey) {
  const normalized = normalizeTranslationModels(settings.models);
  const model = settings.model || (normalized.length ? normalized[0] : "") || PROVIDER_DEFAULT_MODELS[settings.provider] || "";
  state.translation = { ...settings, models: normalized, model };
  state.hasApiKey = hasApiKey;
  $("provider").value = settings.provider || "openai";
  $("translation-model").value = model;
  $("base-url").value = settings.base_url || "";
  $("base-url-row").classList.toggle("hidden", $("provider").value !== "custom");
  $("target-language").value = settings.target_language || "中文";
  $("translation-prompt").value = settings.prompt || state.defaultPrompt;
  $("glossary").value = settings.glossary || "";
  selectOrder(settings.bilingual_order || "original_first");
  const concurrency = Math.max(1, Math.min(8, Math.round(Number(settings.concurrency) || 4)));
  $("translation-concurrency").value = String(concurrency);
  updateApiKeyStatus(hasApiKey);
  if (state.fetchedModels.length) renderModelChecklist(state.fetchedModels, normalized);
  const defaultTarget = settings.target_language || "中文";
  const defaultMode = settings.output_mode || "bilingual";
  for (const f of ["f2", "f3"]) {
    const target = (f === "f2" ? state.ui.f2_target : state.ui.f3_target) || defaultTarget;
    const select = $(`target-${f}`);
    if ([...select.options].some((o) => o.value === target)) select.value = target;
    const mode = (f === "f2" ? state.ui.f2_mode : state.ui.f3_mode) || defaultMode;
    selectMode(f, mode);
  }
  selectMode("settings", defaultMode);
  refreshFeatureModelSelects();
}
async function loadTranslationSettings() {
  const view = await invoke("get_translation_settings");
  state.defaultPrompt = view.default_prompt || "";
  applyTranslationSettings(view.settings, view.has_api_key);
}
let translationSaveTimer = null;
function schedulePersistTranslation() {
  if (!state.translationReady) return;
  clearTimeout(translationSaveTimer);
  translationSaveTimer = setTimeout(async () => {
    try {
      const settings = collectTranslationSettings();
      const hasApiKey = await invoke("save_translation_settings", {
        settings,
        apiKey: null,
      });
      state.translation = settings;
      state.hasApiKey = hasApiKey;
      refreshFeatureModelSelects();
      updateApiKeyStatus(hasApiKey);
    } catch (err) {
      log(`自动保存翻译设置失败：${err}`, "error");
    }
  }, 600);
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
  state.fetchedModels = [];
  if (state.translation) state.translation.models = [];
  $("model-check-list").innerHTML = "";
  $("api-key-status").textContent =
    "切换服务后请确认 API Key 对应当前服务，填好后点保存。";
  $("model-list-row").classList.add("hidden");
  refreshFeatureModelSelects();
  schedulePersistTranslation();
});
for (const id of ["translation-model", "base-url", "glossary", "translation-prompt", "translation-concurrency"]) {
  $(id).addEventListener("input", schedulePersistTranslation);
  $(id).addEventListener("change", schedulePersistTranslation);
}
$("target-language").addEventListener("change", schedulePersistTranslation);

async function fetchTranslationModels() {
  const btn = $("fetch-models-button");
  btn.disabled = true;
  $("translation-status").textContent = "正在获取模型列表…";
  try {
    const settings = collectTranslationSettings();
    const key = $("api-key").value.trim();
    const models = await invoke("list_translation_models", {
      settings,
      apiKey: key || null,
    });
    state.fetchedModels = models;
    const saved = normalizeTranslationModels(settings.models);
    let selected = saved.filter((id) => models.some((m) => m.id === id));
    const current = $("translation-model").value.trim();
    if (!selected.length) {
      if (current && models.some((m) => m.id === current)) selected = [current];
      else if (models.length) selected = [models[0].id];
    }
    if (selected.length && !selected.includes($("translation-model").value.trim())) {
      $("translation-model").value = selected[0];
    }
    if (state.translation) state.translation.models = selected;
    renderModelChecklist(models, selected);
    refreshFeatureModelSelects();
    schedulePersistTranslation();
    $("translation-status").textContent =
      `已获取 ${models.length} 个模型，请勾选需要使用的模型。`;
  } catch (err) {
    state.fetchedModels = [];
    $("model-list-row").classList.add("hidden");
    $("translation-status").textContent = `获取模型失败：${err}`;
    showToast(`获取模型失败：${err}`, "error");
  } finally {
    btn.disabled = false;
  }
}
$("fetch-models-button").addEventListener("click", fetchTranslationModels);
$("save-translation-button").addEventListener("click", async () => {
  try {
    await saveTranslationSettings();
    $("translation-status").textContent = "翻译设置已保存。";
    showToast("翻译设置已保存", "success");
  } catch (err) {
    $("translation-status").textContent = `保存失败：${err}`;
    showToast(`保存失败：${err}`, "error");
  }
});
$("test-translation-button").addEventListener("click", async () => {
  const button = $("test-translation-button");
  button.disabled = true;
  $("translation-status").textContent = "正在测试连接…";
  try {
    await saveTranslationSettings();
    const sample = await invoke("test_translation");
    $("translation-status").textContent = `连接成功，测试译文：${sample}`;
    showToast("翻译服务连接成功", "success");
  } catch (err) {
    $("translation-status").textContent = `测试失败：${err}`;
    showToast(`测试失败：${err}`, "error");
  } finally {
    button.disabled = false;
  }
});
$("clear-api-key-button").addEventListener("click", async () => {
  try {
    await invoke("clear_api_key");
    state.hasApiKey = false;
    $("api-key").value = "";
    $("api-key-status").textContent = "API Key 已清除。";
    showToast("API Key 已清除", "success");
  } catch (err) {
    $("api-key-status").textContent = `清除失败：${err}`;
    showToast(`清除失败：${err}`, "error");
  }
});
$("reset-prompt-button").addEventListener("click", () => {
  $("translation-prompt").value = state.defaultPrompt;
  schedulePersistTranslation();
});

// ----------------------------------------------------------------- queue ----
function makeButton(text, className, onClick, iconName) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `q-btn ${className || ""}`.trim();
  if (iconName) btn.appendChild(iconSvg(iconName));
  if (text) {
    const label = document.createElement("span");
    label.textContent = text;
    btn.appendChild(label);
  }
  btn.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
  return btn;
}

const BURN_PRESET_TOKENS = {
  classic: "--burn-classic",
  cinema: "--burn-cinema",
  box: "--burn-box-text",
  invert: "--burn-invert-text",
  heavy: "--burn-heavy",
  neon: "--burn-neon",
  sweet: "--burn-sweet",
  minimal: "--burn-minimal",
  gold: "--burn-gold",
};

function burnPresetColor(preset) {
  const token = BURN_PRESET_TOKENS[preset] || BURN_PRESET_TOKENS.classic;
  return getComputedStyle(document.documentElement).getPropertyValue(token).trim();
}

function normalizeBurnColor(value) {
  let hex = String(value || "").trim();
  if (!hex.startsWith("#")) hex = `#${hex}`;
  if (/^#[0-9a-fA-F]{3}$/.test(hex)) {
    hex = `#${hex[1]}${hex[1]}${hex[2]}${hex[2]}${hex[3]}${hex[3]}`;
  }
  return /^#[0-9a-fA-F]{6}$/.test(hex) ? hex.toUpperCase() : null;
}

function updateBurnPreview() {
  const preview = $("burn-preview");
  const text = $("burn-preview-text");
  if (!preview || !text) return;
  preview.className = `burn-preview burn-style-preview preset-${state.burn.preset}`;
  preview.style.color = state.burn.color;
  text.style.fontSize = `${Math.max(14, Math.round(state.burn.fontSize * 0.46))}px`;
  const sizeInput = $("burn-font-size");
  if (sizeInput && document.activeElement !== sizeInput) sizeInput.value = String(state.burn.fontSize);
  const colorInput = $("burn-color");
  if (colorInput) colorInput.value = state.burn.color.toLowerCase();
  const hexInput = $("burn-color-hex");
  if (hexInput && document.activeElement !== hexInput) hexInput.value = state.burn.color;
}

function setBurnColor(value, persist) {
  const hex = normalizeBurnColor(value);
  if (!hex) return false;
  state.burn.color = hex;
  updateBurnPreview();
  if (persist) saveUiPrefs();
  return true;
}

function selectBurnPreset(preset, opts) {
  const next = BURN_PRESET_TOKENS[preset] ? preset : "classic";
  state.burn.preset = next;
  document.querySelectorAll("#burn-preset-grid .burn-preset").forEach((btn) => {
    const active = btn.dataset.burnPreset === next;
    btn.classList.toggle("selected", active);
    btn.setAttribute("aria-checked", String(active));
  });
  if (!opts || opts.resetColor !== false) {
    const presetColor = normalizeBurnColor(burnPresetColor(next));
    if (presetColor) state.burn.color = presetColor;
  }
  updateBurnPreview();
  if (opts && opts.persist) saveUiPrefs();
}

function initBurnStyleUI() {
  const sizeInput = $("burn-font-size");
  const colorInput = $("burn-color");
  const hexInput = $("burn-color-hex");
  if (!sizeInput || !colorInput || !hexInput || !$("burn-preview")) return;
  if (!BURN_PRESET_TOKENS[state.burn.preset]) state.burn.preset = "classic";
  const fallbackColor = normalizeBurnColor(burnPresetColor(state.burn.preset)) || "";
  state.burn.color = normalizeBurnColor(state.burn.color) || fallbackColor;
  state.burn.fontSize = Math.max(24, Math.min(96, Math.round(Number(state.burn.fontSize) || 48)));
  document.querySelectorAll("#burn-preset-grid .burn-preset").forEach((btn) => {
    btn.addEventListener("click", () => selectBurnPreset(btn.dataset.burnPreset, { resetColor: true, persist: true }));
  });
  sizeInput.addEventListener("input", () => {
    const value = Number(sizeInput.value);
    if (!Number.isFinite(value)) return;
    state.burn.fontSize = Math.max(24, Math.min(96, Math.round(value)));
    updateBurnPreview();
    saveUiPrefs();
  });
  sizeInput.addEventListener("change", () => {
    const value = Number(sizeInput.value);
    state.burn.fontSize = Number.isFinite(value) ? Math.max(24, Math.min(96, Math.round(value))) : 48;
    sizeInput.value = String(state.burn.fontSize);
    updateBurnPreview();
    saveUiPrefs();
  });
  colorInput.addEventListener("input", () => setBurnColor(colorInput.value, true));
  colorInput.addEventListener("change", () => setBurnColor(colorInput.value, true));
  hexInput.addEventListener("input", () => {
    if (normalizeBurnColor(hexInput.value)) setBurnColor(hexInput.value, true);
  });
  hexInput.addEventListener("change", () => {
    if (!setBurnColor(hexInput.value, true)) hexInput.value = state.burn.color;
  });
  selectBurnPreset(state.burn.preset, { resetColor: false });
}

function resetItemTiming(item) {
  item.startedAt = null;
  item.finishedAt = null;
  if (item.time) item.time.textContent = "";
}
function renderItemTime(item) {
  if (!item.time) return;
  if (!item.startedAt || !item.finishedAt) {
    item.time.textContent = "";
    return;
  }
  item.time.textContent = `本任务耗时 ${formatDuration(item.finishedAt - item.startedAt)}`;
}
function updateFeatureTotal(feature) {
  const el = $(`total-${feature}`);
  if (!el) return;
  const items = [...state.features[feature].items.values()].filter((it) => !it.removed);
  const busy = featureJobsRunning(feature) ||
    state.jobQueue.some((job) => job.feature === feature && !job.item.removed) ||
    items.some((it) => ["queued", "running", "waiting"].includes(it.status));
  if (!items.length || busy) {
    el.textContent = "";
    return;
  }
  const starts = items.map((it) => it.startedAt).filter(Boolean);
  const ends = items.map((it) => it.finishedAt).filter(Boolean);
  if (!starts.length || !ends.length) {
    el.textContent = "";
    return;
  }
  const totalMs = Math.max(...ends) - Math.min(...starts);
  const ok = items.filter((it) => it.status === "done").length;
  const failed = items.filter((it) => it.status === "error").length;
  const cancelled = items.filter((it) => it.status === "cancelled").length;
  const parts = [`成功 ${ok}`];
  if (failed) parts.push(`失败 ${failed}`);
  if (cancelled) parts.push(`已取消 ${cancelled}`);
  const title = failed || cancelled ? "全部结束" : "全部完成";
  el.textContent = `${title} · 共 ${items.length} 个任务，总耗时 ${formatDuration(totalMs)}（${parts.join("，")}）`;
}
async function openOutputFolder(item) {
  if (!item.output) return;
  try {
    await invoke("open_folder", { path: dirName(item.output) });
  } catch (err) {
    log(`打开输出目录失败：${err}`, "error");
    setStatus(item.feature, `打开输出目录失败：${err}`);
  }
}

function renderItemActions(item) {
  item.actionsEl.innerHTML = "";
  const { feature } = item;
  if (feature === "f4" && item.status === "waiting") {
    const choices = item.subtitleCandidates || [];
    if (choices.length > 1) {
      const select = createSelect(
        "q-track-select",
        choices.map((path) => ({ value: path, label: fileName(path) })),
        item.subtitle || choices[0],
      );
      select.title = item.subtitle || choices[0];
      select.querySelectorAll(".nselect-option").forEach((option) => {
        option.title = option.textContent;
      });
      select.addEventListener("change", () => {
        item.subtitle = select.value;
        select.title = item.subtitle;
        item.sub.textContent = item.subtitle;
      });
      item.actionsEl.append(
        select,
        makeButton("开始压字幕", "primary", () => {
          item.subtitleCandidates = null;
          enqueueBurn(item, item.subtitle);
        }, "play"),
        makeButton("选择其他字幕", "", () => chooseSubtitleForBurnItem(item), "file"),
      );
    } else {
      item.actionsEl.appendChild(
        makeButton("选择字幕", "primary", () => chooseSubtitleForBurnItem(item), "file"));
    }
  } else if (item.status === "waiting") {
    const select = createSelect(
      "q-track-select",
      (item.tracks || []).map((track) => ({ value: track.index, label: track.label })),
      String(item.audioTrack || 0),
    );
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
      }, "play"),
    );
  }
  if (item.status === "done" && item.output && SUBTITLE_EXTENSIONS.has(extension(item.output))) {
    item.actionsEl.appendChild(
      makeButton("预览编辑", "", () => openEditor(item.output), "edit"));
  }
  if ((feature === "f1" || feature === "f2") && item.status === "done" &&
      item.output && BURNABLE_EXTENSIONS.has(extension(item.output))) {
    item.actionsEl.appendChild(
      makeButton("烧录到视频", "", () => enqueueBurn(item), "film"));
  }
  if (feature === "f4" && item.status === "done" && item.subtitle) {
    item.actionsEl.append(
      makeButton("再次压字幕", "", () => enqueueBurn(item, item.subtitle), "film"),
      makeButton("更换字幕", "", () => chooseSubtitleForBurnItem(item), "file"),
    );
  }
  if (item.status === "done" && item.output) {
    item.actionsEl.appendChild(
      makeButton("打开目录", "", () => openOutputFolder(item), "folder"));
  }
  if (item.status === "error" || item.status === "cancelled") {
    item.actionsEl.appendChild(makeButton("重试", "primary", () => retryItem(item), "retry"));
  }
  const remove = makeButton("移除", "q-remove", () => removeItem(item), "x");
  remove.title = item.status === "running" ? "取消并移除" : "从列表中移除";
  item.actionsEl.appendChild(remove);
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
  const time = document.createElement("span");
  time.className = "q-time";
  main.append(name, sub, time);
  const badge = document.createElement("span");
  badge.className = "q-state";
  badge.textContent = "排队中";
  const actionsEl = document.createElement("span");
  actionsEl.className = "q-actions";
  li.append(main, badge, actionsEl);
  $(`queue-${feature}`).appendChild(li);
  const item = {
    feature, path, li, badge, sub, time, actionsEl,
    status: "queued", output: null, audioTrack: 0, tracks: null,
    snapshot: null, runningJobId: null, removed: false,
    startedAt: null, finishedAt: null,
  };
  state.features[feature].items.set(path, item);
  renderItemActions(item);
  updateFeatureTotal(feature);
  return item;
}

function removeItem(item) {
  if (item.removed) return;
  if (item.feature === "f2") discardF2Pending(item.path);
  item.removed = true;
  const wasRunning = Boolean(item.runningJobId);
  if (wasRunning) {
    const job = state.runningJobs.get(item.runningJobId);
    if (job) {
      job.cancelRequested = true;
      invoke("cancel_job", { jobId: job.id }).catch(() => {});
    }
  }
  state.jobQueue = state.jobQueue.filter((job) => job.item !== item);
  item.li.remove();
  state.features[item.feature].items.delete(item.path);
  if (wasRunning && !updateFeatureProgress(item.feature)) {
    setProgress(item.feature, 0);
  }
  refreshRunDots();
  pumpQueue();
}

function retryItem(item) {
  if (item.feature === "f4" && !item.snapshot) {
    showBurnWaiting(item);
    return;
  }
  if (item.feature === "f2") {
    item.f2Recognized = null;
    // Translation failures keep the recognition result so retry goes
    // straight back to translating.
    if (!item.snapshot || item.snapshot.kind !== "f2_translate") {
      discardF2Pending(item.path);
    }
  }
  resetItemTiming(item);
  item.status = "queued";
  item.li.classList.remove("error", "done", "cancelled");
  item.badge.textContent = "排队中";
  renderItemActions(item);
  enqueueItem(item, item.snapshot);
}

function featureJobsRunning(feature) {
  return [...state.runningJobs.values()].some(
    (job) => job.feature === feature && !job.item.removed
  );
}

function updateFeatureProgress(feature) {
  const active = [...state.runningJobs.values()].filter(
    (job) => job.feature === feature && !job.item.removed && !job.cancelRequested
  );
  if (!active.length) return false;
  const avg = Math.round(
    active.reduce((sum, job) => sum + (job.percent || 0), 0) / active.length
  );
  setProgress(feature, avg);
  return true;
}

function refreshRunDots() {
  for (const f of ["f1", "f2", "f3", "f4"]) {
    const running = featureJobsRunning(f);
    const cancelable =
      [...state.runningJobs.values()].some(
        (job) => job.feature === f && !job.item.removed && !job.cancelRequested
      ) ||
      state.jobQueue.some((job) => job.feature === f && !job.item.removed) ||
      [...state.features[f].items.values()].some(
        (item) => !item.removed && item.status === "waiting"
      );
    const queued = state.jobQueue.some((job) => job.feature === f && !job.item.removed);
    $(`dot-${f}`).classList.toggle("hidden", !(running || queued));
    $(`cancel-${f}`).disabled = !cancelable;
    updateFeatureTotal(f);
  }
}

function buildJob(item, snapshot) {
  const { feature, path } = item;
  if (snapshot) return { feature, item, ...snapshot };
  if (feature === "f1") {
    return {
      feature, item, kind: "transcribe",
      command: "start_transcription",
      params: {
        files: [path],
        language: state.language,
        format: state.format,
        overwrite: state.overwrite,
        audioTracks: { [path]: item.audioTrack || 0 },
      },
    };
  }
  if (feature === "f2") {
    // Stage 1: recognise. Translation settings ride in the snapshot so
    // stage 2 uses what was selected when the item was queued.
    return {
      feature, item, kind: "f2_recognize",
      command: "start_f2_recognize",
      params: {
        file: path,
        language: state.language,
        format: state.format,
        overwrite: state.overwrite,
        audioTrack: item.audioTrack || 0,
        targetLanguage: $("target-f2").value,
        outputMode: state.mode.f2,
        translationModel: $("model-f2").value || null,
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
      translationModel: $("model-f3").value || null,
    },
  };
}

function nextJobId() {
  state.jobSeq += 1;
  return `j${Date.now().toString(36)}_${state.jobSeq}`;
}

function enqueueItem(item, snapshot) {
  const job = buildJob(item, snapshot);
  job.id = nextJobId();
  // Retry snapshots must not keep a stale job id; pumpQueue adds the new one.
  const baseParams = { ...job.params };
  delete baseParams.jobId;
  item.snapshot = { kind: job.kind, command: job.command, params: baseParams };
  if (job.kind === "f2_recognize") {
    item.f2RecognizeSnapshot = item.snapshot;
    item.f2Recognized = null;
  }
  job.params = baseParams;
  item.status = "queued";
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

function enqueueF2Translate(item) {
  const base = (item.snapshot && item.snapshot.params) || {};
  const params = {
    file: item.path,
    format: base.format || state.format,
    overwrite: typeof base.overwrite === "boolean" ? base.overwrite : state.overwrite,
    targetLanguage: base.targetLanguage || $("target-f2").value,
    outputMode: base.outputMode || state.mode.f2,
    translationModel: base.translationModel !== undefined
      ? base.translationModel
      : ($("model-f2").value || null),
  };
  const job = {
    id: nextJobId(),
    feature: "f2",
    item,
    kind: "f2_translate",
    command: "start_f2_translate",
    params,
  };
  // Retrying after a translation error re-enters stage 2 directly.
  item.snapshot = { kind: "f2_translate", command: "start_f2_translate", params };
  item.f2Recognized = null;
  item.status = "queued";
  item.li.classList.remove("running");
  item.badge.textContent = "翻译排队中";
  renderItemActions(item);
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

function burnStyleParams() {
  return {
    burnPreset: state.burn.preset,
    fontSize: state.burn.fontSize,
    fontColor: state.burn.color || burnPresetColor(state.burn.preset),
  };
}

function currentBurnTargetCode() {
  const select = $("target-f3");
  const value = (select && select.value) || state.ui.f3_target ||
    (state.translation && state.translation.target_language) || "中文";
  const match = TARGET_LANGUAGES.find(([label, code]) => label === value || code === value);
  if (match) return match[1];
  const option = select && Array.from(select.options || []).find((opt) => opt.value === value);
  if (option && option.dataset.code) return option.dataset.code;
  return (state.translation && state.translation.target_code) || "zh";
}

async function listBurnSubtitles(video, preferredCode) {
  try {
    const list = await invoke("list_burn_subtitles", { video, preferredCode });
    return Array.isArray(list) ? list : [];
  } catch (_) {
    return [];
  }
}

function showBurnWaiting(item) {
  const choices = item.subtitleCandidates || [];
  item.status = "waiting";
  item.li.classList.remove("running", "done", "error", "cancelled");
  item.li.classList.add("waiting");
  item.badge.textContent = choices.length > 1 ? `发现 ${choices.length} 个字幕` : "需要字幕";
  item.sub.textContent = item.subtitle || "没有找到同名字幕，点击右侧选择字幕";
  renderItemActions(item);
  refreshRunDots();
}

async function chooseSubtitleForBurnItem(item) {
  try {
    const files = await invoke("pick_subtitle_files", { defaultDir: dirName(item.path) });
    if (!files || !files.length) return;
    item.subtitle = files[0];
    item.subtitleCandidates = null;
    item.sub.textContent = item.subtitle;
    enqueueBurn(item, item.subtitle);
  } catch (err) {
    setStatus("f4", `选择字幕失败：${err}`);
  }
}

function enqueueBurn(item, subtitlePath) {
  const subtitle = subtitlePath || item.subtitle || item.output;
  if (!subtitle) return;
  item.subtitle = subtitle;
  resetItemTiming(item);
  const snapshot = {
    kind: "burn_in",
    command: "start_burn_in",
    params: { video: item.path, subtitle, feature: item.feature, ...burnStyleParams() },
  };
  // Retry must re-run the burn, not the transcription snapshot from before.
  item.snapshot = snapshot;
  const job = {
    id: nextJobId(),
    feature: item.feature,
    item,
    ...snapshot,
    params: { ...snapshot.params },
  };
  item.status = "queued";
  item.li.classList.remove("waiting", "done", "error", "cancelled");
  item.badge.textContent = "压字幕排队中";
  renderItemActions(item);
  state.jobQueue.push(job);
  refreshRunDots();
  pumpQueue();
}

function jobLane(job) {
  return job.kind === "f2_translate" || job.kind === "subtitle_translation" ? "translate" : "gpu";
}

function laneRunning(lane) {
  let count = 0;
  for (const job of state.runningJobs.values()) {
    if (jobLane(job) === lane) count += 1;
  }
  return count;
}

function stageLabel(kind) {
  if (kind === "burn_in") return "压字幕中";
  if (kind === "f2_recognize") return "识别中";
  if (kind === "f2_translate") return "翻译中";
  return "生成中";
}

function discardF2Pending(file) {
  if (!file) return;
  invoke("discard_f2_recognition", { file }).catch(() => {});
}

function pumpQueue() {
  // Local GPU work (recognition / burn-in) and remote translation run in
  // separate lanes, so the next video can start recognising while the
  // previous one is still translating.
  let i = 0;
  while (i < state.jobQueue.length) {
    const job = state.jobQueue[i];
    if (job.item.removed) {
      state.jobQueue.splice(i, 1);
      continue;
    }
    if (laneRunning(jobLane(job)) >= state.maxConcurrency) {
      i += 1;
      continue;
    }
    state.jobQueue.splice(i, 1);
    startJob(job);
  }
}

function startJob(job) {
  job.startedAt = Date.now();
  job.percent = 0;
  job.cancelRequested = false;
  if (!job.item.startedAt) job.item.startedAt = Date.now();
  state.runningJobs.set(job.id, job);
  job.item.runningJobId = job.id;
  job.item.status = "running";
  job.item.li.classList.add("running");
  job.item.badge.textContent = `${stageLabel(job.kind)}…`;
  renderItemActions(job.item);
  refreshRunDots();
  if (!updateFeatureProgress(job.feature)) setProgress(job.feature, 0);
  log(`执行任务 ${job.id}（${job.kind}）：${fileName(job.item.path)}`, "debug");
  invoke(job.command, { ...job.params, jobId: job.id }).catch((err) => {
    state.runningJobs.delete(job.id);
    job.item.runningJobId = null;
    if (!job.item.removed) {
      job.item.status = "error";
      job.item.finishedAt = Date.now();
      job.item.li.classList.remove("running");
      job.item.li.classList.add("error");
      job.item.badge.textContent = "启动失败";
      renderItemActions(job.item);
      renderItemTime(job.item);
      setStatus(job.feature, `启动失败：${err}`);
      log(`任务启动失败（${job.command}）：${err}`, "error");
    }
    if (!updateFeatureProgress(job.feature)) setProgress(job.feature, 0);
    refreshRunDots();
    pumpQueue();
  });
}

function finishJob(jobId) {
  const job = state.runningJobs.get(jobId);
  if (!job) return;
  state.runningJobs.delete(jobId);
  if (job.item.runningJobId === jobId) job.item.runningJobId = null;
  updateFeatureProgress(job.feature);
  refreshRunDots();
  pumpQueue();
}

function cancelAllFeature(feature) {
  let any = false;
  for (const job of state.runningJobs.values()) {
    if (job.feature !== feature || job.item.removed || job.cancelRequested) continue;
    job.cancelRequested = true;
    if (!job.item.removed) job.item.badge.textContent = "取消中…";
    invoke("cancel_job", { jobId: job.id }).catch(() => {});
    any = true;
  }
  const remaining = [];
  for (const job of state.jobQueue) {
    if (job.feature === feature && !job.item.removed) {
      const item = job.item;
      item.status = "cancelled";
      item.badge.textContent = "已取消";
      item.li.classList.remove("waiting", "running");
      renderItemActions(item);
      any = true;
    } else if (!job.item.removed) {
      remaining.push(job);
    }
  }
  state.jobQueue = remaining;
  for (const item of state.features[feature].items.values()) {
    if (!item.removed && item.status === "waiting") {
      if (feature === "f2") discardF2Pending(item.path);
      item.status = "cancelled";
      item.badge.textContent = "已取消";
      item.li.classList.remove("waiting");
      renderItemActions(item);
      any = true;
    }
  }
  if (any) setStatus(feature, "已取消。");
  if (!updateFeatureProgress(feature)) setProgress(feature, 0);
  refreshRunDots();
}

function clearFeatureList(feature) {
  for (const job of state.runningJobs.values()) {
    if (job.feature === feature && !job.item.removed) {
      job.cancelRequested = true;
      job.item.removed = true;
      invoke("cancel_job", { jobId: job.id }).catch(() => {});
    }
  }
  state.jobQueue = state.jobQueue.filter((job) => job.feature !== feature);
  for (const item of [...state.features[feature].items.values()]) {
    if (feature === "f2") discardF2Pending(item.path);
    item.removed = true;
    item.li.remove();
  }
  state.features[feature].items.clear();
  setProgress(feature, 0);
  setStatus(feature, "列表已清空。");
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

async function addBurnFiles(paths) {
  const videos = paths.filter((path) => MEDIA_EXTENSIONS.has(extension(path)));
  const subtitles = paths.filter((path) => SUBTITLE_EXTENSIONS.has(extension(path)));
  if (!videos.length) {
    setStatus("f4", "没有找到可压字幕的视频文件。");
    return;
  }
  const used = new Set();
  const stemOf = (path) => {
    const name = fileName(path);
    const ext = extension(path);
    return (ext ? name.slice(0, -(ext.length + 1)) : name).toLowerCase();
  };
  const preferredCode = currentBurnTargetCode();
  for (const video of videos) {
    const item = addQueueItem("f4", video);
    if (!item) continue;
    const stem = stemOf(video);
    let explicit = subtitles.filter((sub) => {
      if (used.has(sub)) return false;
      const subStem = stemOf(sub);
      return subStem === stem || subStem.startsWith(`${stem}.`);
    });
    if (!explicit.length && videos.length === 1 && subtitles.length === 1 && !used.has(subtitles[0])) {
      explicit = subtitles;
    }
    let choices = [];
    if (explicit.length === 1) {
      choices = explicit;
    } else {
      const listed = await listBurnSubtitles(video, preferredCode);
      if (explicit.length > 1) {
        const dropped = new Set(explicit);
        const shared = listed.filter((sub) => dropped.has(sub));
        choices = shared.length ? shared : explicit;
      } else {
        choices = listed;
      }
    }
    if (choices.length === 1) {
      used.add(choices[0]);
      item.sub.textContent = choices[0];
      enqueueBurn(item, choices[0]);
    } else {
      item.subtitleCandidates = choices;
      item.subtitle = choices[0] || null;
      showBurnWaiting(item);
    }
  }
}

async function addFiles(feature, paths) {
  let expanded = paths;
  try {
    expanded = await invoke("expand_paths", {
      paths,
      kind: feature === "f3" ? "subtitle" : feature === "f4" ? "burn" : "media",
    });
  } catch (_) { /* fall back to raw paths */ }
  const wanted = feature === "f3"
    ? SUBTITLE_EXTENSIONS
    : feature === "f4"
      ? new Set([...MEDIA_EXTENSIONS, ...SUBTITLE_EXTENSIONS])
      : MEDIA_EXTENSIONS;
  const accepted = expanded.filter((p) => wanted.has(extension(p)));
  const skipped = expanded.length - accepted.length;
  if (skipped > 0) {
    const hint = feature === "f3"
      ? `跳过 ${skipped} 个文件：字幕翻译只接受 .srt / .vtt / .ass 字幕文件。`
      : `跳过 ${skipped} 个不支持的文件。`;
    setStatus(feature, hint);
    log(hint, "warn");
  }
  if (!accepted.length) {
    if (paths.length) setStatus(feature, "没有找到可处理的文件。");
    return;
  }
  if ((feature === "f1" || feature === "f2") && !requireModel(feature)) return;
  if ((feature === "f2" || feature === "f3") && !requireTranslation(feature)) return;
  log(`添加任务（${feature}）：${accepted.map(fileName).join("、")}`, "debug");
  if (feature === "f4") {
    await addBurnFiles(accepted);
    return;
  }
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

for (const f of ["f1", "f2", "f3", "f4"]) {
  $(`choose-${f}`).addEventListener("click", async () => {
    const files = f === "f3"
      ? await invoke("pick_subtitle_files", { defaultDir: null })
      : await invoke("pick_media_files");
    if (files && files.length) addFiles(f, files);
  });
  $(`choose-folder-${f}`).addEventListener("click", async () => {
    const folder = await invoke("pick_folder", {
      title: f === "f3" ? "选择字幕所在文件夹" : "选择视频所在文件夹",
    });
    if (folder) addFiles(f, [folder]);
  });
  const dropZone = $(`drop-${f}`);
  dropZone.addEventListener("click", () => $(`choose-${f}`).click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      $(`choose-${f}`).click();
    }
  });
  $(`cancel-${f}`).addEventListener("click", () => {
    cancelAllFeature(f);
  });
  $(`clear-${f}`).addEventListener("click", () => {
    clearFeatureList(f);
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
  if (state.editor.dirty && !(await showConfirmDialog("编辑器里有未保存的修改，确定放弃并打开其他字幕吗？", {
    title: "放弃未保存的修改",
    confirmText: "放弃并打开",
  }))) return;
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
    $("editor-scrim").classList.remove("hidden");
  } catch (err) {
    log(`打开字幕预览失败：${err}`, "error");
    showToast(`打开字幕预览失败：${err}`, "error");
  }
}
async function closeEditor() {
  if (state.editor.dirty && !(await showConfirmDialog("有未保存的修改，确定关闭吗？", {
    title: "关闭字幕预览",
    confirmText: "放弃并关闭",
  }))) return;
  state.editor.dirty = false;
  $("editor").classList.add("hidden");
  $("editor-scrim").classList.add("hidden");
}
$("editor-close").addEventListener("click", closeEditor);
$("editor-scrim").addEventListener("click", closeEditor);
window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || $("confirm-dialog").open) return;
  if (document.querySelector(".nselect.open")) return;
  if (!$("editor").classList.contains("hidden")) closeEditor();
});
$("editor-save").addEventListener("click", async () => {
  const cues = [];
  for (const row of $("editor-list").querySelectorAll(".cue-row")) {
    const start = parseCueTime(row.querySelector(".cue-start").value);
    const end = parseCueTime(row.querySelector(".cue-end").value);
    const text = row.querySelector(".cue-text").value;
    if (start === null || end === null || end <= start) {
      $("editor-status").textContent = "有一条字幕的时间格式不对（应为 00:00:01,000），请修正后再保存。";
      return;
    }
    cues.push({ start, end, text });
  }
  try {
    await invoke("save_subtitle_file", { path: state.editor.path, cues });
    state.editor.dirty = false;
    $("editor-status").textContent = "已保存到原字幕文件。";
    showToast("字幕修改已保存", "success");
  } catch (err) {
    $("editor-status").textContent = `保存失败：${err}`;
    showToast(`保存失败：${err}`, "error");
  }
});

// ---------------------------------------------------------------- events ----
function handleTranscriptionEvent(data) {
  const job = data.job_id ? state.runningJobs.get(data.job_id) : null;
  let feature = job ? job.feature : (data.feature || JOB_KIND_TO_FEATURE[data.job_kind]);
  if (!feature && !data.job_id) {
    const first = [...state.runningJobs.values()].find((j) => !j.item.removed);
    feature = first && first.feature;
  }
  if (data.type === "log") {
    log(data.message, String(data.level || "info").toLowerCase());
    if (feature && (!job || (!job.item.removed && !job.cancelRequested))) {
      setStatus(feature, data.message);
    }
    return;
  }
  if (!feature || !job) return;
  const item = job.item;

  if (data.type === "progress") {
    job.percent = typeof data.percent === "number" ? data.percent : job.percent;
    if (job.cancelRequested) return;
    const eta = etaText(job, data.percent);
    if (!item.removed) {
      item.li.classList.add("running");
      item.badge.textContent =
        `${stageLabel(job.kind)} ${data.percent}%${eta}`;
      setStatus(feature, (data.message || "") + eta);
    }
    if (!updateFeatureProgress(feature)) setProgress(feature, job.percent);
    return;
  }

  if (data.type === "file_recognized") {
    job.percent = 100;
    if (!item.removed) {
      item.f2Recognized = {
        originalOutput: data.original_output,
        cues: data.cues,
        detectedLanguage: data.detected_language,
      };
      item.status = "queued";
      item.li.classList.remove("running");
      item.sub.textContent = data.original_output || item.path;
      item.badge.textContent = "识别完成，准备翻译";
    }
    log(`f2 识别完成：${fileName(data.file || item.path)} → ${fileName(data.original_output || "")}（${data.cues} 条）`, "info");
    return;
  }

  if (data.type === "file_done") {
    job.percent = 100;
    if (data.burned) {
      if (!item.removed) {
        item.status = "done";
        item.output = data.output;
        item.li.classList.remove("running");
        item.li.classList.add("done");
        item.badge.textContent = `烧录完成 · ${fileName(data.output)}`;
        item.sub.textContent = data.output;
        renderItemActions(item);
      }
      state.features[feature].lastOutputDir = dirName(data.output);
      if (!updateFeatureProgress(feature)) setProgress(feature, 100);
      setStatus(feature, `带字幕视频生成好了：${fileName(data.output)}`);
      log(`压字幕完成：${fileName(data.file || item.path)} → ${fileName(data.output)}`, "info");
      return;
    }
    const kind = data.translated
      ? (data.output_mode === "bilingual" ? "双语字幕" : `${data.target_language}字幕`)
      : "字幕";
    if (!item.removed) {
      item.status = "done";
      item.output = data.output;
      item.li.classList.remove("running");
      item.li.classList.add("done");
      item.badge.textContent = `完成 · ${fileName(data.output)}`;
      item.sub.textContent = data.output;
      renderItemActions(item);
    }
    state.features[feature].lastOutputDir = dirName(data.output);
    if (!updateFeatureProgress(feature)) setProgress(feature, 100);
    setStatus(feature,
      `${kind}生成好了：${fileName(data.output)}（共 ${data.cues} 条）`);
    log(`${kind}生成完成：${fileName(data.file || item.path)} → ${fileName(data.output)}（${data.cues} 条）`, "info");
    return;
  }

  if (data.type === "file_error") {
    if (job.kind === "f2_translate" && data.code === "recognition_lost") {
      item.snapshot = item.f2RecognizeSnapshot || null;
    }
    if (!item.removed) {
      item.status = "error";
      item.li.classList.remove("running");
      item.li.classList.add("error");
      item.badge.textContent = "失败";
      renderItemActions(item);
    }
    setStatus(feature, `生成失败：${data.message}`);
    log(`任务失败 ${fileName(data.file || item.path)}：${data.message}`, "error");
    return;
  }

  if (data.type === "cancelled") {
    job.cancelRequested = true;
    if (!item.removed) {
      item.status = "cancelled";
      item.li.classList.remove("running");
      item.badge.textContent = "已取消";
      renderItemActions(item);
    }
    if (!updateFeatureProgress(feature)) setProgress(feature, 0);
    log(`已取消：${fileName(item.path)}`, "warn");
    setStatus(feature, "已取消。");
    return;
  }

  if (data.type === "done") {
    const finishedKind = job.kind;
    const recognized = item.f2Recognized;
    const stuck = !item.removed && item.status === "running";
    if (stuck) {
      item.status = "error";
      item.li.classList.remove("running");
      item.li.classList.add("error");
      item.badge.textContent = "任务异常终止";
      log(`任务异常终止：${fileName(item.path)}（${data.job_id}）`, "error");
      renderItemActions(item);
    }
    const status = item.status;
    finishJob(data.job_id);
    if (finishedKind === "f2_recognize" && status === "queued" && !item.removed && recognized) {
      enqueueF2Translate(item);
    } else if (!item.removed && ["done", "error", "cancelled"].includes(status)) {
      item.finishedAt = Date.now();
      renderItemTime(item);
    }
    updateFeatureTotal(feature);
    if (!updateFeatureProgress(feature) && status !== "done") {
      setProgress(feature, 0);
    }
  }
}

async function initEvents() {
  await listen("model-status", (event) => {
    state.modelStatus = event.payload.status;
    refreshModelStatus();
  });
  await listen("app-log", (event) => {
    const payload = event.payload || {};
    log(
      payload.message || "",
      String(payload.level || "info").toLowerCase(),
      false,
      payload.time,
    );
  });
  await listen("transcription-event", (event) => {
    handleTranscriptionEvent(event.payload);
  });

  await getCurrentWebview().onDragDropEvent((event) => {
    const feature = ["f1", "f2", "f3", "f4"].includes(state.page) ? state.page : null;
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
  document.querySelectorAll(".nselect").forEach(enhanceCustomSelect);
  initThemeToggle();
  initNavDrawer();
  setDot("header-status-dot", "ok");
  fillTargetSelects();
  try {
    const history = await invoke("get_log_history");
    for (const entry of history) {
      log(entry.message, entry.level, false, entry.time);
    }
  } catch (_) { /* ignore */ }
  await loadUiSettings();
  initBurnStyleUI();
  selectLanguage(state.language);
  selectFormat(state.format);
  $("overwrite-check").checked = state.overwrite;
  $("concurrency-select").value = String(state.maxConcurrency);
  $("log-level").value = state.logLevel;
  $("log-level").addEventListener("change", (e) => {
    const level = e.target.value;
    if (LOG_LEVELS[level] === undefined) return;
    state.logLevel = level;
    saveUiPrefs();
    renderLogs();
    log(`日志级别已切换为：${LOG_LABELS[level]}`, "info");
  });
  $("open-log-folder").addEventListener("click", async () => {
    try {
      await invoke("open_log_folder");
    } catch (err) {
      log(`打开日志文件夹失败：${err}`, "error");
    }
  });
  selectMode("f2", state.ui.f2_mode || "bilingual");
  selectMode("f3", state.ui.f3_mode || "bilingual");
  selectMode("settings", "bilingual");
  selectOrder("original_first");
  applyRecognitionSettings(state.recognition);
  await initEvents();
  try {
    const gpu = await invoke("get_gpu_info");
    if (gpu) {
      state.gpuAvailable = true;
      setDot("gpu-dot", "ok");
      const shortGpu = gpu
        .replace(/^NVIDIA GeForce\s+/i, "")
        .replace(/（显存\s*([^）]+)）/, " · $1");
      $("nav-gpu").textContent = `显卡：${shortGpu}`;
      $("settings-gpu").textContent = gpu;
    } else {
      state.gpuAvailable = false;
      setDot("gpu-dot", "warn");
      $("nav-gpu").textContent = "显卡：未检测到 NVIDIA 显卡";
      $("settings-gpu").textContent = "未检测到 NVIDIA 显卡（GGUF 识别需要 CUDA 显卡）";
    }
  } catch (_) {
    state.gpuAvailable = false;
  }
  updateDownloadHints();
  try {
    await loadTranslationSettings();
  } catch (err) {
    log(`读取翻译设置失败：${err}`, "error");
  }
  state.translationReady = true;
  try {
    applyRecognitionSettings(await invoke("get_recognition_settings"));
  } catch (err) {
    log(`读取识别设置失败：${err}`, "error");
  }
  state.prefsReady = true;
  const ready = await refreshSetup();
  if (ready) showPage("f1");
  else showSettings("model");
  log(
    `界面就绪：模型=${state.modelReady ? (state.modelDescription || "已配置") : "未配置"}；` +
    `运行组件=${state.runtime ? `ffmpeg=${state.runtime.ffmpegReady ? "就绪" : "缺失"}，llama=${state.runtime.llamaReady ? "就绪" : "缺失"}，角色分离=${state.runtime.diarizerReady ? "就绪" : "缺失"}` : "未知"}；` +
    `GPU=${state.gpuAvailable ? "可用" : "未检测到"}`,
    "info",
  );
})();
window.addEventListener("error", (event) => {
  log(`界面脚本错误：${event.message}（${event.filename || ""}:${event.lineno || 0}）`, "error");
});
window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  log(`未处理的异步错误：${reason && (reason.stack || reason.message) || reason}`, "error");
});
