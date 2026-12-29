// Tauri frontend. Uses the global Tauri API (withGlobalTauri: true),
// so no bundler / npm build step is needed.
//
// Layout: left navigation with three features plus settings.
//   f1 视频生成字幕（可选翻译、可选压制）/ f3 字幕翻译 / f4 字幕压进视频
// Each feature keeps its own queue; jobs run one at a time globally
// (frontend scheduler) so they never fight over the GPU. The model
// stays resident in the backend from startup until exit.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { getCurrentWebview } = window.__TAURI__.webview;
const { getCurrentWindow } = window.__TAURI__.window;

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
  openai: "gpt-6-luna",
  gemini: "gemini-3.5-flash-lite",
  deepseek: "deepseek-flash",
  opencode: "deepseek-v4.1-flash",
  custom: "",
};
const MAX_CONCURRENCY_LIMIT = 8;
const JOB_KIND_TO_FEATURE = {
  transcribe: "f1",
  f2_recognize: "f1",
  f2_translate: "f1",
  subtitle_translation: "f3",
};
const FEATURE_IDS = ["f1", "f3", "f4"];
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
  videoOptions: { translate: false, burn: false },
  bilingualOrder: "original_first",
  ui: { f2_target: null, f3_target: null, f2_mode: null, f3_mode: null, f2_model: null, f3_model: null },
  fetchedModels: [],
  runtime: null,
  gpuAvailable: null,
  modelPath: null,
  components: null,
  componentBusy: null,
  componentProgress: 0,
  modelDownload: { busy: false, started: false, progress: 0, statusText: "" },
  cudaHintAction: "driver",
  mode: { f2: "bilingual", f3: "bilingual", settings: "bilingual" },
  burn: { preset: "classic", fontSize: 48, color: "" },
  features: {
    f1: { items: new Map(), lastOutputDir: null },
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
  idleUnloadMinutes: 0,
  wasBusy: false,
  batchStartedAt: 0,
  keepAwake: false,
  nativeTitle: "",
  editor: { path: null, format: "srt", dirty: false, cues: [], undo: [], page: 0, pageSize: 200 },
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
          idle_unload_minutes: state.idleUnloadMinutes || null,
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
    const idle = Number(ui.idle_unload_minutes);
    if (Number.isFinite(idle) && idle > 0) state.idleUnloadMinutes = Math.round(idle);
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
function formatFileSize(bytes) {
  const n = Math.max(0, Number(bytes) || 0);
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2).replace(/\.?0+$/, "")} GB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1).replace(/\.?0+$/, "")} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${n} B`;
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
  const titles = { f1: "视频生成字幕", f3: "字幕翻译", f4: "字幕压进视频", settings: "设置" };
  for (const p of [...FEATURE_IDS, "settings"]) {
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
    unloaded: "（已释放，任务时自动加载）",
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
  const statusEl = $("model-status");
  if (statusEl) {
    if (status.startsWith("error:")) {
      statusEl.textContent =
        `模型预加载失败：${status.slice(6)} 生成字幕时会重试。`;
    } else if (status === "unloaded" && state.modelReady) {
      statusEl.textContent = "模型显存已释放，下次开始任务时会自动重新加载。";
    } else {
      statusEl.textContent = "";
    }
  }
  updateModelDownloadUI();
  scheduleIdleUnload();
}
function updateDownloadHints() {
  const cudaHint = $("cuda-missing-hint");
  if (cudaHint) {
    let show = false;
    if (state.gpuAvailable === false) {
      state.cudaHintAction = "driver";
      show = true;
      $("cuda-hint-title").textContent = "未检测到可用的 NVIDIA 显卡";
      $("cuda-hint-text").textContent =
        "识别将使用 CPU（速度较慢）。如果电脑有 NVIDIA 显卡，请安装支持 CUDA 的显卡驱动。";
      $("open-nvidia-driver").textContent = "打开 NVIDIA 驱动下载页";
    } else if (state.components && !state.components.cudaReady) {
      state.cudaHintAction = "download";
      show = true;
      $("cuda-hint-title").textContent = "未安装 CUDA 加速组件，当前使用 CPU 识别";
      $("cuda-hint-text").textContent =
        "下载安装 CUDA 加速组件后可使用 NVIDIA 显卡加速识别；组件体积较大，安装完成后下次任务自动生效。";
      const busy = state.componentBusy === "cuda";
      $("open-nvidia-driver").textContent = busy
        ? (state.componentProgress ? "正在下载 " + state.componentProgress + "%" : "正在安装…")
        : "下载并安装 CUDA 组件";
    }
    cudaHint.classList.toggle("hidden", !show);
  }
  const runtimeHint = $("runtime-missing-hint");
  if (runtimeHint && state.runtime) {
    const missing = [];
    if (!state.runtime.ffmpegReady) missing.push("ffmpeg");
    if (!state.runtime.llamaReady) missing.push("llama.cpp 推理引擎");
    runtimeHint.classList.toggle("hidden", missing.length === 0);
    if (missing.length) {
      $("runtime-missing-message").textContent =
        "安装包缺少：" + missing.join("、") + "。请重新安装应用。";
    }
  }
}

function componentLabel(kind) {
  return kind === "cuda" ? "CUDA 加速组件" : "角色分离组件";
}

function updateComponentUI() {
  const comps = state.components;
  if (!comps) return;
  const render = (kind, ready) => {
    const status = $("component-" + kind + "-status");
    const download = $("component-" + kind + "-download");
    const local = $("component-" + kind + "-local");
    if (!status || !download || !local) return;
    const busy = state.componentBusy === kind;
    download.disabled = Boolean(state.componentBusy);
    local.disabled = Boolean(state.componentBusy);
    if (busy) {
      if (state.componentProgress > 0) {
        status.textContent = "下载中 " + state.componentProgress + "%";
        download.textContent = "下载中 " + state.componentProgress + "%";
      } else {
        status.textContent = "正在安装…";
        download.textContent = "安装中…";
      }
      return;
    }
    download.textContent = ready ? "重新下载安装" : "下载并安装";
    if (ready) {
      status.textContent = kind === "cuda" ? "已安装（下次任务使用显卡加速）" : "已安装";
    } else {
      status.textContent = kind === "cuda"
        ? "未安装（当前使用 CPU 识别）"
        : "未安装（开启角色分离前需要安装）";
    }
  };
  render("cuda", Boolean(comps.cudaReady));
  render("diarization", Boolean(comps.diarizationReady));
}

async function installComponent(kind, mode) {
  if (state.componentBusy) {
    showToast("已有组件正在安装，请稍候", "info");
    return;
  }
  if (hasActiveWork()) {
    showToast("有任务正在运行，请等任务结束后再安装组件", "info");
    return;
  }
  state.componentBusy = kind;
  state.componentProgress = 0;
  updateComponentUI();
  updateDownloadHints();
  try {
    let installed;
    if (mode === "local") {
      installed = await invoke("install_component_local", { kind });
    } else {
      await invoke("install_component_download", { kind });
      installed = true;
    }
    if (!installed) return;
    log(componentLabel(kind) + "安装完成", "info");
    showToast(
      kind === "cuda" ? "CUDA 加速组件已安装，下次任务将使用显卡" : "角色分离组件已安装",
      "success"
    );
    await refreshSetup();
  } catch (err) {
    const label = componentLabel(kind);
    log(label + "安装失败：" + err, "error");
    showToast(label + "安装失败：" + err, "error");
  } finally {
    state.componentBusy = null;
    state.componentProgress = 0;
    updateComponentUI();
    updateDownloadHints();
  }
}

async function openExternal(url) {
  try {
    await invoke("open_url", { url });
  } catch (err) {
    showToast(`无法打开链接：${err}`, "error");
  }
}

function updateModelDownloadUI() {
  const dl = state.modelDownload;
  const busy = dl.busy;
  const ready = Boolean(state.modelReady);
  const hasPath = Boolean(state.modelPath);
  const busyLabel = dl.progress > 0 ? `下载中 ${dl.progress}%` : "下载中…";

  let badgeKind = "warn";
  let badgeText = "未安装";
  if (busy) {
    badgeKind = "info";
    badgeText = dl.progress > 0 ? `下载中 ${dl.progress}%` : "正在准备…";
  } else if (ready) {
    if (state.modelStatus === "loading") {
      badgeKind = "info";
      badgeText = "加载中…";
    } else if (state.modelStatus.startsWith("error:")) {
      badgeKind = "error";
      badgeText = "加载失败";
    } else {
      badgeKind = "ok";
      badgeText = "已就绪";
    }
  }
  const badge = $("model-badge");
  if (badge) badge.dataset.kind = badgeKind;
  setDot("model-badge-dot", badgeKind);
  const badgeTextEl = $("model-badge-text");
  if (badgeTextEl) badgeTextEl.textContent = badgeText;

  const setup = $("model-setup-empty");
  if (setup) setup.classList.toggle("hidden", ready);
  if (!ready) {
    const message = $("model-setup-message");
    if (message) {
      message.textContent = hasPath
        ? "当前配置的文件夹里没有找到有效的主模型和 mmproj 文件。请重新下载，或选择包含这两个文件的文件夹。"
        : "还没有可用的识别模型。下载后会自动校验、保存到程序目录并启用，无需再手动选择。";
    }
    const btn = $("download-model-button");
    if (btn) {
      btn.textContent = busy
        ? busyLabel
        : hasPath
          ? "重新下载模型（约 2.4 GB）"
          : "下载 GGUF 模型（约 2.4 GB）";
    }
  }

  for (const id of [
    "download-model-button",
    "pick-model-button",
    "open-model-folder",
    "change-model-button",
    "redownload-model-button",
  ]) {
    const btn = $(id);
    if (btn) btn.disabled = busy;
  }
  const redownload = $("redownload-model-button");
  if (redownload) redownload.textContent = busy ? busyLabel : "重新下载模型…";

  const folderField = $("model-folder-field");
  if (folderField) folderField.classList.toggle("hidden", !(ready || hasPath));
  for (const id of ["model-current-field", "model-release-field", "model-ready-actions"]) {
    const el = $(id);
    if (el) el.classList.toggle("hidden", !ready);
  }

  const box = $("model-download-progress");
  if (box) {
    box.classList.toggle("hidden", !busy && !dl.statusText);
    box.classList.toggle("is-error", !busy && Boolean(dl.statusText));
  }
  const fill = $("model-download-fill");
  if (fill) fill.style.width = `${dl.progress}%`;
  const status = $("model-download-status");
  if (status) status.textContent = dl.statusText || "";
}

async function startModelDownload(force = false) {
  const dl = state.modelDownload;
  if (dl.busy) {
    showToast("已有模型下载任务进行中，请等待完成", "info");
    return;
  }
  if (hasActiveWork()) {
    showToast("有任务正在运行，请等任务结束后再下载模型", "info");
    return;
  }
  if (force) {
    const ok = await showConfirmDialog(
      "将重新下载约 2.4 GB 的识别模型到程序目录，并替换当前模型。下载期间不能开始新任务或更换模型，需要一定时间，确定继续吗？",
      { title: "重新下载识别模型", confirmText: "重新下载" }
    );
    if (!ok) return;
    if (dl.busy || hasActiveWork()) {
      showToast("当前有任务正在运行或下载，请稍后再试", "info");
      return;
    }
  }
  const hadModel = Boolean(state.modelReady);
  dl.busy = true;
  dl.started = false;
  dl.progress = 0;
  dl.statusText = force ? "正在准备重新下载模型…" : "正在检查本地模型并准备下载…";
  updateModelDownloadUI();
  log(force ? "开始重新下载识别模型…" : "开始从 ModelScope 下载识别模型…", "info");
  let succeeded = false;
  try {
    await invoke("download_model", { force: Boolean(force) });
    succeeded = true;
  } catch (err) {
    const message = String(err || "未知错误");
    log(`识别模型下载失败：${message}`, "error");
    showToast("识别模型下载失败：" + message.split("\n")[0], "error");
    let prefix = "下载失败：\n";
    if (dl.started) {
      prefix = hadModel
        ? "重新下载失败（已清理临时文件，当前模型保持不变）：\n"
        : "下载失败（已清理临时文件，可再次点击下载从头重试）：\n";
    }
    dl.statusText = prefix + message;
  } finally {
    dl.busy = false;
    dl.progress = 0;
    updateModelDownloadUI();
    updateDownloadHints();
  }
  if (succeeded) {
    dl.statusText = "";
    updateModelDownloadUI();
    log(force ? "识别模型重新下载完成并已自动配置" : "识别模型下载完成并已自动配置", "info");
    showToast(force ? "识别模型已重新下载并配置" : "识别模型下载完成，已自动配置", "success");
    try {
      await refreshSetup();
    } catch (err) {
      log(`识别模型下载完成，但刷新界面状态失败：${err}`, "warn");
    }
  }
}

async function refreshSetup() {
  const info = await invoke("get_setup_state");
  state.modelReady = info.model_ready;
  state.modelDescription = info.model_description || null;
  state.modelPath = info.model_path || null;
  state.components = {
    cudaReady: Boolean(info.cuda_ready),
    diarizationReady: Boolean(info.diarizer_ready),
  };
  state.runtime = {
    ffmpegReady: Boolean(info.ffmpeg_ready),
    llamaReady: Boolean(info.llama_ready),
    diarizerReady: Boolean(info.diarizer_ready),
  };
  if (info.model_status) state.modelStatus = info.model_status;
  $("model-path").textContent = info.model_path || "";
  $("model-description").textContent =
    info.model_description || (info.model_path ? "模型文件缺失或无效" : "未配置");
  refreshModelStatus();
  updateComponentUI();
  updateDownloadHints();
  if (!state.runtime.ffmpegReady || !state.runtime.llamaReady) {
    $("model-status").textContent = "安装包缺少运行组件，请重新安装应用。";
  }
  return info.model_ready;
}

async function pickModelFolder() {
  try {
    const result = await invoke("pick_model_folder");
    if (!result) return;
    if (result.ok) {
      state.modelDownload.statusText = "";
      log(`模型已配置：${result.asr_model_path}`);
      await refreshSetup();
      showPage("f1");
    } else {
      $("model-status").textContent = result.message;
    }
  } catch (err) {
    $("model-status").textContent = `选择失败：${err}`;
  }
}

async function openModelFolder() {
  if (!state.modelPath) return;
  try {
    await invoke("open_folder", { path: state.modelPath });
  } catch (err) {
    showToast(`无法打开模型文件夹：${err}`, "error");
  }
}

$("pick-model-button").addEventListener("click", pickModelFolder);
$("change-model-button").addEventListener("click", pickModelFolder);
$("open-model-folder").addEventListener("click", openModelFolder);
$("open-gguf-download").addEventListener("click", () => openExternal("https://www.modelscope.cn/models/ggml-org/Qwen3-ASR-1.7B-GGUF"));
$("download-model-button").addEventListener("click", () => startModelDownload(false));
$("redownload-model-button").addEventListener("click", () => startModelDownload(true));
$("open-nvidia-driver").addEventListener("click", () => {
  if (state.cudaHintAction === "download") installComponent("cuda", "download");
  else openExternal("https://www.nvidia.com/en-us/drivers/");
});
$("component-cuda-download").addEventListener("click", () => installComponent("cuda", "download"));
$("component-cuda-local").addEventListener("click", () => installComponent("cuda", "local"));
$("component-diarization-download").addEventListener("click", () => installComponent("diarization", "download"));
$("component-diarization-local").addEventListener("click", () => installComponent("diarization", "local"));
$("open-release-page").addEventListener("click", () =>
  openExternal("https://github.com/chenheliar/qwen3-asr-subtitle/releases/latest")
);

// -------------------------------------------------------------- language ----
function selectLanguage(language) {
  state.language = language;
  for (const f of ["f1"]) {
    document.querySelectorAll(`#language-row-${f} .chip`).forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.language === language);
    });
    const more = $(`language-more-${f}`);
    more.value = [...more.options].some((o) => o.value === language) ? language : "";
  }
}
for (const f of ["f1"]) {
  document.querySelectorAll(`#language-row-${f} .chip`).forEach((btn) => {
    btn.addEventListener("click", () => {
      selectLanguage(btn.dataset.language);
      saveUiPrefs();
    });
  });
  $(`language-more-${f}`).addEventListener("change", (e) => {
    if (!e.target.value) {
      selectLanguage(state.language);
      return;
    }
    selectLanguage(e.target.value);
    saveUiPrefs();
  });
}

// ----------------------------------------------------------- output opts ----
function selectFormat(format) {
  state.format = format;
  document.querySelectorAll("#format-row .chip").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.format === format);
  });
  syncVideoPipelineUI();
}
document.querySelectorAll("#format-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    selectFormat(btn.dataset.format);
    saveUiPrefs();
  });
});

// ------------------------------------------------------- video pipeline ----
function normalizeVideoPipeline(raw) {
  if (!raw || typeof raw !== "object") return null;
  const style = raw.burnStyle && typeof raw.burnStyle === "object" ? raw.burnStyle : null;
  return {
    translate: Boolean(raw.translate),
    burn: Boolean(raw.burn),
    format: ["srt", "vtt", "ass", "txt"].includes(raw.format) ? raw.format : null,
    burnStyle: style
      ? {
          burnPreset: BURN_PRESET_TOKENS[style.burnPreset] ? style.burnPreset : "classic",
          fontSize: Math.max(24, Math.min(96, Math.round(Number(style.fontSize) || 48))),
          fontColor: normalizeBurnColor(style.fontColor) || "",
        }
      : null,
  };
}
function videoPipelineSummary(pipeline) {
  if (!pipeline) return "";
  if (pipeline.translate && pipeline.burn) return "识别 → 翻译 → 压制视频";
  if (pipeline.translate) return "识别 → 翻译";
  if (pipeline.burn) return "识别 → 压制视频";
  return "仅生成原文字幕";
}
function applyVideoPipelineToItem(item, pipeline) {
  item.pipeline = normalizeVideoPipeline(pipeline);
  if (item.sub && item.pipeline) item.sub.textContent = videoPipelineSummary(item.pipeline);
}
function currentVideoPipelineOptions() {
  return {
    translate: Boolean(state.videoOptions.translate),
    burn: Boolean(state.videoOptions.burn),
    format: state.format,
    burnStyle: burnStyleParams(),
  };
}
function syncVideoPipelineUI() {
  const translateToggle = $("video-translate-toggle");
  const burnToggle = $("video-burn-toggle");
  const translateRow = $("translate-row-f1");
  const burnRow = $("burn-row-f1");
  if (!translateToggle || !burnToggle || !translateRow || !burnRow) return;
  const txtFormat = state.format === "txt";
  if (txtFormat && state.videoOptions.burn) state.videoOptions.burn = false;
  translateToggle.checked = state.videoOptions.translate;
  burnToggle.checked = state.videoOptions.burn;
  burnToggle.disabled = txtFormat;
  translateRow.classList.toggle("hidden", !state.videoOptions.translate);
  burnRow.classList.toggle("hidden", !state.videoOptions.burn);
  const hint = $("video-burn-hint");
  if (hint) hint.textContent = txtFormat ? "TXT 字幕不能压进视频，请先在设置中改为 SRT / VTT / ASS。" : "";
  const burnLabel = burnToggle.closest(".switch-label");
  if (burnLabel) burnLabel.classList.toggle("disabled", txtFormat);
}
$("video-translate-toggle").addEventListener("change", (e) => {
  state.videoOptions.translate = e.target.checked;
  syncVideoPipelineUI();
});
$("video-burn-toggle").addEventListener("change", (e) => {
  if (e.target.checked && !BURNABLE_EXTENSIONS.has(state.format)) {
    state.videoOptions.burn = false;
    syncVideoPipelineUI();
    showToast("TXT 字幕不能压进视频，请先在设置中改为 SRT / VTT / ASS。", "info");
    return;
  }
  state.videoOptions.burn = e.target.checked;
  syncVideoPipelineUI();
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
  if (persist && (scope === "f2" || scope === "f3")) {
    const fallbackMode = state.translation && state.translation.output_mode;
    if (scope === "f2") state.ui.f2_mode = mode === fallbackMode ? null : mode;
    else state.ui.f3_mode = mode === fallbackMode ? null : mode;
    saveUiPrefs();
  }
  if (persist && scope === "settings") schedulePersistTranslation();
}
for (const scope of ["f2", "f3", "settings"]) {
  document.querySelectorAll(`#mode-row-${scope} .chip`).forEach((btn) => {
    btn.addEventListener("click", () => selectMode(scope, btn.dataset.mode, true));
  });
}
for (const f of ["f2", "f3"]) {
  $(`target-${f}`).addEventListener("change", (e) => {
    const value = e.target.value;
    const fallback = state.translation && state.translation.target_language;
    const override = value && value !== fallback ? value : null;
    if (f === "f2") state.ui.f2_target = override;
    else state.ui.f3_target = override;
    saveUiPrefs();
  });
  $(`model-${f}`).addEventListener("change", (e) => {
    const value = e.target.value || null;
    const fallback = state.translation ? String(state.translation.model || "").trim() : "";
    const override = value && value !== fallback ? value : null;
    if (f === "f2") state.ui.f2_model = override;
    else state.ui.f3_model = override;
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
  const outputDir = String(settings.output_dir || "").trim() ? settings.output_dir : null;
  const outputDirMode =
    settings.output_dir_mode === "custom" && outputDir ? "custom" : "beside";
  state.recognition = {
    silence_profile: settings.silence_profile || "standard",
    output_dir_mode: outputDirMode,
    output_dir: outputDir,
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
  if (e.target.checked && state.components && !state.components.diarizationReady) {
    e.target.checked = false;
    state.recognition.diarization = false;
    syncDiarizationControls();
    showToast("请先在「可选组件」中下载安装角色分离组件", "info");
    return;
  }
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
async function chooseOutputDir() {
  try {
    return await invoke("pick_folder", { title: "选择字幕输出文件夹" });
  } catch (err) {
    log(`选择字幕输出文件夹失败：${err}`, "error");
    showToast(`选择字幕输出文件夹失败：${err}`, "error");
    return null;
  }
}
document.querySelectorAll("#output-dir-row .chip").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const mode = btn.dataset.outputDir;
    if (mode === "custom" && !state.recognition.output_dir) {
      const picked = await chooseOutputDir();
      if (!picked) {
        applyRecognitionSettings(state.recognition);
        return;
      }
      state.recognition.output_dir = picked;
    }
    state.recognition.output_dir_mode = mode;
    applyRecognitionSettings(state.recognition);
    saveRecognitionSettings();
  });
});
$("pick-output-dir").addEventListener("click", async () => {
  const picked = await chooseOutputDir();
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
  const model = selected || (state.translation.model ? String(state.translation.model).trim() : "");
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
function recommendedTranslationModel(provider) {
  return PROVIDER_DEFAULT_MODELS[provider] || "";
}
function knownTranslationModels() {
  const ids = new Set(Object.values(PROVIDER_DEFAULT_MODELS).filter(Boolean));
  // Previous defaults, so switching providers still replaces them.
  for (const old of ["gpt-4o-mini", "gemini-2.5-flash", "deepseek-chat"]) ids.add(old);
  return ids;
}
function availableTranslationModels() {
  const configured = state.translation ? normalizeTranslationModels(state.translation.models) : [];
  const current = state.translation && state.translation.model ? String(state.translation.model).trim() : "";
  const models = [...configured];
  if (current && !models.includes(current)) models.unshift(current);
  return models;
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
  if (!modelInput.value.trim()) {
    modelInput.value = models[0] || recommendedTranslationModel($("provider").value);
  }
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
function applyFeatureTranslationDefaults(settings) {
  const defaultTarget = settings.target_language || "中文";
  const defaultMode = settings.output_mode || "bilingual";
  for (const f of ["f2", "f3"]) {
    const target = (f === "f2" ? state.ui.f2_target : state.ui.f3_target) || defaultTarget;
    const select = $(`target-${f}`);
    if ([...select.options].some((o) => o.value === target)) select.value = target;
    const mode = (f === "f2" ? state.ui.f2_mode : state.ui.f3_mode) || defaultMode;
    selectMode(f, mode);
  }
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
  const defaultMode = settings.output_mode || "bilingual";
  applyFeatureTranslationDefaults(settings);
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
      applyFeatureTranslationDefaults(settings);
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
  const knownDefaults = knownTranslationModels();
  if (!modelInput.value.trim() || knownDefaults.has(modelInput.value.trim())) {
    modelInput.value = recommendedTranslationModel(provider);
  }
  state.fetchedModels = [];
  if (state.translation) {
    state.translation.provider = provider;
    state.translation.model = modelInput.value.trim();
    state.translation.models = [];
  }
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
      else {
        const preferred = recommendedTranslationModel(settings.provider);
        if (preferred && models.some((m) => m.id === preferred)) selected = [preferred];
        else if (models.length) selected = [models[0].id];
      }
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
    await invoke("clear_api_key", { provider: $("provider").value });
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
  for (const id of ["burn-font-size", "burn-font-size-f1"]) {
    const input = $(id);
    if (input && document.activeElement !== input) input.value = String(state.burn.fontSize);
  }
  for (const id of ["burn-color", "burn-color-f1"]) {
    const input = $(id);
    if (input) input.value = state.burn.color.toLowerCase();
  }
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
  const compactPreset = $("burn-preset-f1");
  if (compactPreset) compactPreset.value = next;
  if (!opts || opts.resetColor !== false) {
    const presetColor = normalizeBurnColor(burnPresetColor(next));
    if (presetColor) state.burn.color = presetColor;
  }
  updateBurnPreview();
  if (opts && opts.persist) saveUiPrefs();
}

function bindBurnSizeInput(input) {
  if (!input) return;
  input.addEventListener("input", () => {
    const value = Number(input.value);
    if (!Number.isFinite(value)) return;
    state.burn.fontSize = Math.max(24, Math.min(96, Math.round(value)));
    updateBurnPreview();
    saveUiPrefs();
  });
  input.addEventListener("change", () => {
    const value = Number(input.value);
    state.burn.fontSize = Number.isFinite(value) ? Math.max(24, Math.min(96, Math.round(value))) : 48;
    input.value = String(state.burn.fontSize);
    updateBurnPreview();
    saveUiPrefs();
  });
}

function bindBurnColorInput(input) {
  if (!input) return;
  input.addEventListener("input", () => setBurnColor(input.value, true));
  input.addEventListener("change", () => setBurnColor(input.value, true));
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
  bindBurnSizeInput(sizeInput);
  bindBurnColorInput(colorInput);
  bindBurnSizeInput($("burn-font-size-f1"));
  bindBurnColorInput($("burn-color-f1"));
  const compactPreset = $("burn-preset-f1");
  if (compactPreset) {
    compactPreset.addEventListener("change", (e) => {
      selectBurnPreset(e.target.value, { resetColor: true, persist: true });
    });
  }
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
async function openOutputFolder(item, target) {
  const output = target || item.output;
  if (!output) return;
  try {
    await invoke("open_folder", { path: dirName(output) });
  } catch (err) {
    log(`打开输出目录失败：${err}`, "error");
    setStatus(item.feature, `打开输出目录失败：${err}`);
  }
}

function clearItemError(item) {
  item.error = null;
  if (item.sub.classList.contains("q-error-text")) {
    item.sub.textContent = item._subBeforeError || item.path;
    item.sub.title = "";
    item.sub.classList.remove("q-error-text");
  }
}
function setItemError(item, message) {
  item._subBeforeError = item.sub.textContent && !item.sub.classList.contains("q-error-text")
    ? item.sub.textContent
    : (item._subBeforeError || item.path);
  item.error = message;
  item.sub.textContent = message;
  item.sub.title = message;
  item.sub.classList.add("q-error-text");
}
async function copyText(text, okMessage) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) {}
    area.remove();
    if (!ok) {
      showToast("复制失败，请从运行日志中手动复制", "error");
      return;
    }
  }
  if (okMessage) showToast(okMessage, "success");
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
  if (feature === "f1") {
    const subtitlePath = item.subtitle || (item.output && SUBTITLE_EXTENSIONS.has(extension(item.output)) ? item.output : null);
    const canPreview = item.status === "done" || item.status === "error" || item.status === "cancelled";
    if (canPreview && subtitlePath) {
      item.actionsEl.appendChild(
        makeButton("预览编辑", "", () => openEditor(subtitlePath), "edit"));
    }
    if (item.status === "done" && subtitlePath && BURNABLE_EXTENSIONS.has(extension(subtitlePath))) {
      if (item.output !== subtitlePath) {
        item.actionsEl.appendChild(
          makeButton("再次压字幕", "", () => enqueueBurn(item, subtitlePath), "film"));
      } else {
        item.actionsEl.appendChild(
          makeButton("烧录到视频", "", () => enqueueBurn(item), "film"));
      }
    }
  } else if (feature === "f3" && item.status === "done" && item.output && SUBTITLE_EXTENSIONS.has(extension(item.output))) {
    item.actionsEl.appendChild(
      makeButton("预览编辑", "", () => openEditor(item.output), "edit"));
  } else if (feature === "f4" && item.status === "done" && item.subtitle) {
    item.actionsEl.append(
      makeButton("再次压字幕", "", () => enqueueBurn(item, item.subtitle), "film"),
      makeButton("更换字幕", "", () => chooseSubtitleForBurnItem(item), "file"),
    );
  }
  const dirTarget = item.status === "done"
    ? item.output
    : (item.feature === "f1" && (item.status === "error" || item.status === "cancelled")
        ? (item.output || item.subtitle)
        : null);
  if (dirTarget) {
    item.actionsEl.appendChild(
      makeButton("打开目录", "", () => openOutputFolder(item, dirTarget), "folder"));
  }
  if (item.status === "error" || item.status === "cancelled") {
    if (item.status === "error" && item.error) {
      item.actionsEl.appendChild(makeButton("复制错误", "", () => copyText(item.error, "错误信息已复制"), "file"));
    }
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
    status: "queued", output: null, subtitle: null, pipeline: null,
    audioTrack: 0, tracks: null,
    snapshot: null, runningJobId: null, removed: false,
    startedAt: null, finishedAt: null, error: null, _subBeforeError: null,
  };
  state.features[feature].items.set(path, item);
  renderItemActions(item);
  updateFeatureTotal(feature);
  return item;
}

function removeItem(item) {
  if (item.removed) return;
  if (item.feature === "f1" && item.pipeline && item.pipeline.translate) discardF2Pending(item.path);
  else if (item.feature === "f3") discardTranslationCheckpoint(item.path);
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
  if (item.feature === "f1" && item.pipeline && item.pipeline.translate) {
    const kind = item.snapshot && item.snapshot.kind;
    item.f2Recognized = null;
    // Translation failures keep the recognition result so retry goes
    // straight back to translating; burn failures only retry burning.
    if (kind !== "f2_translate" && kind !== "burn_in") {
      discardF2Pending(item.path);
    }
  }
  item.finishedAt = null;
  if (item.time) item.time.textContent = "";
  clearItemError(item);
  item.status = "queued";
  item.li.classList.remove("error", "done", "cancelled");
  item.badge.textContent = "排队中";
  renderItemActions(item);
  enqueueItem(item, item.snapshot);
}

function retryFailedItems(feature) {
  const failed = [...state.features[feature].items.values()].filter(
    (item) => !item.removed && item.status === "error"
  );
  if (!failed.length) {
    showToast("没有失败的任务", "info");
    return;
  }
  for (const item of failed) retryItem(item);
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

function hasActiveWork() {
  return (
    [...state.runningJobs.values()].some((job) => !job.item.removed) ||
    state.jobQueue.length > 0 ||
    Object.values(state.features).some((feat) =>
      [...feat.items.values()].some(
        (item) => !item.removed && ["running", "queued", "waiting"].includes(item.status)
      )
    )
  );
}

function persistPendingQueue() {
  const rows = [];
  for (const feature of FEATURE_IDS) {
    for (const item of state.features[feature].items.values()) {
      if (item.removed) continue;
      const pending =
        ["running", "queued"].includes(item.status) ||
        state.jobQueue.some((job) => job.item === item);
      if (!pending) continue;
      let snapshot = item.snapshot;
      if (snapshot && snapshot.kind === "f2_translate") {
        snapshot = item.f2RecognizeSnapshot || null;
      }
      if (feature === "f4" && !snapshot) continue;
      rows.push({
        feature,
        path: item.path,
        audioTrack: item.audioTrack || 0,
        snapshot: snapshot || null,
        pipeline: feature === "f1" ? item.pipeline || null : null,
      });
    }
  }
  try {
    if (rows.length) localStorage.setItem("qwensub-pending-queue", JSON.stringify(rows));
    else localStorage.removeItem("qwensub-pending-queue");
  } catch (_) {}
}

function pendingRowPipeline(row, feature, snapshot) {
  if (feature !== "f1") return null;
  if (row.pipeline && typeof row.pipeline === "object") {
    const raw = { ...row.pipeline };
    if (raw.burn && !raw.burnStyle && snapshot && snapshot.kind === "burn_in" && snapshot.params) {
      raw.burnStyle = {
        burnPreset: snapshot.params.burnPreset,
        fontSize: snapshot.params.fontSize,
        fontColor: snapshot.params.fontColor,
      };
    }
    const pipeline = normalizeVideoPipeline(raw);
    if (pipeline) return pipeline;
  }
  // 兼容旧版 f1 / f2 两个队列写出的待处理任务。
  const kind = snapshot && snapshot.kind;
  const translate = row.feature === "f2" || kind === "f2_recognize" || kind === "f2_translate";
  const burn = kind === "burn_in";
  const burnStyle = burn && snapshot && snapshot.params
    ? {
        burnPreset: snapshot.params.burnPreset,
        fontSize: snapshot.params.fontSize,
        fontColor: snapshot.params.fontColor,
      }
    : null;
  return normalizeVideoPipeline({ translate, burn, burnStyle });
}

async function restorePendingQueue() {
  let rows = [];
  try {
    rows = JSON.parse(localStorage.getItem("qwensub-pending-queue") || "[]");
  } catch (_) {
    rows = [];
  }
  if (!Array.isArray(rows) || !rows.length) return;
  const pendingPriority = (row) => {
    const feature = row.feature === "f2" ? "f1" : row.feature;
    if (feature !== "f1") return 0;
    const pipeline = pendingRowPipeline(row, feature, row.snapshot || null);
    return pipeline && (pipeline.translate || pipeline.burn) ? 1 : 0;
  };
  rows = rows
    .filter((row) => row && typeof row === "object")
    .sort((a, b) => pendingPriority(b) - pendingPriority(a));
  let restored = 0;
  for (const row of rows) {
    if (!row || !row.path) continue;
    const feature = row.feature === "f2" ? "f1" : row.feature;
    if (!FEATURE_IDS.includes(feature)) continue;
    let snapshot = row.snapshot || null;
    if (snapshot && snapshot.kind === "f2_translate" && !row.recognizeSnapshot) snapshot = null;
    if (feature === "f4" && !snapshot) continue;
    const pipeline = pendingRowPipeline(row, feature, snapshot);
    if ((feature === "f3" || (pipeline && pipeline.translate)) && !state.hasApiKey) continue;
    const item = addQueueItem(feature, row.path);
    if (!item) continue;
    item.audioTrack = Number(row.audioTrack) || 0;
    if (pipeline) applyVideoPipelineToItem(item, pipeline);
    if (snapshot && snapshot.kind === "burn_in") {
      snapshot = { ...snapshot, params: { ...snapshot.params, feature } };
    }
    enqueueItem(item, snapshot);
    restored += 1;
  }
  persistPendingQueue();
  if (restored) {
    const message = "已恢复 " + restored + " 个上次未完成的任务";
    log(message, "info");
    showToast(message, "info");
  }
}

let idleUnloadTimer = null;
function scheduleIdleUnload() {
  clearTimeout(idleUnloadTimer);
  idleUnloadTimer = null;
  if (!state.idleUnloadMinutes || state.modelStatus !== "resident" || hasActiveWork()) return;
  idleUnloadTimer = setTimeout(async () => {
    idleUnloadTimer = null;
    if (hasActiveWork() || state.modelStatus !== "resident") return;
    try {
      const released = await invoke("release_model");
      if (released) showToast("已自动释放模型显存", "info");
    } catch (err) {
      log("自动释放模型显存失败：" + err, "warn");
    }
  }, state.idleUnloadMinutes * 60000);
}

function logStamp(entry) {
  const d = new Date(entry.time);
  const pad = (n) => String(n).padStart(2, "0");
  return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()) + " " +
    pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds());
}
function formatLogsForExport() {
  return state.logs.map((entry) =>
    "[" + logStamp(entry) + "] [" + (LOG_LABELS[entry.level] || entry.level) + "] " + entry.message
  ).join("\n");
}

function refreshRunDots() {
  for (const f of FEATURE_IDS) {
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
    const retryFailed = $(`retry-failed-${f}`);
    if (retryFailed) {
      retryFailed.disabled = ![...state.features[f].items.values()].some(
        (item) => !item.removed && item.status === "error"
      );
    }
    updateFeatureTotal(f);
  }
  const activeCount = Object.values(state.features).reduce(
    (count, feat) =>
      count + [...feat.items.values()].filter(
        (item) => !item.removed && ["running", "queued", "waiting"].includes(item.status)
      ).length,
    0
  );
  const busy = hasActiveWork();
  const nativeTitle = activeCount ? "(" + activeCount + ") 视频字幕生成器" : "视频字幕生成器";
  document.title = nativeTitle;
  if (state.nativeTitle !== nativeTitle) {
    state.nativeTitle = nativeTitle;
    invoke("set_window_title", { title: nativeTitle }).catch(() => {});
  }
  if (busy !== state.keepAwake) {
    state.keepAwake = busy;
    invoke("set_keep_awake", { active: busy }).catch(() => {});
  }
  if (busy) {
    if (!state.wasBusy) state.batchStartedAt = Date.now();
    clearTimeout(idleUnloadTimer);
    idleUnloadTimer = null;
  } else if (state.wasBusy) {
    const since = state.batchStartedAt || 0;
    let done = 0;
    let failed = 0;
    let cancelled = 0;
    for (const feat of Object.values(state.features)) {
      for (const item of feat.items.values()) {
        if (item.removed || !item.finishedAt || item.finishedAt < since) continue;
        if (item.status === "done") done += 1;
        else if (item.status === "error") failed += 1;
        else if (item.status === "cancelled") cancelled += 1;
      }
    }
    if (done + failed + cancelled > 0 && (!document.hasFocus() || document.hidden)) {
      const parts = ["成功 " + done];
      if (failed) parts.push("失败 " + failed);
      if (cancelled) parts.push("已取消 " + cancelled);
      invoke("notify_done", {
        title: "字幕任务全部结束",
        body: parts.join("，"),
      }).catch(() => {});
    }
    scheduleIdleUnload();
  }
  state.wasBusy = busy;
  persistPendingQueue();
}

function buildJob(item, snapshot) {
  const { feature, path } = item;
  if (snapshot) return { feature, item, ...snapshot };
  if (feature === "f1") {
    const format = (item.pipeline && item.pipeline.format) || state.format;
    if (item.pipeline && item.pipeline.translate) {
      // Stage 1: recognise. Translation settings ride in the snapshot so
      // stage 2 uses what was selected when the item was queued.
      return {
        feature, item, kind: "f2_recognize",
        command: "start_f2_recognize",
        params: {
          file: path,
          language: state.language,
          format,
          overwrite: state.overwrite,
          audioTrack: item.audioTrack || 0,
          targetLanguage: $("target-f2").value,
          outputMode: state.mode.f2,
          translationModel: $("model-f2").value || null,
        },
      };
    }
    return {
      feature, item, kind: "transcribe",
      command: "start_transcription",
      params: {
        files: [path],
        language: state.language,
        format,
        overwrite: state.overwrite,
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
  if (job.kind === "burn_in") {
    if (baseParams.subtitle) item.subtitle = baseParams.subtitle;
    baseParams.feature = job.feature;
  }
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
    feature: item.feature,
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

function enqueueBurn(item, subtitlePath, options) {
  const fallbackSubtitle =
    item.output && BURNABLE_EXTENSIONS.has(extension(item.output)) ? item.output : null;
  const subtitle = subtitlePath || item.subtitle || fallbackSubtitle;
  if (!subtitle) return;
  item.subtitle = subtitle;
  if (!options || options.resetTiming !== false) {
    resetItemTiming(item);
  } else {
    item.finishedAt = null;
    if (item.time) item.time.textContent = "";
  }
  const style = (options && options.style) || burnStyleParams();
  const snapshot = {
    kind: "burn_in",
    command: "start_burn_in",
    params: { video: item.path, subtitle, feature: item.feature, ...style },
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
function discardTranslationCheckpoint(file) {
  if (!file) return;
  invoke("discard_translation_checkpoint", { file }).catch(() => {});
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
      const burnFailed = job.kind === "burn_in" && Boolean(job.item.subtitle);
      const message = burnFailed ? `字幕已生成，压制失败：${err}` : String(err);
      job.item.status = "error";
      job.item.finishedAt = Date.now();
      job.item.li.classList.remove("running");
      job.item.li.classList.add("error");
      job.item.badge.textContent = burnFailed ? "压制失败" : "启动失败";
      setItemError(job.item, message);
      renderItemActions(job.item);
      renderItemTime(job.item);
      setStatus(job.feature, burnFailed ? `压制失败：${err}（字幕已保留）` : `启动失败：${err}`);
      log(`任务启动失败（${job.command}）：${message}`, "error");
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
      if (feature === "f1" && item.pipeline && item.pipeline.translate) discardF2Pending(item.path);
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
    if (feature === "f1" && item.pipeline && item.pipeline.translate) discardF2Pending(item.path);
    else if (feature === "f3") discardTranslationCheckpoint(item.path);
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
  setStatus(feature, "还没配置识别模型，先去设置里下载或选择模型文件夹。");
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
  const videoPipeline = feature === "f1" ? currentVideoPipelineOptions() : null;
  if (videoPipeline && videoPipeline.burn && !BURNABLE_EXTENSIONS.has(state.format)) {
    setStatus("f1", "TXT 字幕不能压进视频，请先在设置中将字幕格式改为 SRT、VTT 或 ASS。");
    return;
  }
  if (feature === "f1" && !requireModel(feature)) return;
  if (((videoPipeline && videoPipeline.translate) || feature === "f3") && !requireTranslation(feature)) return;
  log(`添加任务（${feature}）：${accepted.map(fileName).join("、")}`, "debug");
  if (feature === "f4") {
    await addBurnFiles(accepted);
    return;
  }
  const toProbe = [];
  for (const path of accepted) {
    const item = addQueueItem(feature, path);
    if (!item) continue;
    if (feature === "f1") {
      applyVideoPipelineToItem(item, videoPipeline);
      toProbe.push({ item, path });
    } else {
      enqueueItem(item);
    }
  }
  // Probe tracks with a small worker pool so large folders do not block.
  const pendingProbe = toProbe.slice();
  const worker = async () => {
    while (pendingProbe.length) {
      const { item, path } = pendingProbe.shift();
      if (item.removed) continue;
      let tracks = [];
      try {
        tracks = await invoke("probe_audio_tracks", { path });
      } catch (_) { tracks = []; }
      if (item.removed) continue;
      if (tracks && tracks.length > 1) {
        item.tracks = tracks;
        item.status = "waiting";
        item.li.classList.add("waiting");
        item.badge.textContent = `有 ${tracks.length} 条音轨`;
        item.sub.textContent = "请选择要识别的音轨";
        renderItemActions(item);
        refreshRunDots();
      } else {
        enqueueItem(item);
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(4, pendingProbe.length) }, worker));
}

for (const f of FEATURE_IDS) {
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
  const retryFailedButton = $(`retry-failed-${f}`);
  if (retryFailedButton) {
    retryFailedButton.addEventListener("click", () => retryFailedItems(f));
  }
  $(`clear-${f}`).addEventListener("click", async () => {
    const active =
      [...state.runningJobs.values()].some((job) => job.feature === f && !job.item.removed) ||
      state.jobQueue.some((job) => job.feature === f && !job.item.removed) ||
      [...state.features[f].items.values()].some(
        (item) => !item.removed && ["running", "queued", "waiting"].includes(item.status)
      );
    if (active) {
      const ok = await showConfirmDialog(
        "还有任务正在运行或排队，清空会取消它们并移除所有队列记录。",
        { title: "清空列表", confirmText: "清空并取消", danger: true }
      );
      if (!ok) return;
    }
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
function pushEditorUndo() {
  const ed = state.editor;
  ed.undo.push(ed.cues.map((cue) => ({ ...cue })));
  if (ed.undo.length > 50) ed.undo.shift();
}
function undoEditor() {
  const ed = state.editor;
  if (!ed.undo.length) return;
  ed.cues = ed.undo.pop();
  ed.dirty = true;
  renderEditor();
}
function renderEditor() {
  const ed = state.editor;
  const list = $("editor-list");
  list.innerHTML = "";
  const total = ed.cues.length;
  const pageSize = ed.pageSize || 200;
  const pages = Math.max(1, Math.ceil(total / pageSize));
  ed.page = Math.max(0, Math.min(pages - 1, ed.page || 0));
  const startIndex = ed.page * pageSize;
  const endIndex = Math.min(total, startIndex + pageSize);
  $("editor-page-info").textContent = "第 " + (ed.page + 1) + "/" + pages + " 页 · 共 " + total + " 条";
  $("editor-page-prev").disabled = ed.page <= 0;
  $("editor-page-next").disabled = ed.page >= pages - 1;
  $("editor-undo").disabled = ed.undo.length === 0;
  for (let i = startIndex; i < endIndex; i++) {
    const cue = ed.cues[i];
    const row = document.createElement("div");
    row.className = "cue-row";
    const times = document.createElement("div");
    times.className = "cue-times";
    const index = document.createElement("span");
    index.className = "cue-index";
    index.textContent = "#" + (i + 1);
    const start = document.createElement("input");
    start.className = "cue-time cue-start";
    start.value = cue.start;
    const arrow = document.createElement("span");
    arrow.textContent = "→";
    const end = document.createElement("input");
    end.className = "cue-time cue-end";
    end.value = cue.end;
    const ops = document.createElement("span");
    ops.className = "cue-ops";
    const addOp = (label, fn) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cue-op";
      btn.textContent = label;
      btn.addEventListener("click", fn);
      ops.appendChild(btn);
    };
    const text = document.createElement("textarea");
    text.className = "cue-text";
    text.rows = Math.max(1, cue.text.split("\n").length);
    text.value = cue.text;
    start.addEventListener("input", () => { ed.cues[i].start = start.value; ed.dirty = true; });
    end.addEventListener("input", () => { ed.cues[i].end = end.value; ed.dirty = true; });
    text.addEventListener("input", () => { ed.cues[i].text = text.value; ed.dirty = true; });
    addOp("拆分", () => {
      const raw = ed.cues[i].text;
      let cut = text.selectionStart || 0;
      if (cut <= 0 || cut >= raw.length) cut = Math.ceil(raw.length / 2);
      const first = raw.slice(0, cut).trim();
      const second = raw.slice(cut).trim();
      if (!first || !second) {
        showToast("文本太短或光标位置无法拆分", "info");
        return;
      }
      const startSec = parseCueTime(ed.cues[i].start);
      const endSec = parseCueTime(ed.cues[i].end);
      if (startSec === null || endSec === null || endSec <= startSec) {
        showToast("请先修正这条字幕的时间", "error");
        return;
      }
      pushEditorUndo();
      const mid = formatCueTime((startSec + endSec) / 2);
      ed.cues[i].text = first;
      ed.cues[i].end = mid;
      ed.cues.splice(i + 1, 0, { start: mid, end: formatCueTime(endSec), text: second });
      ed.dirty = true;
      renderEditor();
    });
    addOp("合并下一条", () => {
      if (i + 1 >= ed.cues.length) {
        showToast("已经是最后一条", "info");
        return;
      }
      pushEditorUndo();
      const next = ed.cues[i + 1];
      ed.cues[i].text = ed.cues[i].text + (ed.cues[i].text && next.text ? "\n" : "") + next.text;
      ed.cues[i].end = next.end;
      ed.cues.splice(i + 1, 1);
      ed.dirty = true;
      renderEditor();
    });
    addOp("下方插入", () => {
      pushEditorUndo();
      const endSec = parseCueTime(ed.cues[i].end);
      const base = endSec === null ? 0 : endSec;
      ed.cues.splice(i + 1, 0, {
        start: formatCueTime(base),
        end: formatCueTime(base + 2),
        text: "",
      });
      ed.dirty = true;
      renderEditor();
    });
    addOp("删除", () => {
      pushEditorUndo();
      ed.cues.splice(i, 1);
      ed.dirty = true;
      renderEditor();
    });
    times.append(index, start, arrow, end, ops);
    row.append(times, text);
    list.appendChild(row);
  }
}
async function openEditor(path) {
  if (state.editor.dirty && !(await showConfirmDialog("编辑器里有未保存的修改，确定放弃并打开其他字幕吗？", {
    title: "放弃未保存的修改",
    confirmText: "放弃并打开",
  }))) return;
  try {
    const view = await invoke("read_subtitle_file", { path });
    state.editor = {
      path: view.path,
      format: view.format,
      dirty: false,
      undo: [],
      page: 0,
      pageSize: 200,
      cues: view.cues.map((cue) => ({
        start: formatCueTime(cue.start),
        end: formatCueTime(cue.end),
        text: cue.text,
      })),
    };
    $("editor-title").textContent = "字幕预览 · " + fileName(view.path);
    $("editor-path").textContent = view.path;
    $("editor-status").textContent =
      "共 " + view.cues.length + " 条，可直接改时间/文本，或批量平移、拆分合并；保存时原文件会备份为 .bak。";
    renderEditor();
    $("editor").classList.remove("hidden");
    $("editor-scrim").classList.remove("hidden");
  } catch (err) {
    log("打开字幕预览失败：" + err, "error");
    showToast("打开字幕预览失败：" + err, "error");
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
$("editor-undo").addEventListener("click", undoEditor);
$("editor-shift-apply").addEventListener("click", () => {
  const ed = state.editor;
  const seconds = Number($("editor-shift-seconds").value);
  if (!Number.isFinite(seconds) || seconds === 0) {
    showToast("请输入要平移的秒数", "info");
    return;
  }
  let minStart = Infinity;
  for (const cue of ed.cues) {
    const s = parseCueTime(cue.start);
    if (s !== null) minStart = Math.min(minStart, s);
  }
  if (!Number.isFinite(minStart)) {
    showToast("没有可解析的时间", "error");
    return;
  }
  const shift = minStart + seconds < 0 ? -minStart : seconds;
  pushEditorUndo();
  let touched = 0;
  for (const cue of ed.cues) {
    const s = parseCueTime(cue.start);
    const e = parseCueTime(cue.end);
    if (s === null || e === null) continue;
    cue.start = formatCueTime(s + shift);
    cue.end = formatCueTime(e + shift);
    touched += 1;
  }
  ed.dirty = true;
  renderEditor();
  $("editor-status").textContent = "已整体平移 " + shift.toFixed(1) + " 秒（" + touched + " 条）。";
});
$("editor-replace-all").addEventListener("click", () => {
  const ed = state.editor;
  const search = $("editor-search").value;
  const replacement = $("editor-replace").value;
  if (!search) {
    showToast("请输入要查找的文本", "info");
    return;
  }
  let count = 0;
  const matched = [];
  for (const cue of ed.cues) {
    if (!cue.text.includes(search)) continue;
    count += cue.text.split(search).length - 1;
    matched.push(cue);
  }
  if (!count) {
    showToast("没有找到匹配文本", "info");
    return;
  }
  pushEditorUndo();
  for (const cue of matched) {
    cue.text = cue.text.split(search).join(replacement);
  }
  ed.dirty = true;
  renderEditor();
  $("editor-status").textContent = "已替换 " + count + " 处。";
});
$("editor-page-prev").addEventListener("click", () => {
  const ed = state.editor;
  if (ed.page > 0) {
    ed.page -= 1;
    renderEditor();
  }
});
$("editor-page-next").addEventListener("click", () => {
  const ed = state.editor;
  const pages = Math.max(1, Math.ceil(ed.cues.length / (ed.pageSize || 200)));
  if (ed.page < pages - 1) {
    ed.page += 1;
    renderEditor();
  }
});
window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || $("confirm-dialog").open) return;
  if (document.querySelector(".nselect.open")) return;
  if (!$("editor").classList.contains("hidden")) closeEditor();
});
window.addEventListener("keydown", (event) => {
  if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "z") return;
  if ($("editor").classList.contains("hidden")) return;
  const tag = ((event.target && event.target.tagName) || "").toLowerCase();
  if (tag === "input" || tag === "textarea") return;
  event.preventDefault();
  undoEditor();
});
$("editor-save").addEventListener("click", async () => {
  const ed = state.editor;
  const cues = [];
  for (let i = 0; i < ed.cues.length; i++) {
    const cue = ed.cues[i];
    const start = parseCueTime(cue.start);
    const end = parseCueTime(cue.end);
    if (start === null || end === null || end <= start) {
      ed.page = Math.floor(i / (ed.pageSize || 200));
      renderEditor();
      $("editor-status").textContent =
        "第 " + (i + 1) + " 条字幕的时间格式不对（应为 00:00:01,000 且结束大于开始），请修正后再保存。";
      return;
    }
    cues.push({ start, end, text: cue.text });
  }
  try {
    await invoke("save_subtitle_file", { path: ed.path, cues });
    ed.dirty = false;
    $("editor-status").textContent = "已保存到原字幕文件（原文件备份为 .bak）。";
    showToast("字幕修改已保存", "success");
  } catch (err) {
    $("editor-status").textContent = "保存失败：" + err;
    showToast("保存失败：" + err, "error");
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
      if (item.feature === "f1") item.subtitle = data.original_output || item.subtitle;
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
    log(`识别阶段完成：${fileName(data.file || item.path)} → ${fileName(data.original_output || "")}（${data.cues} 条）`, "info");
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
      if (item.feature === "f1") item.subtitle = data.output;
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
    const burnFailed = job.kind === "burn_in" && Boolean(item.subtitle);
    const message = burnFailed ? `字幕已生成，压制失败：${data.message}` : data.message;
    if (!item.removed) {
      item.status = "error";
      item.li.classList.remove("running");
      item.li.classList.add("error");
      item.badge.textContent = "失败";
      setItemError(item, message);
      renderItemActions(item);
    }
    setStatus(feature, burnFailed ? `压制失败：${data.message}（字幕已保留）` : `生成失败：${data.message}`);
    log(`任务失败 ${fileName(data.file || item.path)}：${message}`, "error");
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
    let status = item.status;
    if (job.cancelRequested && !item.removed && !["done", "error", "cancelled"].includes(status)) {
      status = "cancelled";
      item.status = "cancelled";
      item.li.classList.remove("running");
      item.badge.textContent = "已取消";
      renderItemActions(item);
    }
    const autoBurn =
      !item.removed &&
      !job.cancelRequested &&
      item.feature === "f1" &&
      item.pipeline &&
      item.pipeline.burn &&
      status === "done" &&
      (finishedKind === "transcribe" || finishedKind === "f2_translate") &&
      item.output &&
      BURNABLE_EXTENSIONS.has(extension(item.output));
    const skippedBurn =
      !item.removed &&
      !job.cancelRequested &&
      item.feature === "f1" &&
      item.pipeline &&
      item.pipeline.burn &&
      status === "done" &&
      (finishedKind === "transcribe" || finishedKind === "f2_translate") &&
      item.output &&
      !BURNABLE_EXTENSIONS.has(extension(item.output));
    if (finishedKind === "f2_recognize" && status === "queued" && !item.removed && recognized) {
      enqueueF2Translate(item);
    } else if (autoBurn) {
      enqueueBurn(item, item.output, { style: item.pipeline.burnStyle, resetTiming: false });
    } else if (!item.removed && ["done", "error", "cancelled"].includes(status)) {
      item.finishedAt = Date.now();
      renderItemTime(item);
    }
    if (skippedBurn) showToast("输出为 TXT，已跳过压制", "info");
    finishJob(data.job_id);
    updateFeatureTotal(feature);
    if (!updateFeatureProgress(feature) && status !== "done") {
      setProgress(feature, 0);
    }
  }
}

async function initCloseGuard() {
  const win = getCurrentWindow();
  let closing = false;
  await win.onCloseRequested(async (event) => {
    if (closing) return;
    if (!hasActiveWork()) return;
    event.preventDefault();
    const ok = await showConfirmDialog(
      "还有任务正在运行或排队，退出会中断它们，确定退出吗？",
      { title: "退出应用", confirmText: "仍然退出", danger: true }
    );
    if (ok) {
      closing = true;
      await invoke("close_main_window");
    }
  });
}

async function initEvents() {
  await listen("model-status", (event) => {
    state.modelStatus = event.payload.status;
    refreshModelStatus();
  });
  await listen("component-progress", (event) => {
    const p = event.payload || {};
    if (!state.componentBusy || p.kind !== state.componentBusy) return;
    const total = Number(p.total) || 0;
    const done = Number(p.downloaded) || 0;
    if (total > 0) state.componentProgress = Math.min(100, Math.round((done / total) * 100));
    updateComponentUI();
    updateDownloadHints();
  });
  await listen("model-download-progress", (event) => {
    const p = event.payload || {};
    const dl = state.modelDownload;
    if (!dl.busy) return;
    dl.started = true;
    const received = Number(p.overall_received) || 0;
    const total = Number(p.overall_total) || 0;
    if (total > 0) dl.progress = Math.min(100, Math.round((received / total) * 100));
    const file = p.file
      ? ` · ${p.file}（${Number(p.file_index) || 1}/${Number(p.file_count) || 1}）`
      : "";
    dl.statusText = `正在从 ModelScope 下载${file}\n${formatFileSize(received)} / ${formatFileSize(total)}（${dl.progress}%）`;
    updateModelDownloadUI();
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
    const feature = FEATURE_IDS.includes(state.page) ? state.page : null;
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
  $("copy-logs").addEventListener("click", () => {
    copyText(formatLogsForExport() || "（暂无日志）", "日志已复制");
  });
  $("export-diagnostics").addEventListener("click", async () => {
    try {
      const path = await invoke("export_diagnostics", { logText: formatLogsForExport() });
      if (path) {
        log("诊断信息已导出：" + path, "info");
        showToast("诊断包已导出", "success");
      }
    } catch (err) {
      log("导出诊断包失败：" + err, "error");
      showToast("导出诊断包失败：" + err, "error");
    }
  });
  $("idle-unload").value = String(state.idleUnloadMinutes || 0);
  $("idle-unload").addEventListener("change", (e) => {
    const minutes = Math.max(0, Math.round(Number(e.target.value) || 0));
    state.idleUnloadMinutes = [0, 10, 30, 60].includes(minutes) ? minutes : 0;
    saveUiPrefs();
    scheduleIdleUnload();
  });
  $("release-model-button").addEventListener("click", async () => {
    try {
      const released = await invoke("release_model");
      showToast(released ? "模型显存已释放" : "模型当前未加载", released ? "success" : "info");
    } catch (err) {
      log("释放模型显存失败：" + err, "error");
      showToast("释放模型显存失败：" + err, "error");
    }
  });
  selectMode("f2", state.ui.f2_mode || "bilingual");
  selectMode("f3", state.ui.f3_mode || "bilingual");
  selectMode("settings", "bilingual");
  selectOrder("original_first");
  applyRecognitionSettings(state.recognition);
  await initEvents();
  await initCloseGuard();
  try {
    const gpu = await invoke("get_gpu_info");
    if (gpu) {
      state.gpuAvailable = true;
      state.gpuInfo = gpu;
      setDot("gpu-dot", "ok");
      const totalGb = (gpu.total_mib / 1024).toFixed(gpu.total_mib >= 10240 ? 0 : 1).replace(/\.0$/, "");
      const freeGb = (gpu.free_mib / 1024).toFixed(1).replace(/\.0$/, "");
      const shortGpu = gpu.name.replace(/^NVIDIA GeForce\s+/i, "");
      $("nav-gpu").textContent = `显卡：${shortGpu} · ${totalGb} GB`;
      $("nav-gpu").title = `${gpu.name}：可用 ${freeGb} GB / 共 ${totalGb} GB`;
      const lowVram = gpu.free_mib < 4096 ? "（可用显存不足 4 GB，可能影响模型加载）" : "";
      $("settings-gpu").textContent = `${gpu.name}（显存 ${totalGb} GB，可用 ${freeGb} GB）${lowVram}`;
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
  if (ready) {
    showPage("f1");
    await restorePendingQueue();
  } else {
    showSettings("model");
  }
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
