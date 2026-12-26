// Tauri frontend. Uses the global Tauri API (withGlobalTauri: true),
// so no bundler / npm build step is needed.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const { getCurrentWebview } = window.__TAURI__.webview;

const MEDIA_EXTENSIONS = new Set([
  "mp4", "mkv", "mov", "avi", "webm", "flv", "ts", "m2ts", "m4v", "wmv",
  "mpg", "mpeg", "mp3", "wav", "m4a", "flac", "ogg", "aac", "opus",
]);

const $ = (id) => document.getElementById(id);
const state = {
  language: localStorage.getItem("language") || "auto",
  running: false,
  queue: new Map(), // path -> {li, badge}
  lastOutputDir: null,
  modelReady: false,
};

function log(message) {
  const el = $("log");
  el.textContent += message + "\n";
  el.scrollTop = el.scrollHeight;
}

function setStatus(message) {
  $("status").textContent = message;
}

function setProgress(percent) {
  $("progress-fill").style.width = `${Math.max(0, Math.min(100, percent))}%`;
}

function fileName(path) {
  return path.split(/[\\/]/).pop();
}

function dirName(path) {
  const idx = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  return idx > 0 ? path.slice(0, idx) : path;
}

// ---------------------------------------------------------------- setup ----
async function refreshSetup() {
  const info = await invoke("get_setup_state");
  state.modelReady = info.model_ready;
  if (info.model_ready) {
    $("model-status").textContent = "模型文件已配置好。";
    $("model-path").textContent = info.asr_model_path || "";
  } else if (info.asr_model_path) {
    $("model-status").textContent = "之前配置的模型文件夹找不到了，请重新选择。";
    $("model-path").textContent = info.asr_model_path;
  }
  if (!info.ffmpeg_ready) {
    $("model-status").textContent = "安装包里缺少 ffmpeg，请重新安装应用。";
  }
  $("setup-panel").classList.toggle("hidden", info.model_ready);
  $("main-panel").classList.toggle("hidden", !info.model_ready);
  return info.model_ready;
}

$("pick-model-button").addEventListener("click", async () => {
  try {
    const result = await invoke("pick_model_folder");
    if (!result) return; // user cancelled
    if (result.ok) {
      log(`模型已配置：${result.asr_model_path}`);
      await refreshSetup();
    } else {
      $("model-status").textContent = result.message;
    }
  } catch (err) {
    $("model-status").textContent = `选择失败：${err}`;
  }
});

$("reconfigure-button").addEventListener("click", () => {
  $("setup-panel").classList.remove("hidden");
  $("main-panel").classList.add("hidden");
});

// ------------------------------------------------------------- language ----
function selectLanguage(language) {
  state.language = language;
  localStorage.setItem("language", language);
  document.querySelectorAll("#language-row button").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.language === language);
  });
  const more = $("language-more");
  more.value = [...more.options].some((o) => o.value === language) ? language : "";
}

document.querySelectorAll("#language-row button").forEach((btn) => {
  btn.addEventListener("click", () => selectLanguage(btn.dataset.language));
});
$("language-more").addEventListener("change", (e) => {
  if (e.target.value) selectLanguage(e.target.value);
});


// ---------------------------------------------------------- translation ----
const PROVIDER_DEFAULT_MODELS = {
  openai: "gpt-4o-mini",
  gemini: "gemini-2.5-flash",
  deepseek: "deepseek-chat",
  custom: "",
};
let defaultPrompt = "";

function collectTranslationSettings() {
  const target = $("target-language");
  const option = target.options[target.selectedIndex];
  return {
    enabled: $("translation-enabled").checked,
    provider: $("provider").value,
    model: $("translation-model").value.trim(),
    base_url: $("base-url").value.trim(),
    target_language: target.value,
    target_code: option ? option.dataset.code : "",
    output_mode: $("output-mode").value,
    prompt: $("translation-prompt").value,
  };
}

function applyTranslationSettings(settings, hasApiKey) {
  $("translation-enabled").checked = !!settings.enabled;
  $("translation-body").classList.toggle("hidden", !settings.enabled);
  $("provider").value = settings.provider || "openai";
  $("translation-model").value =
    settings.model || PROVIDER_DEFAULT_MODELS[$("provider").value] || "";
  $("base-url").value = settings.base_url || "";
  $("base-url-row").classList.toggle("hidden", $("provider").value !== "custom");
  $("target-language").value = settings.target_language || "中文";
  $("output-mode").value = settings.output_mode || "bilingual";
  $("translation-prompt").value = settings.prompt || defaultPrompt;
  $("api-key-status").textContent = hasApiKey
    ? "API Key 已保存到系统凭据管理器，留空表示不修改。"
    : "API Key 会保存到系统凭据管理器，不会写进配置文件。";
}

async function loadTranslationSettings() {
  try {
    const view = await invoke("get_translation_settings");
    defaultPrompt = view.default_prompt || "";
    applyTranslationSettings(view.settings, view.has_api_key);
  } catch (err) {
    log(`读取翻译设置失败：${err}`);
  }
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

$("translation-enabled").addEventListener("change", async (e) => {
  $("translation-body").classList.toggle("hidden", !e.target.checked);
  try {
    await saveTranslationSettings();
  } catch (err) {
    $("translation-status").textContent = `保存失败：${err}`;
  }
});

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
  $("translation-prompt").value = defaultPrompt;
});

// ---------------------------------------------------------------- queue ----
function addToQueue(paths) {
  const media = paths.filter((p) =>
    MEDIA_EXTENSIONS.has((p.split(".").pop() || "").toLowerCase())
  );
  const skipped = paths.length - media.length;
  if (skipped > 0) log(`跳过 ${skipped} 个不支持的文件。`);
  const fresh = [];
  for (const path of media) {
    if (state.queue.has(path)) continue;
    const li = document.createElement("li");
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = "[等待中]";
    li.append(badge, document.createTextNode(fileName(path)));
    $("queue").appendChild(li);
    state.queue.set(path, { li, badge });
    fresh.push(path);
  }
  if (fresh.length > 0) startTranscription(fresh);
}

async function startTranscription(files) {
  if (state.running) {
    // The Rust side runs one batch at a time; queue by re-invoking later.
    state.pending = (state.pending || []).concat(files);
    return;
  }
  state.running = true;
  $("cancel-button").disabled = false;
  try {
    await saveTranslationSettings();
  } catch (err) {
    log(`保存翻译设置失败：${err}`);
  }
  $("open-folder-button").classList.remove("done-highlight");
  setProgress(0);
  try {
    await invoke("start_transcription", {
      files,
      language: state.language,
      format: $("format-select").value,
      overwrite: $("overwrite-check").checked,
    });
  } catch (err) {
    setStatus(`启动失败：${err}`);
    log(`启动失败：${err}`);
    state.running = false;
    $("cancel-button").disabled = true;
  }
}

$("choose-button").addEventListener("click", async () => {
  const files = await invoke("pick_media_files");
  if (files && files.length) addToQueue(files);
});
$("drop-zone").addEventListener("click", () => $("choose-button").click());

$("cancel-button").addEventListener("click", async () => {
  await invoke("cancel_transcription");
  setStatus("正在取消…");
  $("cancel-button").disabled = true;
});

$("open-folder-button").addEventListener("click", async () => {
  if (state.lastOutputDir) {
    await invoke("open_folder", { path: state.lastOutputDir });
  } else {
    setStatus("还没有生成字幕，先拖一个视频进来吧。");
  }
});

$("clear-button").addEventListener("click", () => {
  for (const [path, item] of state.queue) {
    if (!item.li.classList.contains("running")) {
      item.li.remove();
      state.queue.delete(path);
    }
  }
});

// --------------------------------------------------------------- events ----
async function initEvents() {
          await listen("transcription-event", (event) => {
    const data = event.payload;
    if (data.type === "log") {
      log(data.message);
    } else if (data.type === "device") {
      $("gpu-info").textContent = `显卡：${data.message}`;
    } else if (data.type === "progress") {
      setProgress(data.percent);
      setStatus(data.message);
      const item = state.queue.get(data.file);
      if (item) {
        item.li.classList.add("running");
        item.badge.textContent = "[生成中]";
      }
    } else if (data.type === "file_done") {
      const item = state.queue.get(data.file);
      if (item) {
        item.li.classList.remove("running");
        item.li.classList.add("done");
        item.badge.textContent = "[已完成]";
      }
      state.lastOutputDir = dirName(data.output);
      setProgress(100);
      const kind = data.translated
        ? (data.output_mode === "bilingual" ? "双语字幕" : `${data.target_language}字幕`)
        : "字幕";
      setStatus(`✅ ${kind}生成好了：${fileName(data.output)}（共 ${data.cues} 条，就在视频旁边）`);
      $("open-folder-button").classList.add("done-highlight");
      log(`字幕已生成：${data.output}`);
    } else if (data.type === "file_error") {
      const item = state.queue.get(data.file);
      if (item) {
        item.li.classList.remove("running");
        item.li.classList.add("error");
        item.badge.textContent = "[失败]";
      }
      setStatus(`生成失败：${data.message}`);
      log(`失败 ${data.file}：${data.message}`);
    } else if (data.type === "done") {
      state.running = false;
      $("cancel-button").disabled = true;
      if (state.pending && state.pending.length) {
        const next = state.pending;
        state.pending = [];
        startTranscription(next);
      }
    } else if (data.type === "cancelled") {
      state.running = false;
      $("cancel-button").disabled = true;
      setStatus("已取消。");
      for (const item of state.queue.values()) {
        if (item.li.classList.contains("running")) {
          item.li.classList.remove("running");
          item.badge.textContent = "[已取消]";
        }
      }
    }
  });

  // Native drag & drop with real file paths.
  await getCurrentWebview().onDragDropEvent((event) => {
    const zone = $("drop-zone");
    if (event.payload.type === "over") {
      zone.classList.add("drag-over");
    } else if (event.payload.type === "drop") {
      zone.classList.remove("drag-over");
      if (state.modelReady) {
        addToQueue(event.payload.paths || []);
      }
    } else {
      zone.classList.remove("drag-over");
    }
  });
}

// ----------------------------------------------------------------- init ----
(async () => {
  selectLanguage(state.language);
  await initEvents();
  try {
    const gpu = await invoke("get_gpu_info");
    if (gpu) $("gpu-info").textContent = `显卡：${gpu}`;
  } catch (_) { /* nvidia-smi not available */ }
  await refreshSetup();
  await loadTranslationSettings();
})();
