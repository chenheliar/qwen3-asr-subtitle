# 视频字幕生成器（Qwen3-ASR）

把视频拖进窗口，自动在视频同目录生成同名 `.srt` 字幕。桌面应用（Tauri），
全程在本地显卡上运行，不上传任何文件。

界面是左右分栏工作台，左边四个功能、底部设置：

1. **视频生成字幕** — 拖视频出原文字幕。
2. **视频生成翻译字幕** — 拖视频，识别后自动翻译，出双语或仅译文字幕。
3. **字幕翻译** — 拖已有 `.srt` / `.vtt` / `.ass` 字幕文件只翻译，译文生成在
   原文件旁边（如 `movie.en.srt` → `movie.en.zh.srt`）。
4. **字幕压进视频** — 把 `.srt` / `.vtt` / `.ass` 直接压进画面生成 `视频名.subtitled.mp4`；
   自动匹配视频旁的同名或带语言后缀的字幕（如 `视频名.zh.srt`、`视频名.en.zh.srt`，
   优先当前翻译目标语言并忽略 `.original` 备份），有多个候选时在队列里选择后开始；
   内置 9 套样式预设，可自定义字号和字体颜色，导出时优先使用 NVIDIA CUDA 解码与 NVENC 编码。

每个功能有自己的队列，可在设置里调整最大并发任务数；设置里分「识别模型」和
「翻译」两页，配一次即可。模型在应用启动后自动加载并常驻显卡，直到退出，
多个文件连续生成不用反复加载。

v0.5.0 新增：

- **字幕质量**：静音切分灵敏度三档（安静/标准/嘈杂）；术语表
  （设置「翻译」页，一行一条 `原文=译文`，注入翻译提示词并统一识别写法）；
  双语顺序可切换原文在上/译文在上；时间分配按标点停顿加权。
- **体验**：生成完可「预览编辑」逐条改时间和文本并写回原文件；
  可拖整个文件夹批量处理；字幕可统一输出到指定文件夹；失败可单独重试、
  队列项可移除；进度显示预计剩余时间。
- **新功能**：「烧录到视频」把字幕压进画面生成 `视频名.subtitled.mp4`；
  输出格式新增 ASS；多音轨视频可选择要识别的音轨。

## 用户使用（小白版）

1. 从 GitHub Actions 的构建产物（或 Releases）下载 Windows 安装包，双击安装。
   安装包里已经带好全部运行组件，包括 **ffmpeg**，不需要装 Python 或其他东西。
2. 第一次打开会直接进设置页，点「选择…」，选中模型所在的文件夹（也可以选它的
   上一级文件夹），程序会自动识别是哪一种。配置只做这一次。
   - **全量模型**（精度最高）：`Qwen3-ASR-1.7B` 文件夹，里面有
     `config.json` 和 safetensors 权重分片，约 4.5 GB。
     在 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-ASR-1.7B) 或
     [Hugging Face](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 下载整个仓库。
   - **GGUF 量化模型**（体积小）：文件夹里有主模型 `.gguf` 和
     `mmproj` 开头的 `.gguf` 两个文件。例如
     [ggml-org/Qwen3-ASR-1.7B-GGUF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF)
     的 Q8_0 版：`Qwen3-ASR-1.7B-Q8_0.gguf`（2.02 GB）+
     `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf`（339 MB），精度接近全量；
     同仓库的 BF16 版也可以。
3. 配置好后自动跳到「视频生成字幕」。选好视频语言（中文 / 英文 / 日语 /
   自动检测…），把视频拖进窗口，等进度走完，字幕就在视频旁边，
   播放器可自动加载。

### 翻译字幕

在设置「翻译」页填好服务商、模型和 API Key 后，功能 ②③ 即可使用；
目标语言和双语/仅译文在功能页顶部临时选，设置里存的是默认值：

- **目标语言**：中文、英语、日语、韩语、粤语、法语、德语、西班牙语等。
- **输出方式**：双语字幕（原文 + 译文）或仅译文字幕。生成的主字幕文件
  仍与视频同名（播放器自动加载），原文字幕另存为 `视频名.original.srt`。
- **翻译服务**：OpenAI、Gemini、DeepSeek，或任意 OpenAI 兼容接口
  （填 Base URL）。模型名称可改，API Key 保存到系统凭据管理器
  （Windows 凭据管理器），不写进配置文件。
- **翻译并发数**：设置「翻译」页可调 1–8 路同时翻译，默认 4 路；
  每批最多 80 条并校验条数，调大更快，过高可能触发服务商限流。
- **多模型**：设置「翻译」页获取模型后可勾选多个；功能 ②③ 顶部可选择本次翻译使用的模型。
- **提示词可修改**：默认提示词要求逐条对应、只输出 JSON；
  `{target_language}` 会替换成目标语言。改坏了可以一键恢复默认。
- 点「测试连接」可以先验证服务、模型和 Key 是否可用。
- 翻译按批进行并校验条数对齐；某批条数不对会自动拆小重试。
  翻译整体失败时仍会生成原文字幕，不会白跑一趟识别。

建议：NVIDIA 显卡、显存 ≥ 6 GB（RTX 4070 12 GB 很宽裕）。GGUF 量化模型
只使用 CUDA 版 llama.cpp 推理，不会回退到 CPU 或 Vulkan；驱动需支持 CUDA 13。

## 架构（纯 Rust，无 Python）

| 部分 | 实现 |
| --- | --- |
| 图形界面 | Tauri 2 + 原生 HTML/CSS/JS（`src/`） |
| 后端逻辑 | Rust（`src-tauri/src/`）：模型配置校验、文件选择、任务调度、取消 |
| 抽音轨 / 静音检测 | 安装包内置的 **ffmpeg**（Tauri `externalBin` sidecar），一次调用同时提取 16 kHz 音频并检测静音区间 |
| 分段 | Rust 按静音切分语音段（最长 20 秒，合并短停顿，长段在最安静处切开） |
| 语音识别（全量） | [`qwen3-asr`](https://docs.rs/crate/qwen3-asr) 纯 Rust 引擎（candle），Windows 版启用 CUDA 显卡加速 |
| 语音识别（GGUF） | 安装包内置 llama.cpp CUDA 13.5 版（`src-tauri/src/llama.rs` 调用其本地服务，4 个并行槽位、按段长限制 `max_tokens`），跑 ggml-org 布局的 GGUF 主模型 + mmproj 对 |
| 字幕生成 | Rust 断句 + SRT/VTT/TXT 渲染（`src-tauri/src/subtitle.rs`） |
| 翻译 | Rust 调用 OpenAI / Gemini / DeepSeek / OpenAI 兼容接口（`src-tauri/src/translate.rs`），提示词可改，输出译文或双语字幕 |
| 模型文件 | 不打包，用户首次打开时配置本地文件夹，路径会被记住 |

字幕时间轴来自语音段的起止时间（静音切分），单段最长 20 秒，长文本会按
句子再拆分并按字数分配时间。

## 构建安装包（GitHub Actions）

推送到 `main` 或打 `v*` 标签、或在 Actions 页面手动运行
**Build Windows installer**，流水线会：

1. 安装 Rust 和 CUDA Toolkit 12.8；
2. 下载 LGPL 静态版 ffmpeg、llama.cpp CUDA 13.5 版（含 CUDA 运行库）和 sherpa-onnx，打包进安装包；
3. 生成应用图标，跑 Rust 单元测试；
4. `cargo tauri build --features cuda --bundles nsis` 生成 NSIS 安装包；
5. 上传为构建产物 `qwen3-asr-subtitle-windows-installer`；
   打标签时同时发布到 Releases。

## 本地开发

前置：Rust stable、（Windows 显卡版）CUDA Toolkit 12.8。

```bash
# 1. 准备打包用的 ffmpeg、CUDA 版 llama.cpp 与 sherpa-onnx
./scripts/fetch-ffmpeg.sh          # Windows: powershell -File scripts/fetch-ffmpeg.ps1
# Windows 还需：powershell -File scripts/fetch-llama.ps1 和 scripts/fetch-sherpa.ps1
# 2. 生成图标
python3 scripts/generate-icon.py
cargo install tauri-cli --version "^2" --locked
cargo tauri icon src-tauri/icons/icon.png
# 3. 开发运行（CPU）/ 显卡版
cargo tauri dev
cargo tauri dev --features cuda    # NVIDIA
cargo tauri dev --features metal   # macOS Apple Silicon
# 4. 打包
cargo tauri build --features cuda --bundles nsis
```

## 项目结构

```
src/                     前端界面（拖拽、语言选择、进度、模型配置）
src-tauri/src/lib.rs     Tauri 命令与任务调度
src-tauri/src/config.rs  模型文件夹校验与配置持久化
src-tauri/src/pipeline.rs ffmpeg 单次抽音轨+静音检测、分段、并行识别
src-tauri/src/subtitle.rs 字幕断句与 SRT/VTT/TXT 渲染（含单元测试）
src-tauri/src/translate.rs 第三方模型翻译：分批、条数校验、双语合并（含单元测试）
scripts/                 构建期脚本（下载 ffmpeg、生成图标）
.github/workflows/       Windows 安装包自动构建
```

## 说明

- 模型权重为 Qwen 官方开源（Apache-2.0），本地推理无云端内容审核，听到什么转什么。
- ffmpeg 使用 LGPL 静态构建（BtbN FFmpeg-Builds），随安装包分发。
