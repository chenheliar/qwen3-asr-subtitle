//! GGUF 识别模型的应用内下载器（Qwen3-ASR-1.7B-GGUF，Q8_0）。
//!
//! 单一稳定源：ModelScope（国内直连，无需代理）。不做多源回退与断点续传：
//! 两个文件先下载到临时目录，任一文件下载失败或校验不通过即整体清理，
//! 下次点击从头重新下载；两个文件都通过固定字节数与 SHA-256 校验后，
//! 才移入可执行文件同级的正式模型目录（`<安装目录>/models/Qwen3-ASR-1.7B-GGUF`）。

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MODEL_REPO: &str = "ggml-org/Qwen3-ASR-1.7B-GGUF";
/// 固定提交，避免上游重新上传后同一 URL 的内容发生漂移。
const MODEL_REVISION: &str = "c805fd550277559eeecac313c16f1724c6152122";
const MODEL_DIR_NAME: &str = "Qwen3-ASR-1.7B-GGUF";
/// ModelScope 对部分模型文件拦截非浏览器 UA（参考 SnapText 的 403 记录）。
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
/// 每个文件的超时按最低持续速度估算（阻塞式 reqwest 没有空闲读超时）。
const MIN_DOWNLOAD_SPEED_BYTES_PER_SEC: u64 = 150 * 1024;
const MIN_REQUEST_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const PROGRESS_INTERVAL: Duration = Duration::from_millis(120);
const COPY_BUF_BYTES: usize = 256 * 1024;

/// 单个模型文件的固定元数据。
#[derive(Debug, Clone, Copy)]
pub struct ModelFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// 推荐的 Q8_0 识别模型（主模型 + mmproj），哈希来自 Hugging Face 与 ModelScope
/// 仓库 API 核对（两边一致）。
pub const MODEL_FILES: &[ModelFile] = &[
    ModelFile {
        name: "Qwen3-ASR-1.7B-Q8_0.gguf",
        size: 2_165_035_232,
        sha256: "cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d",
    },
    ModelFile {
        name: "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
        size: 355_709_376,
        sha256: "24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883",
    },
];

/// 进度事件（整体进度按两个文件的固定总字节数加权）。
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DownloadProgress {
    pub file: String,
    /// 从 1 开始。
    pub file_index: usize,
    pub file_count: usize,
    pub file_received: u64,
    pub file_total: u64,
    pub overall_received: u64,
    pub overall_total: u64,
}

fn model_base_url() -> String {
    format!("https://www.modelscope.cn/models/{MODEL_REPO}/resolve/{MODEL_REVISION}")
}

/// 模型正式目录：`<安装目录>/models/Qwen3-ASR-1.7B-GGUF`。
pub fn target_dir(install_dir: &Path) -> PathBuf {
    install_dir.join("models").join(MODEL_DIR_NAME)
}

/// 下载临时目录：任一文件失败时整体删除。
fn staging_dir(install_dir: &Path) -> PathBuf {
    install_dir
        .join("models")
        .join(format!("{MODEL_DIR_NAME}.tmp"))
}

fn build_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()
        .map_err(|e| format!("无法创建下载客户端：{e}"))
}

/// 单个文件的请求超时：至少 1 小时，或按约 150 KB/s 的持续速度估算。
fn request_timeout(file: &ModelFile) -> Duration {
    let seconds = (file.size / MIN_DOWNLOAD_SPEED_BYTES_PER_SEC)
        .max(MIN_REQUEST_TIMEOUT.as_secs());
    Duration::from_secs(seconds)
}

/// 清理上次下载中断（例如下载中直接关闭应用）留下的临时目录。
pub fn cleanup_staging(install_dir: &Path) {
    let _ = fs::remove_dir_all(staging_dir(install_dir));
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("读取文件失败：{e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("读取文件失败：{e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn file_matches(path: &Path, file: &ModelFile) -> Result<bool, String> {
    let meta = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("读取模型文件信息失败：{e}")),
    };
    if !meta.is_file() || meta.len() != file.size {
        return Ok(false);
    }
    Ok(sha256_file(path)? == file.sha256)
}

/// 下载单个文件到临时目录并校验；任何一步失败都返回错误（由调用方清理临时目录）。
fn download_one(
    client: &reqwest::blocking::Client,
    url: &str,
    file: &ModelFile,
    dest: &Path,
    on_progress: &mut dyn FnMut(u64),
) -> Result<(), String> {
    let request = client
        .get(url)
        .header("accept", "*/*")
        .timeout(request_timeout(file));
    let mut response = request.send().map_err(|e| {
        if e.is_timeout() {
            "连接或下载超时，请检查网络后重试。".to_string()
        } else if e.is_connect() {
            "无法连接 ModelScope，请检查网络后重试。".to_string()
        } else {
            format!("请求失败：{e}")
        }
    })?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("HTTP {}", status.as_u16()));
    }
    if let Some(length) = response.content_length() {
        if length != file.size {
            return Err(format!(
                "服务器返回的文件大小不符：{length}/{} 字节",
                file.size
            ));
        }
    }
    let mut output =
        fs::File::create(dest).map_err(|e| format!("创建临时文件失败：{e}"))?;
    let mut received: u64 = 0;
    let mut last_emit = Instant::now();
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    loop {
        let n = response
            .read(&mut buf)
            .map_err(|e| format!("读取下载数据失败（可能是连接中断或超时）：{e}"))?;
        if n == 0 {
            break;
        }
        output
            .write_all(&buf[..n])
            .map_err(|e| format!("写入临时文件失败：{e}"))?;
        received += n as u64;
        if received > file.size {
            return Err(format!(
                "下载数据超出预期大小（{} 字节）",
                file.size
            ));
        }
        if last_emit.elapsed() >= PROGRESS_INTERVAL {
            on_progress(received);
            last_emit = Instant::now();
        }
    }
    output
        .flush()
        .map_err(|e| format!("写入临时文件失败：{e}"))?;
    drop(output);
    if received != file.size {
        return Err(format!(
            "下载不完整：{received}/{} 字节（连接中断）",
            file.size
        ));
    }
    let actual = sha256_file(dest)?;
    if actual != file.sha256 {
        return Err(format!(
            "SHA-256 校验失败（期望 {}，实际 {actual}）",
            file.sha256
        ));
    }
    on_progress(received);
    Ok(())
}

/// 下载/校验一组文件并移入正式目录；用于生产与单测（单测传小文件与本地 mock 源）。
///
/// `force` 为 true 时即使目标目录里的文件都已合法也重新下载（用于界面上的
/// “重新下载模型”）；为 false 时，两个文件都已存在且校验通过就直接返回。
fn download_model_files(
    install_dir: &Path,
    files: &[ModelFile],
    base_url: &str,
    client: &reqwest::blocking::Client,
    force: bool,
    on_progress: &mut dyn FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    let dir = target_dir(install_dir);
    let staging = staging_dir(install_dir);
    // 上次异常退出/被关闭可能留下临时目录；不做续传，直接清掉。
    let _ = fs::remove_dir_all(&staging);

    if !force {
        let mut all_ready = true;
        for file in files {
            if !file_matches(&dir.join(file.name), file)? {
                all_ready = false;
                break;
            }
        }
        if all_ready {
            return Ok(dir);
        }
    }

    fs::create_dir_all(&staging).map_err(|e| {
        format!(
            "创建临时下载目录失败（{}）：{e}",
            staging.display()
        )
    })?;

    let total: u64 = files.iter().map(|file| file.size).sum();
    let count = files.len();
    let base = base_url.trim_end_matches('/');
    let mut download = || -> Result<(), String> {
        let mut finished: u64 = 0;
        for (index, file) in files.iter().enumerate() {
            let part = staging.join(file.name);
            let mut report = |received: u64| {
                on_progress(DownloadProgress {
                    file: file.name.to_string(),
                    file_index: index + 1,
                    file_count: count,
                    file_received: received,
                    file_total: file.size,
                    overall_received: finished + received,
                    overall_total: total,
                });
            };
            let url = format!("{base}/{}", file.name);
            download_one(client, &url, file, &part, &mut report)
                .map_err(|e| format!("下载 {} 失败：{e}", file.name))?;
            finished += file.size;
        }
        Ok(())
    };
    if let Err(message) = download() {
        let _ = fs::remove_dir_all(&staging);
        return Err(message);
    }

    // 两个文件都已校验通过，移入正式目录；替换前清除旧的无效文件。
    if let Err(e) = fs::create_dir_all(&dir) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("创建模型目录失败（{}）：{e}", dir.display()));
    }
    for file in files {
        let src = staging.join(file.name);
        let dest = dir.join(file.name);
        // Windows 上 fs::rename 会原子替换已存在的目标文件，无需先删旧文件。
        if let Err(e) = fs::rename(&src, &dest) {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("保存模型文件 {} 失败：{e}", file.name));
        }
    }
    let _ = fs::remove_dir_all(&staging);
    Ok(dir)
}

/// 下载（或校验已存在的）Q8_0 识别模型到 [`target_dir`]。
///
/// 两个目标文件都已存在且通过校验时直接返回；否则两个文件全部重新下载。
/// `force` 为 true 时跳过“已存在且合法”的快速路径，强制重新下载并替换。
pub fn download_model(
    install_dir: &Path,
    force: bool,
    on_progress: &mut dyn FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    let client = build_client()?;
    download_model_files(
        install_dir,
        MODEL_FILES,
        &model_base_url(),
        &client,
        force,
        on_progress,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "qwen3-model-download-test-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_client() -> reqwest::blocking::Client {
        reqwest::blocking::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(5))
            .no_proxy()
            .build()
            .unwrap()
    }

    fn tiny_file(name: &'static str, data: &[u8]) -> ModelFile {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let digest: &'static str = Box::leak(hex(&hasher.finalize()).into_boxed_str());
        ModelFile {
            name,
            size: data.len() as u64,
            sha256: digest,
        }
    }

    struct MockResponse {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        declared_len: Option<usize>,
    }

    impl MockResponse {
        fn new(status: u16, body: &[u8]) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: body.to_vec(),
                declared_len: None,
            }
        }

        fn ok(body: &[u8]) -> Self {
            Self::new(200, body)
        }

        fn with_declared_len(mut self, len: usize) -> Self {
            self.declared_len = Some(len);
            self
        }
    }

    /// 最小 HTTP 模拟服务器：按顺序为每个请求返回一个预设响应，并记录请求原文。
    fn mock_server(
        responses: Vec<MockResponse>,
    ) -> (String, Arc<Mutex<Vec<String>>>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        let handle = thread::spawn(move || {
            for response in responses {
                let (mut stream, _) = listener.accept().expect("accept mock client");
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut raw = Vec::new();
                let mut chunk = [0u8; 1024];
                loop {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&raw).to_string());
                let reason = match response.status {
                    200 => "OK",
                    403 => "Forbidden",
                    404 => "Not Found",
                    _ => "Status",
                };
                let mut head = format!(
                    "HTTP/1.1 {} {}\r\nConnection: close\r\n",
                    response.status, reason
                );
                for (name, value) in &response.headers {
                    head.push_str(&format!("{name}: {value}\r\n"));
                }
                let len = response.declared_len.unwrap_or(response.body.len());
                head.push_str(&format!("Content-Length: {len}\r\n\r\n"));
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&response.body);
                let _ = stream.flush();
            }
        });
        (format!("http://{addr}"), requests, handle)
    }

    #[test]
    fn model_scope_base_url_is_pinned() {
        let url = model_base_url();
        assert_eq!(
            url,
            format!("https://www.modelscope.cn/models/{MODEL_REPO}/resolve/{MODEL_REVISION}")
        );
        assert!(url.contains("modelscope.cn"));
        assert!(!url.contains("hf-mirror"));
        assert!(!url.contains("huggingface"));
    }

    #[test]
    fn pinned_files_match_expected_metadata() {
        assert_eq!(MODEL_FILES.len(), 2);
        assert_eq!(MODEL_FILES[0].name, "Qwen3-ASR-1.7B-Q8_0.gguf");
        assert_eq!(MODEL_FILES[0].size, 2_165_035_232);
        assert_eq!(
            MODEL_FILES[0].sha256,
            "cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d"
        );
        assert_eq!(MODEL_FILES[1].name, "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf");
        assert_eq!(MODEL_FILES[1].size, 355_709_376);
        assert_eq!(
            MODEL_FILES[1].sha256,
            "24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883"
        );
        assert_eq!(
            MODEL_FILES.iter().map(|file| file.size).sum::<u64>(),
            2_520_744_608
        );
        for file in MODEL_FILES {
            assert_eq!(file.sha256.len(), 64);
            assert!(file.sha256.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn existing_file_checks_size_and_sha256() {
        let dir = temp_dir("existing");
        let data = b"abcdef";
        let file = tiny_file("m.bin", data);
        let path = dir.join("m.bin");
        assert!(!file_matches(&path, &file).unwrap());
        fs::write(&path, data).unwrap();
        assert!(file_matches(&path, &file).unwrap());
        fs::write(&path, b"abcdeg").unwrap();
        assert!(!file_matches(&path, &file).unwrap());
        fs::write(&path, b"abc").unwrap();
        assert!(!file_matches(&path, &file).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn downloads_both_files_into_final_dir_and_cleans_staging() {
        let data_dir = temp_dir("success");
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        let (base, requests, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::ok(b"ghijkl"),
        ]);
        let client = test_client();
        let mut progress = Vec::new();
        let dir = download_model_files(&data_dir, &files, &base, &client, false, &mut |p| {
            progress.push(p)
        })
        .unwrap();
        assert_eq!(dir, target_dir(&data_dir));
        assert_eq!(fs::read(dir.join("model.bin")).unwrap(), b"abcdef");
        assert_eq!(fs::read(dir.join("mmproj.bin")).unwrap(), b"ghijkl");
        assert!(!staging_dir(&data_dir).exists());
        handle.join().unwrap();
        let log = requests.lock().unwrap().join("\n");
        assert!(log.contains("/model.bin"), "{log}");
        assert!(log.contains("/mmproj.bin"), "{log}");
        assert!(log.to_ascii_lowercase().contains("user-agent: mozilla/5.0"));
        let last = progress.last().unwrap();
        assert_eq!(last.overall_received, 12);
        assert_eq!(last.overall_total, 12);
        assert_eq!(last.file_index, 2);
        assert_eq!(last.file_count, 2);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn failure_on_second_file_discards_everything_and_cleans_staging() {
        let data_dir = temp_dir("fail-second");
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        let (base, _, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::new(403, b""),
        ]);
        let client = test_client();
        let err = download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("mmproj.bin"), "{err}");
        assert!(err.contains("HTTP 403"), "{err}");
        assert!(!staging_dir(&data_dir).exists());
        assert!(!target_dir(&data_dir).join("model.bin").exists());
        assert!(!target_dir(&data_dir).join("mmproj.bin").exists());
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn hash_mismatch_on_second_file_discards_everything() {
        let data_dir = temp_dir("badhash");
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        let (base, _, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::ok(b"ghijkX"),
        ]);
        let client = test_client();
        let err = download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("SHA-256"), "{err}");
        assert!(!staging_dir(&data_dir).exists());
        assert!(!target_dir(&data_dir).exists());
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn size_mismatch_and_truncation_fail_cleanly() {
        let files = [tiny_file("model.bin", b"abcdef")];
        // 响应头声明的大小与固定清单不符 → 提前拒绝。
        let data_dir = temp_dir("declared-len");
        let (base, _, handle) =
            mock_server(vec![MockResponse::ok(b"abcdef").with_declared_len(7)]);
        let client = test_client();
        let err = download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("大小不符"), "{err}");
        assert!(!staging_dir(&data_dir).exists());
        assert!(!target_dir(&data_dir).exists());
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&data_dir);

        // 声明大小正确但响应体提前断开 → 判为不完整并清理。
        let data_dir = temp_dir("truncated");
        let (base, _, handle) =
            mock_server(vec![MockResponse::ok(b"abc").with_declared_len(6)]);
        let err = download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("model.bin"), "{err}");
        assert!(!staging_dir(&data_dir).exists());
        assert!(!target_dir(&data_dir).exists());
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn existing_valid_files_skip_download_without_requests() {
        let data_dir = temp_dir("skip");
        let dir = target_dir(&data_dir);
        fs::create_dir_all(&dir).unwrap();
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        fs::write(dir.join("model.bin"), b"abcdef").unwrap();
        fs::write(dir.join("mmproj.bin"), b"ghijkl").unwrap();
        let (base, requests, handle) = mock_server(vec![]);
        let client = test_client();
        let result = download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {});
        assert_eq!(result.unwrap(), dir);
        handle.join().unwrap();
        assert!(requests.lock().unwrap().is_empty());
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn partial_existing_files_trigger_full_redownload() {
        let data_dir = temp_dir("partial");
        let dir = target_dir(&data_dir);
        fs::create_dir_all(&dir).unwrap();
        // 只有主模型合法、mmproj 缺失 → 两个文件都重新下载。
        fs::write(dir.join("model.bin"), b"abcdef").unwrap();
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        let (base, requests, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::ok(b"ghijkl"),
        ]);
        let client = test_client();
        download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {}).unwrap();
        handle.join().unwrap();
        let log = requests.lock().unwrap().join("\n");
        assert!(log.contains("/model.bin"), "{log}");
        assert!(log.contains("/mmproj.bin"), "{log}");
        assert_eq!(fs::read(dir.join("mmproj.bin")).unwrap(), b"ghijkl");
        assert!(!staging_dir(&data_dir).exists());
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn stale_staging_from_previous_run_is_replaced() {
        let data_dir = temp_dir("stale");
        let staging = staging_dir(&data_dir);
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("model.bin"), b"old-junk").unwrap();
        fs::write(staging.join("junk.tmp"), b"junk").unwrap();
        let files = [tiny_file("model.bin", b"abcdef")];
        let (base, _, handle) = mock_server(vec![MockResponse::ok(b"abcdef")]);
        let client = test_client();
        download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {}).unwrap();
        assert_eq!(
            fs::read(target_dir(&data_dir).join("model.bin")).unwrap(),
            b"abcdef"
        );
        assert!(!staging.exists());
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn cleanup_staging_removes_leftover_directory() {
        let data_dir = temp_dir("cleanup");
        let staging = staging_dir(&data_dir);
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("model.bin"), b"partial").unwrap();
        cleanup_staging(&data_dir);
        assert!(!staging.exists());
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn downloaded_dir_is_accepted_by_config_validator() {
        let data_dir = temp_dir("config-contract");
        let files = [
            tiny_file("Qwen3-ASR-1.7B-Q8_0.gguf", b"tiny-model"),
            tiny_file("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", b"tiny-mmproj"),
        ];
        let (base, _, handle) = mock_server(vec![
            MockResponse::ok(b"tiny-model"),
            MockResponse::ok(b"tiny-mmproj"),
        ]);
        let client = test_client();
        let dir =
            download_model_files(&data_dir, &files, &base, &client, false, &mut |_| {}).unwrap();
        handle.join().unwrap();
        let source = crate::config::validate_model_dir(&dir).unwrap();
        assert_eq!(
            source.model.file_name().unwrap().to_string_lossy(),
            "Qwen3-ASR-1.7B-Q8_0.gguf"
        );
        assert_eq!(
            source.mmproj.file_name().unwrap().to_string_lossy(),
            "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
        );
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn request_timeout_allows_slow_but_steady_downloads() {
        assert!(request_timeout(&MODEL_FILES[0]) >= Duration::from_secs(3 * 60 * 60));
        assert!(request_timeout(&MODEL_FILES[1]) >= MIN_REQUEST_TIMEOUT);
    }

    #[test]
    fn force_redownload_requests_both_files_even_when_existing_are_valid() {
        let data_dir = temp_dir("force");
        let dir = target_dir(&data_dir);
        fs::create_dir_all(&dir).unwrap();
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        fs::write(dir.join("model.bin"), b"abcdef").unwrap();
        fs::write(dir.join("mmproj.bin"), b"ghijkl").unwrap();
        let (base, requests, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::ok(b"ghijkl"),
        ]);
        let client = test_client();
        download_model_files(&data_dir, &files, &base, &client, true, &mut |_| {}).unwrap();
        handle.join().unwrap();
        let log = requests.lock().unwrap().join("\n");
        assert!(log.contains("/model.bin"), "{log}");
        assert!(log.contains("/mmproj.bin"), "{log}");
        assert_eq!(fs::read(dir.join("model.bin")).unwrap(), b"abcdef");
        assert_eq!(fs::read(dir.join("mmproj.bin")).unwrap(), b"ghijkl");
        assert!(!staging_dir(&data_dir).exists());
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn failed_force_redownload_keeps_old_files_and_cleans_staging() {
        let data_dir = temp_dir("force-fail");
        let dir = target_dir(&data_dir);
        fs::create_dir_all(&dir).unwrap();
        let files = [
            tiny_file("model.bin", b"abcdef"),
            tiny_file("mmproj.bin", b"ghijkl"),
        ];
        fs::write(dir.join("model.bin"), b"abcdef").unwrap();
        fs::write(dir.join("mmproj.bin"), b"ghijkl").unwrap();
        let (base, _, handle) = mock_server(vec![
            MockResponse::ok(b"abcdef"),
            MockResponse::new(403, b""),
        ]);
        let client = test_client();
        let err = download_model_files(&data_dir, &files, &base, &client, true, &mut |_| {})
            .unwrap_err();
        assert!(err.contains("mmproj.bin"), "{err}");
        handle.join().unwrap();
        assert_eq!(fs::read(dir.join("model.bin")).unwrap(), b"abcdef");
        assert_eq!(fs::read(dir.join("mmproj.bin")).unwrap(), b"ghijkl");
        assert!(!staging_dir(&data_dir).exists());
        let _ = fs::remove_dir_all(&data_dir);
    }
}
