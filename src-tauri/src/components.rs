//! Optional downloadable components: CUDA runtime + llama.cpp CUDA
//! backend, and the speaker-diarization CLI/models. The base installer
//! ships CPU-only; these archives are hosted as GitHub Release assets and
//! installed into the app data directory on demand.

use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const CUDA_KIND: &str = "cuda";
pub const DIARIZATION_KIND: &str = "diarization";

const CUDA_REQUIRED: &[&str] = &[
    "ggml-cuda.dll",
    "cublasLt64_13.dll",
    "cublas64_13.dll",
    "cudart64_13.dll",
];
const DIARIZATION_REQUIRED: &[&str] = &[
    "sherpa-onnx-offline-speaker-diarization.exe",
    "pyannote-segmentation-3-0.onnx",
    "3dspeaker_eres2net.onnx",
    "onnxruntime.dll",
];

const RELEASE_REPO: &str = "chenheliar/qwen3-asr-subtitle";
const RELEASE_TAG: &str = concat!("v", env!("CARGO_PKG_VERSION"));

pub fn asset_name(kind: &str) -> Result<&'static str, String> {
    match kind {
        CUDA_KIND => Ok("qwen3-asr-cuda-win-x64.zip"),
        DIARIZATION_KIND => Ok("qwen3-asr-diarization-win-x64.zip"),
        _ => Err(format!("未知组件类型：{kind}")),
    }
}

fn required_files(kind: &str) -> Result<&'static [&'static str], String> {
    match kind {
        CUDA_KIND => Ok(CUDA_REQUIRED),
        DIARIZATION_KIND => Ok(DIARIZATION_REQUIRED),
        _ => Err(format!("未知组件类型：{kind}")),
    }
}

pub fn component_dir(data_dir: &Path, kind: &str) -> Result<PathBuf, String> {
    match kind {
        CUDA_KIND => Ok(data_dir.join("components").join("cuda")),
        DIARIZATION_KIND => Ok(data_dir.join("components").join("sherpa")),
        _ => Err(format!("未知组件类型：{kind}")),
    }
}

pub fn dir_ready(dir: &Path, kind: &str) -> bool {
    let required = match required_files(kind) {
        Ok(files) => files,
        Err(_) => return false,
    };
    required.iter().all(|name| dir.join(name).is_file())
}

pub fn cuda_ready(data_dir: &Path) -> bool {
    component_dir(data_dir, CUDA_KIND)
        .map(|dir| dir_ready(&dir, CUDA_KIND))
        .unwrap_or(false)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("读取文件失败：{e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("读取文件失败：{e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn parse_checksum_manifest(text: &str, asset: &str) -> Option<String> {
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else { continue };
        let Some(name) = parts.next() else { continue };
        let name = name.trim_start_matches('*');
        if name == asset
            && hash.len() == 64
            && hash.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn release_asset_url(asset: &str) -> String {
    format!("https://github.com/{RELEASE_REPO}/releases/download/{RELEASE_TAG}/{asset}")
}

pub fn install_zip_file(data_dir: &Path, kind: &str, zip_path: &Path) -> Result<(), String> {
    let required = required_files(kind)?;
    let dest = component_dir(data_dir, kind)?;
    let parent = dest
        .parent()
        .ok_or_else(|| "无效的组件目录".to_string())?
        .to_path_buf();
    fs::create_dir_all(&parent).map_err(|e| format!("创建组件目录失败：{e}"))?;
    let tmp_dir = parent.join(format!(".tmp-{kind}-{}", std::process::id()));
    if tmp_dir.exists() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("准备组件目录失败：{e}"))?;
    let extract = || -> Result<(), String> {
        let file = fs::File::open(zip_path).map_err(|e| format!("打开组件压缩包失败：{e}"))?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| format!("组件压缩包无效：{e}"))?;
        for index in 0..archive.len() {
            let mut entry = archive
                .by_index(index)
                .map_err(|e| format!("读取组件压缩包失败：{e}"))?;
            if entry.is_dir() {
                continue;
            }
            let Some(rel) = entry.enclosed_name() else {
                return Err("组件压缩包包含非法路径。".to_string());
            };
            let Some(name) = rel.file_name().map(|n| n.to_os_string()) else {
                continue;
            };
            let out_path = tmp_dir.join(name);
            let mut out = fs::File::create(&out_path)
                .map_err(|e| format!("写入组件文件失败：{e}"))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("解压组件文件失败：{e}"))?;
        }
        for name in required {
            if !tmp_dir.join(name).is_file() {
                return Err(format!("组件压缩包不完整：缺少 {name}"));
            }
        }
        if dest.exists() {
            fs::remove_dir_all(&dest).map_err(|e| {
                format!("替换旧组件失败（请先关闭占用组件的任务）：{e}")
            })?;
        }
        fs::rename(&tmp_dir, &dest).map_err(|e| format!("安装组件失败：{e}"))?;
        Ok(())
    };
    let result = extract();
    if result.is_err() {
        let _ = fs::remove_dir_all(&tmp_dir);
    }
    result
}

pub fn download_and_install<F: FnMut(u64, u64)>(
    data_dir: &Path,
    kind: &str,
    mut on_progress: F,
) -> Result<(), String> {
    let asset = asset_name(kind)?;
    let components_root = data_dir.join("components");
    fs::create_dir_all(&components_root).map_err(|e| format!("创建组件目录失败：{e}"))?;
    let client = reqwest::blocking::Client::builder()
        .user_agent("qwen3-asr-subtitle")
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()
        .map_err(|e| format!("无法创建下载客户端：{e}"))?;

    let manifest_url = release_asset_url("SHA256SUMS.txt");
    let manifest_resp = client
        .get(&manifest_url)
        .send()
        .map_err(|e| format!("下载组件校验清单失败：{e}"))?;
    if !manifest_resp.status().is_success() {
        return Err(format!(
            "下载组件校验清单失败（HTTP {}）。若无法自动下载，请打开 Releases 页面手动下载 ZIP，再用「从本地 ZIP 安装…」。",
            manifest_resp.status().as_u16()
        ));
    }
    let manifest = manifest_resp
        .text()
        .map_err(|e| format!("读取组件校验清单失败：{e}"))?;
    let expected = parse_checksum_manifest(&manifest, asset)
        .ok_or_else(|| "组件校验清单中没有找到对应文件。".to_string())?;

    let url = release_asset_url(asset);
    let mut resp = client
        .get(&url)
        .send()
        .map_err(|e| format!("下载组件失败：{e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "下载组件失败（HTTP {}）。若无法自动下载，请打开 Releases 页面手动下载 ZIP，再用「从本地 ZIP 安装…」。",
            resp.status().as_u16()
        ));
    }
    let total = resp.content_length().unwrap_or(0);
    let tmp_zip = components_root.join(format!(".download-{kind}.zip"));
    if tmp_zip.exists() {
        let _ = fs::remove_file(&tmp_zip);
    }
    let mut file = fs::File::create(&tmp_zip).map_err(|e| format!("写入临时文件失败：{e}"))?;
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();
    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("下载组件失败：{e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("写入临时文件失败：{e}"))?;
        downloaded += n as u64;
        if last_emit.elapsed() >= Duration::from_millis(150) {
            on_progress(downloaded, total);
            last_emit = Instant::now();
        }
    }
    drop(file);
    on_progress(downloaded, total);

    let actual = sha256_file(&tmp_zip)?;
    if actual != expected {
        let _ = fs::remove_file(&tmp_zip);
        return Err("组件压缩包校验失败，请重试或手动下载安装。".to_string());
    }
    let result = install_zip_file(data_dir, kind, &tmp_zip);
    let _ = fs::remove_file(&tmp_zip);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_matching_entry() {
        let manifest = "aaaa  qwen3-asr-cuda-win-x64.zip\n\
0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  qwen3-asr-diarization-win-x64.zip\n";
        assert_eq!(
            parse_checksum_manifest(manifest, "qwen3-asr-diarization-win-x64.zip").as_deref(),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        );
        assert_eq!(parse_checksum_manifest(manifest, "missing.zip"), None);
    }

    #[test]
    fn sha256_matches_known_vector() {
        let dir = std::env::temp_dir().join(format!("qwen-component-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let file = dir.join("abc.bin");
        fs::write(&file, b"abc").unwrap();
        assert_eq!(
            sha256_file(&file).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_install_extracts_required_files() {
        let dir = std::env::temp_dir().join(format!("qwen-zip-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("diarization.zip");
        let file = fs::File::create(&zip_path).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default();
        for name in DIARIZATION_REQUIRED {
            writer.start_file(*name, opts).unwrap();
            writer.write_all(b"x").unwrap();
        }
        writer.finish().unwrap();
        let data_dir = dir.join("data");
        install_zip_file(&data_dir, DIARIZATION_KIND, &zip_path).unwrap();
        let installed = component_dir(&data_dir, DIARIZATION_KIND).unwrap();
        assert!(dir_ready(&installed, DIARIZATION_KIND));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cuda_ready_requires_all_files() {
        let dir = std::env::temp_dir().join(format!("qwen-cuda-test-{}", std::process::id()));
        let comp = component_dir(&dir, CUDA_KIND).unwrap();
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&comp).unwrap();
        fs::write(comp.join("ggml-cuda.dll"), b"x").unwrap();
        assert!(!cuda_ready(&dir));
        for name in CUDA_REQUIRED.iter().skip(1) {
            fs::write(comp.join(name), b"x").unwrap();
        }
        assert!(cuda_ready(&dir));
        let _ = fs::remove_dir_all(&dir);
    }
}
