use std::env;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const AUDIOCPP_VERSION: &str = "v0.9.9";
const LIB_OVERRIDE_ENV: &str = "MUSICGPT_AUDIOCPP_LIB";

static LOAD_LOCK: Mutex<()> = Mutex::new(());

/// Errors produced when acquiring or dynamically loading `libaudiocpp`.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RuntimeError {
    #[error("unsupported platform for prebuilt audio.cpp: {os}/{arch}")]
    UnsupportedTarget {
        os: &'static str,
        arch: &'static str,
    },
    #[error("failed to download audio.cpp runtime: {0}")]
    Http(#[from] reqwest::Error),
    #[error("failed to install audio.cpp runtime: {0}")]
    Io(#[from] io::Error),
    #[cfg(windows)]
    #[error("failed to extract audio.cpp runtime archive: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("{0}")]
    AudioCpp(#[from] audiocpp::Error),
}

struct ArchiveSpec {
    variant: &'static str,
    archive: &'static str,
}

/// Ensures `libaudiocpp` is installed in `<home>/lib/<version>/<variant>/` (downloading it
/// on first use) and loaded into the process via `audiocpp::init_from`.
pub(crate) fn ensure_loaded(home_dir: &Path, on_log: impl Fn(&str)) -> Result<(), RuntimeError> {
    if audiocpp::is_initialized() {
        return Ok(());
    }
    let _guard = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if audiocpp::is_initialized() {
        return Ok(());
    }

    if let Some(custom) = env::var_os(LIB_OVERRIDE_ENV).filter(|v| !v.is_empty()) {
        audiocpp::init_from(PathBuf::from(custom))?;
        return Ok(());
    }

    let lib_path = ensure_installed(home_dir, &on_log)?;
    audiocpp::init_from(&lib_path)?;
    Ok(())
}

fn ensure_installed(home_dir: &Path, on_log: &impl Fn(&str)) -> Result<PathBuf, RuntimeError> {
    let spec = archive_spec()?;
    let lib_dir = home_dir
        .join("lib")
        .join(AUDIOCPP_VERSION)
        .join(spec.variant);
    let lib_path = lib_dir.join(lib_filename());
    let marker = lib_dir.join(".installed");

    if marker.exists() && lib_path.exists() {
        return Ok(lib_path);
    }

    let url = format!(
        "https://github.com/0xShug0/audio.cpp/releases/download/{AUDIOCPP_VERSION}/{}",
        spec.archive
    );
    on_log(&format!(
        "Downloading audio.cpp runtime ({})...",
        spec.archive
    ));

    let _ = fs::remove_dir_all(&lib_dir);
    fs::create_dir_all(&lib_dir)?;

    let archive_path = lib_dir.join(format!(".{}.part", spec.archive));
    let mut response = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()?
        .get(&url)
        .send()?
        .error_for_status()?;
    let mut out = File::create(&archive_path)?;
    io::copy(&mut response, &mut out)?;
    drop(out);

    on_log(&format!("Extracting {}...", spec.archive));
    extract_libs(&archive_path, &lib_dir)?;
    let _ = fs::remove_file(&archive_path);
    fs::write(&marker, &url)?;
    Ok(lib_path)
}

fn lib_filename() -> &'static str {
    if cfg!(target_os = "macos") {
        "libaudiocpp.dylib"
    } else if cfg!(target_os = "windows") {
        "audiocpp.dll"
    } else {
        "libaudiocpp.so"
    }
}

fn archive_spec() -> Result<ArchiveSpec, RuntimeError> {
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    let use_cuda = cfg!(feature = "cuda");
    let use_vulkan = cfg!(feature = "vulkan");

    match (os, arch, use_cuda, use_vulkan) {
        ("macos", "aarch64", _, _) => Ok(ArchiveSpec {
            variant: "metal",
            archive: "audio-v0.9.9-lib-macos-arm64-metal.tar.gz",
        }),
        ("macos", "x86_64", _, _) => Ok(ArchiveSpec {
            variant: "cpu",
            archive: "audio-v0.9.9-lib-macos-x64-cpu.tar.gz",
        }),
        ("linux", "x86_64", true, _) => Ok(ArchiveSpec {
            variant: "cuda",
            archive: "audio-v0.9.9-lib-ubuntu-x64-cuda12.8.tar.gz",
        }),
        ("linux", "x86_64", false, true) => Ok(ArchiveSpec {
            variant: "vulkan",
            archive: "audio-v0.9.9-lib-ubuntu-x64-vulkan-portable.tar.gz",
        }),
        ("linux", "x86_64", false, false) => Ok(ArchiveSpec {
            variant: "cpu",
            archive: "audio-v0.9.9-lib-ubuntu-x64-cpu-portable.tar.gz",
        }),
        ("linux", "aarch64", _, _) => Ok(ArchiveSpec {
            variant: "cpu",
            archive: "audio-v0.9.9-b583f2ff-lib-ubuntu-arm64-cpu-portable.tar.gz",
        }),
        ("windows", "x86_64", true, _) => Ok(ArchiveSpec {
            variant: "cuda",
            archive: "audio-v0.9.9-lib-windows-x64-cuda12.4.zip",
        }),
        ("windows", "x86_64", false, true) => Ok(ArchiveSpec {
            variant: "vulkan",
            archive: "audio-v0.9.9-lib-windows-x64-vulkan-portable.zip",
        }),
        ("windows", "x86_64", false, false) => Ok(ArchiveSpec {
            variant: "cpu",
            archive: "audio-v0.9.9-lib-windows-x64-cpu-portable.zip",
        }),
        _ => Err(RuntimeError::UnsupportedTarget { os, arch }),
    }
}

#[cfg(not(windows))]
fn extract_libs(archive_path: &Path, dest_dir: &Path) -> Result<(), RuntimeError> {
    let file = File::open(archive_path)?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let normalized = path.to_string_lossy();
        let Some(rel) = normalized.trim_start_matches("./").strip_prefix("libs/") else {
            continue;
        };
        if rel.is_empty() {
            continue;
        }
        let out = dest_dir.join(rel);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        entry.unpack(&out)?;
    }
    Ok(())
}

#[cfg(windows)]
fn extract_libs(archive_path: &Path, dest_dir: &Path) -> Result<(), RuntimeError> {
    let file = File::open(archive_path)?;
    let mut zip = zip::ZipArchive::new(file)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().replace('\\', "/");
        let Some(rel) = name.trim_start_matches("./").strip_prefix("libs/") else {
            continue;
        };
        if rel.is_empty() || entry.is_dir() {
            continue;
        }
        let out = dest_dir.join(rel);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut outfile = File::create(&out)?;
        io::copy(&mut entry, &mut outfile)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn archive_spec_resolves_for_current_platform() {
        let spec = archive_spec().expect("current platform should have a prebuilt archive");
        assert!(!spec.variant.is_empty());
        assert!(spec.archive.starts_with("audio-"));
    }

    #[cfg(not(windows))]
    #[test]
    fn extract_libs_unpacks_only_libs_entries_and_symlinks() {
        let tmp = TempDir::new().unwrap();
        let archive_path = tmp.path().join("test.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(
                File::create(&archive_path).unwrap(),
                flate2::Compression::default(),
            );
            let mut builder = tar::Builder::new(gz);

            let mut header = tar::Header::new_gnu();
            header.set_size(4);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, "./include/audiocpp.h", &b"skip"[..])
                .unwrap();

            let mut lib_header = tar::Header::new_gnu();
            lib_header.set_size(5);
            lib_header.set_mode(0o755);
            lib_header.set_cksum();
            builder
                .append_data(&mut lib_header, "./libs/libaudiocpp.0.dylib", &b"hello"[..])
                .unwrap();

            let mut link_header = tar::Header::new_gnu();
            link_header.set_entry_type(tar::EntryType::Symlink);
            link_header.set_size(0);
            link_header.set_mode(0o777);
            link_header.set_cksum();
            builder
                .append_link(
                    &mut link_header,
                    "./libs/libaudiocpp.dylib",
                    "libaudiocpp.0.dylib",
                )
                .unwrap();

            builder.into_inner().unwrap().finish().unwrap();
        }

        let dest = tmp.path().join("out");
        fs::create_dir_all(&dest).unwrap();
        extract_libs(&archive_path, &dest).unwrap();

        assert!(!dest.join("include").exists());
        assert_eq!(
            fs::read(dest.join("libaudiocpp.0.dylib")).unwrap(),
            b"hello"
        );
        assert_eq!(
            fs::read_link(dest.join("libaudiocpp.dylib")).unwrap(),
            Path::new("libaudiocpp.0.dylib")
        );
    }

    #[cfg(windows)]
    #[test]
    fn extract_libs_unpacks_only_libs_entries() {
        use std::io::Write;

        let tmp = TempDir::new().unwrap();
        let archive_path = tmp.path().join("test.zip");
        {
            let mut zip = zip::ZipWriter::new(File::create(&archive_path).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            zip.start_file("include/audiocpp.h", opts).unwrap();
            zip.write_all(b"skip").unwrap();
            zip.start_file("libs/audiocpp.dll", opts).unwrap();
            zip.write_all(b"hello").unwrap();
            zip.finish().unwrap();
        }

        let dest = tmp.path().join("out");
        fs::create_dir_all(&dest).unwrap();
        extract_libs(&archive_path, &dest).unwrap();

        assert!(!dest.join("include").exists());
        assert_eq!(fs::read(dest.join("audiocpp.dll")).unwrap(), b"hello");
    }
}
