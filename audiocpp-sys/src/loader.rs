use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::bindings::{AudiocppLib, AUDIOCPP_ABI_VERSION_MAJOR};

const LIB_OVERRIDE_ENV: &str = "AUDIOCPP_LIB";

/// Error returned when locating, downloading, or loading `libaudiocpp`.
#[derive(Debug)]
pub struct LoadError(String);

impl LoadError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoadError {}

#[cfg(windows)]
pub(crate) unsafe fn load_os_library(
    path: &OsStr,
) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::windows::{Library, LOAD_WITH_ALTERED_SEARCH_PATH};
    // Search the DLL's own directory first for sibling DLLs (ggml.dll, ggml-base.dll,
    // vcomp140.dll, etc.), then System32 and PATH (for system CUDA/Vulkan runtimes).
    if Path::new(path).is_absolute() {
        Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH).map(Into::into)
    } else {
        libloading::Library::new(path)
    }
}

#[cfg(not(windows))]
pub(crate) unsafe fn load_os_library(
    path: &OsStr,
) -> Result<libloading::Library, libloading::Error> {
    libloading::Library::new(path)
}

pub(crate) unsafe fn load_and_verify(path: &OsStr) -> Result<AudiocppLib, LoadError> {
    let library = load_os_library(path).map_err(|err| {
        LoadError::new(format!(
            "failed to load audio.cpp library from {}: {err}",
            Path::new(path).display()
        ))
    })?;
    let loaded = AudiocppLib::from_library(library).map_err(|err| {
        LoadError::new(format!(
            "failed to resolve audio.cpp symbols from {}: {err}",
            Path::new(path).display()
        ))
    })?;

    let abi = loaded.audiocpp_abi_version();
    let major = abi >> 16;
    if major != AUDIOCPP_ABI_VERSION_MAJOR {
        return Err(LoadError::new(format!(
            "incompatible audio.cpp ABI major version {major} (expected {AUDIOCPP_ABI_VERSION_MAJOR})"
        )));
    }
    Ok(loaded)
}

pub(crate) fn resolve_library_path() -> Result<PathBuf, LoadError> {
    if let Some(custom) = env::var_os(LIB_OVERRIDE_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(custom));
    }

    #[cfg(feature = "download")]
    {
        download::ensure_downloaded()
    }

    #[cfg(not(feature = "download"))]
    {
        Ok(PathBuf::from(lib_filename()))
    }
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

#[cfg(feature = "download")]
mod download {
    use std::env;
    use std::fs::{self, File};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{lib_filename, LoadError};

    const UPSTREAM_VERSION: &str = "v0.9.9";
    const CACHE_DIR_ENV: &str = "AUDIOCPP_CACHE_DIR";
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    struct ArchiveSpec {
        variant: &'static str,
        archive: &'static str,
    }

    pub(super) fn ensure_downloaded() -> Result<PathBuf, LoadError> {
        let spec = archive_spec()?;
        let version_dir = cache_root()?.join(UPSTREAM_VERSION);
        let lib_dir = version_dir.join(spec.variant);
        let lib_path = lib_dir.join(lib_filename());
        let marker = lib_dir.join(".installed");

        if marker.exists() && lib_path.exists() {
            return Ok(lib_path);
        }

        fs::create_dir_all(&version_dir)
            .map_err(|e| LoadError::new(format!("failed to create audio.cpp cache dir: {e}")))?;

        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let staging_dir = version_dir.join(format!(
            ".staging-{}-{}-{seq}",
            spec.variant,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&staging_dir);
        fs::create_dir_all(&staging_dir)
            .map_err(|e| LoadError::new(format!("failed to create staging dir: {e}")))?;

        let res = populate_staging(&staging_dir, spec.archive);
        if let Err(err) = res {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(err);
        }

        if fs::rename(&staging_dir, &lib_dir).is_err() {
            // Another process may have populated the cache concurrently.
            if marker.exists() && lib_path.exists() {
                let _ = fs::remove_dir_all(&staging_dir);
                return Ok(lib_path);
            }
            let _ = fs::remove_dir_all(&lib_dir);
            fs::rename(&staging_dir, &lib_dir).map_err(|e| {
                let _ = fs::remove_dir_all(&staging_dir);
                LoadError::new(format!("failed to finalize audio.cpp cache dir: {e}"))
            })?;
        }

        Ok(lib_path)
    }

    fn populate_staging(staging_dir: &Path, archive: &str) -> Result<(), LoadError> {
        let url = format!(
            "https://github.com/0xShug0/audio.cpp/releases/download/{UPSTREAM_VERSION}/{archive}"
        );
        let archive_path = staging_dir.join(format!(".{archive}.part"));
        let mut response = reqwest::blocking::Client::builder()
            .timeout(None)
            .build()
            .map_err(|e| LoadError::new(format!("failed to build HTTP client: {e}")))?
            .get(&url)
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|e| LoadError::new(format!("failed to download {url}: {e}")))?;
        let mut out = File::create(&archive_path)
            .map_err(|e| LoadError::new(format!("failed to create archive file: {e}")))?;
        io::copy(&mut response, &mut out)
            .map_err(|e| LoadError::new(format!("failed to write archive {url}: {e}")))?;
        drop(out);

        extract_libs(&archive_path, staging_dir)?;
        let _ = fs::remove_file(&archive_path);
        fs::write(staging_dir.join(".installed"), &url)
            .map_err(|e| LoadError::new(format!("failed to write cache marker: {e}")))?;
        Ok(())
    }

    fn cache_root() -> Result<PathBuf, LoadError> {
        if let Some(custom) = env::var_os(CACHE_DIR_ENV).filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(custom));
        }
        #[cfg(target_os = "macos")]
        if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("audiocpp"));
        }
        #[cfg(windows)]
        {
            if let Some(dir) = env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
                return Ok(PathBuf::from(dir).join("audiocpp"));
            }
            if let Some(home) = env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
                return Ok(PathBuf::from(home).join(".cache").join("audiocpp"));
            }
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
                return Ok(PathBuf::from(xdg).join("audiocpp"));
            }
            if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
                return Ok(PathBuf::from(home).join(".cache").join("audiocpp"));
            }
        }
        Ok(env::temp_dir().join("audiocpp-cache"))
    }

    fn archive_spec() -> Result<ArchiveSpec, LoadError> {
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
            _ => Err(LoadError::new(format!(
                "unsupported platform for prebuilt audio.cpp: {os}/{arch}"
            ))),
        }
    }

    #[cfg(not(windows))]
    fn extract_libs(archive_path: &Path, dest_dir: &Path) -> Result<(), LoadError> {
        let file = File::open(archive_path)
            .map_err(|e| LoadError::new(format!("failed to open archive: {e}")))?;
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
        let entries = tar
            .entries()
            .map_err(|e| LoadError::new(format!("failed to read tar archive: {e}")))?;
        for entry in entries {
            let mut entry =
                entry.map_err(|e| LoadError::new(format!("failed to read tar entry: {e}")))?;
            let path = entry
                .path()
                .map_err(|e| LoadError::new(format!("failed to read tar entry path: {e}")))?
                .into_owned();
            let normalized = path.to_string_lossy();
            let Some(rel) = normalized.trim_start_matches("./").strip_prefix("libs/") else {
                continue;
            };
            if rel.is_empty() {
                continue;
            }
            let out = dest_dir.join(rel);
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| LoadError::new(format!("failed to create dir: {e}")))?;
            }
            entry
                .unpack(&out)
                .map_err(|e| LoadError::new(format!("failed to unpack {rel}: {e}")))?;
        }
        Ok(())
    }

    #[cfg(windows)]
    fn extract_libs(archive_path: &Path, dest_dir: &Path) -> Result<(), LoadError> {
        let file = File::open(archive_path)
            .map_err(|e| LoadError::new(format!("failed to open archive: {e}")))?;
        let mut zip = zip::ZipArchive::new(file)
            .map_err(|e| LoadError::new(format!("failed to read zip archive: {e}")))?;
        for i in 0..zip.len() {
            let mut entry = zip
                .by_index(i)
                .map_err(|e| LoadError::new(format!("failed to read zip entry: {e}")))?;
            let name = entry.name().replace('\\', "/");
            let Some(rel) = name.trim_start_matches("./").strip_prefix("libs/") else {
                continue;
            };
            if rel.is_empty() || entry.is_dir() {
                continue;
            }
            let out = dest_dir.join(rel);
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| LoadError::new(format!("failed to create dir: {e}")))?;
            }
            let mut outfile = File::create(&out)
                .map_err(|e| LoadError::new(format!("failed to create {rel}: {e}")))?;
            io::copy(&mut entry, &mut outfile)
                .map_err(|e| LoadError::new(format!("failed to unpack {rel}: {e}")))?;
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
}
