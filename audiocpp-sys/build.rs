#![allow(clippy::expect_fun_call)]

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const AUDIOCPP_VERSION: &str = "v0.9.9";

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let audiocpp_dir = download_audiocpp(&out_dir);
    let include_dir = audiocpp_dir.join("include");
    let lib_dir = audiocpp_dir.join("libs");

    let mut build = cxx_build::bridge("src/lib.rs");
    build
        .files(find_files_by_extension(&manifest_dir.join("src"), "cpp"))
        .std("c++17")
        .include("src")
        .include(&include_dir)
        .flag_if_supported("-Wno-unused-parameter");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        build.define("AUDIOCPP_USE_DLL", None);
    }

    if which::which("sccache").is_ok() {
        env::set_var("CXX", "sccache c++");
        env::set_var("CC", "sccache cc");
    }

    build.compile("audiocpp-bridge");

    setup_library_paths(&lib_dir, &out_dir);
    setup_rerun_triggers(&manifest_dir);
}

fn archive_name() -> &'static str {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let use_cuda = env::var("CARGO_FEATURE_CUDA").is_ok();
    let use_vulkan = env::var("CARGO_FEATURE_VULKAN").is_ok();

    match (
        target_os.as_str(),
        target_arch.as_str(),
        use_cuda,
        use_vulkan,
    ) {
        ("macos", "aarch64", _, _) => "audio-v0.9.9-lib-macos-arm64-metal.tar.gz",
        ("macos", "x86_64", _, _) => "audio-v0.9.9-lib-macos-x64-cpu.tar.gz",
        ("linux", "x86_64", true, _) => "audio-v0.9.9-lib-ubuntu-x64-cuda12.8.tar.gz",
        ("linux", "x86_64", false, true) => "audio-v0.9.9-lib-ubuntu-x64-vulkan-portable.tar.gz",
        ("linux", "x86_64", false, false) => "audio-v0.9.9-lib-ubuntu-x64-cpu-portable.tar.gz",
        ("linux", "aarch64", _, _) => "audio-v0.9.9-b583f2ff-lib-ubuntu-arm64-cpu-portable.tar.gz",
        ("windows", "x86_64", true, _) => "audio-v0.9.9-lib-windows-x64-cuda12.4.zip",
        ("windows", "x86_64", false, true) => "audio-v0.9.9-lib-windows-x64-vulkan-portable.zip",
        ("windows", "x86_64", false, false) => "audio-v0.9.9-lib-windows-x64-cpu-portable.zip",
        (os, arch, _, _) => panic!("Unsupported target for prebuilt audio.cpp: {os}/{arch}"),
    }
}

fn download_audiocpp(out_dir: &Path) -> PathBuf {
    let target_dir = out_dir.join("audiocpp");
    let archive = archive_name();
    let marker = out_dir.join(format!(".{archive}.installed"));

    if marker.exists() && target_dir.join("include").join("audiocpp.h").exists() {
        return target_dir;
    }

    let _ = fs::remove_dir_all(&target_dir);
    fs::create_dir_all(&target_dir).expect("Failed to create audiocpp output directory");

    let url = format!(
        "https://github.com/0xShug0/audio.cpp/releases/download/{AUDIOCPP_VERSION}/{archive}"
    );
    println!("cargo:warning=Downloading prebuilt audio.cpp ({archive})...");

    let archive_path = out_dir.join(archive);
    let mut response = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .expect("Failed to build HTTP client")
        .get(&url)
        .send()
        .expect(&format!("Failed to download {url}"))
        .error_for_status()
        .expect(&format!("HTTP error downloading {url}"));

    let mut file = fs::File::create(&archive_path)
        .expect(&format!("Failed to create {}", archive_path.display()));
    io::copy(&mut response, &mut file)
        .expect(&format!("Failed to write {}", archive_path.display()));
    drop(file);

    println!("cargo:warning=Extracting {archive}...");
    if archive.ends_with(".zip") {
        extract_zip(&archive_path, &target_dir);
    } else {
        extract_tar_gz(&archive_path, &target_dir);
    }

    let _ = fs::remove_file(&archive_path);
    fs::write(&marker, &url).expect("Failed to write audiocpp install marker");

    target_dir
}

fn extract_tar_gz(archive_path: &Path, dest_dir: &Path) {
    let file =
        fs::File::open(archive_path).expect(&format!("Failed to open {}", archive_path.display()));
    let decoder = flate2::read::GzDecoder::new(file);
    let mut archive = tar::Archive::new(decoder);
    archive
        .unpack(dest_dir)
        .expect(&format!("Failed to extract {}", archive_path.display()));
}

fn extract_zip(archive_path: &Path, dest_dir: &Path) {
    let file =
        fs::File::open(archive_path).expect(&format!("Failed to open {}", archive_path.display()));
    let mut archive = zip::ZipArchive::new(file)
        .expect(&format!("Failed to read zip {}", archive_path.display()));

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).expect("Failed to read zip entry");
        let out_path = dest_dir.join(entry.mangled_name());
        if entry.is_dir() {
            fs::create_dir_all(&out_path).expect("Failed to create directory");
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).expect("Failed to create parent directory");
            }
            let mut outfile = fs::File::create(&out_path).expect("Failed to create file");
            io::copy(&mut entry, &mut outfile).expect("Failed to extract zip file");
        }
    }
}

fn setup_library_paths(lib_dir: &Path, out_dir: &Path) {
    stage_libs_in_target_deps(lib_dir, out_dir);

    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:version={AUDIOCPP_VERSION}");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=audiocpp");

    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/deps");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        }
        Ok("linux") => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/deps");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        }
        _ => {}
    }
}

fn target_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    // OUT_DIR is `<target>/<profile>/build/<pkg-hash>/out` (or `<target>/<profile>/build/<pkg>/<hash>/out`).
    for ancestor in out_dir.ancestors() {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("build") {
            return ancestor.parent().map(Path::to_path_buf);
        }
    }
    None
}

fn stage_libs_in_target_deps(lib_dir: &Path, out_dir: &Path) {
    let Some(profile_dir) = target_profile_dir(out_dir) else {
        return;
    };
    let target_dir = profile_dir.join("deps");
    if !(target_dir.exists() || fs::create_dir_all(&target_dir).is_ok()) {
        return;
    }

    let Ok(entries) = fs::read_dir(lib_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(filename) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_runtime_lib(&filename) {
            let dest = target_dir.join(&filename);
            let _ = fs::remove_file(&dest);
            #[cfg(unix)]
            let _ = std::os::unix::fs::symlink(&path, &dest);
            #[cfg(windows)]
            let _ = fs::copy(&path, &dest);
        }
    }
}

fn is_runtime_lib(filename: &str) -> bool {
    filename.ends_with(".dylib")
        || filename.ends_with(".so")
        || filename.contains(".so.")
        || filename.ends_with(".dll")
}

fn setup_rerun_triggers(manifest_dir: &Path) {
    let src_dir = manifest_dir.join("src");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");

    for ext in ["cpp", "h"] {
        for file in find_files_by_extension(&src_dir, ext) {
            println!("cargo:rerun-if-changed={}", file.display());
        }
    }
}

fn find_files_by_extension(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .expect("Failed to read src directory")
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e == ext)
                .unwrap_or(false)
        })
        .map(|entry| entry.path())
        .collect();
    files.sort();
    files
}
