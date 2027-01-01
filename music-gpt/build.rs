use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MUSICGPT_HOME");
    println!("cargo:rerun-if-env-changed=MUSICGPT_SKIP_LIB_INSTALL");

    let installed_lib_dir = install_runtime_libs();

    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/deps");
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../lib");
            if let Some(dir) = &installed_lib_dir {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
            }
        }
        Ok("linux") => {
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/deps");
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
            if let Some(dir) = &installed_lib_dir {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
            }
        }
        _ => {}
    }
}

fn install_runtime_libs() -> Option<PathBuf> {
    if env::var("MUSICGPT_SKIP_LIB_INSTALL").as_deref() == Ok("1") {
        return None;
    }
    let src_lib_dir = PathBuf::from(env::var_os("DEP_AUDIOCPP_RUNTIME_LIB_DIR")?);
    let version =
        env::var("DEP_AUDIOCPP_RUNTIME_VERSION").unwrap_or_else(|_| "current".to_string());
    let dest_dir = musicgpt_home_dir()?.join("lib").join(version);

    if fs::create_dir_all(&dest_dir).is_err() {
        return None;
    }

    let entries = fs::read_dir(&src_lib_dir).ok()?;
    for entry in entries.flatten() {
        let src_path = entry.path();
        let Some(filename) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_runtime_lib(&filename) {
            continue;
        }
        let dest_path = dest_dir.join(&filename);
        let Ok(meta) = fs::symlink_metadata(&src_path) else {
            continue;
        };

        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            if let Ok(target) = fs::read_link(&src_path) {
                if fs::read_link(&dest_path).ok().as_ref() != Some(&target) {
                    let _ = fs::remove_file(&dest_path);
                    let _ = std::os::unix::fs::symlink(&target, &dest_path);
                }
            }
        } else if meta.is_file() {
            let already_present = fs::symlink_metadata(&dest_path)
                .map(|m| m.is_file() && m.len() == meta.len())
                .unwrap_or(false);
            if !already_present {
                let tmp = dest_dir.join(format!(".{filename}.tmp.{}", std::process::id()));
                if fs::copy(&src_path, &tmp).is_ok() {
                    let _ = fs::rename(&tmp, &dest_path);
                } else {
                    let _ = fs::remove_file(&tmp);
                }
            }
        }
    }

    Some(dest_dir)
}

fn musicgpt_home_dir() -> Option<PathBuf> {
    if let Some(custom) = env::var_os("MUSICGPT_HOME") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(|h| Path::new(&h).join(".musicgpt"))
}

fn is_runtime_lib(filename: &str) -> bool {
    filename.ends_with(".dylib")
        || filename.ends_with(".so")
        || filename.contains(".so.")
        || filename.ends_with(".dll")
}
