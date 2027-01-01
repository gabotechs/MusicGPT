fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if let Ok(dir) = std::env::var("DEP_AUDIOCPP_LIB_DIR") {
        println!("cargo:lib_dir={dir}");
    }
    if let Ok(ver) = std::env::var("DEP_AUDIOCPP_VERSION") {
        println!("cargo:version={ver}");
    }
}
