use std::collections::HashMap;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let ui_lib_dir = manifest_dir
        .join("../slint_framework/crates/components/ui")
        .canonicalize()
        .expect("slint_framework/crates/components/ui must exist");

    let mut libraries = HashMap::new();
    libraries.insert("slint_framework".to_string(), ui_lib_dir);

    let config = slint_build::CompilerConfiguration::new().with_library_paths(libraries);
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("Slint compilation failed for Pixel_Refine_Mobile");
}
