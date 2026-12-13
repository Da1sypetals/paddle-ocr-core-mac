use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));

    let lib_dir = manifest_dir.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=pdfium");
    println!("cargo:rustc-link-lib=framework=CoreGraphics");
    println!("cargo:rerun-if-changed=lib/libpdfium.a");

    // 编译原生 Objective-C ANE 桥接静态库
    let objc_src = manifest_dir.join("objc/ane_runtime.m");
    let obj_path = out_dir.join("ane_runtime.o");
    let ar_path = out_dir.join("libane_runtime.a");
    println!("cargo:rerun-if-changed={}", objc_src.display());

    let status = Command::new("xcrun")
        .args([
            "clang",
            "-O2",
            "-fobjc-arc",
            "-c",
            objc_src.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("invoke xcrun clang");
    assert!(status.success(), "clang compile objc/ane_runtime.m failed");

    let status = Command::new("ar")
        .args(["rcs", ar_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("invoke ar");
    assert!(status.success(), "ar libane_runtime.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ane_runtime");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=IOSurface");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
