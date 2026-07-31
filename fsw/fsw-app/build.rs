//! Puts `memory.x` where the linker can find it, and rebuilds if it changes.

use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is always set by cargo"));
    File::create(out.join("memory.x"))
        .expect("cannot create memory.x in OUT_DIR")
        .write_all(include_bytes!("memory.x"))
        .expect("cannot write memory.x");
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rerun-if-changed=memory.x");
    println!("cargo:rerun-if-changed=build.rs");
}
