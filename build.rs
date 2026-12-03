//! The pinned revision of genomics-interval-kernels, read from Cargo.lock at build time
//! (`KERNELS_LOCK_SOURCE`: the `source` of the package, empty when it has none - a path).

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock = std::fs::read_to_string("Cargo.lock").unwrap_or_default();
    let source = lock
        .split("[[package]]")
        .find(|block| block.contains("\nname = \"genomics-interval-kernels\"\n"))
        .and_then(|block| block.lines().find_map(|line| line.strip_prefix("source = \"")))
        .map(|rest| rest.trim_end_matches('"').to_string())
        .unwrap_or_default();
    println!("cargo:rustc-env=KERNELS_LOCK_SOURCE={source}");
}
