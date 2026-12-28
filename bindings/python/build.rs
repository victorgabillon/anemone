//! A local optional bridge must name its actual Python ABI explicitly.
use std::env;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    let python = env::var("PYO3_PYTHON").expect(
        "set PYO3_PYTHON to the application interpreter before building the optional bridge",
    );
    let output = Command::new(python)
        .args([
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ])
        .output()
        .expect("cannot inspect the explicitly selected Python interpreter");
    assert!(
        output.status.success(),
        "cannot inspect selected Python ABI"
    );
    let abi = String::from_utf8(output.stdout).expect("Python ABI must be UTF-8");
    let abi = abi.trim();
    assert!(
        abi.chars().all(|c| c.is_ascii_digit() || c == '.'),
        "invalid Python ABI"
    );
    println!("cargo:rustc-env=ANEMONE_PYTHON_ABI={abi}");
}
