fn main() -> Result<(), std::env::VarError> {
    // Cargo's PROFILE identifies the inherited profile family, including for
    // custom profiles. Capture it when compiling the receipt producer.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=BITNET_CLI_PROFILE_FAMILY={}", std::env::var("PROFILE")?);
    Ok(())
}
