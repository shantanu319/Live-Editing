#[cfg(target_os = "macos")]
fn main() -> Result<(), platform_macos::input_method::RunError> {
    platform_macos::input_method::run()
}

#[cfg(not(target_os = "macos"))]
fn main() {}
