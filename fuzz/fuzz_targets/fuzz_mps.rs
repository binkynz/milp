#![no_main]

use libfuzzer_sys::fuzz_target;
use milp_core::scale::scale_problem;
use milp_format::mps::{ReadOptions, read_str};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let options = ReadOptions {
        max_bytes: Some(64 * 1024),
        ..ReadOptions::default()
    };
    if let Ok(raw) = read_str(text, options) {
        let _ = scale_problem(&raw);
    }
});
