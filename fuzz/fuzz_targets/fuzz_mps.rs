#![no_main]

use std::num::NonZeroUsize;

use libfuzzer_sys::fuzz_target;
use milp_core::scale::scale_problem;
use milp_format::mps::{ReadOptions, read_str};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let options = ReadOptions {
        max_bytes: NonZeroUsize::new(64 * 1024),
        ..ReadOptions::default()
    };
    if let Ok(raw) = read_str(text, options) {
        let _ = scale_problem(&raw);
    }
});
