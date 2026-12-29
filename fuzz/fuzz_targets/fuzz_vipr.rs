#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use milp_format::vipr::{ReadOptions, read_certificate};

fuzz_target!(|data: &[u8]| {
    if data.len() > 64 * 1024 {
        return;
    }
    let _ = read_certificate(Cursor::new(data), ReadOptions { max_bytes: None });
});
