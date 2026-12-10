#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_fuzz::harness;

fuzz_target!(|data: &[u8]| {
    if let Err(err) = harness::check_presolve_replay(data) {
        panic!("{err}");
    }
});
