#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_fuzz::harness;

fuzz_target!(|data: &[u8]| {
    if let Err(err) = harness::lp_budget::check_lp_partial_budget(data) {
        panic!("{err}");
    }
});
