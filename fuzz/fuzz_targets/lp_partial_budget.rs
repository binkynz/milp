#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_fuzz::lp_budget;

fuzz_target!(|data: &[u8]| {
    if let Err(err) = lp_budget::check_lp_partial_budget(data) {
        panic!("{err}");
    }
});
