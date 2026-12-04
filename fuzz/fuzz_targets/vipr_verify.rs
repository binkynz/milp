#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_testkit::fuzz;

fuzz_target!(|data: &[u8]| {
    if let Err(err) = fuzz::check_vipr_verify(data) {
        panic!("{err}");
    }
});
