#![no_main]

use libfuzzer_sys::fuzz_target;

use milp_fuzz::pool_ops;

fuzz_target!(|data: &[u8]| {
    if let Err(err) = pool_ops::check_cut_pool_ops(data) {
        panic!("{err}");
    }
});
