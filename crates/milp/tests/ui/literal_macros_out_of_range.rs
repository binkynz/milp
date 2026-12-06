use milp::options;

fn main() {
    let _a = options::work_units!(0);
    let _b = options::time_limit!(0 ms);
    let _c = options::time_limit!(25 h);
    let _d = options::memory_limit!(0 MiB);
    let _e = options::tree_memory_limit!(8 MiB);
    let _f = options::tolerance_ratio!(3 / 2);
}
