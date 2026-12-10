use milp::options;

const _: options::WorkUnits = match options::WorkUnits::new(0) {
    Ok(v) => v,
    Err(err) => {
        core::mem::forget(err);
        panic!("WorkUnits::new(0) returned Err");
    }
};

fn main() {}
