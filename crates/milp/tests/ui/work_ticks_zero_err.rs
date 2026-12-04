use milp::options;

const _: options::WorkTicks = match options::WorkTicks::new(0) {
    Ok(v) => v,
    Err(_) => panic!("WorkTicks::new(0) returned Err"),
};

fn main() {}
