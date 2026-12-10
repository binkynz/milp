use milp::{exact, model, options};

#[derive(Clone)]
struct ForeignScalar;

impl exact::Scalar for ForeignScalar {}

fn check_sealed(opts: &options::Options) {
    let _ = options::derive_policies(opts, None);
    let _ = exact::scale::ZERO_RATIONAL;
    let _ = milp::core::Problem::new();
    let _ = model::LinearExpr(Vec::new());
}

fn main() {
    let opts = options::Options::new();
    check_sealed(&opts);
}
