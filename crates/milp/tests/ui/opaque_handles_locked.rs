use milp::{lp, model, solve};

fn check_handles() {
    let _v = model::Var(0);
    let _c = model::Constraint(0);
    let _l = model::LevelId(0);
    let _lv = lp::Var(0);
    let _lr = lp::Row(0);
}

fn check_invariant(e: solve::InvariantError) {
    let _ = e.inner;
}

fn main() {
    check_handles();
    let _ = check_invariant;
}
