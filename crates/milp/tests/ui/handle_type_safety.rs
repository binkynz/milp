use milp::{lp, model};

fn main() {
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let c = b.add_le([(x, 1)], 1).unwrap();
    let l = b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();

    let mut lb = lp::Builder::new();
    let lx = lb.add_bounded(0, 1).unwrap();

    // Var, Constraint, LevelId, and lp::Var are distinct opaque handle types and cannot mix.
    let _bad_var: model::Var = c;
    let _bad_level: model::LevelId = x;
    let _bad_row: model::Constraint = l;
    let _bad_lp_mix: model::Var = lx;
}
