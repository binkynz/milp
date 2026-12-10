use milp::{lp, model};

fn main() {
    let mut m = model::Model::new();
    let x = m.bin_var().unwrap();
    let c = m.constrain(x.le(1)).unwrap();
    let l = m.minimize(x).unwrap();

    let mut lm = lp::LpModel::new();
    let lx = lm.real_var(0.0..=1.0).unwrap();

    // Var, Constraint, LevelId, and lp::Var are distinct opaque handle types and cannot mix.
    let _bad_var: model::Var = c;
    let _bad_level: model::LevelId = x;
    let _bad_row: model::Constraint = l;
    let _bad_lp_mix: model::Var = lx;
}
