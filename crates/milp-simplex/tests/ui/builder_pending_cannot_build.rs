use milp_simplex::model::builder;

fn main() {
    let pending = builder::Builder::new();
    let _model = pending.build();
}
