use milp::model;

fn main() {
    let mut m = model::Model::new();
    let x = m.bin_var().unwrap();
    let y = m.bin_var().unwrap();
    let _ = m.constrain(milp::constraint!(x * y <= 1));
}
