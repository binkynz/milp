#![allow(unreachable_code)]

use milp_simplex::certificate;

fn main() {
    let _farkas = certificate::Farkas {
        multipliers: Vec::new(),
        margin: todo!(),
        binding: todo!(),
    };
}
