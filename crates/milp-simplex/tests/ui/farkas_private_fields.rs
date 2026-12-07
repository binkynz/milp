#![allow(unreachable_code)]

use milp_simplex::bound::certificate;

fn main() {
    let _farkas = certificate::Farkas {
        multipliers: Vec::new(),
        margin: todo!(),
        binding: todo!(),
    };
}
