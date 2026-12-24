#![allow(unreachable_code)]

use milp_simplex::cert;

fn main() {
    let _cutoff = cert::Cutoff {
        multipliers: Vec::new(),
        objective: todo!(),
        cutoff: 0,
        safe_bound: todo!(),
    };
}
