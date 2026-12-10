#![allow(unreachable_code)]

use milp_simplex::cert;

fn main() {
    let _pd = cert::PrimalDual {
        safe_bound: None,
        multipliers: Vec::new(),
        reduced_costs: Vec::new(),
        primal_values: Vec::new(),
        binding: todo!(),
    };
}
