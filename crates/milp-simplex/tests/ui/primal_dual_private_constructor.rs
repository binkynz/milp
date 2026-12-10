#![allow(unreachable_code)]

use milp_simplex::cert;

fn main() {
    let _pd: cert::PrimalDual = cert::PrimalDual::new(
        None,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        todo!(),
    );
}
