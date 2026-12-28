// compile-flags: --crate-name milp_exact
#![allow(dead_code, unused_imports, foreign_free_fn, orphan_free_fn)]

mod integer {
    pub struct Int;
    use crate::algebra::Scalar;
    use crate::wide::Wide;
}
mod wide {
    pub struct Wide;
}
mod vast {
    pub struct Vast;
}
mod dyadic {
    pub struct Dyadic;
}
mod value {
    pub struct Value;
}
mod rational {
    pub struct Rational;
    use crate::linear::Solver;
    fn inline_bad(_: &crate::elim::Elim) {}
}
mod decimal {
    pub struct Decimal;
}
mod algebra {
    pub struct Scalar;
    use crate::value::Value;
    use crate::rational::Rational;
    use crate::elim::Elim;
}
mod elim {
    pub struct Elim;
    use crate::algebra::Scalar;
    use crate::integer::Int;
}
mod linear {
    pub struct Solver;
    use crate::rational::Rational;
    use crate::elim::Elim;
}
mod rogue_exact {}

fn main() {}
