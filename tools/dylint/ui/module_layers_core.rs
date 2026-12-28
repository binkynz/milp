// compile-flags: --crate-name milp_core
#![allow(dead_code, unused_imports, foreign_free_fn, orphan_free_fn)]

mod invariant {
    pub struct Error;
}
mod units {
    pub struct Unit;
    use crate::util::Helper;
}
mod rng {
    pub struct Rng;
    use crate::coord::Col;
}
mod index {
    pub struct IndexVec;
    use crate::invariant::Error;
}
mod util {
    pub struct Helper;
    use crate::domain::Endpoint;
    fn inline_bad(_: &crate::domain::Endpoint) {}
}
mod coord {
    pub struct Col;
    use crate::index::IndexVec;
    use crate::util::Helper;
}
mod domain {
    pub struct Endpoint;
}
mod sparse {
    pub struct Matrix;
}
mod row_origin {
    pub struct Origin;
    use crate::coord::Col;
    use crate::clock::Work;
}
mod clock {
    pub struct Work;
}
mod exec {
    pub struct Pool;
    use crate::clock::Work;
}
mod pacing {
    pub struct Pace;
    use crate::clock::Work;
}
mod raw {
    pub struct Raw;
    use crate::scale::Factor;
}
mod problem {
    pub struct Problem;
    use crate::domain::Endpoint;
    use crate::scale::Factor;
}
mod scale {
    pub struct Factor;
    use crate::raw::Raw;
}
mod space {
    pub struct Node;
    use crate::problem::Problem;
}
mod proof {
    pub struct Proof;
    use crate::problem::Problem;
}
mod check {
    pub struct Checker;
    use crate::proof::Proof;
}
mod unclassified {}

fn main() {}
