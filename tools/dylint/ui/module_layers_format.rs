// compile-flags: --crate-name milp_format
#![allow(dead_code, unused_imports, foreign_free_fn, orphan_free_fn)]

mod error {
    pub struct Error;
    use crate::limit::Budget;
}
mod limit {
    pub struct Budget;
    use crate::error::Error;
    use crate::mps::Mps;
}
mod mps {
    pub struct Mps;
    use crate::error::Error;
    use crate::limit::Budget;
    use crate::sol::Sol;
}
mod sol {
    pub struct Sol;
    use crate::error::Error;
    use crate::limit::Budget;
    fn inline_bad(_: &crate::vipr::Vipr) {}
}
mod vipr {
    pub struct Vipr;
    use crate::error::Error;
    use crate::limit::Budget;
    use crate::mps::Mps;
}
mod rogue_format {}

fn main() {}
