// compile-flags: --crate-name layered_flat
#![allow(dead_code, unused_imports)]

mod base {
    pub struct Base;
    use crate::mid::Mid;
}

mod mid {
    pub struct Mid;
    use crate::base::Base;
    use crate::top::Top;
}

mod top {
    pub struct Top;
    use crate::base::Base;
    use crate::mid::Mid;

    fn inline_ok(_: &crate::base::Base) {}
}

mod rogue {}

fn main() {}
