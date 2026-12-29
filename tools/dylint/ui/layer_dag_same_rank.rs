// compile-flags: --crate-name layered_same_rank
#![allow(dead_code, unused_imports)]

mod err {
    pub struct Err;
}

mod engine {
    pub mod alpha {
        pub struct Alpha;
        use crate::err::Err;
        use crate::engine::beta::Beta;
        use crate::facade::Facade;

        fn inline_ok(_: &crate::engine::beta::Beta) {}
        fn inline_bad(_: &crate::facade::Facade) {}
    }

    pub mod beta {
        pub struct Beta;
        use crate::engine::alpha::Alpha;
        use crate::err::Err;
    }

    pub mod rogue_engine {}
}

mod facade {
    pub struct Facade;
    use crate::engine::alpha::Alpha;
    use crate::engine::beta::Beta;
    use crate::err::Err;
}

mod rogue_root {}

fn main() {}
