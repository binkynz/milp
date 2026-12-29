// compile-flags: --crate-name layered_strict
#![allow(dead_code, unused_imports)]

mod engine {
    pub mod base {
        pub struct Base;
        use crate::engine::mid_a::MidA;
        use crate::api::Api;
    }

    pub mod mid_a {
        pub struct MidA;
        use crate::engine::base::Base;
        use crate::engine::mid_b::MidB;
        use crate::engine::top::Top;
    }

    pub mod mid_b {
        pub struct MidB;
        pub fn run() {}
        use crate::engine::base::Base;
    }

    pub mod top {
        pub struct Top;
        use crate::engine::base::Base;
        use crate::engine::mid_a::MidA;
        use crate::engine::mid_b::MidB;
        use crate::api::Api;

        fn inline_ok(_: &crate::engine::base::Base) {}
        fn inline_bad(_: &crate::api::Api) {}
    }

    pub mod rogue_engine {}
}

mod api {
    pub struct Api;
    use crate::engine::base::Base;
    use crate::engine::mid_a::MidA;
    use crate::engine::top::Top;
}

mod rogue_root {}

fn main() {}
