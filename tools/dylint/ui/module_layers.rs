// compile-flags: --crate-name milp
#![allow(dead_code, unused_imports, orphan_free_fn)]

mod engine {
    pub mod policy {
        pub struct Policy;

        use crate::engine::lp::Lp;
        use crate::engine::domain::Domain;
        use crate::engine::cuts::Cut;
        use crate::engine::search::Search;
        use crate::api::Api;
    }

    pub mod lp {
        pub struct Lp;

        use crate::engine::policy::Policy;
        use crate::engine::domain::Domain;
        use crate::engine::presolve::Presolve;
        use crate::engine::search::Search;
        use crate::api::Api;
    }

    pub mod domain {
        pub struct Domain;

        use crate::engine::policy::Policy;
        use crate::engine::lp::Lp;
        use crate::engine::cuts::Cut;
        use crate::engine::search::Search;
        use crate::api::Api;
    }

    pub mod presolve {
        pub struct Presolve;
        pub mod sub {
            pub struct Helper;
        }

        use crate::engine::policy::Policy;
        use crate::engine::lp::Lp;
        use crate::engine::domain::Domain;
        use crate::engine::presolve::sub::Helper;
        use crate::engine::cuts::Cut;
        use super::heur::Heur;
        use crate::engine::{lp::Lp as LpAlias, sym::Sym};
        use crate::engine::cert::Cert;
        use crate::engine::search::Search;
        use crate::api::Api;
    }

    pub mod cuts {
        pub struct Cut;

        impl Cut {
            pub fn new() -> Self {
                Self
            }
        }

        pub trait Separate {}

        pub fn run() {}

        use crate::engine::policy::Policy;
        use crate::engine::lp::Lp;
        use crate::engine::domain::Domain;
        use crate::engine::presolve::Presolve;
        use crate::engine::heur::Heur;
    }

    pub mod sym {
        pub struct Sym;
    }

    pub mod heur {
        pub struct Heur;

        struct InlineField {
            cut: crate::engine::cuts::Cut,
        }

        impl crate::engine::cuts::Separate for Heur {}

        fn inline_call() {
            crate::engine::cuts::run();
            super::cuts::run();
        }

        fn inline_assoc_and_pattern() {
            let crate::engine::cuts::Cut = crate::engine::cuts::Cut::new();
        }

        fn inline_upward(_: &crate::api::Api) {}

        fn inline_allowed(_: &crate::engine::lp::Lp, _: &crate::engine::heur::Heur) {
            let _ = crate::engine::policy::Policy;
        }

        macro_rules! call_cuts {
            () => {
                crate::engine::cuts::run()
            };
        }

        fn inline_from_macro() {
            call_cuts!();
        }
    }

    pub mod cert {
        pub struct Cert;
    }

    pub mod search {
        pub struct Search;

        use crate::engine::policy::Policy;
        use crate::engine::lp::Lp;
        use crate::engine::domain::Domain;
        use crate::engine::presolve::Presolve;
        use crate::engine::cuts::Cut;
        use crate::engine::sym::Sym;
        use crate::engine::heur::Heur;
        use crate::engine::cert::Cert;
        use crate::api::Api;
    }

    pub mod rogue_engine {}
}

mod api {
    pub struct Api;

    use crate::engine::policy::Policy;
    use crate::engine::lp::Lp;
    use crate::engine::domain::Domain;
    use crate::engine::presolve::Presolve;
    use crate::engine::cuts::Cut;
    use crate::engine::sym::Sym;
    use crate::engine::heur::Heur;
    use crate::engine::cert::Cert;
    use crate::engine::search::Search;
}

mod rogue_root {}

fn main() {}
