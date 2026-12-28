// compile-flags: --crate-name milp_simplex
#![allow(dead_code, unused_imports, orphan_free_fn)]

mod error {
    pub struct Error;
}

mod counter {
    pub struct Counter;
    use crate::error::Error;
}

mod slot {
    pub struct Slot;
    use crate::counter::Counter;
    use crate::error::Error;
}

mod policy {
    pub struct Policy;
    use crate::slot::Slot;
}

mod model {
    pub struct Model;
    use crate::policy::Policy;
    use crate::cert::Cert;
}

mod cert {
    pub struct Cert;
    use crate::engine::bound::Bound;
    use crate::model::Model;
}

mod outcome {
    pub struct Outcome;
    use crate::cert::Cert;
}

mod solve {
    pub struct Solve;
    use crate::outcome::Outcome;
    use crate::engine::crossover::Crossover;
    use crate::engine::sifting::Sifting;
}

mod session {
    pub struct Session;
    use crate::solve::Solve;
}

mod engine {
    pub mod scale {
        pub struct Scale;
        use crate::model::Model;
        use crate::engine::bound::Bound;
    }

    pub mod bound {
        pub struct Bound;
        use crate::engine::scale::Scale;
    }

    pub mod factor {
        pub struct Factor;
        use crate::engine::bound::Bound;
    }

    pub mod state {
        pub struct State;
        use crate::engine::factor::Factor;
    }

    pub mod kernel {
        pub struct Kernel;
        use crate::engine::state::State;
    }

    pub mod phase {
        pub struct Phase;
        use crate::engine::kernel::Kernel;
        use crate::cert::Cert;
    }

    pub mod presolve {
        pub struct Presolve;
        use crate::cert::Cert;
        use crate::engine::phase::Phase;
    }

    pub mod primal {
        pub struct Primal;
        use crate::engine::phase::Phase;
        use crate::engine::dual::Dual;
        use crate::engine::barrier::Barrier;
        use crate::outcome::Outcome;

        fn inline_lateral(_: &crate::engine::dual::Dual) {}
    }

    pub mod dual {
        pub struct Dual;
        use crate::engine::primal::Primal;
        use crate::engine::phase::Phase;
    }

    pub mod barrier {
        pub struct Barrier;
        use crate::engine::dual::Dual;
    }

    pub mod crossover {
        pub struct Crossover;
        use crate::engine::primal::Primal;
        use crate::engine::dual::Dual;
        use crate::engine::barrier::Barrier;
        use crate::engine::sifting::Sifting;
    }

    pub mod sifting {
        pub struct Sifting;
        use crate::engine::dual::Dual;
        use crate::engine::crossover::Crossover;
    }

    pub mod rogue_engine {}
}

mod rogue_root {}

fn main() {}
