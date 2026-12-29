#![allow(dead_code)]

pub struct AllPub {
    pub alpha: u32,
    pub beta: u32,
}

struct AllPrivate {
    alpha: u32,
    beta: u32,
}

struct SingleField {
    pub alpha: u32,
}

struct Unit;

struct MixedNamed {
    pub alpha: u32,
    beta: u32,
}

struct MixedCrate {
    pub alpha: u32,
    pub(crate) beta: u32,
}

struct MixedTuple(pub u32, u32);

mod outer {
    pub mod inner {
        pub struct AllCrate {
            pub(crate) alpha: u32,
            pub(crate) beta: u32,
        }

        pub struct AllSuper {
            pub(super) alpha: u32,
            pub(super) beta: u32,
        }

        pub struct MixedCratePrivate {
            pub(crate) alpha: u32,
            beta: u32,
        }

        pub struct MixedSuperPrivate {
            pub(super) alpha: u32,
            beta: u32,
        }

        pub struct MixedCrateSuper {
            pub(crate) alpha: u32,
            pub(super) beta: u32,
        }

        pub struct MixedCratePrivateTuple(pub(crate) u32, u32);
    }
}

macro_rules! mixed_struct {
    ($name:ident) => {
        struct $name {
            pub alpha: u32,
            beta: u32,
        }
    };
}

mixed_struct!(FromMacro);

fn main() {}
