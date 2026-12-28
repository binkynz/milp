// compile-flags: --crate-name other_crate
#![allow(dead_code, unused_imports, orphan_free_fn)]

mod engine {
    pub mod policy {
        use crate::engine::search::Search;
        pub struct Policy;

        fn inline(_: &crate::engine::search::Search) {}
    }

    pub mod search {
        pub struct Search;
    }
}

fn main() {}
