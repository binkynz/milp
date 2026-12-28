// compile-flags: --crate-name milp_format --test
#![allow(dead_code, unused_imports, foreign_free_fn, orphan_free_fn)]

mod error {}
mod limit {}
mod mps {}
mod sol {}
mod vipr {}

#[cfg(test)]
mod tests {
    #[test]
    fn ok() {}
}
