// compile-flags: --crate-name unconfigured_crate
#![allow(dead_code)]

mod alpha {
    pub struct Alpha;
}

mod beta {
    use crate::alpha::Alpha;
    pub struct Beta(Alpha);
}

fn main() {}
