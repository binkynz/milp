// compile-flags: --crate-name layered_strict --test
#![allow(dead_code)]

mod engine {
    pub mod base {
        #[cfg(test)]
        mod tests {
            use crate::api::Api;
            fn _ok(_: &crate::api::Api) {}
        }
    }
    pub mod mid_a {}
    pub mod mid_b {}
    pub mod top {}

    #[cfg(test)]
    mod engine_tests {}
}

mod api {
    pub struct Api;
}

#[cfg(test)]
mod root_tests {}
