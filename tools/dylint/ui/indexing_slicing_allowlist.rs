// compile-flags: --crate-name idx_check
#![allow(dead_code)]

mod kernel {
    #[expect(clippy::indexing_slicing)]
    pub fn ok_kernel(slice: &[u32]) -> u32 {
        slice[0]
    }

    pub mod sub {
        #[allow(clippy::indexing_slicing)]
        pub fn ok_nested_kernel(slice: &[u32]) -> u32 {
            slice[0]
        }
    }
}

mod other {
    #[expect(clippy::indexing_slicing)]
    pub fn bad_expect(slice: &[u32]) -> u32 {
        slice[0]
    }

    #[allow(clippy::indexing_slicing)]
    pub fn bad_allow(slice: &[u32]) -> u32 {
        slice[0]
    }

    #[cfg_attr(unix, expect(clippy::indexing_slicing))]
    pub fn bad_cfg_attr(slice: &[u32]) -> u32 {
        slice[0]
    }

    #[cfg(test)]
    mod tests {
        #[expect(clippy::indexing_slicing)]
        pub fn ok_in_test(slice: &[u32]) -> u32 {
            slice[0]
        }
    }
}

fn main() {}
