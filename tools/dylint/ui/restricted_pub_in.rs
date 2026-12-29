#![allow(dead_code)]

mod outer {
    pub mod inner {
        pub(super) fn ok_super() {}
        pub(crate) fn ok_crate() {}
        pub(self) fn ok_self() {}
        pub(in crate::outer) fn bad_item() {}

        pub struct Holder {
            pub(in crate::outer) field: u32,
        }

        impl Holder {
            pub(in crate::outer) fn bad_method(&self) {}
        }

        #[cfg(test)]
        mod tests {
            pub(in crate::outer) fn ok_in_test() {}
        }
    }
}

fn main() {}
