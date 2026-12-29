// compile-flags: --crate-name exact_zone
#![allow(dead_code)]

mod codec_a {
    pub struct CodecA(pub f64);

    impl CodecA {
        pub fn to_float(&self) -> f64 {
            self.0 * 1.0 + 0.5
        }
    }

    pub fn helper(a: &CodecA) -> f64 {
        a.to_float() + 2.0
    }
}

mod codec_b {
    pub struct CodecB(pub i128);

    impl CodecB {
        pub fn as_f32(&self) -> f32 {
            0.0 + 1.0
        }
    }
}

mod core_math {
    use crate::codec_a::CodecA;
    use crate::codec_b::CodecB;

    pub fn ok_decode_from_float(x: f64) -> Option<i64> {
        let _ = x;
        Some(1)
    }

    pub fn bad_literal() -> i64 {
        let _ = 1.5;
        0
    }

    pub fn bad_return_type() -> f64 {
        1.5
    }

    pub fn bad_arith(a: f64, b: f64) -> Option<i64> {
        let _ = a + b;
        None
    }

    pub fn bad_assign_op(mut a: f64, b: f64) {
        a += b;
        let _ = a;
    }

    pub fn bad_neg(a: f64) {
        let _ = -a;
    }

    pub fn bad_method_call(a: &CodecA) {
        let _ = a.to_float();
    }

    pub fn bad_fn_path(bs: &[CodecB]) {
        let _ = bs.first().map(CodecB::as_f32);
    }

    pub fn bad_cast(x: i32) {
        let _ = x as f64;
    }

    pub fn bad_const() {
        let _ = f64::INFINITY;
    }

    pub fn bad_cmp(a: f64, b: f64) -> bool {
        a < b
    }

    pub fn bad_closure(x: f64) {
        let _f = || x;
    }

    pub fn bad_indirect_call(f: fn() -> f64) {
        let _ = f();
    }

    pub struct BadMethods;
    impl BadMethods {
        pub fn bad_opt_method(&self) -> Option<f64> {
            None
        }
    }

    pub trait BadTrait {
        fn bad_ref_method(&self) -> &f64;
    }

    macro_rules! from_macro {
        () => {
            1.5
        };
    }

    pub fn ok_macro_float() {
        let _ = from_macro!();
    }

    mod inner {
        mod codec_a {
            pub fn bad_nested_same_name() -> f64 {
                1.0
            }
        }
    }

    #[cfg(test)]
    mod tests {
        pub fn allowed_in_test(a: f64) -> f64 {
            a + 1.0
        }
    }
}

mod codec {
    pub mod nested_ok {
        pub fn ok_nested(x: f64) -> f64 {
            x + 1.0
        }
    }

    pub mod other {
        pub fn bad_sibling(x: f64) -> f64 {
            x + 1.0
        }
    }
}

fn main() {}
