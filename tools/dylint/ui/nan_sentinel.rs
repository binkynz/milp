// compile-flags: --crate-name nan_check
#![allow(dead_code)]

mod allowed {
    pub fn ieee_max(a: f64, b: f64) -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else if a.total_cmp(&b).is_ge() {
            a
        } else {
            b
        }
    }
}

mod denied {
    pub fn bad_f64() -> f64 {
        f64::NAN
    }

    pub fn bad_f32() -> f32 {
        f32::NAN
    }

    #[cfg(test)]
    mod tests {
        pub fn ok_in_test() -> f64 {
            f64::NAN
        }
    }
}

fn main() {}
