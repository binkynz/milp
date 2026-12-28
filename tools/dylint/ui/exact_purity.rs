// compile-flags: --crate-name milp_exact
#![allow(dead_code)]

mod dyadic {
    pub struct Dyadic(pub f64);

    impl Dyadic {
        pub fn to_f64(&self) -> f64 {
            self.0 * 1.0 + 0.5
        }
    }

    pub fn helper(d: &Dyadic) -> f64 {
        d.to_f64() + 2.0
    }
}

mod wide {
    pub struct Wide(pub i128);

    impl Wide {
        pub fn to_f64(&self) -> f64 {
            0.0 + 1.0
        }
    }
}

mod value {
    use crate::wide::Wide;

    pub fn bad_literal() -> f64 {
        1.5
    }

    pub fn bad_arith(a: f64, b: f64) -> f64 {
        a + b
    }

    pub fn bad_neg(a: f64) -> f64 {
        -a
    }

    pub fn bad_call(w: &Wide) -> f64 {
        w.to_f64()
    }

    pub fn bad_fn_path(ws: &[Wide]) -> Option<f64> {
        ws.first().map(Wide::to_f64)
    }

    pub fn to_f64(x: i64) -> i64 {
        x
    }

    #[cfg(test)]
    mod tests {
        pub fn allowed_in_test(a: f64) -> f64 {
            a + 1.0
        }
    }
}

fn main() {}
