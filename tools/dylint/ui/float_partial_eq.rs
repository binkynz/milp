#![allow(dead_code)]

#[derive(PartialEq)]
struct Direct {
    x: f64,
}

#[derive(PartialEq)]
struct InVec {
    xs: Vec<f64>,
}

#[derive(PartialEq)]
enum FloatEnum {
    Value(f32),
}

struct Finite(f64);

impl PartialEq for Finite {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}

#[derive(PartialEq)]
struct Policy {
    tol: Finite,
}

#[cfg(test)]
mod tests {
    #[derive(PartialEq)]
    struct TestOnly {
        x: f64,
    }
}

fn main() {}
