#![allow(dead_code)]

mod error {
    pub struct Error;
}

mod state {
    pub enum Status {
        AtLower,
        AtUpper,
    }

    impl Status {
        pub fn own_method(self) -> bool {
            matches!(self, Status::AtLower)
        }
    }

    pub fn same_module(status: Status) -> bool {
        status.own_method()
    }

    pub mod sub {
        use super::Status;

        pub fn child_module(status: Status) -> bool {
            status.own_method()
        }
    }
}

mod model {
    pub struct Model;
}

mod other {
    use crate::error::Error;
    use crate::model::Model;
    use crate::state::Status;

    fn orphan_private(status: Status, tol: f64) -> f64 {
        let _ = status;
        tol
    }

    pub(super) fn orphan_with_error(status: Status) -> Result<bool, Error> {
        Ok(status.own_method())
    }

    pub fn orphan_pub_return(flag: bool) -> Status {
        if flag {
            Status::AtLower
        } else {
            Status::AtUpper
        }
    }

    pub fn cohesive_cross_module(model: &Model, status: Status) -> bool {
        let _ = model;
        status.own_method()
    }
}

fn main() {}
