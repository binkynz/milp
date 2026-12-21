//! Internal dev-only testkit providing a shared exact brute-force oracle, deterministic
//! [`SplitMix64`] PRNG, environment-driven `proptest` runner configuration, and declarative
//! model/contract macros.

#![warn(missing_docs)]

pub mod diverse;
pub mod oracle;
pub mod prng;

pub use prng::SplitMix64;

/// Builds a `proptest` runner configuration honoring `PROPTEST_CASES` and `MILP_PROPTEST_PERSIST`.
///
/// By default, failure persistence is disabled so local runs stay free of opaque regression files;
/// set `MILP_PROPTEST_PERSIST=1` (e.g. in scheduled stress jobs) to enable default persistence.
#[must_use]
pub fn proptest_config(default_cases: u32) -> proptest::test_runner::Config {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default_cases);
    let persist = std::env::var("MILP_PROPTEST_PERSIST")
        .map(|v| v == "1")
        .unwrap_or(false);
    let mut cfg = proptest::test_runner::Config {
        cases,
        ..proptest::test_runner::Config::default()
    };
    if !persist {
        cfg.failure_persistence = None;
    }
    cfg
}

/// Concise declarative builder for small `milp_core::problem::Problem` test fixtures.
///
/// # Example
///
/// ```
/// let prob = milp_testkit::test_model! {
///     vars: {
///         x: bin,
///         y: int(0, 3),
///         z: cont(0, 2),
///     },
///     rows: [
///         [(x, 1), (y, 1)] <= 3,
///         [(y, 1), (z, -1)] >= 0,
///         [(x, 2), (z, 1)] == 2,
///     ],
///     obj: min [(x, 3), (y, -1), (z, 2)],
/// };
/// assert_eq!(prob.columns().len(), 3);
/// ```
#[macro_export]
macro_rules! test_model {
    (
        vars: { $( $var:ident : $kind:ident $( ( $lo:expr , $hi:expr ) )? ),* $(,)? },
        rows: [ $( [ $( ($rc:ident, $rv:expr) ),* $(,)? ] $op:tt $rhs:expr ),* $(,)? ],
        obj: $sense:ident [ $( ($oc:ident, $ov:expr) ),* $(,)? ] $(,)?
    ) => {{
        let mut _builder = ::milp_core::problem::builder::Builder::new();
        $(
            let $var = $crate::test_model!(@var _builder, $kind $( ( $lo , $hi ) )? );
        )*
        let mut _row_idx: u32 = 0;
        $(
            let _origin = ::milp_core::problem::constraint::Origin::Model(
                ::milp_core::problem::constraint::Tag::new(_row_idx),
            );
            let _range = $crate::test_model!(@range $op $rhs);
            let _terms = vec![ $( ($rc, i64::from($rv)) ),* ];
            match _builder.add_linear_domain(_terms, _range, _origin) {
                Ok(_) => {}
                Err(_err) => {
                    unreachable!("test_model! row {} rejected: {_err}", _row_idx);
                }
            }
            _row_idx = _row_idx.saturating_add(1);
        )*
        let _sense = $crate::test_model!(@sense $sense);
        let _obj_terms = vec![ $( ($oc, i64::from($ov)) ),* ];
        match _builder.add_level(
            _sense,
            _obj_terms,
            0_i64,
            ::milp_core::problem::objective::HoldRule::exact(),
        ) {
            Ok(_) => {}
            Err(_err) => {
                unreachable!("test_model! objective rejected: {_err}");
            }
        }
        match _builder.build() {
            Ok(_prob) => _prob,
            Err(_err) => unreachable!("test_model! build failed: {_err}"),
        }
    }};

    (@var $builder:ident, bin) => {{
        match $builder.add_binary() {
            Ok(_id) => _id,
            Err(_err) => unreachable!("test_model! binary var rejected: {_err}"),
        }
    }};
    (@var $builder:ident, int ( $lo:expr , $hi:expr )) => {{
        match $builder.add_integer($lo, $hi) {
            Ok(_id) => _id,
            Err(_err) => unreachable!("test_model! integer var rejected: {_err}"),
        }
    }};
    (@var $builder:ident, cont ( $lo:expr , $hi:expr )) => {{
        match $builder.add_continuous($lo, $hi) {
            Ok(_id) => _id,
            Err(_err) => unreachable!("test_model! continuous var rejected: {_err}"),
        }
    }};

    (@range <= $rhs:expr) => { ::milp_core::domain::Range::AtMost($rhs) };
    (@range >= $rhs:expr) => { ::milp_core::domain::Range::AtLeast($rhs) };
    (@range == $rhs:expr) => { ::milp_core::domain::Range::Equal($rhs) };

    (@sense min) => { ::milp_core::problem::objective::Sense::Minimize };
    (@sense max) => { ::milp_core::problem::objective::Sense::Maximize };
}

/// Generates a minimal deterministic contract-test harness module for a solver component.
///
/// Expands to a `#[cfg(test)]` module registering caller-supplied invariance checks under a
/// uniform naming scheme.
#[macro_export]
macro_rules! contract_suite {
    (
        $suite_name:ident {
            $( $check_name:ident : $check_body:block ),* $(,)?
        }
    ) => {
        #[cfg(test)]
        mod $suite_name {
            #[allow(unused_imports)]
            use super::*;
            $(
                #[test]
                fn $check_name() $check_body
            )*
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::{SplitMix64, proptest_config};

    #[test]
    fn splitmix_is_deterministic_and_bounded() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
            let v = a.range_i64(-3, 5);
            let _ = b.range_i64(-3, 5);
            assert!((-3..=5).contains(&v));
            let u = a.range_usize(2, 9);
            let _ = b.range_usize(2, 9);
            assert!((2..=9).contains(&u));
        }
        let mut buf = [0_u8; 17];
        a.fill_bytes(&mut buf);
        assert!(buf.iter().any(|&x| x != 0));
    }

    #[test]
    fn proptest_config_sets_cases_and_disables_persistence_by_default() {
        let cfg = proptest_config(19);
        assert!(cfg.cases > 0);
        if std::env::var("MILP_PROPTEST_PERSIST").as_deref() != Ok("1") {
            assert!(cfg.failure_persistence.is_none());
        }
    }

    #[test]
    fn test_model_macro_builds_valid_problem() {
        let prob = crate::test_model! {
            vars: {
                x: bin,
                y: int(0, 4),
                z: cont(0, 2),
            },
            rows: [
                [(x, 1), (y, 1)] <= 4,
                [(y, 1), (z, -1)] >= 0,
                [(x, 2), (z, 1)] == 2,
            ],
            obj: min [(x, 3), (y, -1), (z, 2)],
        };
        assert_eq!(prob.columns().len(), 3);
        assert_eq!(prob.constraints().len(), 3);
        assert_eq!(prob.objectives().levels().count(), 1);
    }

    crate::contract_suite!(sample_contract {
        smoke_check: {
            assert_eq!(1 + 1, 2);
        }
    });
}
