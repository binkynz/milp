//! Internal dev-only testkit providing a shared exact brute-force oracle, deterministic
//! [`SplitMix64`] PRNG, environment-driven `proptest` runner configuration, and declarative
//! model macro.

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
/// Rows and objective accept either algebraic linear expressions (`2 * x - y + z <= 3`,
/// `min 3 * x - y + 2 * z`) or tuple lists (`[(x, 2), (y, -1), (z, 1)] <= 3`,
/// `min [(x, 3), (y, -1), (z, 2)]`).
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
///         x + y <= 3,
///         y - z >= 0,
///         2 * x + z == 2,
///     ],
///     obj: min 3 * x - y + 2 * z,
/// };
/// assert_eq!(prob.columns().len(), 3);
/// ```
#[macro_export]
macro_rules! test_model {
    (
        vars: { $( $var:ident : $kind:ident $( ( $lo:expr , $hi:expr ) )? ),* $(,)? },
        rows: [ $($rows:tt)* ],
        obj: $sense:ident $($obj:tt)+
    ) => {{
        let mut _builder = ::milp_core::problem::builder::Builder::new();
        $(
            let $var = $crate::test_model!(@var _builder, $kind $( ( $lo , $hi ) )? );
        )*
        let mut _row_idx: u32 = 0;
        $crate::test_model!(@rows _builder, _row_idx ; $($rows)*);
        let _sense = $crate::test_model!(@sense $sense);
        let _obj_terms: ::std::vec::Vec<(::milp_core::problem::column::Id, i64)> =
            $crate::test_model!(@obj_start [] ; $($obj)+);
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

    (@rows $builder:ident, $row_idx:ident ; ) => {};
    (@rows $builder:ident, $row_idx:ident ; , $($rest:tt)*) => {
        $crate::test_model!(@rows $builder, $row_idx ; $($rest)*);
    };
    (@rows $builder:ident, $row_idx:ident ; [ $( ($rc:ident, $rv:expr) ),* $(,)? ] $op:tt $rhs:expr $(, $($rest:tt)*)?) => {
        let _terms = vec![ $( ($rc, i64::from($rv)) ),* ];
        let _range = $crate::test_model!(@range $op $rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
        $( $crate::test_model!(@rows $builder, $row_idx ; $($rest)*); )?
    };
    (@rows $builder:ident, $row_idx:ident ; $($rest:tt)+) => {
        $crate::test_model!(@row_start $builder, $row_idx, [] ; $($rest)+);
    };

    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; - $coeff:literal * $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, -i64::from($coeff)), ] ; $($rest)+);
    };
    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; - $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, -1_i64), ] ; $($rest)+);
    };
    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; + $coeff:literal * $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)+);
    };
    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; + $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, 1_i64), ] ; $($rest)+);
    };
    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; $coeff:literal * $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)+);
    };
    (@row_start $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, 1_i64), ] ; $($rest)+);
    };

    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; + $coeff:literal * $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)+);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; - $coeff:literal * $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, -i64::from($coeff)), ] ; $($rest)+);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; + $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, 1_i64), ] ; $($rest)+);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; - $var:ident $($rest:tt)+) => {
        $crate::test_model!(@row_rest $builder, $row_idx, [ $($acc)* ($var, -1_i64), ] ; $($rest)+);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; <= $rhs:expr , $($rest:tt)*) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::AtMost($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
        $crate::test_model!(@rows $builder, $row_idx ; $($rest)*);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; <= $rhs:expr) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::AtMost($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; >= $rhs:expr , $($rest:tt)*) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::AtLeast($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
        $crate::test_model!(@rows $builder, $row_idx ; $($rest)*);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; >= $rhs:expr) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::AtLeast($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; == $rhs:expr , $($rest:tt)*) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::Equal($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
        $crate::test_model!(@rows $builder, $row_idx ; $($rest)*);
    };
    (@row_rest $builder:ident, $row_idx:ident, [ $($acc:tt)* ] ; == $rhs:expr) => {
        let _terms = vec![ $($acc)* ];
        let _range = ::milp_core::domain::Range::Equal($rhs);
        $crate::test_model!(@push_row $builder, $row_idx, _terms, _range);
    };

    (@push_row $builder:ident, $row_idx:ident, $terms:ident, $range:ident) => {
        let _origin = ::milp_core::problem::constraint::Origin::Model(
            ::milp_core::problem::constraint::Tag::new($row_idx),
        );
        match $builder.add_linear_domain($terms, $range, _origin) {
            Ok(_) => {}
            Err(_err) => {
                unreachable!("test_model! row {} rejected: {_err}", $row_idx);
            }
        }
        $row_idx = $row_idx.saturating_add(1);
    };

    (@obj_start [ $($acc:tt)* ] ; [ $( ($oc:ident, $ov:expr) ),* $(,)? ] $(,)?) => {
        vec![ $($acc)* $( ($oc, i64::from($ov)) ),* ]
    };
    (@obj_start [ $($acc:tt)* ] ; 0 $(,)?) => {
        vec![ $($acc)* ]
    };
    (@obj_start [ $($acc:tt)* ] ; - $coeff:literal * $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, -i64::from($coeff)), ] ; $($rest)*)
    };
    (@obj_start [ $($acc:tt)* ] ; - $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, -1_i64), ] ; $($rest)*)
    };
    (@obj_start [ $($acc:tt)* ] ; + $coeff:literal * $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)*)
    };
    (@obj_start [ $($acc:tt)* ] ; + $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, 1_i64), ] ; $($rest)*)
    };
    (@obj_start [ $($acc:tt)* ] ; $coeff:literal * $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)*)
    };
    (@obj_start [ $($acc:tt)* ] ; $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, 1_i64), ] ; $($rest)*)
    };

    (@obj_rest [ $($acc:tt)* ] ; $(,)?) => {
        vec![ $($acc)* ]
    };
    (@obj_rest [ $($acc:tt)* ] ; + $coeff:literal * $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, i64::from($coeff)), ] ; $($rest)*)
    };
    (@obj_rest [ $($acc:tt)* ] ; - $coeff:literal * $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, -i64::from($coeff)), ] ; $($rest)*)
    };
    (@obj_rest [ $($acc:tt)* ] ; + $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, 1_i64), ] ; $($rest)*)
    };
    (@obj_rest [ $($acc:tt)* ] ; - $var:ident $($rest:tt)*) => {
        $crate::test_model!(@obj_rest [ $($acc)* ($var, -1_i64), ] ; $($rest)*)
    };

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

/// Default work-cap grid for [`sweep_budget_contract`]: a spent budget, expiry inside the first
/// steps, chunk edges, and an effectively unlimited run whose doubling cannot saturate.
pub const BUDGET_SWEEP: [u64; 12] = [0, 1, 2, 4, 8, 16, 32, 64, 128, 512, 2_048, u64::MAX / 4];

/// Checks that a budgeted component stays sound and prefix-deterministic at every cap in
/// `budgets`, returning how many events the capped runs reproduced.
///
/// `run` executes the component from a fresh state under a stop cap, `verify_sound` asserts
/// whatever must hold of a possibly partial result, and `prefix_events` lists the observable
/// events of a run in order, each stamped with a cumulative work count by which it was fixed.
/// Each cap `L` runs at `L` and `2L`, and both are compared with each other and with the run at
/// the largest cap, so a component that drops its results on every expiry cannot agree with
/// itself:
///
/// - no event is stamped past the cap of its run;
/// - the events of the tighter run open those of the wider one, so a cap never fabricates or
///   reorders one (such as blacklisting an input it did not finish examining);
/// - every event of the wider run stamped within the tighter cap also occurs in the tighter run,
///   so expiry never drops one.
///
/// Stamps may be upper bounds; loose stamps only weaken the last check. A component whose choices
/// legitimately depend on the cap should return no events and rely on `verify_sound`.
///
/// # Panics
///
/// Panics when a check fails.
#[must_use = "assert that events were compared, or the prefix checks were vacuous"]
#[track_caller]
pub fn sweep_budget_contract<Out, Event>(
    budgets: &[u64],
    mut run: impl FnMut(u64) -> Out,
    mut verify_sound: impl FnMut(u64, &Out),
    mut prefix_events: impl FnMut(&Out) -> Vec<(u64, Event)>,
) -> usize
where
    Event: PartialEq + core::fmt::Debug,
{
    let mut observe = |cap: u64| {
        let out = run(cap);
        verify_sound(cap, &out);
        let events = prefix_events(&out);
        for (stamp, event) in &events {
            assert!(
                *stamp <= cap,
                "event {event:?} stamped {stamp} past its cap {cap}"
            );
        }
        (cap, events)
    };
    let Some(&largest) = budgets.iter().max() else {
        return 0;
    };
    let reference = observe(largest);
    let mut compared = 0_usize;
    for &cap in budgets {
        let tight = observe(cap);
        let wide = observe(cap.saturating_mul(2));
        assert_prefix(&tight, &wide);
        assert_prefix(&tight, &reference);
        if wide.0 <= largest {
            assert_prefix(&wide, &reference);
        }
        compared = compared.saturating_add(tight.1.len());
    }

    compared
}

/// Asserts that the capped event log `tight` holds exactly the events `wide` fixed within its cap.
#[track_caller]
fn assert_prefix<Event: PartialEq + core::fmt::Debug>(
    (cap, tight): &(u64, Vec<(u64, Event)>),
    (wide_cap, wide): &(u64, Vec<(u64, Event)>),
) {
    for (idx, (_, event)) in tight.iter().enumerate() {
        assert_eq!(
            Some(event),
            wide.get(idx).map(|(_, twin)| twin),
            "event {idx} at cap {cap} is not reproduced at cap {wide_cap}"
        );
    }
    for (stamp, event) in wide.iter().skip(tight.len()) {
        assert!(
            stamp > cap,
            "event {event:?} fixed by work {stamp} was dropped at cap {cap}"
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn splitmix_is_deterministic_and_bounded() {
        let mut a = crate::SplitMix64::new(42);
        let mut b = crate::SplitMix64::new(42);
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
        let cfg = crate::proptest_config(19);
        assert!(cfg.cases > 0);
        if std::env::var("MILP_PROPTEST_PERSIST").as_deref() != Ok("1") {
            assert!(cfg.failure_persistence.is_none());
        }
    }

    /// Scans `items`, charging each its own cost, and reports every even item it finished.
    fn scan_evens(items: &[u64], cap: u64) -> Vec<(u64, u64)> {
        let mut work = 0_u64;
        let mut found = Vec::new();
        for &item in items {
            work = work.saturating_add(item);
            if work > cap {
                break;
            }
            if item % 2 == 0 {
                found.push((work, item));
            }
        }
        found
    }

    const ITEMS: [u64; 8] = [2, 3, 4, 7, 6, 40, 9, 300];

    #[test]
    fn budget_sweep_accepts_a_prefix_deterministic_component() {
        let mut runs = Vec::new();
        let compared = crate::sweep_budget_contract(
            &crate::BUDGET_SWEEP,
            |cap| {
                runs.push(cap);
                scan_evens(&ITEMS, cap)
            },
            |_, found| assert!(found.iter().all(|(_, item)| item % 2 == 0)),
            Clone::clone,
        );
        assert!(compared >= 5, "{compared}");
        let doubled = crate::BUDGET_SWEEP
            .into_iter()
            .flat_map(|cap| [cap, cap * 2]);
        assert!(
            runs.into_iter()
                .eq([u64::MAX / 4].into_iter().chain(doubled))
        );
    }

    #[test]
    #[should_panic(expected = "was dropped at cap 4")]
    fn budget_sweep_rejects_a_result_dropped_on_expiry() {
        let _ = crate::sweep_budget_contract(
            &[4, 1_000],
            // Every expiry discards the finds, so the runs at 4 and 8 agree with each other.
            |cap| {
                let mut found = scan_evens(&ITEMS, cap);
                if cap < ITEMS.into_iter().sum() {
                    found.clear();
                }
                found
            },
            |_, _| {},
            Clone::clone,
        );
    }

    #[test]
    #[should_panic(expected = "event 0 at cap 4 is not reproduced at cap 8")]
    fn budget_sweep_rejects_a_blacklist_entry_caused_by_expiry() {
        let _ = crate::sweep_budget_contract(
            &[4],
            // Blacklists the first item it could not afford.
            |cap| ITEMS.into_iter().find(|&item| item > cap),
            |_, _| {},
            |blacklisted| blacklisted.iter().map(|&item| (0, item)).collect(),
        );
    }

    #[test]
    #[should_panic(expected = "stamped 9 past its cap 8")]
    fn budget_sweep_rejects_an_overshooting_event() {
        let _ = crate::sweep_budget_contract(
            &[8],
            |cap| cap + 1,
            |_, _| {},
            |&stamp| vec![(stamp, ())],
        );
    }

    #[test]
    #[should_panic(expected = "unsound at 2")]
    fn budget_sweep_checks_soundness_of_the_doubled_run() {
        let _ = crate::sweep_budget_contract(
            &[1],
            |cap| cap,
            |cap, _| assert_ne!(cap, 2, "unsound at {cap}"),
            |_| Vec::<(u64, ())>::new(),
        );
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

    #[test]
    fn test_model_macro_accepts_algebraic_syntax() {
        let prob = crate::test_model! {
            vars: {
                x: bin,
                y: int(0, 4),
                z: cont(0, 2),
            },
            rows: [
                x + y <= 4,
                -y + 2 * z >= -1,
                2 * x - z == 2,
                0 * x + z <= 1,
                -3 * x - 2 * y <= 0,
            ],
            obj: max x - 2 * y - z,
        };
        let legacy = crate::test_model! {
            vars: {
                x: bin,
                y: int(0, 4),
                z: cont(0, 2),
            },
            rows: [
                [(x, 1), (y, 1)] <= 4,
                [(y, -1), (z, 2)] >= -1,
                [(x, 2), (z, -1)] == 2,
                [(x, 0), (z, 1)] <= 1,
                [(x, -3), (y, -2)] <= 0,
            ],
            obj: max [(x, 1), (y, -2), (z, -1)],
        };
        assert_eq!(prob.columns().len(), 3);
        assert_eq!(prob.constraints().len(), 5);
        assert_eq!(prob.objectives().levels().count(), 1);
        assert_eq!(
            prob.constraints().linear().collect::<Vec<_>>(),
            legacy.constraints().linear().collect::<Vec<_>>(),
        );
        assert_eq!(
            prob.objectives().objectives(),
            legacy.objectives().objectives(),
        );
        assert_eq!(
            prob.objectives().levels().collect::<Vec<_>>(),
            legacy.objectives().levels().collect::<Vec<_>>(),
        );

        let leading_neg = crate::test_model! {
            vars: { x: bin, y: int(0, 4), z: cont(0, 2) },
            rows: [x <= 1],
            obj: max -3 * x + y + 2 * z,
        };
        let leading_neg_legacy = crate::test_model! {
            vars: { x: bin, y: int(0, 4), z: cont(0, 2) },
            rows: [x <= 1],
            obj: max [(x, -3), (y, 1), (z, 2)],
        };
        assert_eq!(
            leading_neg.objectives().objectives(),
            leading_neg_legacy.objectives().objectives(),
        );

        let empty_rows = crate::test_model! {
            vars: { x: bin },
            rows: [],
            obj: min -x,
        };
        let empty_rows_legacy = crate::test_model! {
            vars: { x: bin },
            rows: [],
            obj: min [(x, -1)],
        };
        assert_eq!(empty_rows.constraints().len(), 0);
        assert_eq!(
            empty_rows.objectives().objectives(),
            empty_rows_legacy.objectives().objectives(),
        );

        let zero_obj = crate::test_model! {
            vars: { x: bin },
            rows: [x <= 1],
            obj: min 0,
        };
        let zero_obj_legacy = crate::test_model! {
            vars: { x: bin },
            rows: [x <= 1],
            obj: min [],
        };
        assert_eq!(zero_obj.constraints().len(), 1);
        assert_eq!(
            zero_obj.objectives().objectives(),
            zero_obj_legacy.objectives().objectives(),
        );
    }
}
