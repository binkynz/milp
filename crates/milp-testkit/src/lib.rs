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

    crate::contract_suite!(sample_contract {
        smoke_check: {
            assert_eq!(1 + 1, 2);
        }
    });
}
