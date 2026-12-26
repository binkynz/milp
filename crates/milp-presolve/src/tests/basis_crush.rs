//! Properties of basis crushing over real multi-rule presolve pipelines.

use std::collections::BTreeSet;

use proptest::prelude::*;
use proptest::strategy::ValueTree as _;

use milp_core::space::coord;
use milp_core::{domain, problem};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use super::forward_map;
use crate::postsolve;

struct Relaxation {
    model: model::Model,
    lowered: direct::LoweredModel,
}

impl Relaxation {
    /// The relaxation of `prob`, or `None` when a row is out of reach of the column boxes, as an
    /// interrupted presolve may leave one: the lowering refuses it, so there is no basis to seek.
    fn of(prob: &problem::Problem) -> Option<Self> {
        let model = model::Model::from_problem(prob).expect("kernel model");
        match direct::lower_kernel_model(&model) {
            Ok(lowered) => Some(Self { model, lowered }),
            Err(error) => {
                let reached = model.linear_rows().iter().enumerate().all(|(slot, row)| {
                    let (least, most) =
                        model
                            .linear_terms(slot)
                            .iter()
                            .fold((0, 0), |(least, most), term| {
                                let spec = model.columns().get(term.column.slot()).expect("column");
                                let at = |side: domain::Endpoint| {
                                    term.coeff * side.finite().expect("boxed column")
                                };
                                let (x, y) = (at(spec.lower), at(spec.upper));
                                (least + x.min(y), most + x.max(y))
                            });
                    let (lower, upper) = row.range.bounds();
                    lower.is_none_or(|lower| lower <= most)
                        && upper.is_none_or(|upper| least <= upper)
                });
                assert!(!reached, "every row is in reach, yet: {error}");
                None
            }
        }
    }

    /// The basis a solve ends on, whatever its outcome.
    fn solved(&self, weights: basis::CaptureWeights) -> basis::BasisState {
        let pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_kernel_model(&self.model, pol).expect("session");
        lp.solve(
            session::LpRequest::from_policy(&pol),
            None,
            &mut super::test_clock(),
        )
        .expect("solve");
        lp.capture_basis(weights)
    }

    fn capture(&self, state: &basis::BasisState) -> postsolve::ProblemBasis {
        postsolve::ProblemBasis::capture(state, &self.model, &self.lowered).expect("capture")
    }

    fn lower(&self, image: &postsolve::ProblemBasis) -> postsolve::LpBasis {
        image.lower(&self.model, &self.lowered).expect("lower")
    }
}

/// Statuses of `state` in variable order, read without going through [`postsolve::ProblemBasis`].
fn read_back(state: &basis::BasisState, at: &Relaxation) -> Vec<basis::BasisStatus> {
    let linear = at.lowered.linear_row_map.iter().enumerate();
    let cards = at.lowered.card_row_map.iter().enumerate();
    let mut rows: Vec<_> = linear
        .map(|(slot, row)| (row, model::ConstraintSlot::Linear(slot)))
        .chain(cards.map(|(slot, row)| (row, model::ConstraintSlot::Cardinality(slot))))
        .filter_map(|(row, slot)| row.map(|row| (row, slot)))
        .collect();
    rows.sort_by_key(|&(row, _)| row);
    at.model
        .columns()
        .iter()
        .map(|spec| state.column_basis_status(&at.lowered, spec.id))
        .chain(
            rows.into_iter()
                .map(|(_, slot)| state.constraint_basis_status(&at.lowered, slot)),
        )
        .collect::<Option<_>>()
        .expect("status of every variable")
}

fn basics(statuses: &[basis::BasisStatus]) -> usize {
    statuses.iter().filter(|s| s.is_basic()).count()
}

/// What a snapshot constructor demands of statuses and weights.
fn assert_loadable(lp: &postsolve::LpBasis, at: &Relaxation) {
    let cols = usize::try_from(at.lowered.simplex_model.columns()).expect("columns");
    let rows = usize::try_from(at.lowered.simplex_model.rows()).expect("rows");
    assert_eq!((lp.columns(), lp.rows()), (cols, rows));
    assert_eq!(lp.statuses().len(), cols + rows);
    assert_eq!(basics(lp.statuses()), rows);
    if let Some(weights) = lp.weights() {
        assert_eq!(weights.len(), rows);
        assert!(
            weights
                .iter()
                .all(|w| (1e-4..=2.0_f64.powi(1_000)).contains(w))
        );
    }
}

/// Checks that every survivor kept its status and every synthesized constraint is basic.
fn assert_renamed(
    fwd: &postsolve::ForwardMap,
    from: &postsolve::ProblemBasis,
    to: &postsolve::ProblemBasis,
) {
    assert_eq!(to.columns().len(), fwd.reduced_cols());
    assert_eq!(to.constraints().len(), fwd.reduced_rows());
    assert_eq!(to.has_weights(), from.has_weights());
    for (slot, status) in (0_u32..).zip(from.columns()) {
        if let Some(red) = fwd.col(coord::OrigCol::new(slot)).expect("column") {
            assert_eq!(to.columns().get(red.slot()), Some(status));
        }
    }
    let mut synthesized: BTreeSet<_> = (0..fwd.reduced_rows()).collect();
    for (slot, status) in (0_u32..).zip(from.constraints()) {
        if let Some(red) = fwd.row(coord::OrigRow::new(slot)).expect("constraint") {
            assert_eq!(to.constraints().get(red.slot()), Some(status));
            synthesized.remove(&red.slot());
        }
    }
    for slot in synthesized {
        assert!(to.constraints().get(slot).expect("synthesized").is_basic());
    }
}

fn captured_with(keep: bool) -> basis::CaptureWeights {
    if keep {
        basis::CaptureWeights::Include
    } else {
        basis::CaptureWeights::Omit
    }
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn crushed_bases_fit_the_reduced_relaxation(
        spec in forward_map::arb_model(),
        setup in forward_map::arb_setup(),
        keep in any::<bool>(),
    ) {
        let prob = spec.to_problem().expect("valid model");
        let orig = Relaxation::of(&prob).expect("original relaxation");
        let image = orig.capture(&orig.solved(captured_with(keep)));
        for setup in [forward_map::FULL, setup] {
            let Some((red, _, fwd)) = forward_map::checked_pass(&prob, setup) else {
                continue;
            };
            let crushed = fwd.crush_basis(&image).expect("crush");
            assert_renamed(&fwd, &image, &crushed);
            if let Some(red) = Relaxation::of(&red) {
                assert_loadable(&red.lower(&crushed), &red);
            }
        }
    }

    #[test]
    fn chained_crushes_agree_with_the_composed_map(
        spec in forward_map::arb_model(),
        first in forward_map::arb_setup(),
        second in forward_map::arb_setup(),
        keep in any::<bool>(),
    ) {
        let prob = spec.to_problem().expect("valid model");
        let Some((red1, _, fwd1)) = forward_map::checked_pass(&prob, first) else {
            return Ok(());
        };
        let Some((red2, _, fwd2)) = forward_map::checked_pass(&red1, second) else {
            return Ok(());
        };
        let orig = Relaxation::of(&prob).expect("original relaxation");
        let image = orig.capture(&orig.solved(captured_with(keep)));
        let chained = fwd2
            .crush_basis(&fwd1.crush_basis(&image).expect("first"))
            .expect("second");
        let both = fwd1.compose(&fwd2).expect("compose");
        let direct = both.crush_basis(&image).expect("composed");
        prop_assert_eq!(&chained, &direct);
        if let Some(red) = Relaxation::of(&red2) {
            prop_assert_eq!(red.lower(&chained), red.lower(&direct));
        }
    }

    #[test]
    fn the_identity_map_round_trips_a_solved_basis(
        spec in forward_map::arb_model(),
        keep in any::<bool>(),
    ) {
        let prob = spec.to_problem().expect("valid model");
        let orig = Relaxation::of(&prob).expect("original relaxation");
        let state = orig.solved(captured_with(keep));
        let image = orig.capture(&state);
        let same = postsolve::ForwardMap::identity(
            prob.columns().len(),
            prob.constraints().len(),
        )
        .expect("identity");
        let crushed = same.crush_basis(&image).expect("crush");
        prop_assert_eq!(&crushed, &image);
        let lp = orig.lower(&crushed);
        assert_loadable(&lp, &orig);
        prop_assert_eq!(lp.statuses(), read_back(&state, &orig));
        prop_assert_eq!(lp.weights(), state.snapshot.carried_weights());
    }

    #[test]
    fn foreign_shapes_are_rejected(
        spec in forward_map::arb_model(),
        setup in forward_map::arb_setup(),
        extra in (0_usize..=2, 0_usize..=2),
    ) {
        let prob = spec.to_problem().expect("valid model");
        let orig = Relaxation::of(&prob).expect("original relaxation");
        let state = orig.solved(basis::CaptureWeights::Include);
        let image = orig.capture(&state);
        let (cols, rows) = (prob.columns().len(), prob.constraints().len());
        if extra != (0, 0) {
            let wider = postsolve::ForwardMap::identity(cols + extra.0, rows + extra.1)
                .expect("identity");
            let error = wider.crush_basis(&image).expect_err("foreign map");
            prop_assert_eq!(error.at(), "postsolve::forward::carry_shape");
        }
        let Some((red, _, fwd)) = forward_map::checked_pass(&prob, setup) else {
            return Ok(());
        };
        if (fwd.reduced_cols(), fwd.reduced_rows()) == (cols, rows) {
            return Ok(());
        }
        let Some(red) = Relaxation::of(&red) else {
            return Ok(());
        };
        image.lower(&red.model, &red.lowered).expect_err("uncrushed basis");
        if red.lowered.simplex_model.columns() != orig.lowered.simplex_model.columns()
            || red.lowered.simplex_model.rows() != orig.lowered.simplex_model.rows()
        {
            postsolve::ProblemBasis::capture(&state, &red.model, &red.lowered)
                .expect_err("foreign state");
        }
    }
}

/// The properties above are only worth their name if the pipelines reach every kind of repair.
#[test]
fn generated_pipelines_reach_every_repair() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let mut seen = BTreeSet::new();
    let (mut reduced, mut without_relaxation) = (0, 0);
    for _ in 0..400 {
        let spec = forward_map::arb_model()
            .new_tree(&mut runner)
            .expect("tree")
            .current();
        let setup = forward_map::arb_setup()
            .new_tree(&mut runner)
            .expect("tree")
            .current();
        let prob = spec.to_problem().expect("valid model");
        let orig = Relaxation::of(&prob).expect("original relaxation");
        let image = orig.capture(&orig.solved(basis::CaptureWeights::Include));
        if image.has_weights() {
            seen.insert("weighted");
        }
        for setup in [forward_map::FULL, setup] {
            let Some((red, _, fwd)) = forward_map::checked_pass(&prob, setup) else {
                continue;
            };
            reduced += 1;
            let Some(red) = Relaxation::of(&red) else {
                without_relaxation += 1;
                continue;
            };
            let crushed = fwd.crush_basis(&image).expect("crush");
            let mapped = (0_u32..)
                .take(fwd.orig_rows())
                .filter_map(|slot| fwd.row(coord::OrigRow::new(slot)).expect("row"))
                .count();
            if mapped < fwd.reduced_rows() {
                seen.insert("synthesized row");
            }
            if red.model.num_cardinalities() > 0 {
                seen.insert("cardinality row");
            }
            if red.model.num_indicators() > 0 {
                seen.insert("indicator without a row");
            }
            let lp = red.lower(&crushed);
            let rowless = crushed.constraints().len() - lp.rows();
            let carried = basics(crushed.columns()) + basics(crushed.constraints()) - rowless;
            seen.insert(match carried.cmp(&lp.rows()) {
                std::cmp::Ordering::Less => "too few basics",
                std::cmp::Ordering::Equal => "balanced",
                std::cmp::Ordering::Greater => "too many basics",
            });
        }
    }
    assert!(
        without_relaxation * 20 < reduced,
        "{without_relaxation} of {reduced} without a relaxation"
    );
    for wanted in [
        "weighted",
        "synthesized row",
        "cardinality row",
        "indicator without a row",
        "too few basics",
        "balanced",
        "too many basics",
    ] {
        assert!(seen.contains(wanted), "{wanted} missing from {seen:?}");
    }
}
