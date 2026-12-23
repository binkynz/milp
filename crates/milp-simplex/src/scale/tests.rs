use std::sync::Arc;

use milp_core::index::Key as _;

use crate::model::{
    row, {builder, fixture},
};
use crate::policy;
use crate::session::{self, rebuilt, snapshot};
use crate::{scale, slot, solve, sparse};

impl scale::Scaling {
    pub(crate) fn equilibrated(model: &crate::model::Model) -> scale::Scaling {
        scale::Scaling::equilibrated_with(model, policy::Equilibration::default())
    }

    // A scaling whose least exponent reads `least`, as a scaling with an exponent below zero would.
    pub(crate) fn with_least(mut self, least: i32) -> scale::Scaling {
        self.matrix.least = least;
        self
    }
}

// used ∈ [0, 1] and spend ∈ [0, 10^8] linked by spend − 10^8·used ≤ 0, with spend ≥ 3·10^7, at
// cost 1 per used: the optimum is used = 0.3 with spend at its floor.
fn relief() -> (crate::model::Model, [crate::model::column::Id; 2]) {
    let mut builder = builder::Builder::new();
    let used = builder.column(fixture::bounds(0, 1)).unwrap();
    let spend = builder.column(fixture::bounds(0, 100_000_000)).unwrap();
    builder
        .row(
            fixture::terms([(spend, 1), (used, -100_000_000)]),
            row::Range::AtMost(0),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(spend, 1)]),
            row::Range::AtLeast(30_000_000),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(used, 1)])).unwrap();

    (builder.build(), [used, spend])
}

#[test]
fn a_wide_box_is_scaled_down_to_a_few_units_and_a_narrow_one_is_not() {
    let (model, [used, spend]) = relief();
    let scaling = scale::Scaling::new(&model);

    assert_eq!(scaling.column_factor(slot::Var::from(used)), 1.0);
    // 10^8 has 27 bits, so the box comes down below 2^4.
    assert_eq!(
        scaling.column_factor(slot::Var::from(spend)),
        f64::from(1 << 23)
    );
    assert_eq!(
        scaling.box_factor(slot::Var::from(spend)),
        1.0 / f64::from(1 << 23)
    );
    // The first row's column-scaled magnitudes are 2^23 and about 2^26, the second's 2^23.
    assert_eq!(scaling.exponent(slot::Row::from_slot(0)), Some(25));
    assert_eq!(scaling.exponent(slot::Row::from_slot(1)), Some(23));
}

// x0 ∈ [0, 2^width] and x1 ∈ [0, 2^40] in x0 + x1 ≤ 1.
fn wide(width: u32) -> (crate::model::Model, [slot::Var; 3]) {
    let mut builder = builder::Builder::new();
    let first = builder.column(fixture::bounds(0, 1 << width)).unwrap();
    let second = builder.column(fixture::bounds(0, 1 << 40)).unwrap();
    builder
        .row(
            fixture::terms([(first, 1), (second, 1)]),
            row::Range::AtMost(1),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(first, 1)])).unwrap();
    let model = builder.build();

    let logical = slot::Var::from_slot(2);
    (
        model,
        [slot::Var::from(first), slot::Var::from(second), logical],
    )
}

// A box of 2^46 makes the LP wide, and every column scale on it stops at 2^16. The strict
// tolerance then counts at most 2^10 of a column scale, in a structural's box and in the row's.
#[test]
fn a_wide_lp_caps_its_column_scales_and_its_strict_tolerances() {
    let (model, [first, second, logical]) = wide(46);
    let scaling = scale::Scaling::new(&model);

    assert_eq!(scaling.width(), scale::Width::Wide);
    assert_eq!(scaling.column_factor(first), f64::from(1 << 16));
    assert_eq!(scaling.column_factor(second), f64::from(1 << 16));
    assert_eq!(scaling.exponent(slot::Row::from_slot(0)), Some(16));
    assert_eq!(scaling.primal_exponent(first), 10);
    assert_eq!(scaling.primal_exponent(logical), 10);
    assert_eq!(scaling.strict(first), scale::Scaling::power(-9));
    assert_eq!(scaling.strict(logical), scale::Scaling::power(-9));
}

#[test]
fn a_narrower_lp_keeps_its_column_scales() {
    let (model, [first, second, _]) = wide(45);
    let scaling = scale::Scaling::new(&model);

    assert_eq!(scaling.width(), scale::Width::Scaled);
    assert_eq!(scaling.column_factor(first), scale::Scaling::power(32));
    assert_eq!(scaling.column_factor(second), scale::Scaling::power(32));
}

// A box of 2^14 is the first whose column scale passes 2^STRICT_COLUMN_LIMIT, and its LP is
// scaled; one unit less keeps the scale at that limit and the LP narrow.
#[test]
fn an_lp_is_scaled_once_a_column_scale_passes_the_strict_limit() {
    for (upper, width, exponent) in [
        ((1 << 14) - 1, scale::Width::Narrow, 10),
        (1 << 14, scale::Width::Scaled, 11),
    ] {
        let mut builder = builder::Builder::new();
        let column = builder.column(fixture::bounds(0, upper)).unwrap();
        builder
            .row(fixture::terms([(column, 1)]), row::Range::AtMost(1))
            .unwrap();
        let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
        let scaling = scale::Scaling::new(&builder.build());

        assert_eq!(scaling.width(), width);
        assert_eq!(
            scaling.column_factor(slot::Var::from(column)),
            scale::Scaling::power(exponent)
        );
    }
}

// A steering side stands for an infinite one, so an LP with one that would be scaled is wide
// whatever finite width a caller writes for it: its column scales stop at 2^16, and so does what
// they add to the objective's exponent. A real side of the same width leaves the LP scaled, and
// a steered LP whose boxes stay below 2^14 stays narrow, its scales within 2^10 either way.
#[test]
fn a_scaled_lp_with_a_steering_side_is_wide_whatever_its_width() {
    let upper = crate::model::column::Steering::of(
        crate::model::column::SideRole::Owned,
        crate::model::column::SideRole::Steering,
    );
    let scaling = |width: u32, steering: crate::model::column::Steering| {
        let mut builder = builder::Builder::new();
        let narrow = builder.column(fixture::bounds(0, 1)).unwrap();
        let free = builder
            .steered(fixture::bounds(0, 1 << width), steering)
            .unwrap();
        builder
            .row(
                fixture::terms([(narrow, 1), (free, 1)]),
                row::Range::AtLeast(0),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([(narrow, -1), (free, 32768)]))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let exponent = scaling.objective_exponent(&[
            (slot::Var::from(narrow), -1),
            (slot::Var::from(free), 32768),
        ]);
        (
            scaling.width(),
            scaling.column_factor(slot::Var::from(free)),
            exponent,
        )
    };

    for width in [22, 36, 53] {
        assert_eq!(
            scaling(width, upper),
            (scale::Width::Wide, scale::Scaling::power(16), 21),
            "a steering side of 2^{width}"
        );
    }
    assert_eq!(
        scaling(11, upper),
        (scale::Width::Narrow, scale::Scaling::power(8), 13)
    );
    assert_eq!(
        scaling(22, crate::model::column::Steering::NONE),
        (scale::Width::Scaled, scale::Scaling::power(19), 24)
    );
}

#[test]
fn values_reduced_costs_and_duals_of_a_scaled_column_come_back_in_model_units() {
    let (model, [used, spend]) = relief();
    let mut engine = session::Session::new(Arc::new(model), policy::SimplexPolicy::default());

    let outcome = engine
        .solve(solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(100)),
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap();

    let solve::Outcome::Optimal(view) = outcome else {
        panic!("{outcome:?}");
    };
    assert_eq!(view.value(spend), Some(30_000_000.0));
    assert!((view.value(used).unwrap() - 0.3).abs() < 1e-12);
    assert!((view.objective().unwrap() - 0.3).abs() < 1e-12);
    assert_eq!(view.reduced_cost(used), Some(0.0));
    let dual = view.dual(crate::model::row::Id::new(1)).unwrap();
    assert!((dual - 1e-8).abs() < 1e-20, "{dual}");
}

// Columns of narrow and wide boxes, and rows of every coefficient size over them appended one at
// a time and in batches, some missing columns and some leaving whole columns out: the scaling and
// the column view grown in place are the ones built again over the grown model.
#[test]
fn the_scaling_grown_by_appended_rows_is_the_one_built_over_the_grown_model() {
    let mut builder = builder::Builder::new();
    let columns: Vec<crate::model::column::Id> = [1, 7, 1 << 14, 1 << 20, 1 << 26, 3, 1 << 30]
        .into_iter()
        .map(|upper| builder.column(fixture::bounds(-upper, upper)).unwrap())
        .collect();
    let [first, second, _, fourth, _, _, last] = columns[..] else {
        panic!("{columns:?}");
    };
    builder
        .row(
            fixture::terms([(first, 1), (fourth, -5)]),
            row::Range::AtMost(9),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(second, 1)])).unwrap();
    let mut engine =
        session::Session::new(Arc::new(builder.build()), policy::SimplexPolicy::default());
    let coefficients = [1_i64, -3, 1 << 12, 17, -(1 << 20), 2, 5];
    let row = |seed: usize| {
        fixture::terms(
            columns
                .iter()
                .enumerate()
                .filter(|&(column, _)| !(column + seed).is_multiple_of(3))
                .map(|(column, &id)| {
                    (
                        id,
                        *coefficients
                            .get((column * 5 + seed) % coefficients.len())
                            .unwrap(),
                    )
                }),
        )
    };
    let same = |engine: &session::Session| {
        let model = engine.model();
        assert_eq!(*engine.scaling(), scale::Scaling::new(model));
        assert_eq!(
            *model.by_column(),
            model.by_row().transposed(model.columns())
        );
    };

    same(&engine);
    for seed in 0..6 {
        engine
            .append_row(row(seed), row::Range::AtMost(1 << 30))
            .unwrap();
        same(&engine);
    }
    engine
        .append_row(fixture::terms([(last, 1)]), row::Range::AtLeast(-1))
        .unwrap();
    same(&engine);
    for count in [1, 4] {
        engine
            .append_rows(
                (0..count).map(|seed| (row(seed + 7), row::Range::AtMost(1 << 30))),
                crate::session::rowset::Charge::Batch,
            )
            .unwrap();
        same(&engine);
    }
}

#[test]
fn equilibrated_balances_extreme_matrix_within_box_safe_clamps_and_appends() {
    let mut builder = builder::Builder::new();
    let c0 = builder.column(fixture::bounds(0, 1)).unwrap();
    let c1 = builder.column(fixture::bounds(0, 1)).unwrap();
    let wide = builder.column(fixture::bounds(0, 1 << 40)).unwrap();
    builder
        .row(
            fixture::terms([(c0, 1 << 20), (c1, 1), (wide, 1 << 10)]),
            row::Range::AtMost(1 << 28),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(c0, 1 << 20), (c1, 1)]),
            row::Range::AtLeast(0),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(c0, 1), (c1, 2), (wide, 3)]))
        .unwrap();
    let built = builder.build();

    let box_row = scale::Scaling::new(&built);
    let eq = scale::Scaling::equilibrated(&built);
    let ratio = |scaling: &scale::Scaling| -> f64 {
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for r in 0..scaling.rows() {
            for (var, val) in scaling.by_row().line(r).unwrap() {
                if var != slot::Var::from(wide) {
                    min_abs = min_abs.min(val.abs());
                    max_abs = max_abs.max(val.abs());
                }
            }
        }
        max_abs / min_abs
    };
    assert!(ratio(&box_row) >= 1_000_000.0);
    assert!(ratio(&eq) <= 16.0, "equilibrated ratio {}", ratio(&eq));
    // Wide-box column keeps wide positive scaling protection rather than scaling down below box need.
    assert!(eq.column_factor(slot::Var::from(wide)) >= scale::Scaling::power(16));

    // Appending rows works cleanly and keeps column scales fixed.
    let mut engine = session::Session::new(
        Arc::new(built),
        policy::SimplexPolicy {
            scaling: policy::ScalingPolicy {
                mode: policy::Scaling::Equilibrated,
                ..policy::ScalingPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        },
    );
    let before = engine.scaling().column_factor(slot::Var::from(c0));
    engine
        .append_row(fixture::terms([(c0, 1), (c1, -1)]), row::Range::AtMost(1))
        .unwrap();
    assert_eq!(engine.scaling().column_factor(slot::Var::from(c0)), before);
}

#[test]
fn equilibrated_upgrades_width_and_handles_rebuild_and_extreme_spread() {
    // Narrow boxes whose matrix drives a column exponent > STRICT_COLUMN_LIMIT must upgrade
    // `Width::Narrow` to `Width::Scaled` (or `Wide` when steered) so `Vertex::check` runs, and
    // extreme row-exponent spreads must never overflow exact bound evaluation.
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 100)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 8192)).unwrap();
    let x2 = builder.column(fixture::bounds(0, 8192)).unwrap();
    builder
        .row(
            fixture::terms([(x0, 1), (x1, 1 << 30)]),
            row::Range::AtMost(0),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(x0, 1), (x2, -(1 << 30))]),
            row::Range::AtLeast(100),
        )
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(x0, -1)])).unwrap();
    let built = Arc::new(builder.build());
    let eq = scale::Scaling::equilibrated(&built);
    assert!(
        eq.width() != scale::Width::Narrow
            || eq.column_factor(slot::Var::from(x0)) <= scale::Scaling::power(10)
    );

    let eq_settings = policy::SimplexPolicy {
        scaling: policy::ScalingPolicy {
            mode: policy::Scaling::Equilibrated,
            ..policy::ScalingPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut engine = session::Session::new(Arc::clone(&built), eq_settings);
    let out = engine
        .solve(solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(100)),
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap();
    // Exact vertex check rejects any primal-violated vertex: never falsely returns Optimal.
    assert_eq!(eq.width(), scale::Width::Scaled);
    assert!(
        matches!(
            out,
            solve::Outcome::Infeasible(_) | solve::Outcome::Unsolved(_)
        ),
        "unexpected {out:?}"
    );

    // Extreme spread across rows stays evaluable without `Reading::Overflow` and `rebuild(&[], Keep)`
    // after `append_row` preserves `Start::Whole`.
    let mut spread = builder::Builder::new();
    let s0 = spread.column(fixture::bounds(0, 1)).unwrap();
    let s1 = spread.column(fixture::bounds(0, 1 << 40)).unwrap();
    let s2 = spread.column(fixture::bounds(0, 1)).unwrap();
    spread
        .row(
            fixture::terms([(s0, 1), (s1, 1 << 38)]),
            row::Range::AtMost(1 << 38),
        )
        .unwrap();
    spread
        .row(fixture::terms([(s2, 1 << 38)]), row::Range::AtMost(1 << 38))
        .unwrap();
    let (spread, _) = spread
        .objective(fixture::terms([(s0, -1), (s1, -1), (s2, -1)]))
        .unwrap();
    let mut spread_engine = session::Session::new(Arc::new(spread.build()), eq_settings);
    spread_engine
        .append_row(fixture::terms([(s0, 1)]), row::Range::AtMost(1))
        .unwrap();
    let opt = spread_engine
        .solve(solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(100)),
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap();
    if let solve::Outcome::Optimal(view) = opt {
        assert!(view.safe().unwrap().is_some());
    }
    let whole = spread_engine.rebuild(&[], snapshot::Weights::Keep).unwrap();
    assert_eq!(whole.start(), rebuilt::Start::Whole);
}

#[test]
fn well_conditioned_matrix_keeps_box_row_column_exponents_under_equilibrated() {
    // Asymmetric 2x2 with spread = 3 (<= 4): passes the spread guard so BoxRow col_exp = [0, 0]
    // is kept (4-pass equilibration would otherwise shift them to [1, -1]).
    let mut well = builder::Builder::new();
    let w0 = well.column(fixture::bounds(0, 16)).unwrap();
    let w1 = well.column(fixture::bounds(0, 16)).unwrap();
    well.row(fixture::terms([(w0, 1), (w1, 8)]), row::Range::AtMost(16))
        .unwrap();
    well.row(fixture::terms([(w0, 1), (w1, 1)]), row::Range::AtMost(16))
        .unwrap();
    let (well, _) = well
        .objective(fixture::terms([(w0, -1), (w1, -1)]))
        .unwrap();
    let well_model = well.build();
    let well_box = scale::Scaling::new(&well_model);
    let well_eq = scale::Scaling::equilibrated(&well_model);
    assert_eq!(
        well_eq.column_factor(slot::Var::from(w0)),
        well_box.column_factor(slot::Var::from(w0))
    );
    assert_eq!(
        well_eq.column_factor(slot::Var::from(w1)),
        well_box.column_factor(slot::Var::from(w1))
    );

    // Exact boundary spread = 4 still stays on BoxRow; spread = 5 equilibrates.
    for (coeff, expect_eq) in [(16_i64, false), (32_i64, true)] {
        let mut mat = builder::Builder::new();
        let x0 = mat.column(fixture::bounds(0, 16)).unwrap();
        let x1 = mat.column(fixture::bounds(0, 16)).unwrap();
        mat.row(
            fixture::terms([(x0, 1), (x1, coeff)]),
            row::Range::AtMost(coeff),
        )
        .unwrap();
        mat.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtMost(16))
            .unwrap();
        let (mat, _) = mat.objective(fixture::terms([(x0, -1), (x1, -1)])).unwrap();
        let built = mat.build();
        let bx = scale::Scaling::new(&built);
        let eq = scale::Scaling::equilibrated(&built);
        assert_eq!(
            eq.column_factor(slot::Var::from(x1)) != bx.column_factor(slot::Var::from(x1)),
            expect_eq,
            "coeff={coeff}"
        );
    }
}

#[test]
fn equilibrated_with_respects_pass_bounds_and_target_spread() {
    let mut builder = builder::Builder::new();
    let c0 = builder.column(fixture::bounds(0, 1)).unwrap();
    let c1 = builder.column(fixture::bounds(0, 1)).unwrap();
    let c2 = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(
            fixture::terms([(c0, 1 << 20), (c1, 1 << 10), (c2, 1)]),
            row::Range::AtMost(1 << 20),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(c0, 1 << 10), (c1, 1)]),
            row::Range::AtMost(1 << 10),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(c1, 1 << 10), (c2, 1)]),
            row::Range::AtMost(1 << 10),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(c0, 1), (c1, 1), (c2, 1)]))
        .unwrap();
    let built = builder.build();
    let eq = scale::Scaling::equilibrated_with(&built, policy::Equilibration::default());
    assert!(eq.rows() == 3);
    let spread = scale::Scaling::row_exponent_spread(built.rows(), built.by_row(), |v| {
        let factor = eq.column_factor(v);
        factor.log2().round() as i32
    });
    assert!(spread <= 4, "expected spread <= 4, got {spread}");
}

#[test]
fn half_steered_zero_finite_relaxes_floor_while_free_steered_keeps_margin() {
    let mut builder = builder::Builder::new();
    let half = builder
        .steered(
            fixture::bounds(0, 1 << 46),
            crate::model::column::Steering::of(
                crate::model::column::SideRole::Owned,
                crate::model::column::SideRole::Steering,
            ),
        )
        .unwrap();
    let free = builder
        .steered(
            fixture::bounds(-(1 << 46), 1 << 46),
            crate::model::column::Steering::BOTH,
        )
        .unwrap();
    let unit = builder.column(fixture::bounds(0, 1)).unwrap();
    builder
        .row(
            fixture::terms([(half, 1 << 20), (unit, 1)]),
            row::Range::AtMost(1 << 20),
        )
        .unwrap();
    builder
        .row(
            fixture::terms([(free, 1 << 20), (unit, 1)]),
            row::Range::Equal(1 << 20),
        )
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(half, 1), (unit, 2)]))
        .unwrap();
    let built = builder.build();

    let eq = scale::Scaling::equilibrated(&built);
    let free_factor = eq.column_factor(slot::Var::from(free));
    let half_factor = eq.column_factor(slot::Var::from(half));
    let protected_floor = scale::Scaling::power(
        policy::WIDE_COLUMN_SCALE_LIMIT - policy::Equilibration::default().wide_box_margin,
    );
    assert!(
        free_factor >= protected_floor,
        "doubly-steered free column must keep margin >= {protected_floor}, got {free_factor}"
    );
    assert!(
        half_factor < protected_floor,
        "half-steered zero-finite column should relax below {protected_floor}, got {half_factor}"
    );
}

#[test]
fn an_explicit_zero_does_not_widen_the_spread() {
    let (model, _) = wide(40);
    let mut scaling = scale::Scaling::new(&model);
    let spread = scaling.spread();
    assert!(spread.is_finite() && spread >= 1.0);

    let lines = (0..scaling.matrix.by_row.count())
        .map(|row| scaling.matrix.by_row.line(row).unwrap().collect::<Vec<_>>())
        .map(|mut line| {
            line.push((slot::Var::from_slot(0), 0.0));
            line
        })
        .collect::<Vec<_>>();
    scaling.matrix.by_row = sparse::Lines::from_lines(lines);
    assert_eq!(scaling.spread(), spread);
}
