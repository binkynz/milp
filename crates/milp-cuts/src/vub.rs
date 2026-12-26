//! Unified variable upper/lower bound (VUB/VLB) ranking, premise lookup, and derivation index.

pub(crate) mod derive;
pub(crate) mod ensure;

use std::cmp::Ordering;

use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cut_proof as cp, structure};

pub use self::derive::DerivedVubIndex;
use crate::env;

/// Returns all valid variable-bound entries for `col` on `side`, ordered deterministically
/// by ascending LP slack (breaking ties by binary column, factor magnitude, offset, and index).
#[must_use]
fn ranked_var_bounds_of_col<'a>(
    bounds: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
    side: domain::Side,
    keep: impl Fn(&structure::VubEntry) -> bool,
) -> Vec<&'a structure::VubEntry> {
    let is_vlb = side == domain::Side::Lower;
    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
    let mut ranked: Vec<(u8, f64, usize, &structure::VubEntry)> = bounds
        .entries_of(col)
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
                && keep(v)
        })
        .map(|(idx, v)| {
            let y_val = point.get(v.binary.slot()).copied().unwrap_or(0.0);
            let rhs = (v.factor as f64) * y_val + (v.offset as f64);
            let slack = if is_vlb { x_val - rhs } else { rhs - x_val };
            let (tier, key_slack) = if !slack.is_finite() {
                (2_u8, f64::INFINITY)
            } else if slack < -1e-6 {
                (1_u8, -slack)
            } else {
                (0_u8, slack.max(0.0))
            };
            (tier, key_slack, idx, v)
        })
        .collect();
    // The index sets every two entries apart.
    ranked.sort_unstable_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.3.binary.cmp(&r.3.binary))
            .then_with(|| l.3.factor.unsigned_abs().cmp(&r.3.factor.unsigned_abs()))
            .then_with(|| l.3.offset.cmp(&r.3.offset))
            .then_with(|| l.2.cmp(&r.2))
    });

    ranked.into_iter().map(|entry| entry.3).collect()
}

/// Entries for `col` on `side` that `keep` accepts, ordered by ascending LP slack.
#[must_use]
pub(crate) fn ranked_bounds_where<'a>(
    bounds: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    scope: &env::SeparationScope<'_>,
    side: domain::Side,
    keep: impl Fn(&structure::VubEntry) -> bool,
) -> Vec<&'a structure::VubEntry> {
    ranked_var_bounds_of_col(bounds, col, point, scope.level, scope.lineage, side, keep)
}

/// Finds the tightest static valid VUB entry `variable <= factor * binary + offset` for
/// `col` in [`structure::VubTable`] (minimum `|factor|`, tie-breaking by offset, binary, and
/// insertion order).
#[must_use]
pub(crate) fn vub_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Option<&'a structure::VubEntry> {
    vubs.entries_of(col)
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
        })
        .min_by(|(li, lv), (ri, rv)| {
            lv.factor
                .unsigned_abs()
                .cmp(&rv.factor.unsigned_abs())
                .then_with(|| lv.offset.cmp(&rv.offset))
                .then_with(|| lv.binary.cmp(&rv.binary))
                .then_with(|| li.cmp(ri))
        })
        .map(|(_, v)| v)
}

/// Returns all valid VUB entries `variable <= factor * binary + offset` for `col` ordered
/// deterministically by ascending LP slack `(factor * y_val + offset - x_val)`.
#[must_use]
pub(crate) fn ranked_vubs_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    let side = domain::Side::Upper;
    ranked_var_bounds_of_col(vubs, col, point, level, lineage, side, |_| true)
}

/// Returns all valid VLB entries `variable >= factor * binary + offset` for `col` ordered
/// deterministically by ascending LP slack `(x_val - (factor * y_val + offset))`.
#[must_use]
pub(crate) fn ranked_vlbs_of_col<'a>(
    vlbs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    let side = domain::Side::Lower;
    ranked_var_bounds_of_col(vlbs, col, point, level, lineage, side, |_| true)
}

/// Iterates all valid [`structure::VubEntry`] items registered across problem columns.
pub(crate) fn iter_all_vubs<'a>(
    problem: &'a problem::Problem,
    vubs: &'a structure::VubTable,
) -> impl Iterator<Item = &'a structure::VubEntry> + 'a {
    problem
        .columns()
        .iter()
        .flat_map(move |(col, _)| vubs.entries_of(col).iter())
}

/// Rewrites `factor * binary + offset` as `lo + (hi - lo) * literal` with `lo < hi`, or `None` when
/// `factor` is zero or the end point overflows.
pub(crate) fn literal_interval(
    entry: &structure::VubEntry,
) -> Option<(structure::BinaryLiteral, i128, i128)> {
    let end = entry.offset.checked_add(entry.factor)?;
    let (polarity, lo, hi) = match entry.factor.cmp(&0) {
        Ordering::Greater => (structure::BinaryPolarity::One, entry.offset, end),
        Ordering::Less => (structure::BinaryPolarity::Zero, end, entry.offset),
        Ordering::Equal => return None,
    };

    Some((
        structure::BinaryLiteral::new(entry.binary, polarity),
        lo,
        hi,
    ))
}

/// Searches `bases` for an exact single-row support inequality proving `x <= factor * b + offset`.
#[must_use]
pub(crate) fn find_vub_row_premise(
    env: &env::SeparationEnv<'_>,
    bases: env::BaseSlices<'_>,
    vub: structure::VubEntry,
) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
    if let Some(derived) = env.derived_vubs() {
        return derived.lookup(vub).map(|(rows, val)| (rows.to_vec(), val));
    }
    for base in bases {
        let Some([first, second]) = base.two_terms() else {
            continue;
        };
        let (ax, ab) = if (first.0, second.0) == (vub.variable, vub.binary) {
            (first.1, second.1)
        } else if (second.0, first.0) == (vub.variable, vub.binary) {
            (second.1, first.1)
        } else {
            continue;
        };
        if ax > 0
            && is_scaled_vub(vub, ax, ab, base.derivation.upper())
            && let Some(rows) = divided_rows(&base.rows, ax)
            && has_integral_rhs(&rows)
        {
            return Some((rows, base.validity));
        }
    }

    // Fallback check against original problem linear rows (e.g., if bases was filtered).
    let problem = env.model.problem;
    problem.constraints().iter().find_map(|(cid, con)| {
        let constraint::ConstraintKind::Linear(row) = con.kind() else {
            return None;
        };
        let premise = linear_row_premise(cid, row, vub)?;
        Some((vec![(premise, 1)], problem.validity()))
    })
}

/// Whether `ax * x + ab * b <= rhs` (or `>=` for negative `ax`) is `|ax|` times `vub`.
fn is_scaled_vub(vub: structure::VubEntry, ax: i128, ab: i128, rhs: i128) -> bool {
    ax.checked_mul(vub.factor).and_then(i128::checked_neg) == Some(ab)
        && ax.checked_mul(vub.offset) == Some(rhs)
}

/// Premise of the two-column `row` when one of its sides is an exact multiple of `vub`.
fn linear_row_premise(
    cid: constraint::Id,
    row: &constraint::LinearConstraint,
    vub: structure::VubEntry,
) -> Option<cp::RowPremise> {
    let &[(c0, a0), (c1, a1)] = row.terms() else {
        return None;
    };
    let (ax, ab) = if (c0, c1) == (vub.variable, vub.binary) {
        (i128::from(a0), i128::from(a1))
    } else if (c1, c0) == (vub.variable, vub.binary) {
        (i128::from(a1), i128::from(a0))
    } else {
        return None;
    };
    let (lower, upper) = row.range().bounds();
    let (side, bound) = match ax.cmp(&0) {
        Ordering::Greater => (domain::Side::Upper, upper?),
        Ordering::Less => (domain::Side::Lower, lower?),
        Ordering::Equal => return None,
    };
    if !is_scaled_vub(vub, ax, ab, i128::from(bound)) {
        return None;
    }
    let divisor = i64::try_from(ax.checked_abs()?).ok()?;

    Some(cp::RowPremise::problem(cid, side, divisor, bound))
}

/// Premises proving a base row divided by `divisor`, or `None` unless it is one plain problem row.
///
/// Each premise keeps its undivided right-hand side beside the divisor, the form `derive_cut` and
/// `coarsen` read.
pub(crate) fn divided_rows(
    rows: &[(cp::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    let &[
        (
            cp::RowPremise::Problem {
                constraint,
                side,
                divisor: 1,
                value,
            },
            1,
        ),
    ] = rows
    else {
        return None;
    };
    let divisor = i64::try_from(divisor).ok().filter(|&d| d > 0)?;

    Some(vec![(
        cp::RowPremise::problem(constraint, side, divisor, value),
        1,
    )])
}

/// Whether no divided row premise rounds its right-hand side.
fn has_integral_rhs(rows: &[(cp::RowPremise, i128)]) -> bool {
    !matches!(
        rows,
        [(cp::RowPremise::Problem { divisor, value, .. }, 1)]
            if *divisor > 1 && value % divisor != 0
    )
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::validity;
    use milp_model::kernel::structure;

    use crate::{env, exact, vub};

    #[test]
    fn tightest_vub_of_col_prefers_smallest_lp_slack_with_deterministic_ties() {
        let mut table = structure::VubTable::new();
        let x = column::Id::new(0);
        let y_loose = column::Id::new(1);
        let y_tight = column::Id::new(2);
        let y_tie = column::Id::new(3);
        let global = structure::global_validity();

        table.insert(structure::VubEntry {
            variable: x,
            binary: y_loose,
            factor: 100,
            offset: 0,
            validity: global,
        });
        table.insert(structure::VubEntry {
            variable: x,
            binary: y_tight,
            factor: -10,
            offset: 10,
            validity: global,
        });
        table.insert(structure::VubEntry {
            variable: x,
            binary: y_tie,
            factor: 10,
            offset: 0,
            validity: global,
        });

        let point = [6.0, 0.5, 0.4, 0.6];
        let picked = vub::ranked_vubs_of_col(&table, x, &point, objective::LevelId::new(0), None)
            .into_iter()
            .next()
            .expect("tightest VUB");
        assert_eq!(picked.binary, y_tight);
        assert_eq!(picked.factor, -10);
    }

    #[test]
    fn find_vub_row_premise_handles_negative_ax_lower_bound_and_remainder_sub() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().expect("bin");
        let x_free = b
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .expect("x_free"),
            )
            .expect("x_free_col");
        let r0 = b
            .add_linear_domain(
                vec![(x_free, -2), (bin, 10)],
                domain::Range::AtLeast(-20),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(bin, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        let vub_entry = structure::VubEntry {
            variable: x_free,
            binary: bin,
            factor: 5,
            offset: 10,
            validity: prob.validity(),
        };
        st.vubs.insert(vub_entry);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 1.0_f64];
        let sep_env = env::SeparationEnv::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );

        let (premises, _) =
            vub::find_vub_row_premise(&sep_env, env::BaseSlices::default(), vub_entry)
                .expect("negative ax lower premise");
        assert_eq!(
            premises,
            vec![(
                milp_model::kernel::cut_proof::RowPremise::problem(r0, domain::Side::Lower, 2, -20),
                1
            )]
        );
        let comb = milp_model::kernel::cut_proof::CombinedProof::new(
            premises,
            Vec::new(),
            1,
            milp_model::kernel::cut_proof::RoundMode::Exact,
        );
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            prob.validity(),
            &[(x_free, 1), (bin, -5)],
            10,
            &comb,
        ));

        let sub = env::remainder::lookup_remainder_sub(
            &sep_env,
            env::BaseSlices::default(),
            x_free,
            domain::Side::Upper,
        )
        .expect("remainder sub");
        assert_eq!(sub.binary, bin);
        assert_eq!(sub.factor, 5);
        assert_eq!(sub.offset, 10);

        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            milp_model::kernel::cut_proof::CombinedProof::new(
                vec![(
                    milp_model::kernel::cut_proof::RowPremise::problem(
                        r0,
                        domain::Side::Lower,
                        2,
                        -20,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                milp_model::kernel::cut_proof::RoundMode::Exact,
            ),
        );
        let deriv =
            exact::Derivation::new(vec![(x_free, 1), (bin, 1_000_000)], 1_000_000).expect("deriv");
        let cut = env::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            milp_model::kernel::cut::SeparatorSlot::Mir,
            &sep_env,
            env::BaseSlices::default(),
            proof,
            16,
        )
        .expect("fallback substitution succeeds on unbounded column");
        assert!(cut.dynamism().is_some_and(|d| d <= 16));
    }
}
