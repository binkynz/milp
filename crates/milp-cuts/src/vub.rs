//! Unified variable upper/lower bound (VUB/VLB) ranking, premise lookup, and derivation index.

mod derive;

use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cut_proof as cp, structure};

pub use self::derive::{DerivedVubIndex, DerivedWorkMeter};
use crate::env;

/// Sense of a variable-bound inequality relating a column to a binary variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundSense {
    /// Variable upper bound (`x <= factor * y + offset`).
    Upper,
    /// Variable lower bound (`x >= factor * y + offset`).
    Lower,
}

/// Returns all valid variable-bound entries for `col` under `sense`, ordered deterministically
/// by ascending LP slack (breaking ties by binary column, factor magnitude, offset, and index).
#[must_use]
pub fn ranked_var_bounds_of_col<'a>(
    bounds: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
    sense: BoundSense,
) -> Vec<&'a structure::VubEntry> {
    let is_vlb = matches!(sense, BoundSense::Lower);
    let x_val = point.get(col.slot()).copied().unwrap_or(0.0);
    let mut ranked: Vec<_> = bounds
        .entries_of(col)
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            v.variable == col
                && v.binary != col
                && v.factor != 0
                && structure::is_valid_at(v.validity, level, lineage)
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
            (
                tier,
                key_slack,
                v.binary,
                v.factor.unsigned_abs(),
                v.offset,
                idx,
                v,
            )
        })
        .collect();
    ranked.sort_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.total_cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
            .then_with(|| l.5.cmp(&r.5))
    });

    ranked.into_iter().map(|entry| entry.6).collect()
}
/// Finds the tightest static valid VUB entry `variable <= factor * binary + offset` for
/// `col` in [`structure::VubTable`] (minimum `|factor|`, tie-breaking by offset, binary, and
/// insertion order).
#[must_use]
pub fn vub_of_col<'a>(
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
pub fn ranked_vubs_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    ranked_var_bounds_of_col(vubs, col, point, level, lineage, BoundSense::Upper)
}

/// Returns all valid VLB entries `variable >= factor * binary + offset` for `col` ordered
/// deterministically by ascending LP slack `(x_val - (factor * y_val + offset))`.
#[must_use]
pub fn ranked_vlbs_of_col<'a>(
    vlbs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Vec<&'a structure::VubEntry> {
    ranked_var_bounds_of_col(vlbs, col, point, level, lineage, BoundSense::Lower)
}

/// Finds the valid VUB entry for `col` with smallest current LP slack (breaking ties
/// deterministically by canonical binary column, factor magnitude, offset, and insertion index).
#[must_use]
pub fn tightest_vub_of_col<'a>(
    vubs: &'a structure::VubTable,
    col: column::Id,
    point: &[f64],
    level: objective::LevelId,
    lineage: Option<&space_node::Lineage>,
) -> Option<&'a structure::VubEntry> {
    ranked_vubs_of_col(vubs, col, point, level, lineage)
        .into_iter()
        .next()
}

/// Iterates all valid [`structure::VubEntry`] items registered across problem columns.
pub fn iter_all_vubs<'a>(
    problem: &'a problem::Problem,
    vubs: &'a structure::VubTable,
) -> impl Iterator<Item = &'a structure::VubEntry> + 'a {
    problem
        .columns()
        .iter()
        .flat_map(move |(col, _)| vubs.entries_of(col).iter())
}

/// Searches `bases` for an exact single-row support inequality proving `x <= factor * b + offset`.
#[must_use]
pub fn find_vub_row_premise(
    env: &env::SeparationEnv<'_>,
    bases: &[env::BaseInequality],
    vub: structure::VubEntry,
) -> Option<(Vec<(cp::RowPremise, i128)>, validity::Validity)> {
    if let Some(derived) = env.derived_vubs() {
        return derived.lookup(vub).map(|(rows, val)| (rows.to_vec(), val));
    }
    for base in bases {
        if base.derivation.len() != 2 {
            continue;
        }
        let mut it = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let (ax, ab) = if c0 == vub.variable && c1 == vub.binary {
            (a0, a1)
        } else if c1 == vub.variable && c0 == vub.binary {
            (a1, a0)
        } else {
            continue;
        };
        if ax <= 0 {
            continue;
        }
        let Some(expected_ab) = ax.checked_mul(vub.factor).and_then(i128::checked_neg) else {
            continue;
        };
        let Some(expected_rhs) = ax.checked_mul(vub.offset) else {
            continue;
        };
        if ab == expected_ab
            && base.derivation.upper() == expected_rhs
            && let Some(scaled) = scale_vub_rows(&base.rows, ax)
        {
            return Some((scaled, base.validity));
        }
    }

    // Fallback check against original problem linear rows (e.g., if bases was filtered).
    for (cid, con) in env.model.problem.constraints().iter() {
        let constraint::ConstraintKind::Linear(lin) = con.kind() else {
            continue;
        };
        if lin.terms().len() != 2 {
            continue;
        }
        let (Some(&(c0, a0)), Some(&(c1, a1))) = (lin.terms().first(), lin.terms().get(1)) else {
            continue;
        };
        let (ax, ab) = if c0 == vub.variable && c1 == vub.binary {
            (i128::from(a0), i128::from(a1))
        } else if c1 == vub.variable && c0 == vub.binary {
            (i128::from(a1), i128::from(a0))
        } else {
            continue;
        };
        if ax > 0
            && let (_, Some(hi)) = lin.range().bounds()
            && let Some(expected_ab) = ax.checked_mul(vub.factor).and_then(i128::checked_neg)
            && let Some(expected_hi) = ax.checked_mul(vub.offset)
            && ab == expected_ab
            && i128::from(hi) == expected_hi
            && let Ok(div_i64) = i64::try_from(ax)
            && let Ok(val_i64) = i64::try_from(vub.offset)
        {
            return Some((
                vec![(
                    cp::RowPremise::problem(cid, domain::Side::Upper, div_i64, val_i64),
                    1,
                )],
                env.model.problem.validity(),
            ));
        }
        if ax < 0
            && let (Some(lo), _) = lin.range().bounds()
            && let Some(neg_ax) = ax.checked_neg()
            && let Some(expected_ab) = neg_ax.checked_mul(vub.factor)
            && let Some(expected_lo) = ax.checked_mul(vub.offset)
            && ab == expected_ab
            && i128::from(lo) == expected_lo
            && let Some(neg_offset) = vub.offset.checked_neg()
            && let Ok(div_i64) = i64::try_from(neg_ax)
            && let Ok(val_i64) = i64::try_from(neg_offset)
        {
            return Some((
                vec![(
                    cp::RowPremise::problem(cid, domain::Side::Lower, div_i64, val_i64),
                    1,
                )],
                env.model.problem.validity(),
            ));
        }
    }

    None
}

pub(super) fn ceil_div_i128(num: i128, den: i128) -> Option<i128> {
    if den <= 0 {
        return None;
    }
    let q = num.div_euclid(den);
    let r = num.rem_euclid(den);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

fn scale_vub_rows_ceil(
    rows: &[(cp::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    if divisor <= 0 {
        return None;
    }
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    if let [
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
    {
        let rhs128 = i128::from(*value);
        let scaled = ceil_div_i128(rhs128, divisor)?;
        if let (Ok(div_i64), Ok(val_i64)) = (i64::try_from(divisor), i64::try_from(scaled)) {
            return Some(vec![(
                cp::RowPremise::problem(*constraint, *side, div_i64, val_i64),
                1,
            )]);
        }
    }

    None
}

/// Divides exact single-row VUB premise weights by integer variable coefficient `divisor > 1`.
#[must_use]
pub fn scale_vub_rows(
    rows: &[(cp::RowPremise, i128)],
    divisor: i128,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    if divisor <= 0 {
        return None;
    }
    if divisor == 1 {
        return Some(rows.to_vec());
    }
    if let [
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
    {
        let rhs128 = i128::from(*value);
        if rhs128 % divisor == 0
            && let (Ok(div_i64), Ok(val_i64)) =
                (i64::try_from(divisor), i64::try_from(rhs128 / divisor))
        {
            return Some(vec![(
                cp::RowPremise::problem(*constraint, *side, div_i64, val_i64),
                1,
            )]);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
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
        let picked = vub::tightest_vub_of_col(&table, x, &point, objective::LevelId::new(0), None)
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
            vub::find_vub_row_premise(&sep_env, &[], vub_entry).expect("negative ax lower premise");
        assert_eq!(
            premises,
            vec![(
                milp_model::kernel::cut_proof::RowPremise::problem(r0, domain::Side::Lower, 2, -10),
                1
            )]
        );

        let sub = env::lookup_remainder_sub(&sep_env, &[], x_free, domain::Side::Upper)
            .expect("remainder sub");
        assert_eq!(sub.binary, bin);
        assert_eq!(sub.factor, 5);
        assert_eq!(sub.offset, 10);

        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            prob.validity(),
            milp_model::kernel::cut_proof::CombinedProof::new(
                vec![(
                    milp_model::kernel::cut_proof::RowPremise::problem(
                        r0,
                        domain::Side::Lower,
                        2,
                        -10,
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
            &[],
            proof,
            16,
        )
        .expect("fallback substitution succeeds on unbounded column");
        assert!(cut.dynamism().is_some_and(|d| d <= 16));
    }
}
