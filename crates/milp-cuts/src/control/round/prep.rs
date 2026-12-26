//! Base-inequality preparation, slack ranking, facility projection, and scan metering for
//! [`super::CutRound`].

use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::problem::{self, column};
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::cut_proof as cp;
use milp_model::policy;

use crate::env as separate;
use crate::exact;

const MAX_CUT_BASE_COEFF: i128 = 1_000_000;
const CUT_BASE_SLACK_CAP: f64 = 1.0 - 1e-6;

pub(super) fn collect_cut_bases_metered(
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
    scope: separate::SeparationScope<'_>,
    point: &[f64],
    work_budget: u64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Vec<separate::BaseInequality> {
    let mut ranked: Vec<(f64, usize, usize, separate::BaseInequality)> = Vec::new();
    for (orig_idx, ac) in active_cuts.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel)
            || clock.is_frame_expired()
            || *work_spent >= work_budget
        {
            break;
        }
        let Some(cut_ref) = ac.cut else {
            continue;
        };
        if cut_ref.terms().is_empty()
            || i128::from(cut_ref.upper()).saturating_abs() > MAX_CUT_BASE_COEFF
        {
            continue;
        }
        let ops = u64::try_from(cut_ref.terms().len())
            .unwrap_or(1)
            .div_ceil(4)
            .max(1);
        charge_round_work(clock, clock::CounterFamily::Scan, ops, work_spent);
        let mut act = 0.0_f64;
        let mut coeff_ok = true;
        for &(col, coeff) in cut_ref.terms() {
            if i128::from(coeff).saturating_abs() > MAX_CUT_BASE_COEFF {
                coeff_ok = false;
                break;
            }
            act += (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0);
        }
        if !coeff_ok || !act.is_finite() {
            continue;
        }
        let slack = ((cut_ref.upper() as f64) - act).max(0.0);
        if !slack.is_finite() || slack >= CUT_BASE_SLACK_CAP {
            continue;
        }
        let single = std::slice::from_ref(ac);
        for base in separate::collect_cut_bases(single, scope) {
            ranked.push((slack, base.derivation.len(), orig_idx, base));
        }
    }
    if !ranked.is_empty() {
        let sort_ops = u64::try_from(ranked.len()).unwrap_or(1).div_ceil(4).max(1);
        charge_round_work(clock, clock::CounterFamily::Scan, sort_ops, work_spent);
    }
    ranked.sort_unstable_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });

    ranked.into_iter().map(|(_, _, _, base)| base).collect()
}

pub(super) fn len2_cut_signature(cut_bases: &[separate::BaseInequality]) -> (usize, u64) {
    let mut count = 0_usize;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for base in cut_bases {
        if base.derivation.len() != 2 {
            continue;
        }
        count = count.saturating_add(1);
        for (col, coeff) in base.derivation.terms() {
            hash ^= u64::try_from(col.slot()).unwrap_or(0);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
            hash ^= coeff as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= base.derivation.upper() as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }

    (count, hash)
}

#[derive(Clone, Copy)]
struct FacilityVarSub {
    bin: column::Id,
    var_is_binary: bool,
    a_var: i128,
    a_bin: i128,
    rhs: i128,
    row: cp::RowPremise,
    mult: i128,
    validity: validity::Validity,
}

pub(super) fn is_unfixed_binary(
    prob: &problem::Problem,
    col_sides: &[exact::BoundSides],
    col: column::Id,
) -> bool {
    separate::is_binary_column(prob, col_sides, col)
}

pub(super) fn prioritize_bases_by_slack(bases: &mut [separate::BaseInequality], point: &[f64]) {
    const TIGHT_SLACK_TOL: f64 = 1e-3;
    const NEAR_SLACK_TOL: f64 = 0.25;

    let mut ranked: Vec<(u8, bool, f64, usize, usize)> = bases
        .iter()
        .enumerate()
        .map(|(idx, base)| {
            let mut act = 0.0_f64;
            for (col, coeff) in base.derivation.terms() {
                let x = point.get(col.slot()).copied().unwrap_or(0.0);
                act += (coeff as f64) * x;
            }
            let upper = base.derivation.upper() as f64;
            let slack = (upper - act).max(0.0);
            let tier = if !slack.is_finite() {
                3_u8
            } else if slack <= TIGHT_SLACK_TOL {
                0_u8
            } else if slack <= NEAR_SLACK_TOL {
                1_u8
            } else {
                2_u8
            };
            let defer_two_var = base.derivation.len() <= 2;
            (tier, defer_two_var, slack, base.derivation.len(), idx)
        })
        .collect();

    ranked.sort_unstable_by(|l, r| {
        l.0.cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.total_cmp(&r.2))
            .then_with(|| l.3.cmp(&r.3))
            .then_with(|| l.4.cmp(&r.4))
    });

    if ranked.iter().enumerate().all(|(pos, entry)| entry.4 == pos) {
        return;
    }
    let mut visited = vec![false; bases.len()];
    for start in 0..ranked.len() {
        if visited.get(start).copied().unwrap_or(true) {
            continue;
        }
        let mut cur = start;
        loop {
            if let Some(slot) = visited.get_mut(cur) {
                *slot = true;
            }
            let next = ranked.get(cur).map_or(cur, |entry| entry.4);
            if next == start {
                break;
            }
            bases.swap(cur, next);
            cur = next;
        }
    }
}

// Scan ops for collecting base inequalities: every term is converted, copied, canonicalised,
// and (for two-sided rows) negated once per base, plus one dispatch per problem constraint.
pub(super) fn base_collect_ops(bases: &[separate::BaseInequality], constraint_count: usize) -> u64 {
    bases
        .iter()
        .map(|b| u64::try_from(b.derivation.len().saturating_add(b.rows.len())).unwrap_or(1))
        .fold(util::sat_u64(constraint_count), u64::saturating_add)
}

// Scan ops for one plain sweep or copy of `bases`: a quarter op per term (contiguous `i128`
// pairs) and at least one op per base for its own allocation and row premises.
pub(super) fn base_copy_ops(bases: &[separate::BaseInequality]) -> u64 {
    bases
        .iter()
        .map(|b| {
            u64::try_from(b.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1)
        })
        .fold(0_u64, u64::saturating_add)
}

// Scan ops for comparing or copying `len` bound-side entries, at the per-column sweep rate.
pub(super) fn side_sweep_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(8))
}

#[track_caller]
pub(super) fn charge_round_work(
    clock: &mut clock::DetClock,
    family: clock::CounterFamily,
    ops: u64,
    work_spent: &mut u64,
) {
    if ops == 0 {
        return;
    }
    clock.record(family, ops);
    *work_spent = work_spent.saturating_add(clock.weights().charge_for(family, ops));
}

pub(super) fn project_facility_bases(
    prob: &problem::Problem,
    col_sides: &[exact::BoundSides],
    bases: &[separate::BaseInequality],
    scope: separate::SeparationScope<'_>,
    op_limit: u64,
    cancel: Option<&clock::CancelToken>,
) -> (Vec<separate::BaseInequality>, u64) {
    let mut subs_by_var: BTreeMap<column::Id, Vec<FacilityVarSub>> = BTreeMap::new();
    let mut hub_degree: BTreeMap<column::Id, usize> = BTreeMap::new();
    let mut ops = 0_u64;

    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            break;
        }
        ops = ops.saturating_add(1);
        if base.derivation.len() != 2 {
            continue;
        }
        let [(premise, mult)] = base.rows.as_slice() else {
            continue;
        };
        if *mult <= 0 {
            continue;
        }
        let Some(sub_validity) =
            separate::join_validity(base.validity, scope.validity, scope.lineage)
        else {
            continue;
        };
        let mut terms = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (terms.next(), terms.next(), terms.next())
        else {
            continue;
        };
        if a0 == 0 || a1 == 0 {
            continue;
        }
        let b0 = is_unfixed_binary(prob, col_sides, c0);
        let b1 = is_unfixed_binary(prob, col_sides, c1);
        let rhs = base.derivation.upper();
        // A two-term base costs its two binary checks plus up to two ordered-map inserts.
        ops = ops.saturating_add(2);

        if b0 != b1 {
            let (var, a_var, bin, a_bin) = if b1 {
                (c0, a0, c1, a1)
            } else {
                (c1, a1, c0, a0)
            };
            subs_by_var.entry(var).or_default().push(FacilityVarSub {
                bin,
                var_is_binary: false,
                a_var,
                a_bin,
                rhs,
                row: *premise,
                mult: *mult,
                validity: sub_validity,
            });
        } else if b0 && b1 && rhs == 0 {
            if a0 > 0 && a1 < 0 {
                *hub_degree.entry(c1).or_insert(0) += 1;
                subs_by_var.entry(c0).or_default().push(FacilityVarSub {
                    bin: c1,
                    var_is_binary: true,
                    a_var: a0,
                    a_bin: a1,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            } else if a1 > 0 && a0 < 0 {
                *hub_degree.entry(c0).or_insert(0) += 1;
                subs_by_var.entry(c1).or_default().push(FacilityVarSub {
                    bin: c0,
                    var_is_binary: true,
                    a_var: a1,
                    a_bin: a0,
                    rhs,
                    row: *premise,
                    mult: *mult,
                    validity: sub_validity,
                });
            }
        }
    }

    if subs_by_var.is_empty() || ops >= op_limit {
        return (Vec::new(), ops);
    }

    subs_by_var.retain(|var, list| {
        let var_deg = hub_degree.get(var).copied().unwrap_or(0);
        list.retain(|sub| {
            !sub.var_is_binary
                || (var_deg == 0 && hub_degree.get(&sub.bin).copied().unwrap_or(0) >= 2)
        });
        !list.is_empty()
    });
    if subs_by_var.is_empty() {
        return (Vec::new(), ops);
    }

    let mut seen_keys: BTreeMap<i128, BTreeSet<Vec<(column::Id, i128)>>> = BTreeMap::new();
    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            return (Vec::new(), ops);
        }
        ops = ops.saturating_add(
            u64::try_from(base.derivation.len())
                .unwrap_or(1)
                .div_ceil(4)
                .max(1),
        );
        if base.derivation.len() >= 2
            && base
                .derivation
                .terms()
                .all(|(c, _)| is_unfixed_binary(prob, col_sides, c))
        {
            // The key copy plus the ordered-set insert comparing keys term by term.
            ops = ops.saturating_add(util::sat_u64(base.derivation.len()));
            let terms: Vec<(column::Id, i128)> = base.derivation.terms().collect();
            seen_keys
                .entry(base.derivation.upper())
                .or_default()
                .insert(terms);
        }
    }

    let mut projected = Vec::new();
    for base in bases {
        if clock::CancelToken::any_cancelled(cancel) || ops >= op_limit {
            break;
        }
        let len = base.derivation.len();
        if len < 2 {
            continue;
        }
        ops = ops.saturating_add(util::sat_u64(len.saturating_add(base.rows.len())));
        let Some(mut cur_validity) =
            separate::join_validity(base.validity, scope.validity, scope.lineage)
        else {
            continue;
        };

        let mut net_terms: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut upper = base.derivation.upper();
        let mut rows = base.rows.clone();
        let mut substituted = 0_usize;
        let mut eliminated_non_binary = 0_usize;
        let mut failed = false;

        for (col, coeff) in base.derivation.terms() {
            let col_is_bin = is_unfixed_binary(prob, col_sides, col);
            let mut best_sub: Option<(bool, u128, i128, FacilityVarSub)> = None;
            if let Some(cands) = subs_by_var.get(&col) {
                ops = ops.saturating_add(util::sat_u64(cands.len()));
                for &sub in cands {
                    let sign_matches = (coeff < 0 && sub.a_var > 0) || (coeff > 0 && sub.a_var < 0);
                    if !sign_matches || (col_is_bin && coeff > 0) {
                        continue;
                    }
                    let (Some(abs_coeff), Some(abs_var)) =
                        (coeff.checked_abs(), sub.a_var.checked_abs())
                    else {
                        continue;
                    };
                    if abs_var == 0 || abs_coeff % abs_var != 0 {
                        continue;
                    }
                    let Some(scale) = abs_coeff.checked_div(abs_var) else {
                        continue;
                    };
                    let Some(scaled_bin) = scale.checked_mul(sub.a_bin) else {
                        continue;
                    };
                    let prefer_unit_scale = scale == 1;
                    let mag = scaled_bin.unsigned_abs();
                    let better = best_sub.as_ref().is_none_or(|(b_unit, b_mag, _, b_sub)| {
                        (prefer_unit_scale, *b_mag) > (*b_unit, mag)
                            || (prefer_unit_scale == *b_unit
                                && *b_mag == mag
                                && sub.bin < b_sub.bin)
                    });
                    if better {
                        best_sub = Some((prefer_unit_scale, mag, scale, sub));
                    }
                }
            }

            if let Some((_, _, scale, sub)) = best_sub {
                let Some(next_val) =
                    separate::join_validity(cur_validity, sub.validity, scope.lineage)
                else {
                    failed = true;
                    break;
                };
                let Some(delta_bin) = scale.checked_mul(sub.a_bin) else {
                    failed = true;
                    break;
                };
                let Some(delta_rhs) = scale.checked_mul(sub.rhs) else {
                    failed = true;
                    break;
                };
                let Some(next_upper) = upper.checked_add(delta_rhs) else {
                    failed = true;
                    break;
                };
                let Some(row_mult) = scale.checked_mul(sub.mult) else {
                    failed = true;
                    break;
                };
                let Some(next_bin_coeff) = net_terms
                    .get(&sub.bin)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(delta_bin)
                else {
                    failed = true;
                    break;
                };
                cur_validity = next_val;
                upper = next_upper;
                rows.push((sub.row, row_mult));
                net_terms.insert(sub.bin, next_bin_coeff);
                substituted = substituted.saturating_add(1);
                if !col_is_bin {
                    eliminated_non_binary = eliminated_non_binary.saturating_add(1);
                }
                continue;
            }

            let is_fixed_int = prob
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
                && col_sides
                    .get(col.slot())
                    .and_then(|s| s.exact_lower().zip(s.exact_upper()))
                    .is_some_and(|(lo, hi)| lo == hi);

            if col_is_bin || is_fixed_int {
                let Some(next_coeff) = net_terms.get(&col).copied().unwrap_or(0).checked_add(coeff)
                else {
                    failed = true;
                    break;
                };
                net_terms.insert(col, next_coeff);
            } else {
                failed = true;
                break;
            }
        }

        if failed || (substituted < 2 && eliminated_non_binary == 0) || substituted == 0 {
            continue;
        }
        let terms: Vec<(column::Id, i128)> =
            net_terms.into_iter().filter(|&(_, v)| v != 0).collect();
        let active_bin_terms = terms
            .iter()
            .filter(|&&(c, _)| is_unfixed_binary(prob, col_sides, c))
            .count();
        if terms.len() < 2
            || active_bin_terms < 2
            || upper >= 0
            || !terms.iter().all(|&(_, v)| v < 0)
            || seen_keys
                .get(&upper)
                .is_some_and(|set| set.contains(terms.as_slice()))
        {
            continue;
        }
        seen_keys.entry(upper).or_default().insert(terms.clone());
        if let Some(deriv) = exact::Derivation::new(terms, upper) {
            projected.push(separate::BaseInequality::new(deriv, rows, cur_validity));
        }
    }

    (projected, ops)
}

/// Indexes the variable bounds of `bases` and the formulation, or returns `None` once cancelled.
pub(super) fn build_derived_vub_index(
    input: &super::CutRoundInput<'_>,
    bases: &[separate::BaseInequality],
    scan_rate: u64,
    vub_frame: &mut clock::DetClock,
    work_spent: &mut u64,
) -> Option<crate::vub::DerivedVubIndex> {
    let vub_budget = (input.budget.work_remaining / scan_rate.max(1)).max(64);
    let mut ops = 0_u64;
    let mut built = crate::vub::DerivedVubIndex::from_bases_budgeted(
        input.model.problem,
        input.relaxation.col_sides,
        input.scope,
        separate::BaseSlices::new(bases),
        crate::vub::derive::DerivedWorkMeter::new(vub_budget, &mut ops, input.cancel),
    )?;
    // `ops` already holds the work spent on the bases, so the merge stops at the same total.
    let merged = built.merge_vub_table_budgeted(
        input.model.problem,
        &input.model.structure.vubs,
        vub_budget,
        &mut ops,
        input.cancel,
    );
    charge_round_work(
        vub_frame,
        clock::CounterFamily::Scan,
        ops.saturating_add(u64::try_from(bases.len()).unwrap_or(0).div_ceil(4))
            .max(1),
        work_spent,
    );
    merged?;
    if !matches!(input.certified, policy::CertifiedMode::Vipr)
        && !input.model.structure.implications.edges().is_empty()
    {
        let mut imp_work = 0_u64;
        let imp_budget = (input.budget.work_remaining / scan_rate / 2).max(64);
        let imp_ops = built.seed_implications(
            input.model,
            input.relaxation.col_sides,
            input.scope,
            crate::vub::derive::DerivedWorkMeter::new(imp_budget, &mut imp_work, input.cancel),
        )?;
        charge_round_work(vub_frame, clock::CounterFamily::Scan, imp_ops, work_spent);
    }
    Some(built)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut_proof, model, structure};

    use crate::control as scheduler;
    use crate::control::round;
    use crate::vub::{self, derive};
    use crate::{env, exact, settings};

    #[test]
    fn a_cancelled_static_merge_yields_no_partial_vub_index() {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(
            vec![(x, 1), (y, -50)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 25.0_f64];
        let cancel = clock::CancelToken::new();
        let input = round::CutRoundInput::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            scheduler::RoundBudget::new(16, 1_024, 1_000_000),
            settings::CutSettings::default(),
        )
        .with_cancel(Some(&cancel));

        // Without bases, the static merge is the first step to see the token.
        let mut build = || {
            let mut work = 0_u64;
            super::build_derived_vub_index(&input, &[], 1, &mut clk, &mut work)
        };
        assert!(build().is_some_and(|index| index.has_any(&prob)));
        cancel.cancel();
        assert!(build().is_none());
    }

    #[test]
    fn static_bounds_merge_after_bases_spend_over_half_the_budget() {
        const PAIRS: u32 = 30;
        const BUDGET: u64 = 100;
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        for i in 0..PAIRS {
            let x = b.add_continuous(0, 100).expect("x");
            b.add_linear_domain(vec![(x, 1), (y, -50)], domain::Range::AtMost(0), tag(i))
                .expect("pair row");
        }
        let z = b.add_continuous(0, 100).expect("z");
        let z_row = b
            .add_linear_domain(vec![(z, 1), (y, -30)], domain::Range::AtMost(0), tag(PAIRS))
            .expect("static row");
        b.add_level(
            objective::Sense::Minimize,
            [(z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = vec![0.5_f64; prob.columns().len()];
        // Only the static table knows the bound on `z`: its row is left out of the bases.
        let mut bases = env::collect_base_inequalities(&prob, &row_sides, prob.validity());
        bases.retain(|base| base.derivation.terms().all(|(col, _)| col != z));
        let bound = structure::VubEntry {
            variable: z,
            binary: y,
            factor: 30,
            offset: 0,
            validity: prob.validity(),
        };
        let mut st = structure::Structure::new();
        st.vubs.insert(bound);
        let scope = env::SeparationScope::root(prob.validity(), objective::LevelId::new(0));

        let mut bases_ops = 0_u64;
        vub::DerivedVubIndex::from_bases_budgeted(
            &prob,
            &col_sides,
            scope,
            env::BaseSlices::new(&bases),
            derive::DerivedWorkMeter::new(BUDGET, &mut bases_ops, None),
        )
        .expect("bases");
        assert!((BUDGET / 2..BUDGET).contains(&bases_ops), "{bases_ops}");

        let input = round::CutRoundInput::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
            scheduler::RoundBudget::new(16, 1_024, BUDGET),
            settings::CutSettings::default(),
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let index = super::build_derived_vub_index(&input, &bases, 1, &mut clk, &mut 0_u64)
            .expect("not cancelled");
        assert!(index.table.entries_of(z).contains(&bound));
        let (rows, _) = index.lookup(bound).expect("static row premise");
        assert_eq!(
            rows,
            &[(
                cut_proof::RowPremise::problem(z_row, domain::Side::Upper, 1, 0),
                1
            )]
        );
    }
}
