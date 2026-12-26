//! Base-inequality preparation, slack ranking, and scan metering for
//! [`super::CutRound`].

use milp_core::clock;
use milp_core::util;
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
        let ops = exact::sweep_ops(cut_ref.terms().len());
        charge_scan(clock, ops, work_spent);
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
        let sort_ops = exact::sweep_ops(ranked.len());
        charge_scan(clock, sort_ops, work_spent);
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
        .map(|b| exact::sweep_ops(b.derivation.len()))
        .fold(0_u64, u64::saturating_add)
}

// Scan ops for comparing or copying `len` bound-side entries, at the per-column sweep rate.
pub(super) fn side_sweep_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(8))
}

/// Charges `ops` scan operations to `clock` and adds their cost to `work_spent`.
#[track_caller]
pub(super) fn charge_scan(clock: &mut clock::DetClock, ops: u64, work_spent: &mut u64) {
    if ops == 0 {
        return;
    }
    clock.record(clock::CounterFamily::Scan, ops);
    *work_spent =
        work_spent.saturating_add(clock.weights().charge_for(clock::CounterFamily::Scan, ops));
}

/// Work units one scan operation costs, at least one.
pub(super) fn scan_rate(clock: &clock::DetClock) -> u64 {
    u64::from(clock.weights().rate(clock::CounterFamily::Scan)).max(1)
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
    charge_scan(
        vub_frame,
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
        charge_scan(vub_frame, imp_ops, work_spent);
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
