//! Large-neighborhood search builders (`RENS`, `RINS`, `Crossover`, `DINS`,
//! `LocalBranching`, and `Proximity`) backed by [`submip::run_submip`].
//!
//! Eliminates arbitrary cutoff-term drops (`MAX_RINS_CUTOFF_TERMS`), fixes
//! semi-bounded general integers safely, enforces `min_fixing_ratio_per_mille`
//! uniformly across fixing neighborhoods, and supports both feasibility-guided
//! Hamming spheres and objective-cutoff proximity search.
//!
//! Follows Danna, Rothberg, and Le Pape (2005) (*RINS*), Berthold (2006)
//! (*RENS*), Rothberg (2007) (*Crossover*), Ghosh (2007) (*DINS*), Fischetti and
//! Lodi (2003) (*Local Branching*), and Fischetti and Monaci (2014) (*Proximity
//! Search*).

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, regime, structure, trail};
use milp_model::policy;

use crate as heur;
use crate::neighborhood_util;
use crate::submip;

pub(crate) mod incumbent;
mod prop;
pub(crate) mod rens;

const MAX_COMPATIBLE_ROUND_DIFF: f64 = 0.25;

pub(super) fn restricting_locks(
    spec: &model::ColumnSpec,
    val: i64,
    locks: structure::LockCounts,
) -> u32 {
    let at_lo = spec.lower.finite() == Some(val);
    let at_hi = spec.upper.finite() == Some(val);
    match (at_lo, at_hi) {
        (true, false) => locks.down,
        (false, true) => locks.up,
        _ => locks.down.saturating_add(locks.up),
    }
}

pub(crate) struct SubMipContext<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) structure: Option<&'a structure::Structure>,
    pub(crate) warm_basis: Option<submip::WarmBasisHint<'a>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) active_slot: usize,
    pub(crate) heur_policy: &'a policy::HeurPolicy,
    pub(crate) lp_policy: &'a policy::LpBridgePolicy,
    pub(crate) incumbent_state: regime::IncumbentState,
    pub(crate) sub_presolver: Option<&'a dyn crate::sub_presolve::SubPresolver>,
    pub(crate) sub_solver: Option<&'a dyn submip::SubSolveRunner>,
}

impl<'a> SubMipContext<'a> {
    fn extras(
        &self,
        extra_cols: &'a [problem::column::Column],
        search_mode: submip::SubMipSearchMode,
    ) -> submip::SubMipExtraInput<'a> {
        submip::SubMipExtraInput::with_presolver(self.warm_basis, search_mode, self.sub_presolver)
            .with_extra_cols(extra_cols)
            .with_sub_solver(self.sub_solver)
    }

    fn solve(
        &self,
        km: &model::Model,
        spec: &submip::SubMipSpec,
        extras: submip::SubMipExtraInput<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<submip::SubMipOutcome, heur::HeurError> {
        submip::run_submip_with_extras(
            km,
            spec,
            extras,
            self.heur_policy,
            self.lp_policy,
            cancel,
            clock,
        )
    }
}

/// Whether `spec` is an integer column with more than one value.
fn is_open_integer(spec: &model::ColumnSpec) -> bool {
    spec.integrality == problem::column::Integrality::Integer
        && !matches!((spec.lower.finite(), spec.upper.finite()), (Some(l), Some(h)) if l == h)
}

/// An integer column to fix: whether it has a cost, its restricting locks, its cost, the column,
/// and the value.
type SafetyCand = (bool, u32, u64, problem::column::Id, i64);

fn sort_safety_cands(cands: &mut [SafetyCand], clock: &mut clock::DetClock) {
    neighborhood_util::record_sort_ops(cands.len(), clock);
    cands.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
}

const fn submip_proved_empty(out: &submip::SubMipOutcome) -> bool {
    out.candidate.is_none()
        && (out.presolve_infeasible
            || matches!(
                out.reach,
                submip::SubMipReach::RootSolved { expired: false, .. }
            ))
}

struct RelaxRetryBounds {
    hard_fixed_len: usize,
    zero_cost_hard_len: usize,
}

fn accumulate_retry_outcome(
    prev: &submip::SubMipOutcome,
    mut next: submip::SubMipOutcome,
) -> submip::SubMipOutcome {
    next.lp_solves = next.lp_solves.saturating_add(prev.lp_solves);
    if next.reach == submip::SubMipReach::NotRun
        || (next.candidate.is_none()
            && next.reach == submip::SubMipReach::ExpiredBeforeRoot
            && matches!(prev.reach, submip::SubMipReach::RootSolved { .. }))
    {
        next.reach = prev.reach;
    }

    next
}

fn relax_and_retry_submip(
    km: &model::Model,
    spec: &mut submip::SubMipSpec,
    extras: submip::SubMipExtraInput<'_>,
    ctx: &SubMipContext<'_>,
    bounds: RelaxRetryBounds,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<submip::SubMipOutcome, heur::HeurError> {
    let mut out = ctx.solve(km, spec, extras, cancel, clock)?;

    while submip_proved_empty(&out)
        && !clock.is_frame_expired()
        && !clock::CancelToken::any_cancelled(cancel)
    {
        let next_len =
            if bounds.hard_fixed_len > 0 && spec.fixed_integers.len() > bounds.hard_fixed_len {
                bounds.hard_fixed_len
            } else if bounds.zero_cost_hard_len > 0
                && spec.fixed_integers.len() > bounds.zero_cost_hard_len
            {
                bounds.zero_cost_hard_len
            } else if spec.fixed_integers.len() > 1 {
                spec.fixed_integers.len() / 2
            } else {
                break;
            };
        if next_len == 0 || next_len >= spec.fixed_integers.len() {
            break;
        }
        spec.fixed_integers.truncate(next_len);
        let retry = ctx.solve(km, spec, extras, cancel, clock)?;
        out = accumulate_retry_outcome(&out, retry);
    }

    Ok(out)
}

fn append_local_box_tightenings(
    km: &model::Model,
    local_boxes: Option<&[trail::ColBox]>,
    tightened_bounds: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(boxes) = local_boxes else {
        return;
    };
    for (spec, bx) in km.columns().iter().zip(boxes.iter()) {
        if let Some(lo) = bx.lower.finite()
            && spec.lower.finite().is_none_or(|root_lo| lo > root_lo)
        {
            tightened_bounds.push((spec.id, domain::Side::Lower, lo));
        }
        if let Some(hi) = bx.upper.finite()
            && spec.upper.finite().is_none_or(|root_hi| hi < root_hi)
        {
            tightened_bounds.push((spec.id, domain::Side::Upper, hi));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::prop;

    fn run_rens(
        km: &milp_model::kernel::model::Model,
        relaxation: &milp_core::space::Relaxed,
        heur_policy: &milp_model::policy::HeurPolicy,
        lp_policy: &milp_model::policy::LpBridgePolicy,
        cancel: Option<&milp_core::clock::CancelToken>,
        clock: &mut milp_core::clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let ctx = super::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy,
            lp_policy,
            incumbent_state: milp_model::kernel::regime::IncumbentState::Absent,
            sub_presolver: None,
            sub_solver: None,
        };
        let out = super::rens::run_rens_with_context(km, relaxation, ctx, cancel, clock)?;

        Ok(out.candidate)
    }
    use milp_core::{clock, problem, space};
    use milp_exact::number;
    use milp_model::kernel::model;
    use milp_model::policy;

    #[test]
    fn strict_cutoff_rows_step_one_even_when_objective_grid_is_none() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let cont = b.add_continuous(0_i64, 5_i64).expect("cont");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        // Include continuous variable in objective so problem builder leaves `level0.grid == None`,
        // while all level coefficients and offset are still exact integers.
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 3_i64), (x1, 5_i64), (cont, 2_i64)],
            4_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        assert!(km.levels().first().is_some_and(|l| l.grid.is_none()));

        // Incumbent [0, 1, 0] has objective 4 + 5 = 9 (shifted = 5).
        // Strict cutoff row must enforce 3*x0 + 5*x1 + 2*cont <= 4 (step = 1).
        let inc_obj = number::Rational::from(9_i64);
        let rows = prop::build_strict_cutoff_rows(&km, 0, &inc_obj);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows.first().map(|r| r.range),
            Some(milp_core::domain::Range::AtMost(4))
        );
    }

    #[test]
    fn try_commit_fixing_continues_without_propagation_when_budget_expired() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let km_arc = std::sync::Arc::new(km.clone());
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut prop = milp_model::kernel::propagation::Propagation::new(km_arc);
        let mut trial_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let mut prop_active = false;
        let mut prop_spent = 0_u64;
        let mut ctx = prop::TrialPropCtx {
            trial_trail: &mut trial_trail,
            prop: &mut prop,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            prop_active: &mut prop_active,
            prop_budget: 0,
            prop_spent: &mut prop_spent,
            clock: &mut clk,
        };

        let committed = prop::try_commit_fixing(&mut ctx, x0, 1).expect("commit ok");
        assert_eq!(committed, Some(true));
        assert_eq!(
            ctx.trial_trail.box_of(x0).and_then(|bx| bx.fixed_value()),
            Some(1)
        );
    }

    #[test]
    fn trial_prop_propagates_push_decision_error_without_committing() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let km_arc = std::sync::Arc::new(km.clone());
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut prop = milp_model::kernel::propagation::Propagation::new(km_arc);
        let mut trial_trail = milp_model::kernel::trail::Trail::from_model(&km);
        let mut prop_active = true;
        let mut prop_spent = 0_u64;
        let before_entries = trial_trail.entries().len();
        let bogus_col = problem::column::Id::new(99);
        let mut ctx = prop::TrialPropCtx {
            trial_trail: &mut trial_trail,
            prop: &mut prop,
            st: &st,
            level_id: problem::objective::LevelId::new(0),
            prop_active: &mut prop_active,
            prop_budget: 1_000,
            prop_spent: &mut prop_spent,
            clock: &mut clk,
        };

        assert!(prop::try_commit_interval(&mut ctx, bogus_col, Some(1), None).is_err());
        assert_eq!(ctx.trial_trail.entries().len(), before_entries);
        assert!(
            crate::verify::push_decision_checked(
                ctx.trial_trail,
                milp_model::kernel::trail::Literal::lower(bogus_col, 1),
                &"test::bogus_push",
            )
            .is_err()
        );
        assert_eq!(ctx.trial_trail.entries().len(), before_entries);
        assert!(
            crate::verify::propagate_literal_checked(
                ctx.trial_trail,
                milp_model::kernel::trail::Literal::upper(bogus_col, 0),
                milp_model::kernel::trail::TrailReason::Decision,
                &"test::bogus_prop",
            )
            .is_err()
        );
        assert_eq!(ctx.trial_trail.entries().len(), before_entries);
    }

    #[test]
    fn neighborhood_prop_budget_scales_in_wu() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        let prop_sub = prop::prop_budget_sub_ticks(&km, &heur_pol);
        assert_eq!(prop_sub, clock::DetClock::work_units_to_sub_ticks(1_024));
        assert!(prop_sub <= clock::DetClock::work_units_to_sub_ticks(16_384));

        // Large models scale continuously at nnz / 2 WU under default submip_work_cap and cap at submip_work_cap / 8.
        let mut big_b = problem::builder::Builder::new();
        let big_vars: Vec<_> = (0..100).map(|_| big_b.add_binary().expect("bin")).collect();
        for _ in 0..400 {
            big_b
                .add_linear(
                    big_vars.iter().map(|&c| (c, 1_i64)),
                    problem::scalar::LinearRange::ge(2_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                )
                .expect("row");
        }
        let big_prob = big_b.build().expect("big prob");
        let big_km = model::Model::from_problem(&big_prob).expect("big km");
        let expected_big = clock::DetClock::work_units_to_sub_ticks(
            u64::try_from(big_km.total_nnz() / 2).expect("nnz"),
        );
        assert_eq!(
            prop::prop_budget_sub_ticks(&big_km, &heur_pol),
            expected_big
        );
        heur_pol.submip.submip_work_cap = policy::DetBudget::from_ticks(16);
        assert_eq!(
            prop::prop_budget_sub_ticks(&big_km, &heur_pol),
            heur_pol.submip.submip_work_cap.sub_ticks() / 8
        );
    }

    #[test]
    fn rens_relaxes_soft_fixings_and_finds_propagated_solution() {
        // Standalone `run_rens` (`sub_solver: None`) exercises trial-propagation recovery;
        // sub-MIP retry coverage lives in `crates/milp-search/tests/neighborhood_e2e.rs`.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let y = b.add_integer(0, 10).expect("y");
        b.add_linear(
            [(y, 1_i64), (x0, -3_i64), (x1, -3_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("lb");
        b.add_linear(
            [(y, 1_i64), (x2, -10_i64)],
            problem::scalar::LinearRange::le(3_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ub");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64), (x3, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [
                (x0, 1_i64),
                (x1, 2_i64),
                (x2, 10_i64),
                (x3, 3_i64),
                (y, 1_i64),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(250);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let rel = space::Relaxed::new(vec![0.8, 0.8, 0.0, 0.2, 2.0]);
        let res = run_rens(&km, &rel, &heur_pol, &lp_pol, None, &mut clk).expect("rens ok");
        assert!(res.is_some());
    }

    #[test]
    fn incumbent_short_slices_count_tail_integers_without_panic() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let x3 = b.add_binary().expect("x3");
        let x4 = b.add_binary().expect("x4");
        b.add_linear(
            [
                (x0, 1_i64),
                (x1, 1_i64),
                (x2, 1_i64),
                (x3, 1_i64),
                (x4, 1_i64),
            ],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        // Require >= 50% fixing ratio over all 5 integer columns (tail must be counted!).
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(500);
        let lp_pol = policy::LpBridgePolicy::default();
        let ctx = || super::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: milp_model::kernel::regime::IncumbentState::Present,
            sub_presolver: None,
            sub_solver: None,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0]);
        let short_inc = vec![number::Rational::from(1_i64), number::Rational::from(1_i64)];
        let short_partner = vec![number::Rational::from(1_i64)];

        // Short incumbent (2/5 fixed) must not panic and RINS/Crossover/DINS handle tail cleanly.
        let _ =
            super::incumbent::run_rins_with_context(&km, &rel, &short_inc, ctx(), None, &mut clk)
                .expect("rins short");
        let cross_out = super::incumbent::run_crossover_with_context(
            &km,
            &short_inc,
            &short_partner,
            ctx(),
            None,
            &mut clk,
        )
        .expect("crossover short");
        // Only 1 agreed column out of 5 total integers (< 50%), so Crossover must bail early.
        assert!(cross_out.candidate.is_none());
        assert_eq!(cross_out.reach, crate::submip::SubMipReach::NotRun);

        let mut pool = crate::pool::CandidatePool::new(4);
        pool.insert(
            &km,
            crate::PrimalCandidate {
                values: short_inc,
                objective: number::Rational::from(0_i64),
                source: crate::CandidateSource::Rounding,
                rule: None,
            },
        );
        let dins_out = super::incumbent::sphere::run_dins_with_context(
            &km,
            &rel,
            &pool,
            ctx(),
            None,
            &mut clk,
        )
        .expect("dins short");
        assert!(dins_out.candidate.is_none());
    }

    #[test]
    fn rens_discovery_bounds_retries_and_uses_stop_on_first_while_present_only_rolls_back_soft() {
        struct RecordingInfeasibleRunner {
            calls: std::sync::Mutex<Vec<(usize, crate::submip::SubMipStopMode)>>,
        }
        impl crate::submip::SubSolveRunner for RecordingInfeasibleRunner {
            fn solve_submip(
                &self,
                req: crate::submip::SubSolveRequest<'_>,
                _cancel: Option<&clock::CancelToken>,
                _clock: &mut clock::DetClock,
            ) -> Result<crate::submip::SubMipOutcome, crate::HeurError> {
                if let Ok(mut guard) = self.calls.lock() {
                    guard.push((req.spec.fixed_integers.len(), req.spec.stop_mode));
                }
                Ok(crate::submip::SubMipOutcome {
                    presolve_infeasible: true,
                    ..crate::submip::SubMipOutcome::default()
                })
            }
        }

        // 16 binaries + 2 fractional binaries + 1 continuous variable so `total_ints == 18`.
        let n = 16_usize;
        let mut b = problem::builder::Builder::new();
        let xs: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let f0 = b.add_binary().expect("f0");
        let f1 = b.add_binary().expect("f1");
        let mut cover: Vec<_> = xs.iter().map(|&c| (c, 1_i64)).collect();
        cover.extend([(f0, 1_i64), (f1, 1_i64)]);
        b.add_linear(
            cover,
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_level(
            problem::objective::Sense::Minimize,
            xs.iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i % 2).unwrap_or(0)))
                .collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(500);
        let lp_pol = policy::LpBridgePolicy::default();

        // Case 1: discovery mode (`Absent`) -> `StopOnFirst`, bounded to 1 initial + 3 retries.
        let mut rel_all_int = vec![1.0_f64; n];
        rel_all_int.extend_from_slice(&[0.5, 0.5]);
        let rel_disc = space::Relaxed::new(rel_all_int);
        let disc_runner = RecordingInfeasibleRunner {
            calls: std::sync::Mutex::new(Vec::new()),
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let disc_ctx = super::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: milp_model::kernel::regime::IncumbentState::Absent,
            sub_presolver: None,
            sub_solver: Some(&disc_runner),
        };
        let _ = super::rens::run_rens_with_context(&km, &rel_disc, disc_ctx, None, &mut clk)
            .expect("disc rens ok");
        let disc_calls = disc_runner.calls.lock().expect("lock").clone();
        assert_eq!(
            disc_calls.len(),
            4,
            "1 initial + max 3 retries: {disc_calls:?}"
        );
        assert!(
            disc_calls
                .iter()
                .all(|&(_, mode)| mode == crate::submip::SubMipStopMode::StopOnFirst)
        );

        // Case 2: present incumbent with speculative fractional rounding -> `ContinueImproving`,
        // exactly 1 retry truncating back to `hard_fixed_len` (no halving past hard fixes).
        let mut rel_spec = vec![1.0_f64; 4];
        rel_spec.extend(std::iter::repeat_n(0.7, n - 4));
        rel_spec.extend_from_slice(&[0.5, 0.5]);
        let rel_pres = space::Relaxed::new(rel_spec);
        let pres_runner = RecordingInfeasibleRunner {
            calls: std::sync::Mutex::new(Vec::new()),
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let pres_ctx = super::SubMipContext {
            shared_model: None,
            root_prop: None,
            structure: None,
            warm_basis: None,
            local_boxes: None,
            active_slot: 0,
            heur_policy: &heur_pol,
            lp_policy: &lp_pol,
            incumbent_state: milp_model::kernel::regime::IncumbentState::Present,
            sub_presolver: None,
            sub_solver: Some(&pres_runner),
        };
        let _ = super::rens::run_rens_with_context(&km, &rel_pres, pres_ctx, None, &mut clk)
            .expect("present rens ok");
        let pres_calls = pres_runner.calls.lock().expect("lock").clone();
        assert_eq!(
            pres_calls.len(),
            2,
            "1 initial + 1 hard-only rollback: {pres_calls:?}"
        );
        assert!(
            pres_calls
                .iter()
                .all(|&(_, mode)| mode == crate::submip::SubMipStopMode::ContinueImproving)
        );
        let first_len = pres_calls.first().map_or(0, |&(l, _)| l);
        let retry_len = pres_calls.get(1).map_or(0, |&(l, _)| l);
        assert!(first_len > retry_len && retry_len == 4, "{pres_calls:?}");
    }
}
