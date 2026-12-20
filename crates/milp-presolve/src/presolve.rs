//! Exact deterministic primal presolve coordinator.
//!
//! Coordinates primal fixpoint cleaning, six-phase native indicator handling,
//! clique/implication graph extraction, ranked probing and generalized `O(k log k)`
//! cardinality covering refutation, equality substitution, parallel row/column merging,
//! dual lock fixing, connected component decomposition, LP-free trivial block solving,
//! lossless bidirectional [`postsolve::Postsolve`] emission, and replay verification.
//!
//! All execution is strictly deterministic and metered via [`milp_core::clock::DetClock`]
//! governed by [`milp_model::policy::PresolvePolicy`] without any simplex LP solver dependency.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

pub mod aggregate;
pub mod clean;
pub mod clique;
pub mod component;
pub mod cover;
pub mod disjunctive;
pub(crate) mod disjunctive_eval;
pub mod emit;
mod emit_structure;
pub mod indicator;
mod indicator_shadow;
pub mod math;
mod math_row;
pub mod postsolve;
pub mod probing;
mod probing_rank;
pub mod record;
pub mod reduce;
mod reduce_dominance;
mod reduce_dual;
mod reduce_subst;
mod reduce_witness;
pub mod replay;
mod replay_ops;
pub mod trivial;
pub mod working;
mod working_rows;

use milp_core::{clock, problem, space};
use milp_model::kernel;
use milp_model::policy;

/// Summary configuration binding presolve reductions to [`policy::PresolvePolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PresolveContext {
    /// Active presolve policy.
    pub policy: policy::PresolvePolicy,
}

/// Primal presolve execution driver governed by [`policy::PresolvePolicy`].
pub struct Presolve;

impl PresolveContext {
    /// Creates a [`PresolveContext`] wrapping `policy`.
    #[must_use]
    pub const fn new(policy: policy::PresolvePolicy) -> Self {
        Self { policy }
    }

    /// Runs primal presolve over `problem` under `acceptance`, optional `hold_lowering`,
    /// cancellation token, and deterministic `clock`.
    pub fn run(
        &self,
        problem: &problem::Problem,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        Presolve::run(
            problem,
            self.policy,
            acceptance,
            hold_lowering,
            cancel,
            clock,
        )
    }
}

impl Presolve {
    /// Executes multi-round primal presolve with smooth effort decay and partial-crush safety.
    pub fn run(
        problem: &problem::Problem,
        policy: policy::PresolvePolicy,
        acceptance: space::Acceptance,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<record::Outcome, record::PresolveError> {
        if policy.enabled.is_off() {
            return unchanged_outcome(
                problem,
                record::Counts {
                    work_sub_ticks: clock.spent_sub_ticks(),
                    ..record::Counts::default()
                },
                clock,
            );
        }

        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return unchanged_outcome(problem, record::Counts::default(), clock);
        }

        let mut ws = working::Working::from_problem(problem, hold_lowering, clock)?;
        let init_nnz = ws.total_live_nnz().max(1);
        let max_rounds = policy.rounds.as_usize();
        let effort_base = math::presolve_work_base(init_nnz);
        // Scale default `effort_factor = 16` to `16 * effort_base` WorkUnits (`16,384 WU` floor)
        // for round 0, decaying smoothly toward a `4,096 WU` floor on subsequent rounds.
        let mut round_budget_sub_ticks = effort_base
            .saturating_mul(u64::from(policy.effort_factor.get()))
            .saturating_mul(1_024)
            .max(16_777_216);

        let mut last_cliques: Option<clique::CliqueAnalysis> = None;
        let mut stopped_reason: Option<clock::StopReason> = None;
        let mut any_modification = false;
        let mut gates = RoundPassGates::default();
        let effort = policy.effort_factor.get();

        for round_idx in 0..max_rounds {
            if clock::CancelToken::any_cancelled(cancel) {
                stopped_reason = Some(clock::StopReason::Cancelled);
                break;
            }
            if round_idx > 0 {
                let decay = u64::from(policy.effort_decay_per_mille.get());
                round_budget_sub_ticks = round_budget_sub_ticks
                    .saturating_mul(decay)
                    .saturating_div(1_000)
                    .max(4_194_304);
            }
            let mut frame = clock.push_frame_sub_ticks(round_budget_sub_ticks);
            let prev_nnz = ws.total_live_nnz();
            let prev_live_cols = ws.eliminated.iter().filter(|&&e| !e).count();
            let prev_recs = ws.records.len();

            // 1. Clean + activity + cardinality fixpoint.
            match clean::run(&mut ws, acceptance, cancel, frame.clock_mut()) {
                Ok(cont) => {
                    if !cont {
                        stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                        break;
                    }
                }
                Err(c) => {
                    return Ok(infeasible_outcome(
                        &ws,
                        c,
                        frame.clock_mut().spent_sub_ticks(),
                    ));
                }
            }

            let cur_nnz = ws.total_live_nnz().max(1);

            // 2. Native six-phase indicator pass (gated by yield/triggers after round 0).
            if gates.indicator.should_run(round_idx, ws_revision(&ws)) {
                let ind_cap = presolve_pass_sub_ticks(cur_nnz, 6, effort);
                let ind_res = {
                    let mut iframe = frame.push_frame_sub_ticks(ind_cap);
                    let res = indicator::run(
                        &mut ws,
                        problem,
                        policy.indicator,
                        policy.big_m_numeric_limit.get(),
                        acceptance,
                        cancel,
                        iframe.clock_mut(),
                    );
                    let _ = iframe.finish();
                    res
                };
                match ind_res {
                    Ok(prog) => gates
                        .indicator
                        .record(PassYield::from_progress(prog), ws_revision(&ws)),
                    Err(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 3. Linear matrix reductions: coefficient tightening, parallel rows, and fast column reductions.
            if policy.strengthen.is_on()
                && gates.tighten_coeff.should_run(round_idx, ws_revision(&ws))
            {
                let coeff_cap = presolve_pass_sub_ticks(cur_nnz, 5, effort);
                let coeff_res = {
                    let mut tframe = frame.push_frame_sub_ticks(coeff_cap);
                    let res = reduce::tighten_coefficients(&mut ws, cancel, tframe.clock_mut());
                    let _ = tframe.finish();
                    res
                };
                match coeff_res {
                    Ok(prog) => gates
                        .tighten_coeff
                        .record(PassYield::from_progress(prog), ws_revision(&ws)),
                    Err(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }
            if gates.parallel_rows.should_run(round_idx, ws_revision(&ws)) {
                let prow_cap = presolve_pass_sub_ticks(cur_nnz, 5, effort);
                let prow_res = {
                    let mut rframe = frame.push_frame_sub_ticks(prow_cap);
                    let res = reduce::merge_parallel_rows(&mut ws, cancel, rframe.clock_mut());
                    let _ = rframe.finish();
                    res
                };
                match prow_res {
                    Ok(prog) => gates
                        .parallel_rows
                        .record(PassYield::from_progress(prog), ws_revision(&ws)),
                    Err(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }
            let fast_ctx = FastColCtx {
                acceptance,
                round_idx,
                nnz: cur_nnz,
                effort,
                aggregate_fill_per_mille: policy.aggregate_fill_per_mille,
                aggregate_max_dynamism: policy.aggregate_max_dynamism,
                probing_roi: policy.probing_roi,
                cancel,
            };
            match run_fast_column_reductions(
                &mut ws,
                problem,
                fast_ctx,
                &mut gates,
                frame.clock_mut(),
            ) {
                Ok(_) => {}
                Err(c) => {
                    return Ok(infeasible_outcome(
                        &ws,
                        c,
                        frame.clock_mut().spent_sub_ticks(),
                    ));
                }
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 4. Clique/GUB/implication graph -> probing -> Tarjan SCC equivalence harvesting.
            let mut probing_prog = false;
            let mut scc_progressed = false;
            if policy.structure.is_on()
                && (round_idx == 0 || ws.binary_dirty)
                && !clock::CancelToken::any_cancelled(cancel)
                && !frame.is_expired()
            {
                ws.binary_dirty = false;
                let clique_nnz = ws.total_live_nnz().max(1);
                let clique_cap = presolve_pass_sub_ticks(clique_nnz, 2, effort);
                let mut ca = {
                    let mut cframe = frame.push_frame_sub_ticks(clique_cap);
                    let res = clique::run(&mut ws, acceptance, cancel, cframe.clock_mut());
                    let _ = cframe.finish();
                    match res {
                        Ok(c) => c,
                        Err(c) => {
                            return Ok(infeasible_outcome(
                                &ws,
                                c,
                                frame.clock_mut().spent_sub_ticks(),
                            ));
                        }
                    }
                };
                if !clock::CancelToken::any_cancelled(cancel) && !frame.is_expired() {
                    // GUB linking reads the clique table, so it gets the clique pass budget.
                    let mut gframe = frame.push_frame_sub_ticks(clique_cap);
                    let res = clique::link_gubs(&mut ws, &mut ca, cancel, gframe.clock_mut());
                    let _ = gframe.finish();
                    if let Err(c) = res {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
                if policy.strengthen.is_on() && !frame.is_expired() {
                    if gates.probing.should_run(round_idx, ws_revision(&ws)) {
                        let probe_cap = presolve_pass_sub_ticks(clique_nnz, 4, effort);
                        let mut pframe = frame.push_frame_sub_ticks(probe_cap);
                        let res = probing::run_with_policy(
                            &mut ws,
                            &mut ca.implications,
                            acceptance,
                            u64::from(effort),
                            policy.probing_roi,
                            cancel,
                            pframe.clock_mut(),
                        );
                        let _ = pframe.finish();
                        match res {
                            Ok(prog) => {
                                probing_prog = prog;
                                gates
                                    .probing
                                    .record(PassYield::from_progress(prog), ws_revision(&ws));
                            }
                            Err(c) => {
                                return Ok(infeasible_outcome(
                                    &ws,
                                    c,
                                    frame.clock_mut().spent_sub_ticks(),
                                ));
                            }
                        }
                    }
                    if !clock::CancelToken::any_cancelled(cancel) && !frame.is_expired() {
                        let scc_cap = presolve_pass_sub_ticks(clique_nnz, 3, effort);
                        let mut sframe = frame.push_frame_sub_ticks(scc_cap);
                        let res = clique::harvest_implication_scc(
                            &mut ws,
                            &ca.implications,
                            acceptance,
                            cancel,
                            sframe.clock_mut(),
                        );
                        let _ = sframe.finish();
                        match res {
                            Ok(prog) => scc_progressed = prog,
                            Err(c) => {
                                return Ok(infeasible_outcome(
                                    &ws,
                                    c,
                                    frame.clock_mut().spent_sub_ticks(),
                                ));
                            }
                        }
                    }
                }
                last_cliques = Some(ca);
            }

            if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired() {
                stopped_reason = Some(stop_reason_now(cancel, frame.clock_mut()));
                break;
            }

            // 5. Re-run fast column reductions so probing and SCC equivalences substitute same-round.
            if probing_prog || scc_progressed {
                let post_ctx = FastColCtx {
                    acceptance,
                    round_idx,
                    nnz: ws.total_live_nnz().max(1),
                    effort,
                    aggregate_fill_per_mille: policy.aggregate_fill_per_mille,
                    aggregate_max_dynamism: policy.aggregate_max_dynamism,
                    probing_roi: policy.probing_roi,
                    cancel,
                };
                match run_fast_column_reductions(
                    &mut ws,
                    problem,
                    post_ctx,
                    &mut gates,
                    frame.clock_mut(),
                ) {
                    Ok(_) => {}
                    Err(c) => {
                        return Ok(infeasible_outcome(
                            &ws,
                            c,
                            frame.clock_mut().spent_sub_ticks(),
                        ));
                    }
                }
            }

            // Post-round cleanup to fold any newly fixed values/rows cleanly.
            match clean::run(&mut ws, acceptance, cancel, frame.clock_mut()) {
                Ok(_) => {}
                Err(c) => {
                    return Ok(infeasible_outcome(
                        &ws,
                        c,
                        frame.clock_mut().spent_sub_ticks(),
                    ));
                }
            }

            ws.counts.rounds = ws.counts.rounds.saturating_add(1);
            let round_recs = ws.records.len().saturating_sub(prev_recs);
            if round_recs > 0 {
                any_modification = true;
            }
            let now_nnz = ws.total_live_nnz();
            let now_live_cols = ws.eliminated.iter().filter(|&&e| !e).count();
            let removed_nnz = prev_nnz.saturating_sub(now_nnz);
            let removed_cols = prev_live_cols.saturating_sub(now_live_cols);
            let removed_per_mille = removed_nnz
                .saturating_mul(1_000)
                .checked_div(prev_nnz)
                .unwrap_or(0);
            let removed_cols_per_mille = removed_cols
                .saturating_mul(1_000)
                .checked_div(prev_live_cols)
                .unwrap_or(0);

            if removed_nnz == 0 && removed_cols == 0 && round_recs == 0 {
                break;
            }
            // Terminate gracefully if reduction tail drops below configured threshold once minimum rounds ran.
            let least = policy.least_removed_per_mille.get() as usize;
            if ws.counts.rounds >= policy.min_rounds_before_least.as_usize()
                && removed_per_mille < least
                && removed_cols_per_mille < least
            {
                break;
            }
        }

        // 5. O(N+M+nnz) connected-component decomposition + LP-free trivial block solving.
        let decomp = component::decompose(&ws, clock);
        if stopped_reason.is_none()
            && policy.trivial_block_solve.is_on()
            && !clock::CancelToken::any_cancelled(cancel)
            && !clock.is_frame_expired()
        {
            match trivial::solve_trivial_components(
                &mut ws, problem, &decomp, acceptance, cancel, clock,
            ) {
                Ok(rep) => {
                    if rep.solved_trivial > 0 {
                        any_modification = true;
                    }
                }
                Err(c) => return Ok(infeasible_outcome(&ws, c, clock.spent_sub_ticks())),
            }
        }

        let comp_report = record::ComponentReport {
            total_components: decomp.components.len(),
            solved_trivial: ws.counts.trivial_blocks_solved,
        };

        ws.counts.work_sub_ticks = clock.spent_sub_ticks();

        if let Some(reason) = stopped_reason {
            if let Some(contradiction) = emit::first_empty_row_contradiction(&ws)? {
                return Ok(infeasible_outcome(
                    &ws,
                    contradiction,
                    clock.spent_sub_ticks(),
                ));
            }
            if policy.partial_crush_no_rollback.is_off() && !any_modification {
                return unchanged_outcome(problem, ws.counts, clock);
            }
            let emitted = emit::emit_reduced(&ws, problem, last_cliques.as_ref(), clock)?;
            let partial = record::Reduced {
                problem: emitted.problem,
                postsolve: emitted.postsolve,
                structure: emitted.structure,
                probe_observations: emitted.probe_observations,
                records: ws.records,
                counts: ws.counts,
                components: comp_report,
            };
            return Ok(record::Outcome::Stopped(Box::new(record::Stopped {
                reason,
                partial,
            })));
        }

        if let Some(contradiction) = emit::first_empty_row_contradiction(&ws)? {
            return Ok(infeasible_outcome(
                &ws,
                contradiction,
                clock.spent_sub_ticks(),
            ));
        }

        if !any_modification
            && ws.records.is_empty()
            && ws.substitutions.is_empty()
            && ws.merges.is_empty()
        {
            return unchanged_outcome(problem, ws.counts, clock);
        }

        let emitted = emit::emit_reduced(&ws, problem, last_cliques.as_ref(), clock)?;

        Ok(record::Outcome::Reduced(Box::new(record::Reduced {
            problem: emitted.problem,
            postsolve: emitted.postsolve,
            structure: emitted.structure,
            probe_observations: emitted.probe_observations,
            records: ws.records,
            counts: ws.counts,
            components: comp_report,
        })))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum PassYield {
    #[default]
    Unchanged,
    Progressed,
}

impl PassYield {
    const fn from_progress(progressed: bool) -> Self {
        if progressed {
            Self::Progressed
        } else {
            Self::Unchanged
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PassGate {
    last_yield: PassYield,
    rev_after_run: usize,
}

impl PassGate {
    /// A deterministic pass re-run on unchanged input repeats its last outcome, so it runs
    /// again only after it yielded or the working model changed since it finished.
    const fn should_run(self, round_idx: usize, cur_rev: usize) -> bool {
        round_idx == 0
            || matches!(self.last_yield, PassYield::Progressed)
            || cur_rev != self.rev_after_run
    }

    const fn record(&mut self, last_yield: PassYield, rev_after_run: usize) {
        self.last_yield = last_yield;
        self.rev_after_run = rev_after_run;
    }
}

#[derive(Clone, Copy, Default)]
struct RoundPassGates {
    indicator: PassGate,
    tighten_coeff: PassGate,
    parallel_rows: PassGate,
    subst_eq: PassGate,
    parallel_cols: PassGate,
    dual_fix: PassGate,
    probing: PassGate,
}

#[derive(Clone, Copy)]
struct FastColCtx<'a> {
    acceptance: space::Acceptance,
    round_idx: usize,
    nnz: usize,
    effort: u32,
    aggregate_fill_per_mille: policy::PerMille,
    aggregate_max_dynamism: policy::PositiveU64,
    probing_roi: policy::Switch,
    cancel: Option<&'a clock::CancelToken>,
}

fn ws_revision(ws: &working::Working) -> usize {
    ws.records
        .len()
        .saturating_add(ws.substitutions.len())
        .saturating_add(ws.merges.len())
        .saturating_add(ws.counts.cols_removed)
        .saturating_add(ws.counts.rows_removed)
        .saturating_add(ws.counts.bounds_tightened)
        .saturating_add(ws.counts.coeffs_tightened)
        .saturating_add(ws.counts.indicators_reduced)
        .saturating_add(ws.counts.cardinalities_reduced)
        .saturating_add(ws.counts.probing_fixings)
        .saturating_add(ws.transforms.len())
        .saturating_add(ws.dominated.len())
        .saturating_add(ws.clique_weakened_rows.len())
}

fn run_fast_column_reductions(
    ws: &mut working::Working,
    problem: &problem::Problem,
    ctx: FastColCtx<'_>,
    gates: &mut RoundPassGates,
    clock: &mut clock::DetClock,
) -> Result<(), record::Contradiction> {
    let pass_cap = presolve_pass_sub_ticks(ctx.nnz, 5, ctx.effort);

    if gates.subst_eq.should_run(ctx.round_idx, ws_revision(ws)) {
        let mut sframe = clock.push_frame_sub_ticks(pass_cap);
        let res = aggregate::substitute_equalities_with_policy(
            ws,
            ctx.acceptance,
            ctx.aggregate_fill_per_mille,
            ctx.aggregate_max_dynamism,
            ctx.cancel,
            sframe.clock_mut(),
        );
        let _ = sframe.finish();
        gates
            .subst_eq
            .record(PassYield::from_progress(res?), ws_revision(ws));
    }
    if clock::CancelToken::any_cancelled(ctx.cancel) || clock.is_frame_expired() {
        return Ok(());
    }
    if gates
        .parallel_cols
        .should_run(ctx.round_idx, ws_revision(ws))
    {
        let mut mframe = clock.push_frame_sub_ticks(pass_cap);
        let res = reduce::merge_parallel_cols(ws, ctx.acceptance, ctx.cancel, mframe.clock_mut());
        let _ = mframe.finish();
        gates
            .parallel_cols
            .record(PassYield::from_progress(res?), ws_revision(ws));
    }
    if clock::CancelToken::any_cancelled(ctx.cancel) || clock.is_frame_expired() {
        return Ok(());
    }
    if gates.dual_fix.should_run(ctx.round_idx, ws_revision(ws)) {
        let mut dframe = clock.push_frame_sub_ticks(pass_cap);
        let res = reduce::dual_fix_with_policy(
            ws,
            problem,
            ctx.acceptance,
            ctx.probing_roi,
            ctx.cancel,
            dframe.clock_mut(),
        );
        let _ = dframe.finish();
        gates
            .dual_fix
            .record(PassYield::from_progress(res?), ws_revision(ws));
    }

    Ok(())
}

fn unchanged_outcome(
    problem: &problem::Problem,
    counts: record::Counts,
    clock: &mut clock::DetClock,
) -> Result<record::Outcome, record::PresolveError> {
    let initial_km = kernel::model::Model::from_problem(problem)
        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
    let initial_struct = kernel::structure::Structure::extract_from_model(&initial_km, clock);
    Ok(record::Outcome::Unchanged {
        postsolve: Box::new(postsolve::Postsolve::identity()),
        structure: Box::new(initial_struct),
        counts,
    })
}

fn presolve_pass_sub_ticks(nnz: usize, mult: u64, effort_factor: u32) -> u64 {
    math::presolve_work_base(nnz)
        .saturating_mul(mult)
        .saturating_mul(u64::from(effort_factor.max(1)))
        .saturating_mul(64)
        .max(mult.saturating_mul(1_048_576))
}

fn stop_reason_now(
    cancel: Option<&clock::CancelToken>,
    clock: &clock::DetClock,
) -> clock::StopReason {
    if clock::CancelToken::any_cancelled(cancel) {
        clock::StopReason::Cancelled
    } else if clock.is_frame_expired() {
        clock::StopReason::WorkLimit
    } else {
        clock::StopReason::Cancelled
    }
}

fn infeasible_outcome(
    ws: &working::Working,
    contradiction: record::Contradiction,
    sub_ticks: u64,
) -> record::Outcome {
    let mut counts = ws.counts;
    counts.work_sub_ticks = sub_ticks;
    record::Outcome::Infeasible {
        contradiction,
        records: ws.records.clone(),
        counts,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{check, clock, domain, problem, space};
    use milp_exact::number;
    use milp_model::policy;

    use super::record;

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn presolve_fixes_trivial_and_checks_postsolve() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).unwrap();
        let y = b.add_integer(0, 5).unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 2)],
            domain::Range::AtLeast(10),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.objective(vec![(x, 1), (y, 3)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let out = super::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk,
        )
        .unwrap();

        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        assert_eq!(red.problem.columns().len(), 0);
        let orig = red
            .postsolve
            .try_uncrush(&space::Point::new(vec![]))
            .unwrap();
        assert_eq!(orig.values(), &[5, 0]);
        let rats: Vec<number::Rational> = orig
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn parallel_merge_then_substituted_or_fixed_rep_postsolve_and_replay_exact() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Degenerate tied instance: x0+x1+x2+x3 == 2, x0+x1 >= 1, x2+x3 <= 1, min 3*(x0+x1+x2+x3).
        let mut b1 = problem::builder::Builder::new();
        let x0 = b1.add_binary().unwrap();
        let x1 = b1.add_binary().unwrap();
        let x2 = b1.add_binary().unwrap();
        let x3 = b1.add_binary().unwrap();
        b1.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            domain::Range::Equal(2),
            tag(0),
        )
        .unwrap();
        b1.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(1), tag(1))
            .unwrap();
        b1.add_linear_domain(vec![(x2, 1), (x3, 1)], domain::Range::AtMost(1), tag(2))
            .unwrap();
        b1.objective(vec![(x0, 3), (x1, 3), (x2, 3), (x3, 3)])
            .unwrap();
        let p1 = b1.build().unwrap();

        let mut clk1 = test_clock();
        let out1 = super::Presolve::run(
            &p1,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk1,
        )
        .unwrap();
        let record::Outcome::Reduced(red1) = out1 else {
            panic!("expected Reduced for degenerate tied instance");
        };
        let mut rclk1 = test_clock();
        super::replay::verify_replay(&p1, &red1.records, None, &mut rclk1).unwrap();
        let red_pt1 = space::Point::new(vec![0; red1.problem.columns().len()]);
        let orig_pt1 = red1.postsolve.try_uncrush(&red_pt1).unwrap();
        let rats1: Vec<number::Rational> = orig_pt1
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        let lvls1 = check::check_problem(&p1, &rats1, check::CheckMode::Integral).unwrap();
        let off1 = red1
            .postsolve
            .objective_offsets()
            .unwrap()
            .first()
            .copied()
            .unwrap_or(0);
        assert_eq!(off1, 6);
        assert_eq!(lvls1.first(), Some(&number::Rational::from(6_i64)));

        // Also check `uncrush_rational`, `uncrush_relaxed`, and `crush` stay consistent.
        let red_rats1: Vec<number::Rational> = red_pt1
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        let orig_rats1 = red1.postsolve.uncrush_rational(&red_rats1).unwrap();
        assert_eq!(orig_rats1, rats1);
        let orig_rel1 = red1
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(vec![
                0.0;
                red1.problem.columns().len()
            ]))
            .unwrap();
        assert_eq!(orig_rel1.width(), 4);
        assert_eq!(red1.postsolve.crush(&orig_pt1).unwrap(), red_pt1);

        // 2. Merged rep fixed at combined sum `2` splits `(1, 1)` cleanly within `[0, 1]^2`.
        let mut b2 = problem::builder::Builder::new();
        let y0 = b2.add_binary().unwrap();
        let y1 = b2.add_binary().unwrap();
        let y2 = b2.add_binary().unwrap();
        let y3 = b2.add_binary().unwrap();
        b2.add_linear_domain(
            vec![(y0, 1), (y1, 1), (y2, 1), (y3, 1)],
            domain::Range::AtLeast(2),
            tag(0),
        )
        .unwrap();
        b2.add_linear_domain(
            vec![(y0, 2), (y1, 2), (y2, 3), (y3, 3)],
            domain::Range::AtMost(5),
            tag(1),
        )
        .unwrap();
        b2.objective(vec![(y0, 2), (y1, 2), (y2, 3), (y3, 3)])
            .unwrap();
        let p2 = b2.build().unwrap();

        let mut clk2 = test_clock();
        let out2 = super::Presolve::run(
            &p2,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk2,
        )
        .unwrap();
        let record::Outcome::Reduced(red2) = out2 else {
            panic!("expected Reduced for merged fixed/substituted instance");
        };
        let mut rclk2 = test_clock();
        super::replay::verify_replay(&p2, &red2.records, None, &mut rclk2).unwrap();
        let red_pt2 = space::Point::new(vec![0; red2.problem.columns().len()]);
        let orig_pt2 = red2.postsolve.try_uncrush(&red_pt2).unwrap();
        assert_eq!(orig_pt2.values(), &[1, 1, 0, 0]);
        let rats2: Vec<number::Rational> = orig_pt2
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        let lvls2 = check::check_problem(&p2, &rats2, check::CheckMode::Integral).unwrap();
        assert_eq!(lvls2.first(), Some(&number::Rational::from(4_i64)));
    }

    #[test]
    fn trivial_block_solve_off_preserves_tiny_component_until_enabled() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_binary().unwrap();
        b.add_linear_domain(
            vec![(x0, 2), (x1, 3), (x2, 4)],
            domain::Range::AtLeast(5),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.objective(vec![(x0, 4), (x1, 5), (x2, 6)]).unwrap();
        let prob = b.build().unwrap();

        let mut off_pol = policy::PresolvePolicy::default();
        off_pol.trivial_block_solve = policy::Switch::Off;
        let mut clk_off = test_clock();
        let out_off = super::Presolve::run(
            &prob,
            off_pol,
            space::Acceptance::Every,
            None,
            None,
            &mut clk_off,
        )
        .unwrap();
        let off_counts = match out_off {
            record::Outcome::Reduced(red) => red.counts,
            record::Outcome::Unchanged { counts, .. } => counts,
            other => panic!("unexpected presolve outcome when trivial_block_solve=Off: {other:?}"),
        };
        assert_eq!(off_counts.trivial_blocks_solved, 0);

        let mut clk_on = test_clock();
        let out_on = super::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk_on,
        )
        .unwrap();
        let record::Outcome::Reduced(red_on) = out_on else {
            panic!("expected Reduced when trivial_block_solve=On");
        };
        assert_eq!(red_on.counts.trivial_blocks_solved, 1);
        assert!(red_on.problem.columns().is_empty());
    }

    #[test]
    fn free_column_retains_open_sides_across_working_and_emitted_problem() {
        let mut b = problem::builder::Builder::new();
        let x_free = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let z_free = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Free,
                    problem::column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let x_bin = b.add_binary().unwrap();
        let y_fix = b.add_integer(1, 1).unwrap();
        let tag = problem::constraint::Tag::new(0);
        // Couple `x_free` to unbounded `z_free` with mixed inequality signs and degree 3
        // so `x_free` keeps open sides while `y_fix` triggers presolve reduction.
        b.add_linear_domain(
            vec![(x_free, 1), (z_free, -1)],
            domain::Range::AtLeast(-5),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x_free, 1), (z_free, 1), (x_bin, -2)],
            domain::Range::AtLeast(-4),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x_free, -1), (z_free, 1)],
            domain::Range::AtLeast(-10),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x_bin, 1), (y_fix, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.objective(vec![(x_free, 1), (x_bin, 1), (y_fix, 3)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let ws = super::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            ws.opens
                .first()
                .is_some_and(|o| o.lower_open && o.upper_open)
        );

        let out = super::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk,
        )
        .unwrap();
        let red = match out {
            record::Outcome::Reduced(r) => r,
            other => panic!("expected Reduced outcome, got {other:?}"),
        };
        let free_cols: Vec<_> = red
            .problem
            .columns()
            .iter()
            .filter(|(_, c)| {
                matches!(c.lower(), problem::column::Side::Free)
                    && matches!(c.upper(), problem::column::Side::Free)
            })
            .collect();
        assert_eq!(free_cols.len(), 2);
    }

    #[test]
    fn continuous_pivot_fractional_bound_excursion_blocks_implied_free_elimination() {
        // 2 * x_cont - y_bin == 0 with x_cont <= 0 forbids y_bin = 1 (`x_cont = 0.5 > 0`).
        // Integer floor_div(1, 2) = 0 <= 0 would wrongly deem x_cont implied-free, and
        // exact singleton bound substitution must preserve `y_bin = 0` when `x_cont` has `deg == 1`.
        let mut b = problem::builder::Builder::new();
        let x_cont = b.add_continuous(-10, 0).unwrap();
        let y_bin = b.add_binary().unwrap();
        let z_bin = b.add_binary().unwrap();
        let tag = problem::constraint::Tag::new(0);
        // Second incidence on `x_cont` ensures `deg > 1` so implied-free elimination is tested directly.
        b.add_linear_domain(
            vec![(x_cont, 2), (y_bin, -1)],
            domain::Range::Equal(0),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x_cont, 1), (z_bin, 1)],
            domain::Range::AtLeast(-10),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.objective(vec![(y_bin, -10), (z_bin, 1)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = super::working::Working::from_problem(&prob, None, &mut clk).unwrap();
        // Verify implied-free check still rejects fractional bound excursion on `x_cont`,
        // while doubleton box projection preserves `y_bin = 0` cleanly.
        let rest_span = super::math::Span::over(&[(1, -1)], &ws.boxes, &ws.opens).unwrap();
        let (lo_ok, hi_ok) = super::reduce::pivot_implied_free_sides_from_rest_span(
            *ws.boxes.first().unwrap(),
            *ws.opens.first().unwrap(),
            2,
            0,
            rest_span,
            super::reduce::PivotRowIntegrality::HasContinuous,
        );
        assert!(!(lo_ok && hi_ok));
        let _sub =
            super::reduce::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap();
        assert_eq!(ws.fixed_value(1), Some(0));
    }

    #[test]
    fn min_rounds_before_least_runs_two_rounds_and_probing_scc_substitutes_same_round() {
        // Construct two binaries coupled via an integer helper so probing discovers a 3-cycle
        // implication (`x0 -> x1 -> x2 -> x0`), Tarjan SCC collapses them, and same-round
        // substitution eliminates the equivalents before round 1.
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().unwrap();
        let x1 = b.add_binary().unwrap();
        let x2 = b.add_binary().unwrap();
        let aux = b.add_integer(0, 10).unwrap();
        let tag = problem::constraint::Tag::new(0);
        b.add_indicator_domain(
            x0,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x1, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_indicator_domain(
            x1,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x2, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_indicator_domain(
            x2,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x0, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x0, 2), (x1, 3), (aux, 1)],
            domain::Range::AtLeast(4),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        b.objective(vec![(x0, 1), (x1, 2), (x2, 3), (aux, 4)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut pol = policy::PresolvePolicy::default();
        assert_eq!(pol.min_rounds_before_least.get(), 2);
        pol.least_removed_per_mille = policy::PerMille::ONE_THOUSAND;

        // With min_rounds_before_least = 1, a high least_removed threshold stops after 1 round.
        pol.min_rounds_before_least = policy::PositiveCount::const_new(1);
        let mut clk_one = test_clock();
        let out_one = super::Presolve::run(
            &prob,
            pol,
            space::Acceptance::Every,
            None,
            None,
            &mut clk_one,
        )
        .unwrap();
        let record::Outcome::Reduced(red_one) = out_one else {
            panic!("expected Reduced");
        };
        assert_eq!(red_one.counts.rounds, 1);
        assert!(red_one.records.iter().any(|r| matches!(
            r,
            record::Record::BinaryEquivalent { .. } | record::Record::Substituted { .. }
        )));

        // Setting min_rounds_before_least = 2 forces at least two rounds.
        pol.min_rounds_before_least = policy::PositiveCount::const_new(2);
        let mut clk = test_clock();
        let out = super::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut clk)
            .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        assert!(red.counts.rounds >= 2);
        assert!(red.records.iter().any(|r| matches!(
            r,
            record::Record::BinaryEquivalent { .. } | record::Record::Substituted { .. }
        )));
    }

    /// Set-partitioning rows of length `len` over columns covering `degree` rows each, plus
    /// `dups` parallel copies per column class.
    /// The gate of a pass that yielded nothing closes on the unchanged model and reopens once
    /// a later pass of the round changes it, here a parallel-column merge, across sizes.
    #[test]
    fn pass_gate_reruns_an_idle_pass_after_a_later_pass_changes_the_model() {
        for pairs in [2_usize, 16, 128] {
            let mut b = problem::builder::Builder::new();
            let mut row = Vec::new();
            let mut obj = Vec::new();
            for p in 0..pairs {
                // Two identical integer columns per pair: parallel, so they merge.
                let cost = i64::try_from(1 + p % 5).unwrap();
                for _ in 0..2 {
                    let x = b.add_integer(0, 3).unwrap();
                    row.push((x, i64::try_from(1 + p % 3).unwrap()));
                    obj.push((x, cost));
                }
            }
            b.add_linear_domain(
                row,
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .unwrap();
            b.objective(obj).unwrap();
            let prob = b.build().unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut ws = super::working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let mut gate = super::PassGate::default();
            assert!(gate.should_run(0, super::ws_revision(&ws)));
            let yielded = super::reduce::substitute_equalities(
                &mut ws,
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .unwrap();
            assert!(!yielded, "pairs={pairs}: no equality to substitute");
            gate.record(
                super::PassYield::from_progress(yielded),
                super::ws_revision(&ws),
            );
            assert!(
                !gate.should_run(1, super::ws_revision(&ws)),
                "pairs={pairs}"
            );
            let merged = super::reduce::merge_parallel_cols(
                &mut ws,
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .unwrap();
            assert!(merged, "pairs={pairs}: parallel columns did not merge");
            assert!(gate.should_run(1, super::ws_revision(&ws)), "pairs={pairs}");
        }
    }

    fn set_partition_model(
        rows: usize,
        len: usize,
        degree: usize,
        dups: usize,
    ) -> (problem::Problem, usize) {
        let mut b = problem::builder::Builder::new();
        let classes = rows * len / degree;
        let mut row_terms: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); rows];
        let mut obj = Vec::new();
        for class in 0..classes {
            // An odd stride is coprime to the power-of-two row count, so the `degree` rows
            // are distinct and every column has exactly that degree.
            let stride = 2 * (class / rows % 5) + 1;
            for copy in 0..=dups {
                let col = b.add_binary().unwrap();
                obj.push((col, i64::try_from(1 + class % 7 + copy).unwrap()));
                for k in 0..degree {
                    let r = (class + k * stride) % rows;
                    row_terms.get_mut(r).unwrap().push((col, 1));
                }
            }
        }
        // A costly singleton per row keeps every rung feasible.
        for (r, terms) in row_terms.iter_mut().enumerate() {
            let col = b.add_binary().unwrap();
            obj.push((col, i64::try_from(64 + r).unwrap()));
            terms.push((col, 1));
        }
        let nnz = row_terms.iter().map(Vec::len).sum();
        assert_eq!(nnz, classes * (dups + 1) * degree + rows);
        for (r, terms) in row_terms.into_iter().enumerate() {
            b.add_linear_domain(
                terms,
                domain::Range::Equal(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(r).unwrap(),
                )),
            )
            .unwrap();
        }
        b.objective(obj).unwrap();
        (b.build().unwrap(), nnz)
    }

    /// Long set-partitioning rows: presolve work per nonzero does not grow with row length
    /// (4x rungs, each within 2x of the last, so a per-row-length factor fails), row count,
    /// exact column degree and duplicate count, the duplicate columns are removed, and the
    /// run repeats bit for bit.
    #[test]
    fn set_partition_presolve_work_per_nonzero_is_flat_across_ladder() {
        for rows in [4_usize, 8] {
            for degree in [1_usize, 3] {
                for dups in [0_usize, 2] {
                    let mut per_nnz = Vec::new();
                    for len in [128_usize, 512, 2_048] {
                        let (prob, nnz) = set_partition_model(rows, len, degree, dups);
                        let run = || {
                            let mut clk = clock::DetClock::new(
                                clock::WorkerId::MAIN,
                                clock::FamilyWeights::default(),
                            );
                            let out = super::Presolve::run(
                                &prob,
                                policy::PresolvePolicy::default(),
                                space::Acceptance::Every,
                                None,
                                None,
                                &mut clk,
                            )
                            .unwrap();
                            (out, clk.spent_sub_ticks())
                        };
                        let (first, spent) = run();
                        if len == 128 {
                            let (second, spent_again) = run();
                            assert_eq!(format!("{first:?}"), format!("{second:?}"));
                            assert_eq!(spent, spent_again);
                        }
                        let record::Outcome::Reduced(reduced) = first else {
                            panic!("rows={rows} len={len} degree={degree} dups={dups}");
                        };
                        assert!(!reduced.records.is_empty());
                        let classes = rows * len / degree;
                        assert!(
                            reduced.counts.cols_removed >= classes * dups,
                            "rows={rows} len={len} degree={degree} dups={dups}: {:?}",
                            reduced.counts
                        );
                        per_nnz.push(spent / u64::try_from(nnz).unwrap());
                    }
                    // Fixed setup amortizes down the ladder; growth would be a length factor.
                    for pair in per_nnz.windows(2) {
                        let &[shorter, longer] = pair else { continue };
                        assert!(
                            longer <= 2 * shorter,
                            "rows={rows} degree={degree} dups={dups}: per-nnz {per_nnz:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn presolve_budget_floor_exact_max_across_nnz_ladder() {
        let mut prev_pass = [0_u64; 4];
        for &nnz in &[1_usize, 100, 1_024, 10_000, 24_576, 100_000, 500_000] {
            let eff = super::math::presolve_work_base(nnz);
            let round_budget = eff.saturating_mul(16).saturating_mul(1_024).max(16_777_216);
            assert!(round_budget >= 16_777_216);
            if nnz <= 1_024 {
                assert_eq!(round_budget, 16_777_216);
            } else {
                assert_eq!(round_budget, eff * 16_384);
            }
            for (idx, &mult) in [2_u64, 4, 5, 6].iter().enumerate() {
                let cap = super::presolve_pass_sub_ticks(nnz, mult, 16);
                let floor = mult.saturating_mul(1_048_576);
                let scaled = eff.saturating_mul(mult).saturating_mul(1_024);
                assert_eq!(cap, scaled.max(floor), "nnz={nnz} mult={mult}");
                if let Some(prev) = prev_pass.get_mut(idx) {
                    assert!(cap >= *prev, "monotone cap at nnz={nnz} mult={mult}");
                    *prev = cap;
                }
            }
        }
    }
}
