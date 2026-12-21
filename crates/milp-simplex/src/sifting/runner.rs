//! Chunk-resumable state-machine driver and direct-polish dispatch for [`super::Sifting`].

use milp_core::clock;

use crate::dual::{self, iteration as dual_iter};
use crate::index::Key as _;
use crate::primal::{self, phase};
use crate::sifting::{dual_sub as sub, pricing as outer_pricing, working_set as ws};
use crate::state::{self, partition};
use crate::{basis, session, slot, solve};

impl super::Sifting {
    /// Advances chunk-resumable sifting execution through norm computation, seed construction,
    /// working-set solves, outer cyclic pricing, purging/admission, and direct polish.
    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        mut env: super::SiftEnv<'_>,
        pivots: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        loop {
            if primal::cancelled(env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            let stage = std::mem::replace(&mut self.stage, super::SiftStage::Idle);
            match stage {
                super::SiftStage::Idle => {
                    self.prepare_initial_stage(env.model, basis, state, clock)
                }
                super::SiftStage::InitNorms { mut next_col, mode } => {
                    let (ops, done) = self
                        .working_set
                        .init_norms_step(env.scaling, &mut next_col)?;
                    let expired = primal.record_external_scan_poll(basis, ops, clock);
                    if done {
                        let seed = ws::SeedBuilder::new(
                            env.model.rows(),
                            env.model.columns(),
                            self.policy.seed_multiplier,
                        );
                        self.stage = super::SiftStage::InitSeed { seed, mode };
                    } else {
                        self.stage = super::SiftStage::InitNorms { next_col, mode };
                    }
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                super::SiftStage::InitSeed { mut seed, mode } => {
                    let ops =
                        self.working_set
                            .seed_step(env.model, env.scaling, state, &mut seed)?;
                    if seed.is_finished(env.model.columns()) {
                        let fin_ops = self.working_set.finalize_seed(state.partition(), &mut seed);
                        let expired = primal.record_external_scan_poll(
                            basis,
                            ops.saturating_add(fin_ops),
                            clock,
                        );
                        self.stage = match mode {
                            super::SubproblemMode::Dual => super::SiftStage::DualSubInit(
                                sub::DualSubInit::new(env.model, state, clock),
                            ),
                            super::SubproblemMode::Primal => super::SiftStage::StartRefactor,
                        };
                        if expired || clock.is_frame_expired() {
                            return Ok(dual_iter::Exit::Budget);
                        }
                    } else {
                        let expired = primal.record_external_scan_poll(basis, ops, clock);
                        self.stage = super::SiftStage::InitSeed { seed, mode };
                        if expired {
                            return Ok(dual_iter::Exit::Budget);
                        }
                    }
                }
                super::SiftStage::DualSubInit(mut init) => {
                    let (ops, done) = init.step(env.model, state, &self.working_set)?;
                    let expired = primal.record_external_scan_poll(basis, ops, clock);
                    if done {
                        let built = sub::DualSub::build_initial(
                            env.model,
                            state,
                            &basis.tolerances(),
                            &self.working_set,
                            init,
                            clock,
                        )?;
                        if let Some(ds) = built {
                            let snap_ops = self
                                .working_set
                                .capture_dual_sub_snapshot(ds.parent_statuses());
                            let _ = primal.record_external_scan_poll(basis, snap_ops, clock);
                            self.dual_sub = Some(ds);
                            self.engines.terminal = session::ActiveEngine::Dual;
                            self.stage = super::SiftStage::DualSubRound;
                        } else {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                        }
                    } else {
                        self.stage = super::SiftStage::DualSubInit(init);
                    }
                    if expired || clock.is_frame_expired() {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                super::SiftStage::DualSubRound => {
                    let p0 = env.counters.pivots;
                    let rem_pivots = self.remaining_pivots(pivots, env.counters);
                    let outcome = {
                        let Some(ref mut ds) = self.dual_sub else {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                            continue;
                        };
                        ds.solve_step(
                            (env.model, env.scaling),
                            state,
                            env.cancel,
                            env.counters,
                            rem_pivots,
                            clock,
                        )?
                    };
                    self.record_subproblem_pivots(env.counters.pivots.saturating_sub(p0));
                    match outcome {
                        sub::DualSubOutcome::Yielded {
                            reason: sub::YieldReason::Cancelled,
                        } => {
                            self.stage = super::SiftStage::DualSubRound;
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                        sub::DualSubOutcome::Yielded {
                            reason: sub::YieldReason::Budget,
                        } => {
                            self.stage = super::SiftStage::DualSubRound;
                            return Ok(dual_iter::Exit::Budget);
                        }
                        sub::DualSubOutcome::SubOptimal => {
                            self.stage = self.outer_price_stage(
                                outer_pricing::OuterPriceMode::PhaseII,
                                env.model,
                                None,
                            );
                        }
                        sub::DualSubOutcome::BailOut => {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                        }
                    }
                }
                super::SiftStage::StartRefactor => {
                    self.engines.terminal = session::ActiveEngine::Primal;
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let mut run_env = env.as_primal();
                    let out = primal.start_factor_only(basis, state, &mut run_env, clock)?;
                    if let Some(exit) = self.advance_primal_stage(
                        basis,
                        out,
                        super::SiftStage::StartRefactor,
                        super::SiftStage::StartPopulate,
                    ) {
                        return Ok(exit);
                    }
                }
                super::SiftStage::StartPopulate => {
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let scope = self.working_set.scope();
                    let run_env = env.as_primal();
                    let out = primal.start_populate_scoped(basis, state, run_env, scope, clock)?;
                    if let Some(exit) = self.advance_primal_stage(
                        basis,
                        out,
                        super::SiftStage::StartPopulate,
                        super::SiftStage::Idle,
                    ) {
                        return Ok(exit);
                    }
                    let snap_ops = self.working_set.capture_round_snapshot(state.partition());
                    let expired = primal.record_external_scan_poll(basis, snap_ops, clock);
                    self.stage = super::SiftStage::PrimalSubproblem {
                        round_start_pivots: env.counters.pivots,
                        round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                    };
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                super::SiftStage::PrimalSubproblem {
                    round_start_pivots,
                    round_start_obj,
                } => {
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let p0 = env.counters.pivots;
                    let scope = self.working_set.scope();
                    let run_env = env.as_primal();
                    let exit = primal.iterate_scoped(basis, state, run_env, scope, clock)?;
                    self.record_subproblem_pivots(env.counters.pivots.saturating_sub(p0));
                    match exit {
                        dual_iter::Exit::Budget => {
                            self.stage = super::SiftStage::PrimalSubproblem {
                                round_start_pivots,
                                round_start_obj,
                            };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        dual_iter::Exit::Cancelled => {
                            self.stage = super::SiftStage::PrimalSubproblem {
                                round_start_pivots,
                                round_start_obj,
                            };
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                        dual_iter::Exit::Optimal => {
                            let sync_ops = self
                                .working_set
                                .sync_basics(state.partition(), self.outer.rounds);
                            let _ = primal.record_external_scan_poll(basis, sync_ops, clock);
                            self.update_outer_progress(state, round_start_obj);
                            self.stage = self.outer_price_stage(
                                outer_pricing::OuterPriceMode::PhaseII,
                                env.model,
                                None,
                            );
                        }
                        dual_iter::Exit::Ray { position, .. } => {
                            let sync_ops = self
                                .working_set
                                .sync_basics(state.partition(), self.outer.rounds);
                            let _ = primal.record_external_scan_poll(basis, sync_ops, clock);
                            if primal.phase_mode() == phase::PhaseMode::PhaseI {
                                self.stage = self.outer_price_stage(
                                    outer_pricing::OuterPriceMode::PhaseI,
                                    env.model,
                                    Some(position),
                                );
                            } else {
                                self.divert_to_direct(basis, state, primal, clock);
                            }
                        }
                        dual_iter::Exit::Trouble(trouble) => {
                            if self.working_set.active_len() < env.model.columns() as usize {
                                self.divert_to_direct(basis, state, primal, clock);
                            } else {
                                self.stage =
                                    super::primal_polish(super::PrimalPolishStage::Iterate);
                                return Ok(dual_iter::Exit::Trouble(trouble));
                            }
                        }
                        dual_iter::Exit::Cutoff => {
                            self.divert_to_direct(basis, state, primal, clock);
                        }
                    }
                }
                super::SiftStage::OuterPrice {
                    mut cursor,
                    farkas_pos,
                } => {
                    let dual_tol = basis.tolerances().numerical.feasibility.dual;
                    let mode = cursor.mode;
                    let outcome =
                        cursor.step(env.scaling, state, &self.working_set, dual_tol, |ops| {
                            primal.record_external_scan_poll(basis, ops, clock)
                        })?;
                    match outcome {
                        outer_pricing::OuterPriceOutcome::Yielded => {
                            self.stage = super::SiftStage::OuterPrice { cursor, farkas_pos };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        outer_pricing::OuterPriceOutcome::Admit(admitted) => {
                            self.outer.last_cursor = cursor.cursor;
                            self.stage = super::SiftStage::PurgeAndAdmit { mode, admitted };
                        }
                        outer_pricing::OuterPriceOutcome::ConfirmedZero => {
                            self.outer.last_cursor = cursor.cursor;
                            match mode {
                                outer_pricing::OuterPriceMode::PhaseI => {
                                    if !primal.prepare_farkas_ray(basis)? {
                                        self.divert_to_direct(basis, state, primal, clock);
                                        continue;
                                    }
                                    self.engines.terminal = session::ActiveEngine::Primal;
                                    self.stage =
                                        super::primal_polish(super::PrimalPolishStage::Iterate);
                                    let pos =
                                        farkas_pos.unwrap_or_else(|| slot::Position::from_slot(0));
                                    return Ok(dual_iter::Exit::Ray {
                                        position: pos,
                                        direction: 1.0,
                                    });
                                }
                                outer_pricing::OuterPriceMode::PhaseII => {
                                    if let Some(ref ds) = self.dual_sub {
                                        ds.install_optimal_basis(
                                            (env.model, env.scaling),
                                            basis,
                                            state,
                                            dual,
                                            env.counters,
                                            clock,
                                        )?;
                                        self.dual_sub = None;
                                        self.engines.dual = super::EngineRunState::Idle;
                                        self.engines.terminal = session::ActiveEngine::Dual;
                                        self.stage =
                                            super::dual_polish(super::DualPolishStage::Start);
                                        continue;
                                    }
                                    let _ = basis.recompute_duals_scoped(
                                        state,
                                        env.scaling,
                                        partition::scope::ColumnScope::All,
                                    )?;
                                    self.engines.terminal = session::ActiveEngine::Primal;
                                    self.stage =
                                        super::primal_polish(super::PrimalPolishStage::Iterate);
                                    return Ok(dual_iter::Exit::Optimal);
                                }
                            }
                        }
                    }
                }
                super::SiftStage::PurgeAndAdmit { mode, admitted } => {
                    self.outer.rounds = self.outer.rounds.saturating_add(1);
                    let tolerances = basis.tolerances();
                    let dual_tol = tolerances.numerical.feasibility.dual;
                    let primal_tol = tolerances.numerical.feasibility.primal;

                    let admit_vars: Vec<slot::Var> = admitted.iter().map(|c| c.var).collect();
                    let structurals = env.model.columns();
                    let roi_diverged = self.outer.rounds >= super::MAX_OUTER_ROUNDS
                        || self.outer.stalled >= super::MAX_OUTER_STALL;

                    if let Some(ref mut ds) = self.dual_sub {
                        let mut purged_vars = Vec::new();
                        let (_, purge_ops) = self.working_set.purge_stale_dual_sub(
                            state,
                            ds.parent_statuses(),
                            &self.policy,
                            dual_tol,
                            self.outer.rounds,
                            &mut purged_vars,
                        );
                        let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer.rounds);
                        let _ = primal.record_external_scan_poll(
                            basis,
                            purge_ops.saturating_add(admit_ops),
                            clock,
                        );
                        let too_wide = !admitted.is_empty()
                            && (self.working_set.active_len() as f64)
                                > self.policy.rematerialize_fraction * f64::from(structurals);
                        if too_wide || roi_diverged {
                            self.divert_to_direct_dual(basis, primal, clock);
                            continue;
                        }
                        if !ds.advance_round(
                            env.model,
                            state,
                            &self.working_set,
                            (&purged_vars, &admit_vars),
                            clock,
                        )? {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                            continue;
                        }
                        let snap_ops = self
                            .working_set
                            .capture_dual_sub_snapshot(ds.parent_statuses());
                        let expired = primal.record_external_scan_poll(basis, snap_ops, clock);
                        self.stage = super::SiftStage::DualSubRound;
                        if expired {
                            return Ok(dual_iter::Exit::Budget);
                        }
                        continue;
                    }

                    let (_, purge_ops) = self.working_set.purge_stale(
                        state,
                        &self.policy,
                        (primal_tol, dual_tol),
                        self.outer.rounds,
                    );
                    let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer.rounds);
                    let update_ops = purge_ops
                        .saturating_add(admit_ops)
                        .saturating_add(u64::try_from(admitted.len()).unwrap_or(u64::MAX));
                    for cand in &admitted {
                        state.set_reduced(cand.var, cand.reduced)?;
                        primal.admit_sifted_column(cand.var, cand.norm_sq);
                    }
                    primal.reset_sifting_pricing(state.partition().vars());

                    let too_wide = !admitted.is_empty()
                        && (self.working_set.active_len() as f64)
                            > self.policy.rematerialize_fraction * f64::from(structurals);
                    if too_wide || roi_diverged {
                        let _ = primal.record_external_scan_poll(basis, update_ops, clock);
                        self.divert_to_direct(basis, state, primal, clock);
                        continue;
                    }

                    if mode == outer_pricing::OuterPriceMode::PhaseII
                        && self.outer.stalled >= super::STALL_PERTURB_ROUNDS
                    {
                        let scope = self.working_set.scope();
                        let run_env = env.as_primal();
                        primal.force_localized_perturbation(basis, state, run_env, scope, clock)?;
                    }

                    let snap_ops = self.working_set.capture_round_snapshot(state.partition());
                    let expired = primal.record_external_scan_poll(
                        basis,
                        update_ops.saturating_add(snap_ops),
                        clock,
                    );
                    self.stage = super::SiftStage::PrimalSubproblem {
                        round_start_pivots: env.counters.pivots,
                        round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                    };
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                super::SiftStage::DirectPolish(mode) => {
                    if let Some(exit) = self.step_direct_polish(
                        basis,
                        state,
                        (dual, primal),
                        &mut env,
                        (pivots, mode),
                        clock,
                    )? {
                        return Ok(exit);
                    }
                }
            }
        }
    }

    fn step_direct_polish(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        env: &mut super::SiftEnv<'_>,
        (pivots, mode): (solve::Pivots, super::PolishMode),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        match mode {
            super::PolishMode::Dual(super::DualPolishStage::Start) => {
                self.dual_sub = None;
                self.engines.terminal = session::ActiveEngine::Dual;
                if self.engines.dual == super::EngineRunState::Idle {
                    let rem = self.remaining_pivots(pivots, env.counters);
                    dual.begin(basis, rem, env.cutoff);
                    self.engines.dual = super::EngineRunState::Begun;
                }
                match dual.start_resumable(
                    basis,
                    state,
                    env.scaling,
                    env.counters,
                    env.cancel,
                    clock,
                )? {
                    dual::StartOutcome::Started => {
                        self.stage = super::dual_polish(super::DualPolishStage::Iterate);
                        Ok(None)
                    }
                    dual::StartOutcome::Budget => {
                        self.stage = super::dual_polish(super::DualPolishStage::Start);
                        Ok(Some(dual_iter::Exit::Budget))
                    }
                    dual::StartOutcome::Cancelled => {
                        self.stage = super::dual_polish(super::DualPolishStage::Start);
                        Ok(Some(dual_iter::Exit::Cancelled))
                    }
                }
            }
            super::PolishMode::Dual(super::DualPolishStage::Iterate) => {
                self.dual_sub = None;
                self.engines.terminal = session::ActiveEngine::Dual;
                let exit =
                    dual.iterate(basis, state, env.scaling, env.counters, env.cancel, clock)?;
                self.stage = super::dual_polish(super::DualPolishStage::Iterate);
                Ok(Some(exit))
            }
            super::PolishMode::Primal(stage) => {
                self.engines.terminal = session::ActiveEngine::Primal;
                self.ensure_primal_begun(basis, primal, pivots, env.counters);
                let mut run_env = env.as_primal();
                match stage {
                    super::PrimalPolishStage::Factor => {
                        let out = primal.start_factor_only(basis, state, &mut run_env, clock)?;
                        Ok(self.advance_primal_stage(
                            basis,
                            out,
                            super::primal_polish(super::PrimalPolishStage::Factor),
                            super::primal_polish(super::PrimalPolishStage::Populate),
                        ))
                    }
                    super::PrimalPolishStage::Populate => {
                        let out = primal.start_populate_scoped(
                            basis,
                            state,
                            run_env,
                            partition::scope::ColumnScope::All,
                            clock,
                        )?;
                        Ok(self.advance_primal_stage(
                            basis,
                            out,
                            super::primal_polish(super::PrimalPolishStage::Populate),
                            super::primal_polish(super::PrimalPolishStage::Iterate),
                        ))
                    }
                    super::PrimalPolishStage::Iterate => {
                        let exit = primal.iterate(basis, state, run_env, clock)?;
                        self.stage = super::primal_polish(super::PrimalPolishStage::Iterate);
                        Ok(Some(exit))
                    }
                }
            }
        }
    }
}
