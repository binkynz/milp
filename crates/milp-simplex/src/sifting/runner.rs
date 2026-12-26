//! Chunk-resumable state-machine driver and direct-polish dispatch for [`super::Sifting`].

use milp_core::clock;

use crate::basis::maintenance;
use crate::dual::{self, iteration as dual_iter};
use crate::primal::{self, phase};
use crate::sifting::{dual_sub as sub, pricing as outer_pricing, working_set as ws};
use crate::state::{self, partition};
use crate::{basis, session, slot, solve};

// What the stages of one call work on.
struct Run<'a, 'env> {
    basis: &'a mut basis::Basis,
    state: &'a mut state::State,
    dual: &'a mut dual::Dual,
    primal: &'a mut primal::Primal,
    env: super::SiftEnv<'env>,
    pivots: solve::Pivots,
    clock: &'a mut clock::DetClock,
}

impl Run<'_, '_> {
    // Charges a scan; whether the budget has run out.
    fn charge_scan(&mut self, ops: u64) -> bool {
        self.primal
            .record_external_scan_poll(self.basis, ops, self.clock)
    }
}

impl super::Sifting {
    /// Advances chunk-resumable sifting execution through norm computation, seed construction,
    /// working-set solves, outer cyclic pricing, purging/admission, and direct polish.
    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        env: super::SiftEnv<'_>,
        pivots: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        let mut run = Run {
            basis,
            state,
            dual,
            primal,
            env,
            pivots,
            clock,
        };
        loop {
            if clock::CancelToken::any_cancelled(run.env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            if let Some(exit) = self.advance(&mut run)? {
                return Ok(exit);
            }
        }
    }

    // Runs the current stage, which leaves the next in its place. An exit when the solve stops or
    // yields there.
    fn advance(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        match std::mem::replace(&mut self.stage, super::SiftStage::Idle) {
            super::SiftStage::Idle => {
                self.prepare_initial_stage(run.env.model, run.basis, run.state, run.clock)?;
                Ok(None)
            }
            super::SiftStage::InitNorms { next_col, mode } => self.init_norms(run, next_col, mode),
            super::SiftStage::InitSeed { seed, mode } => self.init_seed(run, seed, mode),
            super::SiftStage::DualSubInit(init) => self.init_dual_sub(run, init),
            super::SiftStage::DualSubRound => self.solve_dual_sub(run),
            super::SiftStage::StartRefactor => self.start_refactor(run),
            super::SiftStage::StartPopulate => self.start_populate(run),
            super::SiftStage::PrimalSubproblem => self.solve_primal_sub(run),
            super::SiftStage::OuterPrice { cursor } => self.price_outer(run, cursor),
            super::SiftStage::PurgeAndAdmit { mode, admitted } => {
                self.purge_and_admit(run, mode, &admitted)
            }
            super::SiftStage::DirectPolish(mode) => self.step_direct_polish(
                run.basis,
                run.state,
                (run.dual, run.primal),
                &mut run.env,
                (run.pivots, mode),
                run.clock,
            ),
        }
    }

    fn init_norms(
        &mut self,
        run: &mut Run<'_, '_>,
        mut next_col: u32,
        mode: super::SubproblemMode,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let (ops, done) = self
            .working_set
            .init_norms_step(run.env.scaling, &mut next_col)?;
        let expired = run.charge_scan(ops);
        self.stage = if done {
            let seed = ws::SeedBuilder::new(
                run.env.model.rows(),
                run.env.model.columns(),
                self.policy.seed_multiplier,
            );
            super::SiftStage::InitSeed { seed, mode }
        } else {
            super::SiftStage::InitNorms { next_col, mode }
        };
        Ok(expired.then_some(dual_iter::Exit::Budget))
    }

    fn init_seed(
        &mut self,
        run: &mut Run<'_, '_>,
        mut seed: ws::SeedBuilder,
        mode: super::SubproblemMode,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let model = run.env.model;
        let ops = self
            .working_set
            .seed_step(model, run.env.scaling, run.state, &mut seed)?;
        if !seed.is_finished(model.columns()) {
            let expired = run.charge_scan(ops);
            self.stage = super::SiftStage::InitSeed { seed, mode };
            return Ok(expired.then_some(dual_iter::Exit::Budget));
        }
        let fin_ops = self
            .working_set
            .finalize_seed(run.state.partition(), &mut seed);
        let expired = run.charge_scan(ops.saturating_add(fin_ops));
        self.stage = match mode {
            super::SubproblemMode::Dual => {
                super::SiftStage::DualSubInit(sub::DualSubInit::new(model, run.state, run.clock))
            }
            super::SubproblemMode::Primal => super::SiftStage::StartRefactor,
        };
        Ok((expired || run.clock.is_frame_expired()).then_some(dual_iter::Exit::Budget))
    }

    fn init_dual_sub(
        &mut self,
        run: &mut Run<'_, '_>,
        mut init: sub::DualSubInit,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let (ops, done) = init.step(run.env.model, run.state, &self.working_set)?;
        let expired = run.charge_scan(ops);
        if done {
            let built = sub::DualSub::build_initial(
                run.env.model,
                run.state,
                &run.basis.tolerances(),
                &self.working_set,
                init,
                run.clock,
            )?;
            if let Some(ds) = built {
                let snap_ops = self
                    .working_set
                    .capture_dual_sub_snapshot(ds.parent_statuses());
                let _ = run.charge_scan(snap_ops);
                self.dual_sub = Some(ds);
                self.engines.terminal = session::ActiveEngine::Dual;
                self.stage = super::SiftStage::DualSubRound;
            } else {
                self.bail_out_of_dual_sub(run)?;
            }
        } else {
            self.stage = super::SiftStage::DualSubInit(init);
        }
        Ok((expired || run.clock.is_frame_expired()).then_some(dual_iter::Exit::Budget))
    }

    fn bail_out_of_dual_sub(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<(), session::InvariantError> {
        self.handle_dual_sub_bailout(run.env.model, run.basis, run.state, run.primal, run.clock)
    }

    fn divert(&mut self, run: &mut Run<'_, '_>) {
        self.divert_to_direct(run.basis, run.state, run.primal, run.clock);
    }

    fn solve_dual_sub(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let p0 = run.env.counters.pivots;
        let rem_pivots = self.remaining_pivots(run.pivots, run.env.counters);
        let Some(ds) = self.dual_sub.as_mut() else {
            self.bail_out_of_dual_sub(run)?;
            return Ok(None);
        };
        let outcome = ds.solve_step(
            (run.env.model, run.env.scaling),
            run.state,
            run.env.cancel,
            run.env.counters,
            rem_pivots,
            run.clock,
        )?;
        self.record_subproblem_pivots(run.env.counters.pivots.saturating_sub(p0));
        match outcome {
            sub::DualSubOutcome::Yielded { reason } => {
                self.stage = super::SiftStage::DualSubRound;
                Ok(Some(match reason {
                    sub::YieldReason::Cancelled => dual_iter::Exit::Cancelled,
                    sub::YieldReason::Budget => dual_iter::Exit::Budget,
                }))
            }
            sub::DualSubOutcome::SubOptimal => {
                let mode = outer_pricing::OuterPriceMode::PhaseII;
                self.stage = self.outer_price_stage(mode, run.env.model);
                Ok(None)
            }
            sub::DualSubOutcome::BailOut => {
                self.bail_out_of_dual_sub(run)?;
                Ok(None)
            }
        }
    }

    fn start_refactor(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        self.engines.terminal = session::ActiveEngine::Primal;
        self.ensure_primal_begun(run.basis, run.primal, run.pivots, run.env.counters);
        let mut run_env = run.env.as_primal();
        let out = run
            .primal
            .start_factor_only(run.basis, run.state, &mut run_env, run.clock)?;
        Ok(self.advance_primal_stage(
            run.basis,
            out,
            super::SiftStage::StartRefactor,
            super::SiftStage::StartPopulate,
        ))
    }

    fn start_populate(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        self.ensure_primal_begun(run.basis, run.primal, run.pivots, run.env.counters);
        let scope = self.working_set.scope();
        let run_env = run.env.as_primal();
        let out = run
            .primal
            .start_populate_scoped(run.basis, run.state, run_env, scope, run.clock)?;
        if let Some(exit) = self.advance_primal_stage(
            run.basis,
            out,
            super::SiftStage::StartPopulate,
            super::SiftStage::Idle,
        ) {
            return Ok(Some(exit));
        }
        let snap_ops = self
            .working_set
            .capture_round_snapshot(run.state.partition());
        let expired = run.charge_scan(snap_ops);
        self.stage = super::SiftStage::PrimalSubproblem;
        Ok(expired.then_some(dual_iter::Exit::Budget))
    }

    fn solve_primal_sub(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        self.ensure_primal_begun(run.basis, run.primal, run.pivots, run.env.counters);
        let p0 = run.env.counters.pivots;
        let scope = self.working_set.scope();
        let run_env = run.env.as_primal();
        let exit = run
            .primal
            .iterate_scoped(run.basis, run.state, run_env, scope, run.clock)?;
        self.record_subproblem_pivots(run.env.counters.pivots.saturating_sub(p0));
        match exit {
            dual_iter::Exit::Budget | dual_iter::Exit::Cancelled => {
                self.stage = super::SiftStage::PrimalSubproblem;
                return Ok(Some(exit));
            }
            dual_iter::Exit::Optimal => {
                self.sync_basics(run);
                self.update_outer_progress(run.state)?;
                let mode = outer_pricing::OuterPriceMode::PhaseII;
                self.stage = self.outer_price_stage(mode, run.env.model);
            }
            dual_iter::Exit::Ray { position, .. } => {
                self.sync_basics(run);
                if run.primal.phase_mode() == phase::PhaseMode::PhaseI {
                    let mode = outer_pricing::OuterPriceMode::PhaseI {
                        farkas_pos: position,
                    };
                    self.stage = self.outer_price_stage(mode, run.env.model);
                } else {
                    self.divert(run);
                }
            }
            dual_iter::Exit::Trouble(_)
                if self.working_set.active_len() >= run.env.model.columns() as usize =>
            {
                self.stage = super::primal_polish(super::PrimalPolishStage::Iterate);
                return Ok(Some(exit));
            }
            dual_iter::Exit::Trouble(_) | dual_iter::Exit::Cutoff => self.divert(run),
        }
        Ok(None)
    }

    // Admits the basics a subproblem ended on to the working set.
    fn sync_basics(&mut self, run: &mut Run<'_, '_>) {
        let sync_ops = self
            .working_set
            .sync_basics(run.state.partition(), self.outer.rounds);
        let _ = run.charge_scan(sync_ops);
    }

    fn price_outer(
        &mut self,
        run: &mut Run<'_, '_>,
        mut cursor: outer_pricing::OuterPriceCursor,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let dual_tol = run.basis.tolerances().numerical.feasibility.dual;
        let mode = cursor.mode;
        let outcome = cursor.step(
            run.env.scaling,
            run.state,
            &self.working_set,
            dual_tol,
            run.env.cancel,
            |ops| {
                run.primal
                    .record_external_scan_poll(run.basis, ops, run.clock)
            },
        )?;
        match outcome {
            outer_pricing::OuterPriceOutcome::Yielded => {
                self.stage = super::SiftStage::OuterPrice { cursor };
                Ok(Some(dual_iter::Exit::Budget))
            }
            outer_pricing::OuterPriceOutcome::Cancelled => {
                self.stage = super::SiftStage::OuterPrice { cursor };
                Ok(Some(dual_iter::Exit::Cancelled))
            }
            outer_pricing::OuterPriceOutcome::Admit(admitted) => {
                self.outer.last_cursor = cursor.cursor;
                self.stage = super::SiftStage::PurgeAndAdmit { mode, admitted };
                Ok(None)
            }
            outer_pricing::OuterPriceOutcome::ConfirmedZero => {
                self.outer.last_cursor = cursor.cursor;
                match mode {
                    outer_pricing::OuterPriceMode::PhaseI { farkas_pos } => {
                        self.confirm_ray(run, farkas_pos)
                    }
                    outer_pricing::OuterPriceMode::PhaseII => self.confirm_optimal(run),
                }
            }
        }
    }

    // No column outside the working set breaks the subproblem's Farkas ray.
    fn confirm_ray(
        &mut self,
        run: &mut Run<'_, '_>,
        position: slot::Position,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        if !run.primal.prepare_farkas_ray(run.basis)? {
            self.divert(run);
            return Ok(None);
        }
        self.engines.terminal = session::ActiveEngine::Primal;
        self.stage = super::primal_polish(super::PrimalPolishStage::Iterate);
        Ok(Some(dual_iter::Exit::Ray {
            position,
            direction: 1.0,
        }))
    }

    // No column outside the working set improves on the subproblem's optimum.
    fn confirm_optimal(
        &mut self,
        run: &mut Run<'_, '_>,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        if let Some(ds) = &self.dual_sub {
            ds.install_optimal_basis(
                (run.env.model, run.env.scaling),
                run.basis,
                run.state,
                run.dual,
                run.env.counters,
                run.clock,
            )?;
            self.dual_sub = None;
            self.engines.dual = super::EngineRunState::Idle;
            self.engines.terminal = session::ActiveEngine::Dual;
            self.stage = super::dual_polish(super::DualPolishStage::Start);
            return Ok(None);
        }
        // Duals this factor cannot solve for confirm nothing, so direct polish refactorises and
        // prices them again.
        let residual = run.basis.recompute_duals(run.state, run.env.scaling)?;
        if residual == maintenance::Residual::Beyond {
            run.basis.distrust_factor();
            self.divert(run);
            return Ok(None);
        }
        self.engines.terminal = session::ActiveEngine::Primal;
        self.stage = super::primal_polish(super::PrimalPolishStage::Iterate);
        Ok(Some(dual_iter::Exit::Optimal))
    }

    fn purge_and_admit(
        &mut self,
        run: &mut Run<'_, '_>,
        mode: outer_pricing::OuterPriceMode,
        admitted: &[outer_pricing::AdmittedColumn],
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        self.outer.rounds = self.outer.rounds.saturating_add(1);
        if self.dual_sub.is_some() {
            return self.admit_to_dual_sub(run, admitted);
        }

        let tolerances = run.basis.tolerances();
        let feasibility = tolerances.numerical.feasibility;
        let (_, purge_ops) = self.working_set.purge_stale(
            run.state,
            &self.policy,
            (feasibility.primal, feasibility.dual),
            self.outer.rounds,
        );
        let admit_vars: Vec<slot::Var> = admitted.iter().map(|c| c.var).collect();
        let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer.rounds);
        let update_ops = purge_ops
            .saturating_add(admit_ops)
            .saturating_add(u64::try_from(admitted.len()).unwrap_or(u64::MAX));
        for cand in admitted {
            run.state.set_reduced(cand.var, cand.reduced)?;
            run.primal.admit_sifted_column(cand.var, cand.norm_sq);
        }
        run.primal
            .reset_sifting_pricing(run.state.partition().vars());

        if self.stops_paying(run.env.model.columns(), admitted) {
            let _ = run.charge_scan(update_ops);
            self.divert(run);
            return Ok(None);
        }

        if mode == outer_pricing::OuterPriceMode::PhaseII
            && self.outer.stalled >= super::STALL_PERTURB_ROUNDS
        {
            let scope = self.working_set.scope();
            let run_env = run.env.as_primal();
            run.primal
                .force_localized_perturbation(run.basis, run.state, run_env, scope, run.clock)?;
        }

        let snap_ops = self
            .working_set
            .capture_round_snapshot(run.state.partition());
        let expired = run.charge_scan(update_ops.saturating_add(snap_ops));
        self.stage = super::SiftStage::PrimalSubproblem;
        Ok(expired.then_some(dual_iter::Exit::Budget))
    }

    fn admit_to_dual_sub(
        &mut self,
        run: &mut Run<'_, '_>,
        admitted: &[outer_pricing::AdmittedColumn],
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"sifting::admit_to_dual_sub",
        };
        let dual_tol = run.basis.tolerances().numerical.feasibility.dual;
        let admit_vars: Vec<slot::Var> = admitted.iter().map(|c| c.var).collect();
        let ds = self.dual_sub.as_ref().ok_or(missing)?;
        let mut purged_vars = Vec::new();
        let (_, purge_ops) = self.working_set.purge_stale_dual_sub(
            run.state,
            ds.parent_statuses(),
            &self.policy,
            dual_tol,
            self.outer.rounds,
            &mut purged_vars,
        );
        let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer.rounds);
        let _ = run.charge_scan(purge_ops.saturating_add(admit_ops));
        if self.stops_paying(run.env.model.columns(), admitted) {
            self.divert_to_direct_dual(run.basis, run.primal, run.clock);
            return Ok(None);
        }
        let ds = self.dual_sub.as_mut().ok_or(missing)?;
        if !ds.advance_round(
            run.env.model,
            run.state,
            &self.working_set,
            (&purged_vars, &admit_vars),
            run.clock,
        )? {
            self.bail_out_of_dual_sub(run)?;
            return Ok(None);
        }
        let snap_ops = self
            .working_set
            .capture_dual_sub_snapshot(ds.parent_statuses());
        let expired = run.charge_scan(snap_ops);
        self.stage = super::SiftStage::DualSubRound;
        Ok(expired.then_some(dual_iter::Exit::Budget))
    }

    // Whether the working set has grown too wide, or the rounds too many, to go on sifting.
    fn stops_paying(&self, columns: u32, admitted: &[outer_pricing::AdmittedColumn]) -> bool {
        let too_wide = !admitted.is_empty()
            && (self.working_set.active_len() as f64)
                > self.policy.rematerialize_fraction * f64::from(columns);
        too_wide
            || self.outer.rounds >= super::MAX_OUTER_ROUNDS
            || self.outer.stalled >= super::MAX_OUTER_STALL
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
