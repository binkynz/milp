//! Lazy exact optimum-bound caching and scratch reuse for [`super::Optimum`].

use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::{OnceLock, PoisonError};

use milp_core::{clock, util};

use crate::bound::{effort, evaluation};
use crate::counter::{self, diagnostics as counter_diag};
use crate::{model, scale, session, state};

impl super::Optimum {
    pub(super) fn new() -> super::Optimum {
        super::Optimum {
            settled: None,
            direct: None,
            spare: std::sync::Mutex::new(None),
            clock_recorded: std::sync::atomic::AtomicBool::new(false),
        }
    }

    // No optimum stands any more: an overflow its evaluation found and its correction's work
    // move into the counters, and its buffers wait for the next evaluation.
    pub(super) fn forget(
        &mut self,
        counters: &mut counter::Counters,
        tallied: &mut counter_diag::Diagnostics,
    ) {
        *self.clock_recorded.get_mut() = false;
        let settled = self.settled.take();
        let direct = self.direct.take();
        let evaluated = match (
            settled.and_then(OnceLock::into_inner),
            direct.and_then(OnceLock::into_inner),
        ) {
            (Some(Ok(eval)), _) | (_, Some(Ok(eval))) => Some(eval),
            _ => None,
        };

        if let Some(evaluated) = evaluated {
            if let Some(reading) = evaluated.reading() {
                counters.read(reading);
                counters.corrected(evaluated.effort());
                tallied.read(reading);
            }
            *self.spare.get_mut().unwrap_or_else(PoisonError::into_inner) = Some(evaluated);
        }
    }

    pub(super) fn settle(
        &mut self,
        counters: &mut counter::Counters,
        tallied: &mut counter_diag::Diagnostics,
    ) {
        self.forget(counters, tallied);
        self.settled = Some(OnceLock::new());
        self.direct = Some(OnceLock::new());
    }

    fn get_with<'a>(
        &self,
        slot: Option<&'a OnceLock<Result<super::Evaluated, session::InvariantError>>>,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        (correction, budget): (evaluation::CorrectionPolicy, Option<effort::Budget>),
    ) -> Result<Option<&'a super::Evaluated>, session::InvariantError> {
        let Some(settled) = slot else {
            return Ok(None);
        };

        let evaluated = settled.get_or_init(|| {
            let spare = util::lock_unpoisoned(&self.spare).take();
            let mut evaluated =
                spare.unwrap_or_else(|| super::Evaluated::new(model.rows(), model.columns()));
            evaluated.evaluate_with_budget(model, scaling, state, correction, budget)?;
            Ok(evaluated)
        });
        evaluated.as_ref().map(Some).map_err(|error| *error)
    }

    pub(super) fn get(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&super::Evaluated>, session::InvariantError> {
        self.get_with_budget(
            model,
            scaling,
            state,
            (evaluation::CorrectionPolicy::Allow, None),
        )
    }

    fn get_with_budget(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        (correction, budget): (evaluation::CorrectionPolicy, Option<effort::Budget>),
    ) -> Result<Option<&super::Evaluated>, session::InvariantError> {
        // Reuse an already computed uncorrected direct evaluation so reading `safe_direct()`
        // followed by reduced costs or multipliers never re-runs the 384-bit pass.
        if let Some(Ok(evaluated)) = self.read_direct() {
            return Ok(Some(evaluated));
        }

        self.get_with(
            self.settled.as_ref(),
            model,
            scaling,
            state,
            (correction, budget),
        )
    }

    // The direct evaluation, if one was read that needs no correction.
    fn read_direct(&self) -> Option<&Result<super::Evaluated, session::InvariantError>> {
        self.direct
            .as_ref()
            .and_then(OnceLock::get)
            .filter(|direct| {
                !direct.as_ref().is_ok_and(|evaluated| {
                    evaluated.reading() == Some(evaluation::Reading::Unbounded)
                })
            })
    }

    // The evaluation `get` returns where one was read already; it never runs one, so asking
    // changes no count.
    pub(super) fn read(&self) -> Result<Option<&super::Evaluated>, session::InvariantError> {
        self.read_direct()
            .or_else(|| self.settled.as_ref().and_then(OnceLock::get))
            .map(|read| read.as_ref().map_err(|error| *error))
            .transpose()
    }

    // The optimum's evaluation, recorded onto `clock` once. An outer stop refuses its correction,
    // and the bound with it, but leaves the clock expired.
    pub(super) fn get_with_clock(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<&super::Evaluated>, session::InvariantError> {
        let budget = effort::Budget::stop_from_clock(clock);
        let Some(evaluated) = self.get_with_budget(model, scaling, state, (correction, budget))?
        else {
            return Ok(None);
        };
        let should_record = if clock.is_dummy() {
            !self.clock_recorded.load(AtomicOrdering::Acquire)
        } else {
            !self.clock_recorded.swap(true, AtomicOrdering::AcqRel)
        };
        if should_record {
            super::Proof::record_evaluation_clock(model.pass(), &evaluated.effort(), clock);
        }

        Ok(Some(evaluated))
    }

    pub(super) fn get_direct(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&super::Evaluated>, session::InvariantError> {
        if let Some(Ok(evaluated)) = self.settled.as_ref().and_then(OnceLock::get) {
            return Ok(Some(evaluated));
        }

        self.get_with(
            self.direct.as_ref(),
            model,
            scaling,
            state,
            (evaluation::CorrectionPolicy::Skip, None),
        )
    }

    // What an evaluation of the standing optimum found, and what its correction did, which
    // `forget` has yet to count.
    pub(super) fn uncounted(&self) -> Option<(evaluation::Reading, effort::Effort)> {
        let settled = self.settled.as_ref().and_then(OnceLock::get);
        let direct = self.direct.as_ref().and_then(OnceLock::get);
        match (settled, direct) {
            (Some(Ok(evaluated)), _) | (_, Some(Ok(evaluated))) => evaluated
                .reading()
                .map(|reading| (reading, evaluated.effort())),
            _ => None,
        }
    }
}
