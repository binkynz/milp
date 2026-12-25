//! Evaluate exact proofs lazily and bind each to a trail mark and row version, so a proof is never read for boxes it does not hold for.
//!
//! Defer exact optimum-bound evaluation until a view asks for it, reusing scratch buffers across evaluations so unrequested optima pay nothing.

use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, OnceLock};

use milp_core::{clock, index, util};
use milp_exact::value;

mod evaluated;
mod optimum;
mod verify;

use crate::bound::{self, correction, effort, evaluation, listing, multiplier, vertex};
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::model::{self, row};
use crate::sparse::scattered;
use crate::{scale, session, slot, state};

// The exact multipliers behind the engine's safe bounds and certificates. A cutoff check or a
// candidate ray needs its evaluation at once, on scratch of its own; an optimum's waits for a
// view to ask for it.
#[derive(Debug)]
pub(crate) struct Proof {
    scratch: Option<Evaluated>,
    leaving_scratch: Mutex<Option<Evaluated>>,
    // None once the rows the scratch's last bound used changed.
    current: Option<Current>,
    optimum: Optimum,
    vertex: vertex::Vertex,
    // What the bounds counted so far measured beyond the counters: the corrections tried.
    tallied: counter_diag::Diagnostics,
}

// What the scratch's last bound was proved against, and the cutoff the last solve ended on by
// exceeding it with that bound.
#[derive(Clone, Copy, Debug)]
struct Current {
    binding: certificate::Binding,
    cutoff: Option<i64>,
}

// The exact bound of the optimum the last solve ended on. It is evaluated on the first request,
// from the iterate the optimum ended on, which a view's borrow keeps unchanged, since the search
// needs it only to prune or close a node and the evaluation costs a pass over every nonzero in
// wide arithmetic. An overflow or a steering side it finds, and the work of any correction it
// ran, are counted from then on.
#[derive(Debug)]
struct Optimum {
    // None while no optimum stands; empty until the first request for its bound.
    settled: Option<OnceLock<Result<Evaluated, session::InvariantError>>>,
    // Same standing optimum, populated only by direct-only queries that skip free-column
    // correction and widening passes.
    direct: Option<OnceLock<Result<Evaluated, session::InvariantError>>>,
    // The buffers of the last evaluation, kept for the next.
    spare: Mutex<Option<Evaluated>>,
    // Whether this standing optimum's correction effort has been recorded on a non-dummy clock.
    clock_recorded: AtomicBool,
}

// Rounded multipliers with their exact evaluation, and the bound or certificate it gave.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Evaluated {
    multipliers: multiplier::Multipliers,
    evaluation: evaluation::Evaluation,
    // None until the first evaluation.
    reading: Option<evaluation::Reading>,
}

// A candidate Farkas ray to certify against a trail mark and row version.
pub(crate) struct Ray<'a> {
    pub(crate) rho: &'a scattered::Scattered<slot::Row>,
    pub(crate) direction: f64,
    pub(crate) binding: certificate::Binding,
}

// A certificate proved again from its own multipliers over the boxes as they stand, on scratch
// of its own, so nothing the solve left behind is trusted.
pub(crate) struct Verification;

impl Proof {
    pub(crate) fn new() -> Proof {
        Proof {
            scratch: None,
            leaving_scratch: Mutex::new(None),
            current: None,
            optimum: Optimum::new(),
            vertex: vertex::Vertex::new(),
            tallied: counter_diag::Diagnostics::default(),
        }
    }

    pub(crate) fn forget(&mut self, counters: &mut counter::Counters) {
        self.optimum.forget(counters, &mut self.tallied);
        if let Some(current) = &mut self.current {
            current.cutoff = None;
        }
    }

    // The row set changed: the last bound `current` evaluated may lean on a row now deactivated,
    // so its multipliers are no longer handed out.
    pub(crate) fn unbind(&mut self) {
        self.current = None;
    }

    // The iterate as it stands is an optimum, whose bound a view may ask for.
    pub(crate) fn settle(&mut self, counters: &mut counter::Counters) {
        self.optimum.settle(counters, &mut self.tallied);
    }

    // Whether an optimum's vertex stands up to exact arithmetic. By width, an LP whose column
    // scales stay within 2^STRICT_COLUMN_LIMIT is not checked, and nothing runs: its loose primal
    // tolerance in model units is the unit box's, loosened by at most that factor. Every other
    // LP's vertex is checked, and so is every vertex of a solve that pivoted at a lowered
    // objective exponent, whose flips may cross boxes of any width; the pass is counted.
    pub(crate) fn confirm(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        counters: &mut counter::Counters,
        scope: vertex::Scope,
    ) -> Result<vertex::Fit, session::InvariantError> {
        match (scope, scaling.width()) {
            (vertex::Scope::ByWidth, scale::Width::Narrow) => Ok(vertex::Fit::Within),
            (vertex::Scope::Always, _)
            | (vertex::Scope::ByWidth, scale::Width::Scaled | scale::Width::Wide) => {
                counters.passed(model.pass());
                self.vertex.check(model, scaling, state)
            }
        }
    }

    pub(crate) fn optimum(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        self.optimum.get(model, scaling, state)
    }

    // Evaluates the standing optimum's exact safe bound and records any newly incurred exact
    // correction effort onto `clock` once per standing optimum.
    pub(crate) fn optimum_with_clock(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        self.optimum
            .get_with_clock(model, scaling, state, correction, clock)
    }

    // Records an exact evaluation onto `clock`: the model pass over every row, column and nonzero
    // with the correction's recomputing passes, each entry read and then written in wide integer
    // arithmetic, the correction's bookkeeping scans, and its exact operations by width.
    pub(crate) fn record_evaluation_clock(
        model_pass: counter::Pass,
        effort: &effort::Effort,
        clock: &mut clock::DetClock,
    ) {
        let (engine_ops, ops_384, ops_wide) = effort.clock_ops(model_pass);
        if engine_ops > 0 {
            clock.record(clock::CounterFamily::Engine, engine_ops);
        }
        if ops_384 > 0 {
            clock.record(clock::CounterFamily::Correction384, ops_384);
        }
        if ops_wide > 0 {
            clock.record(clock::CounterFamily::CorrectionWide, ops_wide);
        }
    }

    pub(crate) fn optimum_direct(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        self.optimum.get_direct(model, scaling, state)
    }

    pub(crate) fn uncounted(&self) -> Option<(evaluation::Reading, effort::Effort)> {
        self.optimum.uncounted()
    }

    // The bound from the current y under the true costs, for a cutoff check or an unsolved
    // node. Its pass over every row, column and nonzero is counted, since a solve cut into
    // chunks pays it at the end of each, and so is the work of any correction it ran.
    pub(crate) fn current_with_clock(
        &mut self,
        (model, scaling): (&model::Model, &scale::Scaling),
        state: &state::State,
        binding: certificate::Binding,
        counters: &mut counter::Counters,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<value::Value>, session::InvariantError> {
        self.current_with(
            (model, scaling),
            state,
            binding,
            counters,
            correction,
            clock,
        )
    }

    fn current_with(
        &mut self,
        (model, scaling): (&model::Model, &scale::Scaling),
        state: &state::State,
        binding: certificate::Binding,
        counters: &mut counter::Counters,
        correction: evaluation::CorrectionPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<Option<value::Value>, session::InvariantError> {
        let budget = effort::Budget::from_clock(clock);
        let scratch = self
            .scratch
            .get_or_insert_with(|| Evaluated::new(model.rows(), model.columns()));
        let reading = scratch.evaluate_with_budget(model, scaling, state, correction, budget)?;
        self.current = Some(Current {
            binding,
            cutoff: None,
        });
        let effort = scratch.effort();
        counters.passed_bound(model.pass());
        counters.corrected(effort);
        Proof::record_evaluation_clock(model.pass(), &effort, clock);

        counters.read(reading);
        self.tallied.read(reading);
        Ok(reading.value())
    }

    // The bound `current` gives, where it exceeds `cutoff` and so ends the solve; the multipliers
    // behind it stay in the scratch for `cutoff`.
    pub(crate) fn exceeding_with_clock(
        &mut self,
        cutoff: i64,
        (model, scaling): (&model::Model, &scale::Scaling),
        state: &state::State,
        binding: certificate::Binding,
        counters: &mut counter::Counters,
        clock: &mut clock::DetClock,
    ) -> Result<Option<bound::Safe>, session::InvariantError> {
        let value = self
            .current_with_clock(
                (model, scaling),
                state,
                binding,
                counters,
                evaluation::CorrectionPolicy::Allow,
                clock,
            )?
            .filter(|value| value.exceeds(cutoff));
        if value.is_some() {
            self.current = Some(Current {
                binding,
                cutoff: Some(cutoff),
            });
        }
        Ok(value.map(|value| bound::Safe::new(value, binding)))
    }

    // The certificate of the cutoff the last solve ended on, while `binding` stands and unless the
    // bound was corrected, whose multipliers are not dyadic.
    pub(crate) fn cutoff(
        &self,
        state: &state::State,
        binding: certificate::Binding,
    ) -> Option<certificate::Cutoff> {
        let cutoff = self.current?.cutoff?;
        let proved = self.last(binding)?.dual_bound(state, binding)?;
        Some(certificate::Cutoff::new(proved, cutoff))
    }

    // Updates the recorded cutoff on the current binding when a resumed race confirms an earlier
    // cutoff bound still exceeds the caller's new cutoff.
    pub(crate) fn retarget_cutoff(&mut self, cutoff: i64) {
        if let Some(current) = self.current.as_mut() {
            current.cutoff = Some(cutoff);
        }
    }

    // The certificate of the standing optimum's bound once a view read it, which `binding` names
    // while the optimum stands, unless that bound was corrected.
    pub(crate) fn optimum_bound(
        &self,
        state: &state::State,
        binding: certificate::Binding,
    ) -> Result<Option<certificate::DualBound>, session::InvariantError> {
        Ok(self
            .optimum
            .read()?
            .and_then(|evaluated| evaluated.dual_bound(state, binding)))
    }

    // The bound from the current y under the true costs, as `current` gives it, on scratch of
    // its own, so that the multipliers and correction `current` last evaluated stay behind it:
    // for an iterate the solve is about to leave. Its plain pass and its reading are kept out of
    // the counters and the tallies, as the model-unit pass at an optimum is; the work of a
    // correction it ran is counted, since the solve always evaluates it whether or not it is
    // read later, and that work can far exceed the pass.
    pub(crate) fn leaving(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        counters: &mut counter::Counters,
    ) -> Result<Option<value::Value>, session::InvariantError> {
        // Every evaluation overwrites these buffers, so what a panic left behind is as good as any.
        let mut evaluated = util::lock_unpoisoned(&self.leaving_scratch)
            .take()
            .unwrap_or_else(|| Evaluated::new(model.rows(), model.columns()));
        let reading = evaluated.evaluate(model, scaling, state);
        counters.corrected(evaluated.effort());
        *util::lock_unpoisoned(&self.leaving_scratch) = Some(evaluated);
        Ok(reading?.value())
    }

    // The corrections the bounds counted so far tried, with the standing optimum's once its
    // bound was read.
    pub(crate) fn tallied(&self) -> counter_diag::Diagnostics {
        let mut tallied = self.tallied;
        if let Some((reading, _)) = self.optimum.uncounted() {
            tallied.read(reading);
        }
        tallied
    }

    // The evaluation of the last bound `current` read, while it was read against `binding`.
    pub(crate) fn last(&self, binding: certificate::Binding) -> Option<&Evaluated> {
        self.scratch
            .as_ref()
            .filter(|_| self.bound_to() == Some(binding))
    }

    fn bound_to(&self) -> Option<certificate::Binding> {
        self.current.map(|current| current.binding)
    }

    // The corrected multipliers behind the last bound `current` evaluated, while it gave one.
    pub(crate) fn current_correction(
        &self,
    ) -> Option<(certificate::Binding, &correction::Correction)> {
        self.bound_to()
            .zip(self.scratch.as_ref().and_then(Evaluated::correction))
    }

    // The wide pass's multipliers behind that same bound, where its multipliers leave 384 bits or
    // its value was floored, the list then proving the exact value above the floored bound.
    pub(crate) fn current_widened(&self) -> Option<(certificate::Binding, &listing::Widened)> {
        self.bound_to()
            .zip(self.scratch.as_ref().and_then(Evaluated::widened))
    }

    // The multipliers of the last bound `current` evaluated, while it gave one, with what they
    // were proved against.
    pub(crate) fn current_multipliers(
        &self,
    ) -> Option<(certificate::Binding, &[(row::Id, bound::Multiplier)])> {
        self.bound_to()
            .zip(self.scratch.as_ref().and_then(Evaluated::listed))
    }

    // The bound from caller-supplied duals in model units, with scratch of its own so the
    // engine's proofs stay intact, and the corrected multipliers behind it when it was corrected;
    // its plain pass is not counted, the work of a correction it ran is.
    pub(crate) fn duals(
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        duals: impl IntoIterator<Item = (row::Id, f64)>,
        counters: &mut counter::Counters,
    ) -> Option<(value::Value, Option<correction::Correction>)> {
        let objective_exponent = state.costs().exponent();
        let mut scaled = index::Vec::new();
        scaled.fill(model.rows(), 0.0);
        for (row, dual) in duals {
            let row = slot::Row::from(row);
            let exponent = scaling.exponent(row)?;
            *scaled.get_mut(row)? = dual * scale::Scaling::power(exponent - objective_exponent);
        }

        let mut evaluated = Evaluated::new(model.rows(), model.columns());
        let bound =
            evaluated.evaluate_duals(model, scaling, state, scaled.values().iter().copied());
        counters.corrected(evaluated.effort());
        bound
    }

    // The certificate, bound to what the ray was proved against, if one sign proved it.
    pub(crate) fn certify(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        ray: Ray<'_>,
        counters: &mut counter::Counters,
    ) -> Result<Option<certificate::Farkas>, session::InvariantError> {
        let scratch = self
            .scratch
            .get_or_insert_with(|| Evaluated::new(model.rows(), model.columns()));
        let (margin, overflows) = scratch.certify(model, scaling, state, ray.rho, ray.direction)?;

        for _ in 0..overflows {
            counters.overflowed();
        }
        let farkas = margin
            .map(|margin| certificate::Farkas::new(scratch.ray().to_vec(), margin, ray.binding));
        if farkas.is_some() {
            counters.certified();
        }
        Ok(farkas)
    }
}
