//! Evaluate exact proofs lazily and bind each to a trail mark and row version, so a proof is never read for boxes it does not hold for.
//!
//! Defer exact optimum-bound evaluation until a view asks for it, reusing scratch buffers across evaluations so unrequested optima pay nothing.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock, PoisonError};

use milp_core::clock;
use milp_exact::value;

use crate::bound::correction::listing;
use crate::bound::{self, correction, effort, evaluation, multiplier, vertex};
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::index::{self, Key as _};
use crate::model::{self, column, row};
use crate::sparse::scattered;
use crate::{scale, session, slot, state};

// The exact multipliers behind the engine's safe bounds and certificates. A cutoff check or a
// candidate ray needs its evaluation at once, on scratch of its own; an optimum's waits for a
// view to ask for it.
#[derive(Debug)]
pub(crate) struct Proof {
    scratch: Option<Evaluated>,
    leaving_scratch: Mutex<Option<Evaluated>>,
    // What the scratch's last bound was proved against; None once the rows it used changed.
    current: Option<certificate::Binding>,
    optimum: Optimum,
    vertex: vertex::Vertex,
    // What the bounds counted so far measured beyond the counters: the corrections tried.
    tallied: counter_diag::Diagnostics,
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

impl Optimum {
    fn new() -> Optimum {
        Optimum {
            settled: None,
            direct: None,
            spare: Mutex::new(None),
            clock_recorded: AtomicBool::new(false),
        }
    }

    // No optimum stands any more: an overflow its evaluation found and its correction's work
    // move into the counters, and its buffers wait for the next evaluation.
    fn forget(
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

    fn settle(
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
        slot: Option<&'a OnceLock<Result<Evaluated, session::InvariantError>>>,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
    ) -> Result<Option<&'a Evaluated>, session::InvariantError> {
        let Some(settled) = slot else {
            return Ok(None);
        };

        let evaluated = settled.get_or_init(|| {
            let spare = self
                .spare
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let mut evaluated =
                spare.unwrap_or_else(|| Evaluated::new(model.rows(), model.columns()));
            evaluated.evaluate_with(model, scaling, state, correction)?;
            Ok(evaluated)
        });
        evaluated.as_ref().map(Some).map_err(|error| *error)
    }

    fn get(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        // Reuse an already computed uncorrected direct evaluation so reading `safe_direct()`
        // followed by reduced costs or multipliers never re-runs the 384-bit pass.
        if let Some(Ok(evaluated)) = self.direct.as_ref().and_then(OnceLock::get)
            && evaluated.reading() != Some(evaluation::Reading::Unbounded)
        {
            return Ok(Some(evaluated));
        }

        self.get_with(
            self.settled.as_ref(),
            model,
            scaling,
            state,
            evaluation::CorrectionPolicy::Allow,
        )
    }

    fn get_with_clock(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        clock: &mut clock::DetClock,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        let Some(evaluated) = self.get(model, scaling, state)? else {
            return Ok(None);
        };
        let should_record = if clock.is_dummy() {
            !self.clock_recorded.load(AtomicOrdering::Acquire)
        } else {
            !self.clock_recorded.swap(true, AtomicOrdering::AcqRel)
        };
        if should_record {
            Proof::record_evaluation_clock(model.pass(), &evaluated.effort(), clock);
        }

        Ok(Some(evaluated))
    }

    fn get_direct(
        &self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        if let Some(Ok(evaluated)) = self.settled.as_ref().and_then(OnceLock::get) {
            return Ok(Some(evaluated));
        }

        self.get_with(
            self.direct.as_ref(),
            model,
            scaling,
            state,
            evaluation::CorrectionPolicy::Skip,
        )
    }

    // What an evaluation of the standing optimum found, and what its correction did, which
    // `forget` has yet to count.
    fn uncounted(&self) -> Option<(evaluation::Reading, effort::Effort)> {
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
    pub(crate) fn new(_rows: u32, _columns: u32) -> Proof {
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
        clock: &mut clock::DetClock,
    ) -> Result<Option<&Evaluated>, session::InvariantError> {
        self.optimum.get_with_clock(model, scaling, state, clock)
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
        self.current = Some(binding);
        let effort = scratch.effort();
        counters.passed_bound(model.pass());
        counters.corrected(effort);
        Proof::record_evaluation_clock(model.pass(), &effort, clock);

        counters.read(reading);
        self.tallied.read(reading);
        Ok(reading.value())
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
        let mut evaluated = self
            .leaving_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_else(|| Evaluated::new(model.rows(), model.columns()));
        let reading = evaluated.evaluate(model, scaling, state);
        counters.corrected(evaluated.effort());
        *self
            .leaving_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(evaluated);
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
            .filter(|_| self.current == Some(binding))
    }

    // The corrected multipliers behind the last bound `current` evaluated, while it gave one.
    pub(crate) fn current_correction(
        &self,
    ) -> Option<(certificate::Binding, &correction::Correction)> {
        self.current
            .zip(self.scratch.as_ref().and_then(Evaluated::correction))
    }

    // The wide pass's multipliers behind that same bound, where its multipliers leave 384 bits or
    // its value was floored, the list then proving the exact value above the floored bound.
    pub(crate) fn current_widened(&self) -> Option<(certificate::Binding, &listing::Widened)> {
        self.current
            .zip(self.scratch.as_ref().and_then(Evaluated::widened))
    }

    // The multipliers of the last bound `current` evaluated, while it gave one, with what they
    // were proved against.
    pub(crate) fn current_multipliers(
        &self,
    ) -> Option<(certificate::Binding, &[(row::Id, bound::Multiplier)])> {
        self.current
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

impl Evaluated {
    pub(crate) fn new(rows: u32, columns: u32) -> Evaluated {
        Evaluated {
            multipliers: multiplier::Multipliers::new(rows),
            evaluation: evaluation::Evaluation::new(rows, columns),
            reading: None,
        }
    }

    pub(crate) fn bound(&self) -> Option<value::Value> {
        self.reading.and_then(evaluation::Reading::value)
    }

    pub(crate) fn reading(&self) -> Option<evaluation::Reading> {
        self.reading
    }

    // What the last bound's correction did, held or refused; nothing for a bound or certificate
    // that ran none.
    pub(crate) fn effort(&self) -> effort::Effort {
        self.evaluation.effort()
    }

    // The exact evaluation behind the last reading, its multipliers and reduced costs over 2^E.
    pub(crate) fn evaluation(&self) -> &evaluation::Evaluation {
        &self.evaluation
    }

    // The rounded multipliers behind an uncorrected bound; a corrected one rests on other
    // multipliers, which `correction` hands out.
    pub(crate) fn listed(&self) -> Option<&[(row::Id, bound::Multiplier)]> {
        self.uncorrected().then(|| self.multipliers.listed())
    }

    // An uncorrected bound's exact reduced costs; a corrected bound's are not kept.
    pub(crate) fn reduced(&self, var: slot::Var) -> Option<value::Value> {
        if !self.uncorrected() {
            return None;
        }
        self.evaluation.reduced(var)
    }

    pub(crate) fn correction(&self) -> Option<&correction::Correction> {
        match self.reading {
            Some(evaluation::Reading::Corrected(_)) => self.evaluation.correction(),
            _ => None,
        }
    }

    // The wide pass's multipliers behind a corrected bound whose multipliers leave 384 bits, or
    // whose value was floored, the list then proving the exact value above the floored bound.
    pub(crate) fn widened(&self) -> Option<&listing::Widened> {
        match self.reading {
            Some(evaluation::Reading::Corrected(_)) => self.evaluation.widened(),
            _ => None,
        }
    }

    // The bound from the current y under the true costs, whatever the working costs were: weak
    // duality holds for any multipliers, so a perturbed or unfinished y only weakens it. No
    // value when the exact sum leaves its range or a reduced cost picks a steering side. A
    // deactivated row's dual is left out: its box is implied by the column boxes, so dropping it
    // can only raise the bound.
    pub(crate) fn evaluate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_with(model, scaling, state, evaluation::CorrectionPolicy::Allow)
    }

    pub(crate) fn evaluate_with(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_with_budget(model, scaling, state, correction, None)
    }

    pub(crate) fn evaluate_with_budget(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
        budget: Option<effort::Budget>,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        let objective = model
            .objective(state.costs().objective())
            .unwrap_or_default();

        self.evaluate_at_with_budget(
            (model, scaling),
            (
                state.costs().exponent(),
                state
                    .rows()
                    .zeroed(state.price().y().values().iter().copied()),
            ),
            (state.domain().boxes(), state.rows()),
            objective,
            (correction, budget),
        )
    }

    // `evaluate`'s steps over y already zeroed on the deactivated rows, scaled by 2^-exponent
    // as the active objective is, and over boxes given apart from the engine's: a deferred
    // bound's comes out bit for bit as the eager one it stands in for, its correction included,
    // which reads nothing else.
    pub(crate) fn evaluate_at(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        (exponent, duals): (i32, impl Iterator<Item = f64> + Clone),
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_at_with_budget(
            (model, scaling),
            (exponent, duals),
            (boxes, rows),
            objective,
            (evaluation::CorrectionPolicy::Allow, None),
        )
    }

    fn evaluate_at_with_budget(
        &mut self,
        (model, scaling): (&model::Model, &scale::Scaling),
        (exponent, duals): (i32, impl Iterator<Item = f64> + Clone),
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
        (correction, budget): (evaluation::CorrectionPolicy, Option<effort::Budget>),
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.reading = None;
        self.multipliers.round(scaling, exponent, duals)?;
        self.multipliers.clamp(model)?;

        let reading = self.evaluation.evaluate_bound_with_budget(
            &self.multipliers,
            model,
            (boxes, rows),
            objective,
            correction,
            budget,
        );
        self.reading = Some(reading);
        Ok(reading)
    }

    // The candidate ray direction · ρ_r proves the rows infeasible over the current boxes when
    // Σ_i min(V_i L_i, V_i U_i) − Σ_j max(g_j l_j, g_j u_j) > 0 with g = Aᵀ V exactly, which is
    // the bound's evaluation with a zero objective. Either sign of the ray may be the proof.
    // A deactivated row is left out of the ray. Returns the margin, if one sign proved it, with
    // its multipliers in `ray`, and how many evaluations overflowed.
    fn certify(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        rho: &scattered::Scattered<slot::Row>,
        direction: f64,
    ) -> Result<(Option<value::Value>, u64), session::InvariantError> {
        self.reading = None;
        let ray = (0..model.rows())
            .map(|row| direction * rho.value(slot::Row::from_slot(row)).unwrap_or(0.0));
        if !self
            .multipliers
            .round_ray(scaling, state.rows().zeroed(ray.clone()))?
        {
            return Ok((None, 0));
        }

        let mut overflows = 0;
        for negated in [false, true] {
            if negated {
                // The first sign's clamp zeroed entries the other sign may use, so a model with
                // a steering side rounds the ray again before negating it.
                if model.steered() {
                    self.multipliers
                        .round_ray(scaling, state.rows().zeroed(ray.clone()))?;
                }
                self.multipliers.negate()?;
            }
            self.multipliers.clamp(model)?;

            let margin =
                self.evaluation
                    .evaluate(&self.multipliers, model, state.domain().boxes(), &[]);
            let margin = match margin {
                evaluation::Reading::Value(margin) => margin,
                evaluation::Reading::Overflow => {
                    overflows += 1;
                    continue;
                }
                // A certificate is never corrected, so these two do not arise here.
                evaluation::Reading::Unbounded
                | evaluation::Reading::Corrected(_)
                | evaluation::Reading::Refused => continue,
            };
            if margin.sign() == Ordering::Greater {
                return Ok((Some(margin), overflows));
            }
        }
        Ok((None, overflows))
    }

    // The bound from caller-supplied duals, already in the scaled units of the active objective;
    // what its correction did stays behind it in `effort`.
    fn evaluate_duals(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        duals: impl Iterator<Item = f64> + Clone,
    ) -> Option<(value::Value, Option<correction::Correction>)> {
        self.multipliers
            .round(
                scaling,
                state.costs().exponent(),
                state.rows().zeroed(duals),
            )
            .ok()?;
        self.multipliers.clamp(model).ok()?;
        let objective = model
            .objective(state.costs().objective())
            .unwrap_or_default();

        let value = self
            .evaluation
            .evaluate_bound(
                &self.multipliers,
                model,
                (state.domain().boxes(), state.rows()),
                objective,
            )
            .value()?;
        Some((value, self.evaluation.correction().cloned()))
    }

    // The multipliers of the ray `certify` last proved infeasible.
    fn ray(&self) -> &[(row::Id, bound::Multiplier)] {
        self.multipliers.listed()
    }

    fn uncorrected(&self) -> bool {
        matches!(self.reading, Some(evaluation::Reading::Value(_)))
    }
}

impl Verification {
    // Whether Σ_i min(V_i L_i, V_i U_i) − Σ_j max(g_j l_j, g_j u_j) > 0 with g = Aᵀ V exactly. A
    // certificate that leans on a deactivated row proves nothing about the active rows, and one
    // whose g_j ≠ 0 picks a side of its column that steers in force over these boxes proves nothing
    // at all: that side is −∞.
    pub(crate) fn farkas_guarded(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        let _guard = clock.enter_dummy();
        Verification::farkas(model, state, multipliers)
    }

    pub(crate) fn farkas(
        model: &model::Model,
        state: &state::State,
        multipliers: &[(row::Id, bound::Multiplier)],
    ) -> Result<bool, session::InvariantError> {
        if multipliers
            .iter()
            .any(|&(row, _)| state.rows().deactivated(slot::Row::from(row)))
        {
            return Ok(false);
        }

        let mut listed = multiplier::Multipliers::from_listed(model.rows(), multipliers)?;
        listed.clamp(model)?;
        let margin = evaluation::Evaluation::new(model.rows(), model.columns()).evaluate(
            &listed,
            model,
            state.domain().boxes(),
            &[],
        );
        Ok(margin
            .value()
            .is_some_and(|margin| margin.sign() == Ordering::Greater))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::model::{builder, column, row, term};
    use crate::{policy, session, solve};

    #[test]
    fn safe_with_clock_meters_correction_once_per_settled_optimum() {
        // Steered equality constraint requiring non-dyadic dual multiplier 1/3.
        let mut b = builder::Builder::new();
        let w = b
            .steered(
                column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                column::Steering::BOTH,
            )
            .unwrap();
        let x0 = b.column(column::Bounds::new(0, 4).unwrap()).unwrap();
        let eq_terms = term::Terms::from_values([(w, 3), (x0, 1)]).unwrap();
        b.row(eq_terms, row::Range::Equal(0)).unwrap();
        let obj_terms = term::Terms::from_values([(w, 1), (x0, 1)]).unwrap();
        let (b, _) = b.objective(obj_terms).unwrap();
        let model = Arc::new(b.build());

        let mut sess = session::Session::new(model, policy::SimplexPolicy::default());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(200)))
            .with_bound(policy::BoundEvaluationPolicy::Direct);

        let view = match sess.solve_with_clock(req, None, &mut clk).unwrap() {
            solve::Outcome::Optimal(view) => view,
            other => panic!("expected optimal steered LP, got {other:?}"),
        };

        assert_eq!(view.safe_direct().unwrap(), None);

        // Inside DummyClockGuard, real clock remains uncharged and clock_recorded stays false.
        {
            let mut dummy = clk.enter_dummy();
            let b_dummy = view.safe_with_clock(dummy.clock_mut()).unwrap();
            assert!(b_dummy.is_some());
            assert!(dummy.elapsed_sub_ticks() > 0);
        }

        let before = clk.spent_sub_ticks();
        let before_384 = clk.family_count(clock::CounterFamily::Correction384);
        let before_wide = clk.family_count(clock::CounterFamily::CorrectionWide);
        let before_engine = clk.family_count(clock::CounterFamily::Engine);

        let bound1 = view.safe_with_clock(&mut clk).unwrap();
        assert!(bound1.is_some());
        let after = clk.spent_sub_ticks();
        let after_384 = clk.family_count(clock::CounterFamily::Correction384);
        let after_wide = clk.family_count(clock::CounterFamily::CorrectionWide);
        assert!(after > before);
        assert!(after_384 > before_384 || after_wide > before_wide);
        // The exact evaluation's own pass over the model is charged with its correction.
        let after_engine = clk.family_count(clock::CounterFamily::Engine);
        assert!(after_engine > before_engine);

        // Repeated calls on the same settled optimum do not double-charge DetClock.
        let bound2 = view.safe_with_clock(&mut clk).unwrap();
        assert_eq!(bound2, bound1);
        assert_eq!(clk.spent_sub_ticks(), after);
        assert_eq!(
            clk.family_count(clock::CounterFamily::Correction384),
            after_384
        );
        assert_eq!(
            clk.family_count(clock::CounterFamily::CorrectionWide),
            after_wide
        );
    }

    #[test]
    fn bound_with_clock_respects_frame_budget_on_free_column_correction_across_ladder() {
        for n in [6_usize, 12, 24, 48] {
            let mut b = builder::Builder::new();
            let mut free_vars = Vec::with_capacity(n);
            for _ in 0..n {
                free_vars.push(
                    b.steered(
                        column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                        column::Steering::BOTH,
                    )
                    .unwrap(),
                );
            }
            let slack_x = b.column(column::Bounds::new(0, 100).unwrap()).unwrap();
            for i in 0..n {
                let v0 = *free_vars.get(i).unwrap();
                let v1 = *free_vars.get((i + 1) % n).unwrap();
                b.row(
                    term::Terms::from_values([(v0, 3), (v1, 2), (slack_x, 1)]).unwrap(),
                    row::Range::Equal(i64::try_from(i + 1).unwrap()),
                )
                .unwrap();
            }
            let mut obj = vec![(slack_x, 1)];
            for (i, &v) in free_vars.iter().enumerate() {
                obj.push((v, i64::try_from((i % 5) + 1).unwrap()));
            }
            let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
            let model = Arc::new(b.build());

            let run_with_cap = |cap_sub_ticks: u64| {
                let mut sess =
                    session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let solve_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)))
                    .with_bound(policy::BoundEvaluationPolicy::Direct);
                let out = sess.solve_with_clock(solve_req, None, &mut clk).unwrap();
                assert!(matches!(out, solve::Outcome::Unsolved(_)));

                let before = clk.spent_sub_ticks();
                let mut frame = clk.push_frame_sub_ticks(cap_sub_ticks);
                let bound = sess.bound_with_clock(frame.clock_mut()).unwrap();
                let _ = frame.finish();
                let delta = clk.spent_sub_ticks().saturating_sub(before);
                let c384 = clk.family_count(clock::CounterFamily::Correction384);
                let cwide = clk.family_count(clock::CounterFamily::CorrectionWide);
                (bound, delta, c384, cwide)
            };

            let (zero_bound, _, zero_384, zero_wide) = run_with_cap(0);
            assert_eq!(zero_bound, None);
            assert_eq!(zero_384, 0, "n={n}: zero budget must skip 384-bit kernel");
            assert_eq!(zero_wide, 0, "n={n}: zero budget must skip wide kernel");

            // A 1-wu budget that refuses must not spill into CorrectionWide (`Vast` fallback).
            let (tiny_bound, tiny_delta, _, tiny_wide) =
                run_with_cap(clock::DetClock::work_units_to_sub_ticks(1));
            if tiny_bound.is_none() {
                assert_eq!(tiny_wide, 0, "n={n}: Refusal::Allowance skipped Vast");
            }
            let tight_slack = clock::DetClock::work_units_to_sub_ticks(64);
            assert!(
                tiny_delta
                    <= clock::DetClock::work_units_to_sub_ticks(1).saturating_add(tight_slack),
                "n={n}: tiny bounded delta {tiny_delta} exceeded tight slack"
            );

            let cap_wu = clock::DetClock::work_units_to_sub_ticks(256);
            let (_, bounded_delta, _, _) = run_with_cap(cap_wu);
            let pass_slack = clock::DetClock::work_units_to_sub_ticks(64);
            assert!(
                bounded_delta <= cap_wu.saturating_add(pass_slack),
                "n={n}: bounded correction delta {bounded_delta} exceeded cap {cap_wu} + slack"
            );
        }
    }

    #[test]
    fn root_bound_with_clock_does_not_poison_cached_interior_on_transient_budget_expiry() {
        for n in [6_usize, 12] {
            let mut b = builder::Builder::new();
            let mut free_vars = Vec::with_capacity(n);
            for _ in 0..n {
                free_vars.push(
                    b.steered(
                        column::Bounds::new(-(1 << 20), 1 << 20).unwrap(),
                        column::Steering::BOTH,
                    )
                    .unwrap(),
                );
            }
            let slack_x = b.column(column::Bounds::new(0, 100).unwrap()).unwrap();
            for i in 0..n {
                let v0 = *free_vars.get(i).unwrap();
                let v1 = *free_vars.get((i + 1) % n).unwrap();
                b.row(
                    term::Terms::from_values([(v0, 3), (v1, 2), (slack_x, 1)]).unwrap(),
                    row::Range::Equal(i64::try_from(i + 1).unwrap()),
                )
                .unwrap();
            }
            let mut obj = vec![(slack_x, 1)];
            for (i, &v) in free_vars.iter().enumerate() {
                obj.push((v, i64::try_from((i % 5) + 1).unwrap()));
            }
            let (b, _) = b.objective(term::Terms::from_values(obj).unwrap()).unwrap();
            let model = Arc::new(b.build());

            let mut sess = session::Session::new(model, policy::SimplexPolicy::default());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let solve_req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1)))
                .with_bound(policy::BoundEvaluationPolicy::Direct);
            assert!(matches!(
                sess.solve_with_clock(solve_req, None, &mut clk).unwrap(),
                solve::Outcome::Unsolved(_)
            ));

            // Produce a refused reading (`Refusal::Allowance`) so `root_bound_with_clock` engages.
            let mut tiny_frame =
                clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(1));
            assert_eq!(sess.bound_with_clock(tiny_frame.clock_mut()).unwrap(), None);
            let _ = tiny_frame.finish();

            // Zero-tick and mid-flight 1-tick transient expiries must NOT poison `CachedInterior`.
            for cap_wu in [0_u64, 1] {
                let mut aux_frame =
                    clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(cap_wu));
                assert_eq!(
                    sess.root_bound_with_clock(solve::Pivots::new(64), aux_frame.clock_mut())
                        .unwrap(),
                    None
                );
                let _ = aux_frame.finish();
            }

            // Subsequent call on the same objective with ample budget still recovers a bound.
            let recovered = sess
                .root_bound_with_clock(solve::Pivots::new(64), &mut clk)
                .unwrap();
            assert!(
                recovered.is_some(),
                "n={n}: transient budget exhaustion must not poison CachedInterior"
            );
        }
    }
}
