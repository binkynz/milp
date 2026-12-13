//! Evaluate exact proofs lazily and bind each to a trail mark and row version, so a proof is never read for boxes it does not hold for.
//!
//! Defer exact optimum-bound evaluation until a view asks for it, reusing scratch buffers across evaluations so unrequested optima pay nothing.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock, PoisonError};

use milp_core::clock;
use milp_exact::value;

use crate::bound::correction::listing;
use crate::bound::kernel::vertex;
use crate::bound::{self, correction, effort, evaluation, multiplier};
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

/// Project-and-shift for a safe dual bound.
///
/// No exact basis solve: the auxiliary LP's duals are rounded as every bound's multipliers are, R* recomputed exactly, only the columns free on both sides projected with the correction's peeling and dense kernel in 3,584-bit integers, every sign and strict margin checked in integers (failing points refused, never repaired), λ exact over one common denominator of y′ and y*, every sign checked again after the step, and the bound exact or floored onto a dyadic grid in place of arbitrary precision.
///
/// # References
///
/// - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.
pub(crate) mod shift {
    use std::cmp::Ordering;

    use milp_exact::integer::Integer as _;
    use milp_exact::{integer, value, vast, wide};

    use crate::bound::correction::peeling;
    use crate::bound::{correction, effort, evaluation, kernel, multiplier};
    use crate::index::{self, Key as _};
    use crate::model::{self, column};
    use crate::{counter, scale, session, slot, state};

    // The bound of y = (1 − λ) y′ + λ y* for a reading's multipliers y′, with every column free on
    // both sides projected, and an interior point y*, with the least λ in [0, 1] that leaves no
    // sign-constrained dual on its wrong side: a multiplier whose row has one steering side and a
    // reduced cost whose column has one steering side in force over the reading's boxes. Both are
    // brought to the common denominator 2^C·D′·D*, so every oriented value a′ and a* is an integer
    // there, each a′ < 0 asks for λ ≥ −a′ / (a* − a′), and y's multipliers and reduced costs over
    // 2^C·D′·D*·q are (q − p) y′ + p y* exactly for λ = p/q. R = c − Aᵀy holds for y since it holds
    // for both, so Σ_i min(y_i L_i, y_i U_i) + Σ_j min(R_j l_j, R_j u_j) over the boxes is a bound by
    // weak duality once no weight picks a steering side, which each is checked for again. The value
    // is held exactly where it fits a value and floored onto the finest dyadic grid one holds
    // otherwise, which only lowers a lower bound. `effort` gains each integer operation. Beside the
    // value it hands back y's multipliers and reduced costs over 2^C·D′·D*·q, as built, with the
    // common exponent and the row pairs it already holds, so a caller can state the bound's proof;
    // nothing is derived from them unless asked.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Shift;

    // The combination y = (1 − λ) y′ + λ y* a shift read its bound from, over one denominator with
    // its common exponent, and the pairs (y′_i, y*_i) by row over one scale, kept only to count the
    // rows the shift moved: none where λ = 0, else those where y′ and y* differ.
    #[derive(Clone, Debug)]
    pub(crate) struct Shifted {
        combination: correction::Corrected<vast::Vast>,
        exponent: u16,
        rows: Vec<RowPair>,
    }

    // A dual point y* that every reading of the model may be shifted toward: zero on every row that
    // may not move, R*_j = 0 on every column free on both sides as built, and strictly signed on
    // every other sign-constrained dual, a multiplier whose row has one steering side and a reduced
    // cost whose column has one, so it picks no steering side and keeps a margin on each. It is the
    // floating-point answer of an auxiliary LP made exact: the duals rounded onto the dyadic grid as
    // every bound's are, R* = 2^K c − Aᵀ Y* recomputed exactly, the free columns projected, and each
    // sign and margin then checked exactly, so its validity rests on that check alone, never on
    // the solve. Flags are the model's as built: a reading's steering sides in force are among them,
    // so y* holds for every reading of the model, whatever its boxes.
    #[derive(Clone, Debug)]
    pub(crate) struct Interior {
        point: correction::Corrected<vast::Vast>,
        common: u16,
    }

    // Multipliers Y and reduced costs R over 2^E moved so that every column free on both sides has
    // R_j = 0 exactly: the system A_Fᵀ Δ = R_F over the rows that may move, solved by the
    // correction's peeling and dense kernel in the correction-only wide integer, with Y' = Y·D + M
    // and R' = R·D − Aᵀ M over 2^E·D as the correction builds them. Only those columns are
    // projected: every other column's R_j has a finite side for either sign or a single sign to keep,
    // which the shift keeps. No column to project leaves Y and R as they are, over D = 1. None where
    // the kernel refuses the system, a value leaves the range, or a projected R_j is not zero.
    // `effort` gains every step.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Projection;

    // Why the shift gave no bound: no interior point the exact check accepts, a check that failed
    // where the auxiliary LP itself left a margin at zero (the model's dual has implied
    // equalities), the reading's free columns not projected exactly, or no step toward the point
    // that keeps every sign, or one that left the integer's range.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Declined {
        Unverified,
        Implied,
        Unprojected,
        Unshifted,
    }

    #[derive(Clone, Debug)]
    pub(crate) enum VerifyOutcome {
        Verified(Box<Interior>),
        Declined(Declined),
        BudgetExhausted,
    }

    impl Shift {
        // None where a′ is wrong while a* is not strictly on its side, where any weight of y still
        // picks a steering side or a part leaves the integer's range.
        pub(crate) fn bound(
            model: &model::Model,
            (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
            steering: &index::Vec<slot::Var, column::Steering>,
            (reading, common): (&correction::Corrected<vast::Vast>, u16),
            point: &Interior,
            effort: &mut effort::Effort,
        ) -> Option<(value::Value, Shifted)> {
            let (star, inner) = point.point();
            let exponent = common.max(inner);
            let scale = |value: &vast::Vast, from: u16, other: &vast::Vast| {
                value
                    .checked_shl(u32::from(exponent - from))?
                    .checked_mul(other)
            };
            let count = |length: usize| effort::Effort::count(length);
            effort.integer::<vast::Vast>(count(
                reading
                    .multipliers()
                    .len()
                    .saturating_add(reading.reduced().len())
                    .saturating_mul(2),
            ));
            let star_denominator = star.denominator();
            let reading_denominator = reading.denominator();
            let pairs = |own: &[vast::Vast], other: &[vast::Vast]| {
                own.iter()
                    .zip(other)
                    .map(|(own, other)| {
                        Some((
                            scale(own, common, &star_denominator)?,
                            scale(other, inner, &reading_denominator)?,
                        ))
                    })
                    .collect::<Option<Vec<(vast::Vast, vast::Vast)>>>()
            };
            let multipliers = pairs(reading.multipliers(), star.multipliers())?;
            let reduced = pairs(reading.reduced(), star.reduced())?;

            // Each dual's orientation: +1 where only the upper side steers, so the weight must not be
            // negative, −1 where only the lower side does, none where neither does.
            let row_sides = model
                .ranges()
                .iter()
                .map(|(row, range)| (!rows.deactivated(row)).then(|| range.steering()));
            let column_sides = steering.values().iter().map(|&steering| Some(steering));
            let sides: Vec<Option<column::Steering>> = row_sides.chain(column_sides).collect();
            let weights: Vec<(vast::Vast, vast::Vast)> =
                multipliers.into_iter().chain(reduced).collect();

            let (mut p, mut q) = (vast::Vast::ZERO, vast::Vast::ONE);
            for ((own, other), side) in weights.iter().zip(&sides) {
                let Some(orientation) = side.and_then(Shift::orientation) else {
                    continue;
                };
                let (own, other) = (
                    Shift::oriented(own, orientation)?,
                    Shift::oriented(other, orientation)?,
                );
                if own.signum() != Ordering::Less {
                    continue;
                }
                effort.integer::<vast::Vast>(4);
                let gap = other.checked_sub(&own)?;
                if other.signum() == Ordering::Less || gap.signum() != Ordering::Greater {
                    return None;
                }
                let need = own.checked_neg()?;
                if need.checked_mul(&q)? > p.checked_mul(&gap)? {
                    (p, q) = (need, gap);
                }
            }
            effort.fraction::<vast::Vast>(1);
            let shared = p.gcd(&q)?;
            if shared != vast::Vast::ZERO {
                (p, q) = (
                    integer::Division::exact(&p, &shared)?,
                    integer::Division::exact(&q, &shared)?,
                );
            }
            let rest = q.checked_sub(&p)?;

            effort.integer::<vast::Vast>(count(weights.len().saturating_mul(3)));
            let combined = weights
                .iter()
                .map(|(own, other)| rest.checked_mul(own)?.checked_add(&p.checked_mul(other)?))
                .collect::<Option<Vec<vast::Vast>>>()?;
            effort.scanned(count(combined.len()));
            let picks = combined.iter().zip(&sides).any(|(value, side)| match side {
                Some(side) => side.picked(value.signum()),
                None => *value != vast::Vast::ZERO,
            });
            if picks {
                return None;
            }

            let rows_count = usize::try_from(model.rows()).ok()?;
            let (multipliers, reduced) = combined.split_at_checked(rows_count)?;
            let denominator = reading_denominator
                .checked_mul(&star_denominator)?
                .checked_mul(&q)?;
            let combination =
                correction::Corrected::whole(denominator, multipliers.to_vec(), reduced.to_vec());
            let total = combination.total(model, boxes, effort)?;
            effort.fraction::<vast::Vast>(1);
            let value = value::Value::lowest(total, exponent, denominator)
                .or_else(|| value::Value::floored(total, exponent, denominator))?;

            let rows: Vec<RowPair> = match p == vast::Vast::ZERO {
                true => Vec::new(),
                false => weights
                    .into_iter()
                    .take(rows_count)
                    .map(|(reading, interior)| RowPair { reading, interior })
                    .collect(),
            };
            Some((value, Shifted::new(combination, exponent, rows)))
        }

        // +1 where only the upper side steers, −1 where only the lower; none for a free sign or for
        // both, whose weight the projection or the clamp holds at zero.
        fn orientation(steering: column::Steering) -> Option<bool> {
            match (steering.lower.is_steering(), steering.upper.is_steering()) {
                (false, true) => Some(true),
                (true, false) => Some(false),
                _ => None,
            }
        }

        fn oriented(value: &vast::Vast, upper: bool) -> Option<vast::Vast> {
            if upper {
                Some(*value)
            } else {
                value.checked_neg()
            }
        }
    }

    impl Shifted {
        // The nonzero multipliers as exact values in lowest terms, with the rows the shift moved;
        // none where a value leaves 384 bits. Its work is counted in an effort of its own.
        pub(crate) fn correction(&self) -> Option<correction::Correction> {
            let listed = self
                .combination
                .correction(self.exponent, &mut effort::Effort::default())?;
            let moved = self
                .rows
                .iter()
                .filter(|pair| pair.reading != pair.interior)
                .count();
            Some(correction::Correction::new(
                listed.multipliers().to_vec(),
                u32::try_from(moved).ok()?,
            ))
        }

        fn new(
            combination: correction::Corrected<vast::Vast>,
            exponent: u16,
            rows: Vec<RowPair>,
        ) -> Shifted {
            Shifted {
                combination,
                exponent,
                rows,
            }
        }

        #[cfg(test)]
        fn combination(&self) -> &correction::Corrected<vast::Vast> {
            &self.combination
        }

        #[cfg(test)]
        fn exponent(&self) -> u16 {
            self.exponent
        }
    }

    impl Interior {
        // y* from `duals`, in model units by row, read against the state's rows and active costs.
        // Refused as not verified where the evaluation, the projection or a check fails, or as
        // implied equalities where the check fails and the auxiliary LP left some margin at zero,
        // which says no point holds every sign strictly. `effort` gains the evaluation's pass and
        // checks, `projected` the projection's steps.
        #[cfg(test)]
        #[cfg(test)]
        pub(crate) fn verify(
            (model, scaling, state): (&model::Model, &scale::Scaling, &state::State),
            (duals, strict): (&[f64], bool),
            objective: &[(slot::Var, i64)],
            (effort, projected): (&mut effort::Effort, &mut effort::Effort),
        ) -> Result<Result<Interior, Declined>, session::InvariantError> {
            Ok(
                match Interior::verify_with_budget(
                    (model, scaling, state),
                    (duals, strict),
                    objective,
                    (effort, projected),
                    None,
                )? {
                    VerifyOutcome::Verified(interior) => Ok(*interior),
                    VerifyOutcome::Declined(declined) => Err(declined),
                    VerifyOutcome::BudgetExhausted => Err(Declined::Unverified),
                },
            )
        }

        pub(crate) fn verify_with_budget(
            (model, scaling, state): (&model::Model, &scale::Scaling, &state::State),
            (duals, strict): (&[f64], bool),
            objective: &[(slot::Var, i64)],
            (effort, projected): (&mut effort::Effort, &mut effort::Effort),
            budget: Option<effort::Budget>,
        ) -> Result<VerifyOutcome, session::InvariantError> {
            let failed = if strict {
                Declined::Unverified
            } else {
                Declined::Implied
            };
            if budget.is_some_and(|b| b.exceeded(counter::Pass::NONE, effort)) {
                return Ok(VerifyOutcome::BudgetExhausted);
            }
            let exponent = state.costs().exponent();
            let mut scaled = Vec::new();
            for (row, &dual) in (0_u32..).zip(duals) {
                let row = slot::Row::from_slot(row);
                let power = scaling.exponent(row).ok_or(session::InvariantError {
                    at: "interior::verify",
                })?;
                scaled.push(dual * scale::Scaling::power(power - exponent));
            }
            let mut multipliers = multiplier::Multipliers::new(model.rows());
            multipliers.round(
                scaling,
                exponent,
                state.rows().zeroed(scaled.iter().copied()),
            )?;
            multipliers.clamp(model)?;

            let mut evaluation = evaluation::Evaluation::new(model.rows(), model.columns());
            effort.passed(model.pass().count());
            if evaluation
                .exact_with_budget(
                    &multipliers,
                    (model, state.domain().boxes()),
                    objective,
                    effort,
                    budget,
                )
                .is_none()
            {
                if effort.refusal() == Some(effort::Refusal::Allowance) {
                    return Ok(VerifyOutcome::BudgetExhausted);
                }
                return Ok(VerifyOutcome::Declined(failed));
            }
            if budget.is_some_and(|b| b.exceeded(counter::Pass::NONE, effort)) {
                return Ok(VerifyOutcome::BudgetExhausted);
            }
            let (scaled, reduced, common) = evaluation.parts();
            let barred = Interior::barred(model, state);
            let free: Vec<u32> = (0_u32..)
                .zip(model.column_steering().values())
                .filter(|(_, steering)| {
                    steering.lower.is_steering() && steering.upper.is_steering()
                })
                .map(|(column, _)| column)
                .collect();
            let project_budget =
                budget.map(|b| b.consume(effort.sub_ticks(counter::Pass::NONE, b.weights())));
            let Some(point) = Projection::project(
                model,
                (scaled, reduced),
                &free,
                &barred,
                projected,
                project_budget,
            ) else {
                if projected.refusal() == Some(effort::Refusal::Allowance) {
                    return Ok(VerifyOutcome::BudgetExhausted);
                }
                return Ok(VerifyOutcome::Declined(failed));
            };

            let interior = Interior { point, common };
            let interior_budget = project_budget
                .map(|b| b.consume(projected.sub_ticks(counter::Pass::NONE, b.weights())));
            if interior_budget
                .is_some_and(|b| b.exceeded(counter::Pass::NONE, &effort::Effort::default()))
            {
                return Ok(VerifyOutcome::BudgetExhausted);
            }
            Ok(if interior.strict(model, &barred, effort) {
                VerifyOutcome::Verified(Box::new(interior))
            } else {
                VerifyOutcome::Declined(failed)
            })
        }

        // The same point over `rows` rows, a zero multiplier on each row appended since it was found:
        // R* = 2^K c − Aᵀ Y* is unchanged, and the shift checks every sign of its combination again.
        pub(crate) fn over(&self, rows: u32) -> Interior {
            let mut multipliers = self.point.multipliers().to_vec();
            let rows = usize::try_from(rows).unwrap_or(usize::MAX);
            if multipliers.len() < rows {
                multipliers.resize(rows, vast::Vast::ZERO);
            }
            Interior {
                point: correction::Corrected::whole(
                    self.point.denominator(),
                    multipliers,
                    self.point.reduced().to_vec(),
                ),
                common: self.common,
            }
        }

        // The rows whose multiplier may not move: a deactivated row, whose box the column boxes
        // imply, and one whose both sides steer.
        pub(crate) fn barred(model: &model::Model, state: &state::State) -> Vec<bool> {
            model
                .ranges()
                .iter()
                .map(|(row, range)| {
                    let steering = range.steering();
                    state.rows().deactivated(row)
                        || (steering.lower.is_steering() && steering.upper.is_steering())
                })
                .collect()
        }

        // Y* by row and R* by column, over 2^K·D*, with K.
        fn point(&self) -> (&correction::Corrected<vast::Vast>, u16) {
            (&self.point, self.common)
        }

        // Whether every sign-constrained dual is strictly on its side, and every barred row's
        // multiplier zero: a row with one steering side keeps its multiplier off it, a column with
        // one keeps its reduced cost off it.
        fn strict(
            &self,
            model: &model::Model,
            barred: &[bool],
            effort: &mut effort::Effort,
        ) -> bool {
            let multipliers = self.point.multipliers();
            let reduced = self.point.reduced();
            effort.integer::<vast::Vast>(effort::Effort::count(
                multipliers.len().saturating_add(reduced.len()),
            ));
            let rows = multipliers
                .iter()
                .zip(model.ranges().values())
                .zip(barred)
                .all(|((value, range), &barred)| {
                    let steering = range.steering();
                    if barred {
                        return *value == vast::Vast::ZERO;
                    }
                    Interior::kept(*value, steering.lower, steering.upper)
                });
            let columns = reduced.iter().zip(model.column_steering().values()).all(
                |(value, steering)| match (steering.lower, steering.upper) {
                    (column::SideRole::Steering, column::SideRole::Steering) => {
                        *value == vast::Vast::ZERO
                    }
                    (lower, upper) => Interior::kept(*value, lower, upper),
                },
            );
            rows && columns
        }

        // A weight with at most one steering side strictly off it: positive where only the upper
        // side steers, negative where only the lower; any value where neither does.
        fn kept(value: vast::Vast, lower: column::SideRole, upper: column::SideRole) -> bool {
            match (lower, upper) {
                (column::SideRole::Owned, column::SideRole::Steering) => {
                    value.signum() == Ordering::Greater
                }
                (column::SideRole::Steering, column::SideRole::Owned) => {
                    value.signum() == Ordering::Less
                }
                _ => true,
            }
        }

        // A point given whole, for the shift's own tests.
        #[cfg(test)]
        fn of(point: correction::Corrected<vast::Vast>, common: u16) -> Interior {
            Interior { point, common }
        }
    }

    impl Projection {
        pub(crate) fn project(
            model: &model::Model,
            (scaled, reduced): (
                &index::Vec<slot::Row, i128>,
                &index::Vec<slot::Var, wide::Wide>,
            ),
            free: &[u32],
            barred: &[bool],
            effort: &mut effort::Effort,
            budget: Option<effort::Budget>,
        ) -> Option<correction::Corrected<vast::Vast>> {
            let model_pass = model.pass();
            let deltas = if free.is_empty() {
                Vec::new()
            } else {
                let mut allowance = budget.map_or(kernel::LARGEST, |b| {
                    kernel::LARGEST.min(b.kernel_allowance::<vast::Vast>(model_pass, effort))
                });
                let (deltas, _) = peeling::Peeling::<vast::Vast>::new_with_budget(
                    model,
                    free,
                    barred,
                    (reduced, &mut *effort),
                    (model_pass, budget),
                )?
                .solve_with_budget((&mut allowance, &mut *effort), (model_pass, budget))?;
                deltas
            };
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let projected = correction::Corrected::new(model, scaled, reduced, &deltas, effort)?;

            effort.scanned(effort::Effort::count(free.len()));
            let reduced = projected.reduced();
            for &column in free {
                let value = reduced.get(usize::try_from(column).ok()?)?;
                if *value != vast::Vast::ZERO {
                    return None;
                }
            }
            Some(projected)
        }
    }

    // A paired reading and interior multiplier for one row over a common scale.
    #[derive(Clone, Copy, Debug)]
    struct RowPair {
        reading: vast::Vast,
        interior: vast::Vast,
    }

    #[cfg(test)]
    mod tests {
        use std::cmp::Ordering;
        use std::sync::Arc;

        use milp_core::clock;
        use milp_exact::integer::Integer as _;
        use milp_exact::{integer, value, vast};

        use crate::bound::proof::shift;
        use crate::bound::{correction, effort};
        use crate::model::{
            self, column, {builder, fixture},
        };
        use crate::{index, slot, state};
        use crate::{policy, session};

        type Fraction = integer::Fraction<vast::Vast>;

        // min x₀ + 2x₁ over x₀ + x₁ ∈ [1, 3], x₀ ∈ [0, 100] free above and x₁ ∈ [0, 5]: R₀ = 1 − y must
        // not be negative, R₁ = 2 − y is free.
        fn model() -> (model::Model, index::Vec<slot::Var, column::Bounds>) {
            let mut built = builder::Builder::new();
            let free = built
                .steered(
                    column::Bounds::new(0, 100).unwrap(),
                    column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                )
                .unwrap();
            let boxed = built.column(column::Bounds::new(0, 5).unwrap()).unwrap();
            built
                .row(
                    fixture::terms([(free, 1), (boxed, 1)]),
                    fixture::between(1, 3),
                )
                .unwrap();
            let (built, _) = built
                .objective(fixture::terms([(free, 1), (boxed, 2)]))
                .unwrap();
            let mut boxes = index::Vec::new();
            for (lower, upper) in [(0, 100), (0, 5), (1, 3)] {
                boxes.push(column::Bounds::new(lower, upper).unwrap());
            }
            (built.build(), boxes)
        }

        fn engine() -> session::Session {
            let (model, _) = model();
            session::Session::new(Arc::new(model), policy::SimplexPolicy::default())
        }

        fn verified(
            engine: &session::Session,
            dual: f64,
            open: bool,
        ) -> Result<shift::Interior, shift::Declined> {
            let model = engine.model();
            let objective = model
                .objective(engine.state().costs().objective())
                .unwrap_or_default();
            shift::Interior::verify(
                (model, engine.scaling(), engine.state()),
                (&[dual], open),
                objective,
                (
                    &mut effort::Effort::default(),
                    &mut effort::Effort::default(),
                ),
            )
            .unwrap()
        }

        // Y then R₀ and R₁, over the denominator.
        fn point(denominator: i128, values: &[i128]) -> correction::Corrected<vast::Vast> {
            let values: Vec<vast::Vast> = values
                .iter()
                .map(|&value| vast::Vast::from_i128(value))
                .collect();
            let (multipliers, reduced) = values.split_at(1);
            correction::Corrected::whole(
                vast::Vast::from_i128(denominator),
                multipliers.to_vec(),
                reduced.to_vec(),
            )
        }

        fn vast_from_limbs(limbs: [u64; 6]) -> vast::Vast {
            let mut acc = vast::Vast::ZERO;
            for &limb in limbs.iter().rev() {
                acc = acc
                    .checked_shl(64)
                    .unwrap()
                    .checked_add(&vast::Vast::from_i128(i128::from(limb)))
                    .unwrap();
            }
            acc
        }

        fn rational(value: &value::Value) -> Fraction {
            let num = vast_from_limbs(value.magnitude());
            let num = match value.sign() {
                Ordering::Less => num.checked_neg().unwrap(),
                Ordering::Equal | Ordering::Greater => num,
            };
            let den = vast_from_limbs(value.denominator())
                .checked_shl(u32::from(value.exponent()))
                .unwrap();
            Fraction::new(num, den).unwrap()
        }

        fn frac(numerator: i128, denominator: i128) -> Fraction {
            Fraction::new(
                vast::Vast::from_i128(numerator),
                vast::Vast::from_i128(denominator),
            )
            .unwrap()
        }

        fn mul_frac(a: Fraction, b: Fraction) -> Fraction {
            Fraction::new(
                a.numerator().checked_mul(&b.numerator()).unwrap(),
                a.denominator().checked_mul(&b.denominator()).unwrap(),
            )
            .unwrap()
        }

        fn div_frac(a: Fraction, b: Fraction) -> Fraction {
            Fraction::new(
                a.numerator().checked_mul(&b.denominator()).unwrap(),
                a.denominator().checked_mul(&b.numerator()).unwrap(),
            )
            .unwrap()
        }

        // The bound of (1 − λ) y′ + λ y* with the least λ in [0, 1] keeping R₀ ≥ 0, evaluated in exact
        // fractions over the same boxes.
        fn evaluated(y: Fraction, star: Fraction) -> Fraction {
            let one = frac(1, 1);
            let reduced = |v: Fraction| one.checked_sub(v).unwrap();
            let (a, b) = (reduced(y), reduced(star));
            let lambda = if a.numerator().signum() == Ordering::Less {
                let neg_a = Fraction::ZERO.checked_sub(a).unwrap();
                div_frac(neg_a, b.checked_sub(a).unwrap())
            } else {
                Fraction::ZERO
            };
            let shifted = mul_frac(one.checked_sub(lambda).unwrap(), y)
                .checked_add(mul_frac(lambda, star))
                .unwrap();
            let row = if shifted.numerator().signum() == Ordering::Greater {
                shifted
            } else {
                shifted.scaled(3).unwrap()
            };
            let column = |r: Fraction, upper: i64| {
                if r.numerator().signum() == Ordering::Less {
                    r.scaled(upper).unwrap()
                } else {
                    Fraction::ZERO
                }
            };
            let first = reduced(shifted);
            let second = frac(2, 1).checked_sub(shifted).unwrap();
            row.checked_add(column(first, 100))
                .unwrap()
                .checked_add(column(second, 5))
                .unwrap()
        }

        // y* = 1/2 keeps R₀* = 1/2 strictly positive: verified, exactly the rounded dual.
        #[test]
        fn a_point_strictly_inside_every_sign_is_verified() {
            let engine = engine();
            let point = verified(&engine, 0.5, true).unwrap();
            let (point, _) = point.point();
            assert!(point.reduced().first().unwrap().signum() == std::cmp::Ordering::Greater);
        }

        // y* = 3/2, as a floating-point answer a hair off might give it, leaves R₀* negative: the exact
        // check refuses it, and so it does y* = 1, whose R₀* is no more than zero. Where the auxiliary
        // LP itself left a margin at zero, the same refusal reads as implied equalities.
        #[test]
        fn a_point_the_exact_check_refuses_is_not_verified() {
            let engine = engine();
            assert_eq!(
                verified(&engine, 1.5, true).unwrap_err(),
                shift::Declined::Unverified
            );
            assert_eq!(
                verified(&engine, 1.0, true).unwrap_err(),
                shift::Declined::Unverified
            );
            assert_eq!(
                verified(&engine, 1.0, false).unwrap_err(),
                shift::Declined::Implied
            );
        }

        // y′ = 5/2 over 2¹ leaves R₀ = −3/2, and y* = 1/3 over 3 keeps R₀* = 2/3: λ = 9/13 brings R₀ to
        // zero, and the bound is the big-rational one exactly.
        #[test]
        fn the_shift_s_bound_is_the_exact_bound_of_its_combination() {
            let (model, boxes) = model();
            let rows = state::domain::Rows::new(2, 1);
            let steering = model.column_steering_in_force(&boxes);
            let reading = point(1, &[5, 2 - 5, 4 - 5]);
            let star = shift::Interior::of(point(3, &[1, 3 - 1, 6 - 1]), 0);
            let mut effort = effort::Effort::default();
            let value = shift::Shift::bound(
                &model,
                (&boxes, &rows),
                &steering,
                (&reading, 1),
                &star,
                &mut effort,
            )
            .unwrap()
            .0;
            let expected = evaluated(frac(5, 2), frac(1, 3));
            assert_eq!(rational(&value), expected);
            assert!(effort.operations() > 0);
        }

        // y′ = 1/2 already keeps every sign: λ is zero and the bound is y′'s own.
        #[test]
        fn a_reading_that_keeps_every_sign_is_not_moved() {
            let (model, boxes) = model();
            let rows = state::domain::Rows::new(2, 1);
            let steering = model.column_steering_in_force(&boxes);
            let reading = point(1, &[1, 2 - 1, 4 - 1]);
            let star = shift::Interior::of(point(1, &[0, 1, 2]), 0);
            let value = shift::Shift::bound(
                &model,
                (&boxes, &rows),
                &steering,
                (&reading, 1),
                &star,
                &mut effort::Effort::default(),
            )
            .unwrap()
            .0;
            let expected = evaluated(frac(1, 2), Fraction::ZERO);
            assert_eq!(rational(&value), expected);
        }

        // A point whose own R₀* is negative cannot repair R₀: no bound.
        #[test]
        fn a_point_on_the_wrong_side_gives_no_bound() {
            let (model, boxes) = model();
            let rows = state::domain::Rows::new(2, 1);
            let steering = model.column_steering_in_force(&boxes);
            let reading = point(1, &[5, 2 - 5, 4 - 5]);
            let star = shift::Interior::of(point(1, &[2, -1, 0]), 0);
            let value = shift::Shift::bound(
                &model,
                (&boxes, &rows),
                &steering,
                (&reading, 1),
                &star,
                &mut effort::Effort::default(),
            );
            assert!(value.is_none());
        }

        // The combination handed back beside the value is the one it was read from: its multiplier, as
        // an exact value, is (1 − λ) y′ + λ y* = 1 at λ = 9/13, the only row the shift moved, and its
        // bound over the boxes is the value.
        #[test]
        fn the_shift_hands_back_the_combination_behind_its_bound() {
            let (model, boxes) = model();
            let rows = state::domain::Rows::new(2, 1);
            let steering = model.column_steering_in_force(&boxes);
            let reading = point(1, &[5, 2 - 5, 4 - 5]);
            let star = shift::Interior::of(point(3, &[1, 3 - 1, 6 - 1]), 0);
            let (value, kept) = shift::Shift::bound(
                &model,
                (&boxes, &rows),
                &steering,
                (&reading, 1),
                &star,
                &mut effort::Effort::default(),
            )
            .unwrap();
            let correction = kept.correction().unwrap();
            let listed: Vec<Fraction> = correction
                .multipliers()
                .iter()
                .map(|(_, multiplier)| rational(multiplier))
                .collect();
            assert_eq!(listed, vec![frac(1, 1)]);
            assert_eq!(correction.moved(), 1);
            let total = kept
                .combination()
                .total(&model, &boxes, &mut effort::Effort::default())
                .unwrap();
            let again =
                value::Value::lowest(total, kept.exponent(), kept.combination().denominator())
                    .unwrap();
            assert_eq!(rational(&again), rational(&value));
        }

        #[test]
        fn verify_with_budget_reports_budget_exhausted_for_open_and_closed_margins() {
            let engine = engine();
            let model = engine.model();
            let objective = model
                .objective(engine.state().costs().objective())
                .unwrap_or_default();
            for cap_wu in [0_u64, 1] {
                for strict in [true, false] {
                    let mut clk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    let mut frame =
                        clk.push_frame_sub_ticks(clock::DetClock::work_units_to_sub_ticks(cap_wu));
                    let budget = effort::Budget::from_clock(frame.clock_mut());
                    let outcome = shift::Interior::verify_with_budget(
                        (model, engine.scaling(), engine.state()),
                        (&[1.0], strict),
                        objective,
                        (
                            &mut effort::Effort::default(),
                            &mut effort::Effort::default(),
                        ),
                        budget,
                    )
                    .unwrap();
                    let _ = frame.finish();
                    assert!(
                        matches!(outcome, shift::VerifyOutcome::BudgetExhausted),
                        "cap_wu={cap_wu}, strict={strict}: expected BudgetExhausted"
                    );
                }
            }
        }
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
