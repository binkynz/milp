//! Evaluate exact proofs lazily and bind each to a trail mark and row version, so a proof is never read for boxes it does not hold for.
//!
//! Defer exact optimum-bound evaluation until a view asks for it, reusing scratch buffers across evaluations so unrequested optima pay nothing.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock, PoisonError};

use milp_core::clock;
use milp_core::index;
use milp_exact::value;

mod evaluated;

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

    // Re-verifies exact weak duality from `cert`'s dyadic row multipliers against `model`,
    // `state`'s active boxes, and the active objective, checks that every column's exact reduced
    // cost matches `cert.reduced_costs()`, and checks that `cert.primal_values()` matches the
    // verified active iterate in ascending column order. Rejects deactivated, out-of-range,
    // duplicate, or out-of-order rows, or multipliers/reduced costs leaning on steering sides.
    pub(crate) fn primal_dual(
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        cert: &certificate::PrimalDual,
    ) -> Result<bool, session::InvariantError> {
        let Some(safe_bound) = cert.safe_bound() else {
            return Ok(false);
        };
        let multipliers = cert.multipliers();
        let mut prev_row: Option<row::Id> = None;
        for &(row, _) in multipliers {
            if prev_row.is_some_and(|prev| row <= prev)
                || row.get() >= model.rows()
                || state.rows().deactivated(slot::Row::from(row))
            {
                return Ok(false);
            }
            prev_row = Some(row);
        }
        let objective = crate::bound::active_objective(model, state)?;
        let listed = multiplier::Multipliers::from_listed(model.rows(), multipliers)?;
        if model.steered() && listed.lean_on_steering(model) {
            return Ok(false);
        }
        let mut eval = evaluation::Evaluation::new(model.rows(), model.columns());
        let reading = eval.evaluate(&listed, model, state.domain().boxes(), objective);
        let Some(recomputed) = reading.value() else {
            return Ok(false);
        };
        if !same_exact_value(recomputed, safe_bound.value()) {
            return Ok(false);
        }
        let reduced = cert.reduced_costs();
        let expected_cols =
            usize::try_from(model.columns()).map_err(|_| session::InvariantError {
                at: "verification::primal_dual",
            })?;
        if reduced.len() != expected_cols {
            return Ok(false);
        }
        for (idx, &(col, rc)) in reduced.iter().enumerate() {
            if usize::try_from(col.get()).ok() != Some(idx) {
                return Ok(false);
            }
            let Some(expected_rc) = eval.reduced(slot::Var::from(col)) else {
                return Ok(false);
            };
            if !same_exact_value(expected_rc, rc.value()) {
                return Ok(false);
            }
        }
        let primal = cert.primal_values();
        if primal.len() != expected_cols {
            return Ok(false);
        }
        for (idx, &(col, val)) in primal.iter().enumerate() {
            if usize::try_from(col.get()).ok() != Some(idx) || !val.is_finite() {
                return Ok(false);
            }
            let var = slot::Var::from(col);
            let expected = state.primal().value(var)? * scaling.column_factor(var);
            if !expected.is_finite() || val.to_bits() != expected.to_bits() {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

// Compares two reduced `value::Value`s mathematically by stripping redundant binary factors from
// dyadic or reduced rational numerators up to `exponent`, so `Evaluation` outputs with different
// common binary shifts (e.g. from zero-multiplier rows) still compare equal.
fn same_exact_value(lhs: value::Value, rhs: value::Value) -> bool {
    canonical_value(lhs) == canonical_value(rhs)
}

fn canonical_value(val: value::Value) -> (Ordering, [u64; 6], u16, [u64; 6]) {
    let sign = val.sign();
    if sign == Ordering::Equal {
        return (Ordering::Equal, [0; 6], 0, [1, 0, 0, 0, 0, 0]);
    }
    let mut mag = val.magnitude();
    let exp = val.exponent();
    let den = val.denominator();
    let mut tz = 0_u16;
    for &limb in &mag {
        if limb == 0 {
            tz = tz.saturating_add(64);
        } else {
            tz = tz.saturating_add(u16::try_from(limb.trailing_zeros()).unwrap_or(64));
            break;
        }
    }
    let strip = tz.min(exp);
    let reduced_exp = exp.saturating_sub(strip);
    if strip > 0 {
        let word_shift = usize::from(strip / 64);
        let bit_shift = u32::from(strip % 64);
        let mut next = [0_u64; 6];
        for (i, dst) in next.iter_mut().enumerate() {
            let src = i.saturating_add(word_shift);
            if let Some(&lo) = mag.get(src) {
                let mut v = lo >> bit_shift;
                if bit_shift > 0
                    && let Some(&hi) = mag.get(src.saturating_add(1))
                {
                    v |= hi << (64 - bit_shift);
                }
                *dst = v;
            }
        }
        mag = next;
    }
    (sign, mag, reduced_exp, den)
}

#[cfg(test)]
mod tests {
    use milp_exact::{value, wide};

    use crate::bound::proof;

    #[test]
    fn same_exact_value_normalizes_dyadic_exponents_and_distinguishes_values() {
        let one_a = value::Value::new(wide::Wide::from_i128(1), 0);
        let one_b = value::Value::new(wide::Wide::from_i128(1 << 5), 5);
        assert!(proof::same_exact_value(one_a, one_b));

        let zero_a = value::Value::new(wide::Wide::ZERO, 0);
        let zero_b = value::Value::new(wide::Wide::ZERO, 55);
        assert!(proof::same_exact_value(zero_a, zero_b));

        let neg_shifted = value::Value::new(wide::Wide::from_i128(-3 << 65), 67);
        let neg_base = value::Value::new(wide::Wide::from_i128(-3), 2);
        assert!(proof::same_exact_value(neg_shifted, neg_base));

        let other = value::Value::new(wide::Wide::from_i128(5), 2);
        assert!(!proof::same_exact_value(one_a, other));
        assert!(!proof::same_exact_value(neg_base, other));
    }
}
