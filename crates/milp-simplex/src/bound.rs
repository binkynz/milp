//! Bound-mutation vocabulary, exact safe dual bounds, reduced costs, and deferred bounds.
//!
//! Exact, and bound to trail mark and row version.
//!
//! # References
//!
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization. Wiley, New York.

pub mod correction;
pub(crate) mod kernel;
pub(crate) mod proof;

use std::fmt;

use milp_core::domain;
use milp_exact::value;

use crate::model::{self, column, row};
use crate::{cert as certificate, scale, session, slot};

/// Errors returned when tightening, restricting, or relaxing bounds on an engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The specified structural column does not exist in the model.
    #[error("{0} is not in the model")]
    UnknownColumn(column::Id),
    /// The specified constraint row does not exist in the model.
    #[error("{0} is not in the model")]
    UnknownRow(row::Id),
    /// A tightening or restriction request would widen the current bound instead of narrowing it.
    #[error("{side:?} bound {requested} would widen the current {current}")]
    Widens {
        /// Which side of the box was targeted.
        side: Side,
        /// The active bound on that side.
        current: i64,
        /// The wider bound that was requested.
        requested: i64,
    },
    /// A relaxation request would narrow the current bound instead of widening it.
    #[error("{side:?} bound {requested} would narrow the current {current}")]
    Narrows {
        /// Which side of the box was targeted.
        side: Side,
        /// The active bound on that side.
        current: i64,
        /// The narrower bound that was requested.
        requested: i64,
    },
    /// A relaxation request went past the model's built bound on that side.
    #[error("{side:?} bound {requested} is beyond the model's {model}")]
    BeyondModel {
        /// Which side of the box was targeted.
        side: Side,
        /// The model's built bound on that side.
        model: i64,
        /// The out-of-model bound that was requested.
        requested: i64,
    },
    /// The targeted row is currently deactivated; reactivate it before changing its range.
    #[error("{0} is deactivated; reactivate it before changing its range")]
    Deactivated(row::Id),
    /// An internal engine invariant failed while updating bounds.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

/// An exact lower bound on the active minimization LP, verified by weak duality against the
/// boxes and row set named by [`Safe::binding`].
///
/// Has no public constructor; exists only after exact arithmetic verification. Equality and
/// `Debug` formatting compare and print only [`Safe::value`].
#[must_use]
#[derive(Clone, Copy)]
pub struct Safe {
    value: value::Value,
    binding: certificate::Binding,
}

/// A dyadic row multiplier `numerator * 2^-exponent` in model units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    numerator: i64,
    exponent: i16,
}

impl Safe {
    pub(crate) fn new(value: value::Value, binding: certificate::Binding) -> Safe {
        Safe { value, binding }
    }

    /// Returns the exact rational lower bound value.
    pub fn value(&self) -> value::Value {
        self.value
    }

    /// Returns `true` if this exact bound is strictly greater than `cutoff`.
    pub fn exceeds(&self, cutoff: i64) -> bool {
        self.value.exceeds(cutoff)
    }

    /// Returns the state [`certificate::Binding`] against which this bound was proved.
    pub fn binding(&self) -> certificate::Binding {
        self.binding
    }
}

// The binding holds an engine's identity, drawn from a process-wide counter, so printing it
// would make every printed outcome depend on how many engines came before.
impl fmt::Debug for Safe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Safe")
            .field("value", &self.value)
            .finish()
    }
}

impl PartialEq for Safe {
    fn eq(&self, other: &Safe) -> bool {
        self.value == other.value
    }
}

impl Eq for Safe {}

impl Multiplier {
    pub(crate) fn new(numerator: i64, exponent: i16) -> Multiplier {
        Multiplier {
            numerator,
            exponent,
        }
    }

    /// Returns the signed integer numerator `n` of `n * 2^-exponent`.
    pub fn numerator(&self) -> i64 {
        self.numerator
    }

    /// Returns the binary exponent `e` of `numerator * 2^-e`.
    pub fn exponent(&self) -> i16 {
        self.exponent
    }
}

/// Names either a structural column's box or a constraint row's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// A structural column's box.
    Column(column::Id),
    /// A constraint row's range (its logical variable's box).
    Row(row::Id),
}

impl Target {
    pub(crate) fn var(
        self,
        model: &model::Model,
        scaling: &scale::Scaling,
    ) -> Result<slot::Var, Error> {
        match self {
            Target::Column(column) if column.get() < model.columns() => Ok(slot::Var::from(column)),
            Target::Column(column) => Err(Error::UnknownColumn(column)),
            Target::Row(row) => scaling
                .logical_of(slot::Row::from(row))
                .filter(|_| row.get() < model.rows())
                .ok_or(Error::UnknownRow(row)),
        }
    }
}

/// Identifies the lower or upper side of a column box or row range.
pub type Side = domain::Side;

/// Result of [`crate::session::Session::tighten`] or [`crate::session::Session::restrict`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tightened {
    /// The bound narrowed and was recorded on the undo trail.
    Applied,
    /// The requested value matched the current bound; nothing changed and no trail entry was
    /// pushed.
    Unchanged,
    /// The requested value crossed the opposite bound, making the box empty; the infeasible
    /// bound was not applied and no trail entry was pushed.
    Empty,
}

/// Result of [`crate::session::Session::relax`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relaxed {
    /// The bound widened toward the model's built box and was recorded on the undo trail.
    Applied,
    /// The requested value matched the current bound; nothing changed and no trail entry was
    /// pushed.
    Unchanged,
}

// What a requested tightening does to a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tightening {
    Narrowed(column::Bounds),
    Unchanged,
    Empty,
}

/// Deferred exact dual bound tokens for lazy evaluation after unwinding to an anchor mark.
///
/// Keep an iterate's multipliers and the boxes it was solved in, to evaluate its exact bound after the engine was brought back to an earlier mark, because a caller that probes many children reads the bounds of few.
pub mod deferred {
    use std::fmt;

    use milp_exact::value;

    use crate::bound::{effort, evaluation, proof};
    use crate::cert as certificate;
    use crate::model::{self, column, objective, row};
    use crate::session::{self, trail};
    use crate::{index, scale, slot, state};

    /// Captures the inputs of an exact safe dual bound without running the exact pass immediately.
    ///
    /// Created by [`crate::solve::solution::View::defer`] or [`crate::session::Session::defer_bound`] relative
    /// to an ancestor anchor mark, and later evaluated via [`crate::session::Session::evaluate_deferred`]
    /// once the engine stands at that anchor mark again with the same row set and active objective.
    /// Evaluation reproduces eager exact bound evaluation bit for bit without reading basis or factor
    /// state.
    #[must_use]
    #[derive(Clone, PartialEq)]
    pub struct Deferred {
        scope: Scope,
        duals: Vec<f64>,
        boxes: Vec<CapturedBox>,
        held: Option<value::Value>,
        // What the eager evaluation gave at capture, which the deferred one must give again.
        #[cfg(debug_assertions)]
        eager: evaluation::Reading,
    }

    impl Deferred {
        pub(crate) fn capture(
            (model, scaling): (&model::Model, &scale::Scaling),
            state: &state::State,
            trail: &trail::Trail,
            anchor: trail::Mark,
            (binding, held): (certificate::Binding, Option<value::Value>),
        ) -> Result<Deferred, session::InvariantError> {
            let stale = || session::InvariantError {
                at: "deferred::capture",
            };
            let boxes = trail
                .since(anchor)
                .map_err(|_| stale())?
                .filter_map(|entry| match entry {
                    trail::Entry::Box { var, .. } => Some(var),
                    trail::Entry::Objective { .. } => None,
                })
                .map(|var| {
                    Ok(CapturedBox {
                        var,
                        bounds: state.domain().bounds(var)?,
                    })
                })
                .collect::<Result<Vec<_>, session::InvariantError>>()?;
            #[cfg(debug_assertions)]
            let eager = proof::Evaluated::new(model.rows(), model.columns())
                .evaluate(model, scaling, state)?;
            #[cfg(not(debug_assertions))]
            let _ = scaling;

            Ok(Deferred {
                scope: Scope {
                    objective: state.costs().objective(),
                    exponent: state.costs().exponent(),
                    rows: model.rows(),
                    anchor,
                    binding,
                },
                duals: state
                    .rows()
                    .zeroed(state.price().y().values().iter().copied())
                    .collect(),
                boxes,
                held,
                #[cfg(debug_assertions)]
                eager,
            })
        }

        /// Returns the state [`certificate::Binding`] (boxes and row set at capture) that the bound
        /// will be proved against when evaluated.
        pub fn binding(&self) -> certificate::Binding {
            self.scope.binding
        }

        // The held bound of a retry's rejected optimum, which the engine sets beside the evaluated
        // one; the evaluation itself reads only y.
        pub(crate) fn held(&self) -> Option<value::Value> {
            self.held
        }

        // The bound over the anchor's boxes with the captured ones laid over them, with what its
        // correction did. A capture read against other rows, another objective or boxes not the
        // anchor's is refused, never evaluated.
        pub(crate) fn evaluate(
            &self,
            (model, scaling): (&model::Model, &scale::Scaling),
            state: &state::State,
            trail: &trail::Trail,
            version: row::Version,
        ) -> Result<(evaluation::Reading, effort::Effort), session::InvariantError> {
            let stale = session::InvariantError {
                at: "deferred::evaluate stale",
            };
            if !trail.owns(self.scope.anchor)
                || !trail.at(self.scope.anchor)
                || version != self.scope.binding.version()
                || model.rows() != self.scope.rows
                || state.costs().objective() != self.scope.objective
                || state.costs().exponent() != self.scope.exponent
            {
                return Err(stale);
            }

            let mut boxes: index::Vec<slot::Var, column::Bounds> = state.domain().boxes().clone();
            for &captured in &self.boxes {
                *boxes.get_mut(captured.var).ok_or(stale)? = captured.bounds;
            }
            let objective = model.objective(self.scope.objective).unwrap_or_default();
            let mut evaluated = proof::Evaluated::new(model.rows(), model.columns());
            let bound = evaluated.evaluate_at(
                model,
                scaling,
                (self.scope.exponent, self.duals.iter().copied()),
                (&boxes, state.rows()),
                objective,
            )?;

            #[cfg(debug_assertions)]
            if bound != self.eager {
                return Err(session::InvariantError {
                    at: "deferred::evaluate differs from the eager bound",
                });
            }
            Ok((bound, evaluated.effort()))
        }
    }

    // The binding names an engine's identity, drawn from a process-wide counter, so printing it
    // would make every printed outcome depend on how many engines came before.
    impl fmt::Debug for Deferred {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter
                .debug_struct("Deferred")
                .field("objective", &self.scope.objective)
                .field("rows", &self.scope.rows)
                .field("boxes", &self.boxes.len())
                .finish_non_exhaustive()
        }
    }

    // Engine state metadata captured with a deferred bound and verified upon evaluation.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Scope {
        objective: objective::Id,
        exponent: i32,
        rows: u32,
        anchor: trail::Mark,
        binding: certificate::Binding,
    }

    // One variable's finite bounds recorded at capture relative to the anchor mark.
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct CapturedBox {
        var: slot::Var,
        bounds: column::Bounds,
    }
}

/// Count what a bound's correction did by kind of operation and by width alongside its last refusal cause, because a refused correction does as much work as one that holds, its operations differ by orders of magnitude, and a caller's shift runs only for specific refusal causes.
pub(crate) mod effort {
    use milp_core::clock;
    use milp_exact::integer;

    use crate::counter;

    pub(crate) const C384_INT_WEIGHT: u64 = 3;
    pub(crate) const C384_KERNEL_WEIGHT: u64 = 12;
    pub(crate) const C384_FRAC_WEIGHT: u64 = 84;
    pub(crate) const CWIDE_INT_WEIGHT: u64 = 14;
    pub(crate) const CWIDE_KERNEL_WEIGHT: u64 = 38;
    pub(crate) const CWIDE_FRAC_WEIGHT: u64 = 58;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Budget {
        max_sub_ticks: u64,
        weights: clock::FamilyWeights,
    }

    impl Budget {
        pub(crate) fn from_clock(clock: &clock::DetClock) -> Option<Budget> {
            clock
                .frame_budget_remaining_sub_ticks()
                .map(|max_sub_ticks| Budget {
                    max_sub_ticks,
                    weights: clock.weights(),
                })
        }

        pub(crate) fn weights(self) -> clock::FamilyWeights {
            self.weights
        }

        pub(crate) fn consume(self, sub_ticks: u64) -> Budget {
            Budget {
                max_sub_ticks: self.max_sub_ticks.saturating_sub(sub_ticks),
                weights: self.weights,
            }
        }

        pub(crate) fn remaining_sub_ticks(self, model_pass: counter::Pass, effort: &Effort) -> u64 {
            let spent = effort.sub_ticks(model_pass, self.weights);
            self.max_sub_ticks.saturating_sub(spent)
        }

        pub(crate) fn exceeded(self, model_pass: counter::Pass, effort: &Effort) -> bool {
            self.remaining_sub_ticks(model_pass, effort) == 0
        }

        pub(crate) fn kernel_allowance<I: integer::Integer>(
            self,
            model_pass: counter::Pass,
            effort: &Effort,
        ) -> u64 {
            let rem = self.remaining_sub_ticks(model_pass, effort);
            let (family, weight) = if I::CORRECTION_ONLY {
                (clock::CounterFamily::CorrectionWide, CWIDE_KERNEL_WEIGHT)
            } else {
                (clock::CounterFamily::Correction384, C384_KERNEL_WEIGHT)
            };
            let per_op = weight.saturating_mul(u64::from(self.weights.rate(family)).max(1));
            rem / per_op.max(1)
        }
    }

    // The correction's work in one evaluation. Width-free: the plain passes over the columns and
    // their nonzeros that recompute the reduced costs, priced as the bound's own pass, and the entries
    // its bookkeeping scanned (lists, signs, positions, terms copied, residues stepped modulo a
    // machine prime). In each width (the 384-bit integer, its coarser-grid retries included, and the
    // correction-only wide one): the kernels' elimination steps, each an entry updated by two
    // products, a difference and an exact division; the fraction operations, each brought to lowest
    // terms or divided exactly; and the plain integer operations on entries, each a product, a sum or
    // a copy. Every count saturates. Beside the counts, the exit that last refused a step, which
    // a refused reading keeps as its cause.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct ScanCounts {
        passed: u64,
        scanned: u64,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct WidthOps {
        pub(crate) kernel: u64,
        pub(crate) fraction: u64,
        pub(crate) integer: u64,
    }

    impl WidthOps {
        fn total(self) -> u64 {
            self.kernel
                .saturating_add(self.fraction)
                .saturating_add(self.integer)
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Effort {
        scans: ScanCounts,
        narrow: WidthOps,
        wide: WidthOps,
        refusal: Option<Refusal>,
    }

    // The exit that refused a correction: a kernel past the size cap or past the work its rounds
    // still allow, one whose Hadamard bound leaves the wide integer's range, equations that
    // contradict each other (a row left with nothing but a nonzero right-hand side, or the
    // residues' check), an exact step that left the integer's range, the rounds' cap, or a steering
    // side picked again after every torn solve stayed in range.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Refusal {
        Size,
        Allowance,
        Hadamard,
        Contradiction,
        Width,
        Rounds,
        Steering,
    }

    impl Effort {
        // The passes that recompute reduced costs, as the bound's pass is counted.
        pub(crate) fn pass(&self) -> counter::Pass {
            counter::Pass::over(self.scans.passed)
        }

        // The bookkeeping's entries, as from-scratch passes are counted.
        pub(crate) fn scan(&self) -> counter::Pass {
            counter::Pass::over(self.scans.scanned)
        }

        // The kernel, fraction and integer counts in the 384-bit integer.
        pub(crate) fn narrow(&self) -> WidthOps {
            self.narrow
        }

        // The same counts in the correction-only wide integer.
        pub(crate) fn wide(&self) -> WidthOps {
            self.wide
        }

        // Every kernel, fraction and integer operation at either width, for a stage counted as one.
        pub(crate) fn operations(&self) -> u64 {
            self.narrow.total().saturating_add(self.wide.total())
        }

        // The exit that last refused a step, if any did.
        pub(crate) fn refusal(&self) -> Option<Refusal> {
            self.refusal
        }

        // A step refused, the latest exit replacing any earlier one.
        pub(crate) fn refuse(&mut self, refusal: Refusal) {
            self.refusal = Some(refusal);
        }

        // No exit read yet, for a pass whose own refusal must not inherit an earlier pass's.
        pub(crate) fn unrefused(&mut self) {
            self.refusal = None;
        }

        pub(crate) fn passed(&mut self, count: u64) {
            self.scans.passed = self.scans.passed.saturating_add(count);
        }

        pub(crate) fn scanned(&mut self, count: u64) {
            self.scans.scanned = self.scans.scanned.saturating_add(count);
        }

        pub(crate) fn kernel<I: integer::Integer>(&mut self, count: u64) {
            let counter = if I::CORRECTION_ONLY {
                &mut self.wide.kernel
            } else {
                &mut self.narrow.kernel
            };
            *counter = counter.saturating_add(count);
        }

        pub(crate) fn fraction<I: integer::Integer>(&mut self, count: u64) {
            let counter = if I::CORRECTION_ONLY {
                &mut self.wide.fraction
            } else {
                &mut self.narrow.fraction
            };
            *counter = counter.saturating_add(count);
        }

        pub(crate) fn integer<I: integer::Integer>(&mut self, count: u64) {
            let counter = if I::CORRECTION_ONLY {
                &mut self.wide.integer
            } else {
                &mut self.narrow.integer
            };
            *counter = counter.saturating_add(count);
        }

        // A length as a count.
        pub(crate) fn count(length: usize) -> u64 {
            u64::try_from(length).unwrap_or(u64::MAX)
        }

        // Unweighted `Engine`, `Correction384`, and `CorrectionWide` operation counts for this
        // evaluation's pass and correction effort.
        pub(crate) fn clock_ops(&self, model_pass: counter::Pass) -> (u64, u64, u64) {
            let engine_ops = model_pass
                .count()
                .saturating_add(self.pass().count())
                .saturating_mul(2)
                .saturating_add(self.scan().count());
            let (ops_384, ops_wide) = self.correction_ops();
            (engine_ops, ops_384, ops_wide)
        }

        pub(crate) fn sub_ticks(
            &self,
            model_pass: counter::Pass,
            weights: clock::FamilyWeights,
        ) -> u64 {
            let (engine_ops, ops_384, ops_wide) = self.clock_ops(model_pass);
            weights
                .charge_for(clock::CounterFamily::Engine, engine_ops)
                .saturating_add(weights.charge_for(clock::CounterFamily::Correction384, ops_384))
                .saturating_add(weights.charge_for(clock::CounterFamily::CorrectionWide, ops_wide))
        }

        pub(crate) fn correction_ops(&self) -> (u64, u64) {
            let ops_384 = self
                .narrow
                .integer
                .saturating_mul(C384_INT_WEIGHT)
                .saturating_add(self.narrow.kernel.saturating_mul(C384_KERNEL_WEIGHT))
                .saturating_add(self.narrow.fraction.saturating_mul(C384_FRAC_WEIGHT));
            let ops_wide = self
                .wide
                .integer
                .saturating_mul(CWIDE_INT_WEIGHT)
                .saturating_add(self.wide.kernel.saturating_mul(CWIDE_KERNEL_WEIGHT))
                .saturating_add(self.wide.fraction.saturating_mul(CWIDE_FRAC_WEIGHT));
            (ops_384, ops_wide)
        }
    }

    impl Refusal {
        // Whether a caller's request may shift the reading instead: the correction asked for
        // equalities a sign-feasible dual point need not meet, or its kernel alone was out of reach,
        // by its size or by the work its rounds still allowed. The shift reads the reading's own
        // multipliers, so a correction given up for its cost loses no bound the shift gives.
        pub(crate) fn shifts(self) -> bool {
            matches!(
                self,
                Refusal::Size | Refusal::Allowance | Refusal::Hadamard | Refusal::Contradiction
            )
        }
    }
}

/// Safe dual bound from any multipliers.
///
/// Evaluated exactly in integers over a power-of-two denominator (i128 with a 384-bit fallback) instead of directed rounding; overflow gives no bound, never a wrong one.
///
/// # References
///
/// - Arnold Neumaier, Oleg Shcherbina (2004). Safe bounds in linear and mixed-integer linear programming. Mathematical Programming 99(2):283-296.
/// - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.
pub(crate) mod evaluation {
    use milp_exact::{value, wide};

    use crate::bound::correction::{self, listing};
    use crate::bound::{effort, multiplier};
    use crate::index::{self, Key as _};
    use crate::model::{self, column};
    use crate::{counter, slot, state};

    pub(crate) struct CoarserGrid {
        pub(crate) scaled: index::Vec<slot::Row, i128>,
        pub(crate) reduced: index::Vec<slot::Var, wide::Wide>,
        pub(crate) exponent: u16,
    }

    // The exact value of Σ_i min(Y_i L_i, Y_i U_i) + Σ_j min(R_j l_j, R_j u_j) with R = 2^E c − Aᵀ Y,
    // for multipliers brought to the common denominator 2^E. Weak duality makes it a lower bound
    // on cᵀx for any multipliers, so only its arithmetic has to be exact. Each column's sum runs in
    // i128 while it fits and in 384 bits after, so 0/1 columns stay on the fast path, and so does
    // each term of the total (`wide::Total`); the result, or the overflow, is the same either way.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Evaluation {
        scaled: index::Vec<slot::Row, i128>,
        costs: index::Vec<slot::Var, i64>,
        reduced: index::Vec<slot::Var, wide::Wide>,
        common: u16,
        // The multipliers behind the last bound, when it was corrected.
        correction: Option<correction::Correction>,
        // The wide pass's multipliers behind the last bound, when it was corrected there and its
        // multipliers leave 384 bits or its value was floored; kept as built without the reduced
        // costs, dropped at the next evaluation.
        widened: Option<listing::Widened>,
        // What the last bound's correction did, whether it held or not; nothing when it ran none.
        effort: effort::Effort,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum CorrectionPolicy {
        Allow,
        Skip,
    }

    // What an exact evaluation gave: the value of the rounded multipliers, the value after the
    // correction that keeps every reduced cost off a steering side, an overflow of the 384-bit sum,
    // no bound at all because a reduced cost picked a steering side, where the side's true value is
    // −∞, or that same −∞ after the correction was tried and could not be made.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Reading {
        Value(value::Value),
        Corrected(value::Value),
        Overflow,
        Unbounded,
        Refused,
    }

    impl Evaluation {
        // Within the magnitude limits the common exponent and per-row shift stay well below this bound;
        // anything larger is a broken scale, reported as an overflow.
        const LARGEST_SHIFT: u32 = 126;

        pub(crate) fn new(rows: u32, columns: u32) -> Evaluation {
            let mut scaled = index::Vec::new();
            scaled.fill(rows, 0);
            let mut costs = index::Vec::new();
            costs.fill(columns, 0);
            let mut reduced = index::Vec::new();
            reduced.fill(columns, wide::Wide::ZERO);

            Evaluation {
                scaled,
                costs,
                reduced,
                common: 0,
                correction: None,
                widened: None,
                effort: effort::Effort::default(),
            }
        }

        // R_j of the last evaluation, over the same denominator as its value.
        pub(crate) fn reduced(&self, var: slot::Var) -> Option<value::Value> {
            self.reduced
                .get(var)
                .map(|&reduced| value::Value::new(reduced, self.common))
        }

        // `boxes` holds every variable's box in model units, logicals after the structurals; an
        // overflow when the exact sum leaves the 384-bit range, and no bound when a nonzero R_j picks
        // a side of its column that steers in force, whose true side is −∞. A column side steers in
        // force only while `boxes` holds its built value: a side a caller moved is a side of this LP.
        // The multipliers never pick a steering side of a row once `Multipliers::clamp` zeroed those;
        // any that still did would give no bound either.
        pub(crate) fn evaluate(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            boxes: &index::Vec<slot::Var, column::Bounds>,
            objective: &[(slot::Var, i64)],
        ) -> Reading {
            self.effort = effort::Effort::default();
            self.widened = None;
            self.sum(multipliers, model, boxes, objective)
                .unwrap_or(Reading::Overflow)
        }

        // `evaluate` for a bound: where a reduced cost picks a steering side of its column, the
        // multipliers are corrected so that none does, and the corrected bound is read, or none
        // when no correction is found. A certificate's evaluation is never corrected: a Farkas ray
        // is proved or not as it was rounded. What the correction did, held or refused, is kept for
        // `effort`.
        pub(crate) fn evaluate_bound(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
            objective: &[(slot::Var, i64)],
        ) -> Reading {
            self.evaluate_bound_with(
                multipliers,
                model,
                (boxes, rows),
                objective,
                CorrectionPolicy::Allow,
            )
        }

        // `evaluate_bound` parameterized by whether free-column correction is permitted when a
        // reduced cost picks a steering side.
        pub(crate) fn evaluate_bound_with(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
            objective: &[(slot::Var, i64)],
            correction: CorrectionPolicy,
        ) -> Reading {
            self.evaluate_bound_with_budget(
                multipliers,
                model,
                (boxes, rows),
                objective,
                correction,
                None,
            )
        }

        // `evaluate_bound_with` bounded deterministically by an optional prefix-invariant planning
        // budget on correction work.
        pub(crate) fn evaluate_bound_with_budget(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
            objective: &[(slot::Var, i64)],
            correction: CorrectionPolicy,
            budget: Option<effort::Budget>,
        ) -> Reading {
            self.correction = None;
            let reading = self.evaluate(multipliers, model, boxes, objective);
            if reading != Reading::Unbounded
                || multipliers.lean_on_steering(model)
                || correction == CorrectionPolicy::Skip
            {
                return reading;
            }

            let mut effort = effort::Effort::default();
            let steering = model.column_steering_in_force(boxes);
            let reading =
                self.corrected_with_budget(model, (boxes, rows), &steering, &mut effort, budget);
            self.effort = effort;
            reading
        }

        // What the last bound's correction did; nothing for a bound that ran none. A refused bound's
        // cause is its refusal: a steering side picked again, the reduced costs leaving 384 bits, or
        // what the wide pass ended on.
        pub(crate) fn effort(&self) -> effort::Effort {
            self.effort
        }

        // Y and every R_j exactly over 2^E for multipliers no clamp leaves on a steering side of a
        // row, whatever sides the reduced costs pick: an interior dual point's check reads every one.
        // None where the sum leaves its range. `effort` gains the reduced costs' pass.
        pub(crate) fn exact_with_budget(
            &mut self,
            multipliers: &multiplier::Multipliers,
            (model, boxes): (&model::Model, &index::Vec<slot::Var, column::Bounds>),
            objective: &[(slot::Var, i64)],
            effort: &mut effort::Effort,
            budget: Option<effort::Budget>,
        ) -> Option<()> {
            if budget.is_some_and(|b| b.exceeded(counter::Pass::NONE, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            if multipliers.lean_on_steering(model) {
                return None;
            }
            if self.evaluate(multipliers, model, boxes, objective) == Reading::Overflow {
                return None;
            }
            self.reduce_with_budget(model, effort, (counter::Pass::NONE, budget))
        }

        // Y and R over 2^E of the last evaluation, with E.
        pub(crate) fn parts(
            &self,
        ) -> (
            &index::Vec<slot::Row, i128>,
            &index::Vec<slot::Var, wide::Wide>,
            u16,
        ) {
            (&self.scaled, &self.reduced, self.common)
        }

        // Y on the grid 2^(E − shift), each truncated toward zero so no sign flips and a zeroed
        // multiplier stays zero, with R recomputed exactly over it and that exponent; none where E
        // is below the shift or a reduced cost leaves 384 bits. The last evaluation is untouched.
        // `effort` gains each multiplier, column and nonzero read.
        pub(crate) fn coarser(
            &self,
            model: &model::Model,
            shift: u16,
            effort: &mut effort::Effort,
        ) -> Option<CoarserGrid> {
            let common = self.common.checked_sub(shift)?;
            let divisor = 1_i128.checked_shl(u32::from(shift))?;
            effort.passed(u64::try_from(self.scaled.values().len()).ok()?);
            let mut scaled = index::Vec::new();
            for &value in self.scaled.values() {
                scaled.push(value / divisor);
            }

            let unit = 1_i128.checked_shl(u32::from(common))?;
            let columns = model.by_column();
            let mut reduced = index::Vec::new();
            for (column, &cost) in (0_u32..).zip(self.costs.values()) {
                effort.passed(Evaluation::visited(columns.length(column)?));
                let entries = columns.line(column)?;
                reduced.push(
                    match Evaluation::narrow_reduced_cost(cost, unit, entries.clone(), &scaled) {
                        Some(value) => wide::Wide::from_i128(value),
                        None => Evaluation::wide_reduced_cost(cost, unit, entries, &scaled)?,
                    },
                );
            }
            Some(CoarserGrid {
                scaled,
                reduced,
                exponent: common,
            })
        }

        // The multipliers behind the last bound, when it was corrected.
        pub(crate) fn correction(&self) -> Option<&correction::Correction> {
            self.correction.as_ref()
        }

        // The wide pass's multipliers behind the last bound, when it was corrected there and its
        // multipliers leave 384 bits or its value was floored.
        pub(crate) fn widened(&self) -> Option<&listing::Widened> {
            self.widened.as_ref()
        }

        // The bound after the correction, or none; `steering` holds the column sides that steer in
        // force over `boxes`.
        fn corrected_with_budget(
            &mut self,
            model: &model::Model,
            (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
            steering: &index::Vec<slot::Var, column::Steering>,
            effort: &mut effort::Effort,
            budget: Option<effort::Budget>,
        ) -> Reading {
            let model_pass = model.pass();
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return Reading::Refused;
            }
            if self
                .reduce_with_budget(model, effort, (model_pass, budget))
                .is_none()
            {
                if effort.refusal() != Some(effort::Refusal::Allowance) {
                    effort.refuse(effort::Refusal::Width);
                }
                return Reading::Refused;
            }
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return Reading::Refused;
            }

            match correction::Corrector::bound(self, model, (boxes, rows), steering, effort, budget)
            {
                Some((value, correction, widened)) => {
                    self.correction = correction;
                    self.widened = widened;
                    Reading::Corrected(value)
                }
                None => Reading::Refused,
            }
        }

        // Every R_j over the rows and costs the last `sum` brought to the common denominator, which
        // stops at the first column that picks a steering side; `effort` gains each column and
        // nonzero read.
        fn reduce_with_budget(
            &mut self,
            model: &model::Model,
            effort: &mut effort::Effort,
            (model_pass, budget): (crate::counter::Pass, Option<effort::Budget>),
        ) -> Option<()> {
            let unit = 1_i128.checked_shl(u32::from(self.common))?;
            let columns = model.by_column();
            for ((column, reduced), &cost) in self
                .reduced
                .values_mut()
                .iter_mut()
                .enumerate()
                .zip(self.costs.values())
            {
                if (column & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                let column = u32::try_from(column).ok()?;
                effort.passed(Evaluation::visited(columns.length(column)?));
                let entries = columns.line(column)?;
                *reduced = match Evaluation::narrow_reduced_cost(
                    cost,
                    unit,
                    entries.clone(),
                    &self.scaled,
                ) {
                    Some(value) => wide::Wide::from_i128(value),
                    None => Evaluation::wide_reduced_cost(cost, unit, entries, &self.scaled)?,
                };
            }
            Some(())
        }

        // `evaluate`'s sum, with none for an overflow.
        fn sum(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            boxes: &index::Vec<slot::Var, column::Bounds>,
            objective: &[(slot::Var, i64)],
        ) -> Option<Reading> {
            let common = multipliers
                .terms()
                .map(|(_, _, exponent)| exponent)
                .max()
                .unwrap_or(0)
                .max(0);
            let common = u32::try_from(common)
                .ok()
                .filter(|&common| common <= Evaluation::LARGEST_SHIFT)?;
            self.common = u16::try_from(common).ok()?;
            if model.steered() && multipliers.lean_on_steering(model) {
                return Some(Reading::Unbounded);
            }

            let mut total = self.rows(multipliers, model, boxes, common)?;

            self.costs.values_mut().fill(0);
            for &(var, cost) in objective {
                *self.costs.get_mut(var)? = cost;
            }

            let unit = 1_i128 << common;
            let columns = model.by_column();
            let steered = model.steered();
            let built = (model.column_steering(), model.boxes());
            for (((column, reduced), &cost), &bounds) in self
                .reduced
                .values_mut()
                .iter_mut()
                .enumerate()
                .zip(self.costs.values())
                .zip(boxes.values())
            {
                let slot = u32::try_from(column).ok()?;
                let entries = columns.line(slot)?;
                match Evaluation::narrow_reduced_cost(cost, unit, entries.clone(), &self.scaled) {
                    Some(value) => {
                        *reduced = wide::Wide::from_i128(value);
                        if steered && Evaluation::unbounded(built, (slot, bounds), value.cmp(&0)) {
                            return Some(Reading::Unbounded);
                        }
                        Evaluation::add(&mut total, value, bounds)?;
                    }
                    None => {
                        *reduced =
                            Evaluation::wide_reduced_cost(cost, unit, entries, &self.scaled)?;
                        if steered && Evaluation::unbounded(built, (slot, bounds), reduced.signum())
                        {
                            return Some(Reading::Unbounded);
                        }
                        total.add_wide(Evaluation::term(*reduced, bounds)?)?;
                    }
                }
            }
            let total = total.value()?;

            Some(Reading::Value(value::Value::new(total, self.common)))
        }

        // A column and its nonzeros.
        fn visited(length: usize) -> u64 {
            u64::try_from(length).map_or(u64::MAX, |length| length.saturating_add(1))
        }

        // Whether a reduced cost of this sign picks a side of the column in `slot` that steers in
        // force over its box `now`, from the built flags and boxes. Only a steered model's columns
        // come here, so the derivation costs nothing elsewhere.
        fn unbounded(
            (steering, built): (
                &index::Vec<slot::Var, column::Steering>,
                &index::Vec<slot::Var, column::Bounds>,
            ),
            (slot, now): (u32, column::Bounds),
            sign: std::cmp::Ordering,
        ) -> bool {
            let var = slot::Var::from_slot(slot);
            steering.get(var).is_some_and(|&steering| {
                built
                    .get(var)
                    .map_or(steering, |&built| steering.in_force(built, now))
                    .picked(sign)
            })
        }

        // Brings every multiplier to the common denominator and sums the rows' part of the bound.
        fn rows(
            &mut self,
            multipliers: &multiplier::Multipliers,
            model: &model::Model,
            boxes: &index::Vec<slot::Var, column::Bounds>,
            common: u32,
        ) -> Option<wide::Total> {
            let mut total = wide::Total::ZERO;

            for ((row, rounded, exponent), scaled) in
                multipliers.terms().zip(self.scaled.values_mut())
            {
                let shift = u32::try_from(i64::from(common) - i64::from(exponent))
                    .ok()
                    .filter(|&shift| shift <= Evaluation::LARGEST_SHIFT)?;
                let value = i128::from(rounded).checked_mul(1_i128 << shift)?;
                let logical = u32::try_from(row.slot())
                    .ok()?
                    .checked_add(model.columns())
                    .map(slot::Var::from_slot)?;
                let &bounds = boxes.get(logical)?;

                Evaluation::add(&mut total, value, bounds)?;
                *scaled = value;
            }
            Some(total)
        }

        // The total with min(v·lower, v·upper) added, in i128 when the product fits. Inlined into
        // the loops over rows and columns, so each term takes no call and no taken branch on its
        // common path.
        #[inline(always)]
        fn add(total: &mut wide::Total, value: i128, bounds: column::Bounds) -> Option<()> {
            let bound = if value < 0 {
                bounds.upper()
            } else {
                bounds.lower()
            };

            match wide::Narrow::product(bound, value) {
                Some(product) => total.add(product),
                None => Evaluation::add_term(total, value, bounds),
            }
        }

        // `add`'s rare case, a product past i128, out of line.
        #[cold]
        #[inline(never)]
        fn add_term(total: &mut wide::Total, value: i128, bounds: column::Bounds) -> Option<()> {
            total.add_wide(Evaluation::term(wide::Wide::from_i128(value), bounds)?)
        }

        // R_j = 2^E c_j − Σ_i a_ij Y_i in i128, or none when a product or a partial sum leaves it.
        fn narrow_reduced_cost(
            cost: i64,
            unit: i128,
            entries: impl Iterator<Item = (slot::Row, i64)>,
            scaled: &index::Vec<slot::Row, i128>,
        ) -> Option<i128> {
            i128::from(cost).checked_mul(unit).and_then(|start| {
                entries.into_iter().try_fold(start, |sum, (row, value)| {
                    sum.checked_sub(wide::Narrow::product(value, *scaled.get(row)?)?)
                })
            })
        }

        // The same R_j in 384 bits, for a column whose sum leaves i128.
        fn wide_reduced_cost(
            cost: i64,
            unit: i128,
            mut entries: impl Iterator<Item = (slot::Row, i64)>,
            scaled: &index::Vec<slot::Row, i128>,
        ) -> Option<wide::Wide> {
            entries.try_fold(
                wide::Wide::from_i128(i128::from(cost)).checked_mul_i128(unit)?,
                |sum, (row, value)| {
                    sum.checked_sub(
                        wide::Wide::from_i128(*scaled.get(row)?)
                            .checked_mul_i128(i128::from(value))?,
                    )
                },
            )
        }

        // min(v·lower, v·upper).
        fn term(value: wide::Wide, bounds: column::Bounds) -> Option<wide::Wide> {
            let bound = if value.is_negative() {
                bounds.upper()
            } else {
                bounds.lower()
            };

            value.checked_mul_i128(i128::from(bound))
        }
    }

    impl Reading {
        pub(crate) fn value(self) -> Option<value::Value> {
            match self {
                Reading::Value(value) | Reading::Corrected(value) => Some(value),
                Reading::Overflow | Reading::Unbounded | Reading::Refused => None,
            }
        }
    }
}

/// Round duals to dyadic multipliers in scaled space, coarsening the grid rather than clamping, so the safe bound stays exact in integers.
pub(crate) mod multiplier {
    use crate::index::{self, Key as _};
    use crate::model::{self, row};
    use crate::{bound, scale, slot};
    use crate::{policy, session};

    // Row multipliers rounded for an exact bound. Each ỹ_i is rounded in scaled space, where the
    // duals are O(1), on a 2^-SAFE_SHIFT grid: that grid is the f64 roundoff of such a dual, so
    // rounding costs no more than the error ỹ already carries, whatever the row's coefficients. A
    // dual beyond SAFE_MULTIPLIER_LIMIT coarsens the grid of every row by the same power of two,
    // so the rounded values stay inside i64 without clamping it, which would weaken the bound.
    // Each keeps the exponent that folds its row's and the objective's power-of-two scales back to
    // model units, so the multiplier in model units is rounded · 2^-exponent exactly.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Multipliers {
        rounded: index::Vec<slot::Row, i64>,
        exponents: index::Vec<slot::Row, i32>,
        listed: Vec<(row::Id, bound::Multiplier)>,
    }

    impl Multipliers {
        // A ray is scale-invariant, so it is first brought to a largest entry in [2^9, 2^10): on the
        // 2^-SAFE_SHIFT grid every entry then keeps its precision relative to the largest.
        const RAY_EXPONENT: i32 = 9;

        pub(crate) fn new(rows: u32) -> Multipliers {
            let mut rounded = index::Vec::new();
            rounded.fill(rows, 0);
            let mut exponents = index::Vec::new();
            exponents.fill(rows, 0);

            Multipliers {
                rounded,
                exponents,
                listed: Vec::new(),
            }
        }

        // The multipliers a certificate lists, every other row at zero.
        pub(crate) fn from_listed(
            rows: u32,
            listed: &[(row::Id, bound::Multiplier)],
        ) -> Result<Multipliers, session::InvariantError> {
            let unknown = session::InvariantError {
                at: "multiplier::from_listed",
            };
            let mut multipliers = Multipliers::new(rows);
            for &(row, multiplier) in listed {
                let row = slot::Row::from(row);
                *multipliers.rounded.get_mut(row).ok_or(unknown)? = multiplier.numerator();
                *multipliers.exponents.get_mut(row).ok_or(unknown)? =
                    i32::from(multiplier.exponent());
            }

            multipliers.list()?;
            Ok(multipliers)
        }

        pub(crate) fn listed(&self) -> &[(row::Id, bound::Multiplier)] {
            &self.listed
        }

        // (row, rounded, exponent) for every row in order.
        pub(crate) fn terms(&self) -> impl Iterator<Item = (slot::Row, i64, i32)> + '_ {
            self.rounded
                .iter()
                .zip(self.exponents.values())
                .map(|((row, &rounded), &exponent)| (row, rounded, exponent))
        }

        // `duals` are the scaled ỹ of each row in order, for an objective scaled by
        // 2^-objective_exponent; missing rows count as 0. Any multipliers give a valid bound, so NaN
        // rounds to 0 and the clamp only keeps a non-finite value inside i64.
        pub(crate) fn round(
            &mut self,
            scaling: &scale::Scaling,
            objective_exponent: i32,
            duals: impl Iterator<Item = f64> + Clone,
        ) -> Result<(), session::InvariantError> {
            let coarsening = Multipliers::coarsening(duals.clone())?;
            let shift = policy::SAFE_SHIFT - coarsening;
            let grid = scale::Scaling::power(shift);
            let reach = policy::SAFE_MULTIPLIER_LIMIT * scale::Scaling::power(coarsening);
            let mut duals = duals;

            for ((row, rounded), exponent) in self
                .rounded
                .values_mut()
                .iter_mut()
                .enumerate()
                .zip(self.exponents.values_mut())
            {
                let row = slot::Row::from_slot(u32::try_from(row).map_err(|_| {
                    session::InvariantError {
                        at: "multiplier::round",
                    }
                })?);
                let dual = duals.next().unwrap_or(0.0);
                let clamped = if dual.is_nan() {
                    0.0
                } else {
                    dual.clamp(-reach, reach)
                };

                *rounded = (clamped * grid).round_ties_even() as i64;
                *exponent = shift
                    + scaling.exponent(row).ok_or(session::InvariantError {
                        at: "multiplier::round",
                    })?
                    - objective_exponent;
            }

            self.list()
        }

        // Rounds a ray after normalising it by a power of two, which is exact; false when the ray is
        // zero or not finite, so there is nothing to certify.
        pub(crate) fn round_ray(
            &mut self,
            scaling: &scale::Scaling,
            ray: impl Iterator<Item = f64> + Clone,
        ) -> Result<bool, session::InvariantError> {
            let largest = ray
                .clone()
                .fold(0.0, |largest: f64, value| largest.max(value.abs()));
            if !largest.is_normal() {
                return Ok(false);
            }

            let biased = i32::try_from((largest.to_bits() >> 52) & 0x7ff).map_err(|_| {
                session::InvariantError {
                    at: "multiplier::round_ray",
                }
            })?;
            let factor = scale::Scaling::power(Multipliers::RAY_EXPONENT - (biased - 1023));
            self.round(scaling, 0, ray.map(|value| value * factor))?;
            Ok(true)
        }

        // Zeroes every multiplier that would pick a steering side of its row's range, a positive one
        // the lower side and a negative one the upper, so neither the bound nor the multipliers
        // handed out rest on it. Any multipliers give a valid bound, so this only weakens it. A
        // model with no steering side is left as it was, listing included.
        pub(crate) fn clamp(
            &mut self,
            model: &model::Model,
        ) -> Result<(), session::InvariantError> {
            if !model.steered() {
                return Ok(());
            }

            let mut zeroed = false;
            for (rounded, range) in self
                .rounded
                .values_mut()
                .iter_mut()
                .zip(model.ranges().values())
            {
                if range.steering().picked((*rounded).cmp(&0)) {
                    *rounded = 0;
                    zeroed = true;
                }
            }
            if zeroed { self.list() } else { Ok(()) }
        }

        // Whether any multiplier picks a steering side of its row's range.
        pub(crate) fn lean_on_steering(&self, model: &model::Model) -> bool {
            self.rounded
                .values()
                .iter()
                .zip(model.ranges().values())
                .any(|(rounded, range)| range.steering().picked(rounded.cmp(&0)))
        }

        pub(crate) fn negate(&mut self) -> Result<(), session::InvariantError> {
            for rounded in self.rounded.values_mut() {
                *rounded = -*rounded;
            }

            self.list()
        }

        // How many powers of two the largest finite dual lies beyond the limit: halving every dual
        // that many times leaves the largest in [limit / 2, limit). Zero when it is within the limit.
        fn coarsening(duals: impl Iterator<Item = f64>) -> Result<i32, session::InvariantError> {
            let largest = duals
                .filter(|dual| dual.is_finite())
                .fold(0.0, |largest: f64, dual| largest.max(dual.abs()));
            if largest < policy::SAFE_MULTIPLIER_LIMIT {
                return Ok(0);
            }

            Ok(Multipliers::binary_exponent(largest)?
                - Multipliers::binary_exponent(policy::SAFE_MULTIPLIER_LIMIT)?
                + 1)
        }

        // ⌊log2 |value|⌋ of a normal value, from its exponent bits.
        fn binary_exponent(value: f64) -> Result<i32, session::InvariantError> {
            let biased = i32::try_from((value.to_bits() >> 52) & 0x7ff).map_err(|_| {
                session::InvariantError {
                    at: "multiplier::binary_exponent",
                }
            })?;
            Ok(biased - 1023)
        }

        fn list(&mut self) -> Result<(), session::InvariantError> {
            let narrow = session::InvariantError {
                at: "multiplier::list",
            };

            self.listed.clear();
            for ((row, &rounded), &exponent) in self.rounded.iter().zip(self.exponents.values()) {
                if rounded == 0 {
                    continue;
                }

                let id = row::Id::new(u32::try_from(row.slot()).map_err(|_| narrow)?);
                let exponent = i16::try_from(exponent).map_err(|_| narrow)?;
                self.listed
                    .push((id, bound::Multiplier::new(rounded, exponent)));
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use std::cmp::Ordering;

        use milp_exact::integer::Integer as _;
        use milp_exact::{integer, value, vast};

        use crate::bound::{evaluation, multiplier};
        use crate::index::{self, Key as _};
        use crate::model::{
            self, column, term, {builder, fixture},
        };
        use crate::policy;
        use crate::{scale, slot, state};

        type Fraction = integer::Fraction<vast::Vast>;

        const COEFFICIENT: i64 = term::Coefficient::LIMIT;
        const BOUND: i64 = column::Bounds::LIMIT;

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

        fn integer(value: i64) -> Fraction {
            Fraction::integer(vast::Vast::from_i128(i128::from(value)))
        }

        // Σ_i min(y_i L_i, y_i U_i) + Σ_j min(r_j l_j, r_j u_j) with r = c − Aᵀy, in exact fractions,
        // from the listed multipliers in model units.
        fn reference(
            model: &model::Model,
            boxes: &index::Vec<slot::Var, column::Bounds>,
            multipliers: &multiplier::Multipliers,
            costs: &[i64],
        ) -> Fraction {
            let mut y = vec![Fraction::ZERO; model.rows() as usize];
            for (row, multiplier) in multipliers.listed() {
                let num = vast::Vast::from_i128(i128::from(multiplier.numerator()));
                let exp = i32::from(multiplier.exponent());
                *y.get_mut(row.get() as usize).unwrap() = if exp >= 0 {
                    let den = vast::Vast::ONE
                        .checked_shl(u32::try_from(exp).unwrap())
                        .unwrap();
                    Fraction::new(num, den).unwrap()
                } else {
                    let scaled = num.checked_shl(u32::try_from(-exp).unwrap()).unwrap();
                    Fraction::integer(scaled)
                };
            }
            let lower_of = |value: Fraction, bounds: column::Bounds| {
                let at_lower = value.scaled(bounds.lower()).unwrap();
                let at_upper = value.scaled(bounds.upper()).unwrap();
                let lhs = at_lower
                    .numerator()
                    .checked_mul(&at_upper.denominator())
                    .unwrap();
                let rhs = at_upper
                    .numerator()
                    .checked_mul(&at_lower.denominator())
                    .unwrap();
                if lhs <= rhs { at_lower } else { at_upper }
            };

            let mut total = Fraction::ZERO;
            for (row, &value) in y.iter().enumerate() {
                let logical = slot::Var::from_slot(model.columns() + u32::try_from(row).unwrap());
                total = total
                    .checked_add(lower_of(value, *boxes.get(logical).unwrap()))
                    .unwrap();
            }
            for (column, &cost) in costs.iter().enumerate() {
                let mut reduced = integer(cost);
                for (row, value) in model
                    .by_column()
                    .line(u32::try_from(column).unwrap())
                    .unwrap()
                {
                    let term = y.get(row.slot()).unwrap().scaled(value).unwrap();
                    reduced = reduced.checked_sub(term).unwrap();
                }
                total = total
                    .checked_add(lower_of(
                        reduced,
                        *boxes
                            .get(slot::Var::from_slot(u32::try_from(column).unwrap()))
                            .unwrap(),
                    ))
                    .unwrap();
            }
            total
        }

        // Columns at the bound limit in two rows, one of unit coefficients and one at the coefficient
        // limit, and a cost at the cost limit on the one column narrow enough for the objective to stay
        // representable as a row: the row exponents span their whole range, the objective exponent is
        // at its largest, and the duals sit at the multiplier limit.
        fn extreme() -> (model::Model, Vec<i64>) {
            let mut builder = builder::Builder::new();
            let columns = [
                builder.column(fixture::bounds(-BOUND, BOUND)).unwrap(),
                builder.column(fixture::bounds(0, 1 << 6)).unwrap(),
                builder.column(fixture::bounds(-BOUND, BOUND)).unwrap(),
            ];
            builder
                .row(
                    fixture::terms([(columns[0], 1), (columns[1], -1)]),
                    fixture::between(-BOUND, BOUND),
                )
                .unwrap();
            builder
                .row(
                    fixture::terms([(columns[0], COEFFICIENT), (columns[2], -COEFFICIENT)]),
                    fixture::between(-BOUND, BOUND),
                )
                .unwrap();
            let costs = vec![0, COEFFICIENT, 0];
            let (builder, _) = builder
                .objective(fixture::terms([(columns[1], COEFFICIENT)]))
                .unwrap();

            (builder.build(), costs)
        }

        #[test]
        fn the_safe_bound_at_the_magnitude_limits_is_some_and_exact() {
            let (model, costs) = extreme();
            let scaling = scale::Scaling::new(&model);
            let state = state::State::slack(&model, &scaling);
            let objective = model.objective(state.costs().objective()).unwrap();
            let exponent = scaling.objective_exponent(objective);
            let limit = policy::SAFE_MULTIPLIER_LIMIT;

            for duals in [[limit, -limit], [-limit, limit], [limit, limit]] {
                let mut multipliers = multiplier::Multipliers::new(model.rows());
                multipliers
                    .round(&scaling, exponent, duals.into_iter())
                    .unwrap();
                let mut evaluation = evaluation::Evaluation::new(model.rows(), model.columns());

                let value = evaluation
                    .evaluate(&multipliers, &model, state.domain().boxes(), objective)
                    .value()
                    .unwrap();

                assert_eq!(
                    rational(&value),
                    reference(&model, state.domain().boxes(), &multipliers, &costs),
                    "{duals:?}"
                );
            }
        }

        #[test]
        fn rounding_is_to_even_on_the_grid_and_folds_the_scales_exactly() {
            let mut builder = builder::Builder::new();
            let column = builder.column(fixture::bounds(0, 1)).unwrap();
            builder
                .row(fixture::terms([(column, 4)]), fixture::between(0, 4))
                .unwrap();
            let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let half_step = scale::Scaling::power(-policy::SAFE_SHIFT - 1);
            let mut multipliers = multiplier::Multipliers::new(1);

            multipliers
                .round(&scaling, 0, [0.75 + half_step].into_iter())
                .unwrap();

            let &[(row, multiplier)] = multipliers.listed() else {
                panic!("{:?}", multipliers.listed());
            };
            assert_eq!(row.get(), 0);
            assert_eq!(multiplier.numerator(), 3 << (policy::SAFE_SHIFT - 2));
            assert_eq!(i32::from(multiplier.exponent()), policy::SAFE_SHIFT + 2);
        }

        // A dual beyond the limit is never clamped, which would weaken the bound: the grid coarsens by
        // the powers of two it lies beyond, and the multiplier keeps its value exactly.
        #[test]
        fn a_dual_beyond_the_limit_coarsens_the_grid_instead_of_being_clamped() {
            let mut builder = builder::Builder::new();
            let column = builder.column(fixture::bounds(0, 1)).unwrap();
            builder
                .row(fixture::terms([(column, 4)]), fixture::between(0, 4))
                .unwrap();
            let (builder, _) = builder.objective(fixture::terms([(column, 1)])).unwrap();
            let model = builder.build();
            let scaling = scale::Scaling::new(&model);
            let mut multipliers = multiplier::Multipliers::new(1);

            multipliers
                .round(&scaling, 0, [3000.0].into_iter())
                .unwrap();

            let &[(_, multiplier)] = multipliers.listed() else {
                panic!("{:?}", multipliers.listed());
            };
            assert_eq!(multiplier.numerator(), 3000 << (policy::SAFE_SHIFT - 2));
            assert_eq!(i32::from(multiplier.exponent()), policy::SAFE_SHIFT);
        }

        #[test]
        fn a_ray_is_normalised_by_a_power_of_two_before_rounding() {
            let (model, _) = extreme();
            let scaling = scale::Scaling::new(&model);
            let mut multipliers = multiplier::Multipliers::new(model.rows());

            assert!(
                !multipliers
                    .round_ray(&scaling, [0.0, 0.0].into_iter())
                    .unwrap()
            );
            assert!(
                multipliers
                    .round_ray(&scaling, [3e-12, -1.5e-12].into_iter())
                    .unwrap()
            );

            let rounded: Vec<i64> = multipliers.terms().map(|(_, rounded, _)| rounded).collect();
            let &[first, second] = rounded.as_slice() else {
                panic!("{rounded:?}");
            };
            assert!(
                (1_u64 << (policy::SAFE_SHIFT + 9)..1_u64 << (policy::SAFE_SHIFT + 10))
                    .contains(&first.unsigned_abs())
            );
            assert_eq!(second, -first / 2);
        }
    }
}
