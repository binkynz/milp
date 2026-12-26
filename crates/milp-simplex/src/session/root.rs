//! Project-and-shift and auxiliary LP for an interior dual point.

use std::sync::Arc;

use milp_core::clock;
use milp_core::index::Key as _;
use milp_exact::value;

use crate::bound::{correction, effort, evaluation, proof, shift};
use crate::counter::{self, diagnostics as counter_diag};
use crate::model::{self, builder, column, objective, row, term};
use crate::session;
use crate::{cert, policy, scale, slot, solve, state};

// A caller's request for a root or relaxation reading the correction refused: where it refused
// for the kernel's size, Hadamard's bound or a contradiction, the reading's multipliers, with
// their free columns projected, are shifted toward an interior dual point y* by the least step
// that leaves every sign right, and that bound is read. The engine cannot tell a root from a node,
// so only this request runs it; no bound, deferred bound or solve does, and a reading that holds
// or corrects is never touched. y* is found once per objective, by the auxiliary LP within the
// caller's pivot cap and its exact check, and kept until the objective changes, a refusal with it:
// rows are only ever appended, deactivated or reactivated, so a point found over fewer rows is
// read with a zero multiplier on each row appended since, and the shift checks every sign of
// the combination again, so a cut round's new rows never solve the auxiliary LP again. The
// auxiliary solves' pivots and touched entries join the counters; the check, the projections and
// the shift count apart, each in its own kind, with their passes as the bound's and their
// bookkeeping among the from-scratch passes. The last shift that gave a bound keeps its
// combination, as built, with the binding it was proved against, its exponent and the row
// pairs it was combined from, so the multipliers behind it and the rows it moved can be handed
// out on request; every other request drops it, and nothing is computed from it until asked.
#[derive(Clone, Debug, Default)]
pub(super) struct Root {
    found: Option<CachedInterior>,
    last: Option<LastShifted>,
}

impl Root {
    // The shifted bound of `evaluated`'s refused reading, or none where it was not refused for
    // one of those causes or the shift gave none, each try counted; a point not yet found is
    // sought within `cap` pivots. The shift's combination is kept against `binding`.
    pub(super) fn bound(
        &mut self,
        evaluated: &proof::Evaluated,
        (model, scaling, state): (&model::Model, &scale::Scaling, &state::State),
        (cap, binding): (solve::Pivots, cert::Binding),
        (counters, diagnostics): (&mut counter::Counters, &mut counter_diag::Diagnostics),
        clock: &mut clock::DetClock,
    ) -> Result<Option<value::Value>, session::InvariantError> {
        self.forget();
        let shifts = evaluated
            .effort()
            .refusal()
            .is_some_and(effort::Refusal::shifts);
        if evaluated.reading() != Some(evaluation::Reading::Refused) || !shifts {
            return Ok(None);
        }

        let mut efforts = [effort::Effort::default(); 3];
        let [verified, projected, shifted] = &mut efforts;
        let id = state.costs().objective();
        let objective = model
            .objective(id)
            .ok_or(session::InvariantError { at: &"root::bound" })?;
        let (scaled, common) = evaluated.evaluation().multipliers();
        let barred = shift::Interior::barred(model, state);

        let current = matches!(&self.found, Some(cached) if cached.objective == id);
        if !current {
            let largest = scaled
                .values()
                .iter()
                .map(|&value| (value as f64 * scale::Scaling::power(-i32::from(common))).abs())
                .fold(0.0, f64::max);
            let Some(result) = Root::seek(
                (model, scaling, state),
                &barred,
                (objective, largest),
                cap,
                (&mut *counters, &mut *verified, &mut *projected),
                clock,
            )?
            else {
                Root::record(efforts, counters, clock);
                return Ok(None);
            };
            self.found = Some(CachedInterior {
                objective: id,
                result,
            });
        }

        let project_budget = effort::Budget::from_clock(clock)
            .map(|b| b.consume(verified.sub_ticks(counter::Pass::NONE, b.weights())));
        let outcome = match self.found.as_ref().map(|cached| &cached.result) {
            Some(Ok(point)) => {
                let boxes = state.domain().boxes();
                let steering = model.column_steering_in_force(boxes);
                let free: Vec<u32> = (0_u32..)
                    .zip(steering.values())
                    .filter(|(_, steering)| {
                        steering.lower.is_steering() && steering.upper.is_steering()
                    })
                    .map(|(column, _)| column)
                    .collect();
                let reading = evaluated
                    .evaluation()
                    .whole(model, projected)
                    .and_then(|whole| {
                        shift::Projection::project(
                            model,
                            whole.pricing(),
                            &free,
                            &barred,
                            projected,
                            project_budget,
                        )
                    });
                match reading {
                    Some(reading) => shift::Shift::bound(
                        model,
                        (boxes, state.rows()),
                        &steering,
                        (&reading, common),
                        &point.over(model.rows()),
                        shifted,
                    )
                    .ok_or(shift::Declined::Unshifted),
                    None => Err(shift::Declined::Unprojected),
                }
            }
            Some(Err(declined)) => Err(*declined),
            None => Err(shift::Declined::Unverified),
        };

        Root::record(efforts, counters, clock);
        efforts.iter().try_for_each(effort::Effort::sound)?;
        diagnostics.shifted(outcome.as_ref().map(|_| ()).map_err(|declined| *declined));
        let Ok((value, shifted)) = outcome else {
            return Ok(None);
        };

        self.last = Some(LastShifted { binding, shifted });
        Ok(Some(value))
    }

    // An interior point for `objective`, or why there is none; none at all where the clock ran out
    // before either was known.
    fn seek(
        (model, scaling, state): (&model::Model, &scale::Scaling, &state::State),
        barred: &[bool],
        (objective, largest): (&[(slot::Var, i64)], f64),
        cap: solve::Pivots,
        (counters, verified, projected): (
            &mut counter::Counters,
            &mut effort::Effort,
            &mut effort::Effort,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Option<Result<shift::Interior, shift::Declined>>, session::InvariantError> {
        let point = match Auxiliary::solve(
            model,
            barred,
            (objective, largest),
            cap,
            (counters, &mut *verified),
            clock,
        ) {
            AuxiliaryOutcome::Found(point) => point,
            AuxiliaryOutcome::Declined => return Ok(Some(Err(shift::Declined::Unverified))),
            AuxiliaryOutcome::BudgetExhausted => return Ok(None),
        };
        let outcome = shift::Interior::verify_with_budget(
            (model, scaling, state),
            (&point.duals, point.margins == Margins::Open),
            objective,
            (verified, projected),
            effort::Budget::from_clock(clock),
        )?;
        Ok(match outcome {
            shift::VerifyOutcome::Verified(interior) => Some(Ok(*interior)),
            shift::VerifyOutcome::Declined(declined) => Some(Err(declined)),
            shift::VerifyOutcome::BudgetExhausted => None,
        })
    }

    // Each stage's passes, bookkeeping and exact operations, recorded as the bound's.
    fn record(
        efforts: [effort::Effort; 3],
        counters: &mut counter::Counters,
        clock: &mut clock::DetClock,
    ) {
        counters.rooted(efforts);
        for stage in &efforts {
            proof::Proof::record_evaluation_clock(counter::Pass::NONE, stage, clock);
        }
    }

    // Drops the last shift's combination: every root request starts with it, whether or not it
    // reaches a reading to shift.
    pub(super) fn forget(&mut self) {
        self.last = None;
    }

    // Clears both the cached interior dual point and the last shifted combination when the active
    // objective's coefficients are replaced under the same objective id.
    pub(super) fn clear(&mut self) {
        self.found = None;
        self.last = None;
    }

    // The exact multipliers behind the last shift's bound while `binding` is the one it was
    // proved against, each in lowest terms, with the rows the shift moved; none where a value
    // leaves 384 bits. Its work is counted in an effort of its own and never in the engine's.
    pub(super) fn multipliers(
        &self,
        binding: cert::Binding,
    ) -> Option<(cert::Binding, correction::Correction)> {
        let last = self.last.as_ref()?;
        if last.binding != binding {
            return None;
        }

        Some((last.binding, last.shifted.correction()?))
    }
}

// Interior dual point (or refusal) cached for one objective level.
#[derive(Clone, Debug)]
struct CachedInterior {
    objective: objective::Id,
    result: Result<shift::Interior, shift::Declined>,
}

// Last shifted bound combination paired with the engine state binding it was proved against.
#[derive(Clone, Debug)]
struct LastShifted {
    binding: cert::Binding,
    shifted: shift::Shifted,
}

// Floating-point dual solution of the auxiliary LP and whether every sign margin opened strictly.
#[derive(Clone, Debug)]
struct Point {
    duals: Vec<f64>,
    margins: Margins,
}

// Whether every sign-constrained margin variable in the auxiliary LP opened past the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Margins {
    Open,
    Closed,
}

// Auxiliary LP model together with the column mapping for row duals and margin variables.
#[derive(Debug)]
struct BuiltLp {
    model: model::Model,
    duals: Vec<Option<column::Id>>,
    margins: Vec<Margin>,
}

// One auxiliary margin column and its configured upper bound cap.
#[derive(Clone, Copy, Debug)]
struct Margin {
    column: column::Id,
    cap: i64,
}

// The auxiliary LP while its rows are added.
struct Draft {
    built: builder::Builder<builder::Pending>,
    duals: Vec<Option<column::Id>>,
    margins: Vec<Margin>,
}

impl Draft {
    fn add_margin(&mut self, cap: i64) -> Option<column::Id> {
        let column = self.built.column(column::Bounds::new(0, cap).ok()?).ok()?;
        self.margins.push(Margin { column, cap });
        Some(column)
    }

    // A row's dual within ±`ymax`, with a margin off zero where the row has one steering side.
    fn add_dual(&mut self, steering: column::Steering, ymax: i64, cap: i64) -> Option<()> {
        let (lower, upper) = match (steering.lower.is_steering(), steering.upper.is_steering()) {
            (false, true) => (0, ymax),
            (true, false) => (-ymax, 0),
            _ => (-ymax, ymax),
        };
        let open = column::Steering::of(
            column::SideRole::from_steering(lower < 0),
            column::SideRole::from_steering(upper > 0),
        );
        let bounds = column::Bounds::new(lower, upper).ok()?;
        let dual = self.built.steered(bounds, open).ok()?;
        self.duals.push(Some(dual));
        if steering.lower != steering.upper {
            let margin = self.add_margin(cap)?;
            let sign = if steering.upper.is_steering() { 1 } else { -1 };
            let terms = term::Terms::from_values([(dual, sign), (margin, -1)]).ok()?;
            self.built.row(terms, row::Range::AtLeast(0)).ok()?;
        }
        Some(())
    }

    // The dual row of a column with a steering side, its cost in units of 2^shift.
    fn add_column(
        &mut self,
        entries: impl Iterator<Item = (slot::Row, i64)>,
        steering: column::Steering,
        (cost, unit, shift): (i64, f64, i32),
        cap: i64,
    ) -> Option<()> {
        let mut terms: Vec<(column::Id, i64)> = entries
            .filter_map(|(row, value)| {
                let dual = self.duals.get(row.slot()).copied().flatten()?;
                Some((dual, value))
            })
            .collect();
        let range = match (steering.lower.is_steering(), steering.upper.is_steering()) {
            (true, true) => {
                row::Range::Equal(Auxiliary::checked_i64((cost as f64 / unit).round())?)
            }
            (false, true) => {
                terms.push((self.add_margin(cap)?, 1));
                row::Range::AtMost(Auxiliary::floor_div_pow2(cost, shift)?)
            }
            _ => {
                terms.push((self.add_margin(cap)?, -1));
                row::Range::AtLeast(Auxiliary::ceil_div_pow2(cost, shift)?)
            }
        };
        if !terms.is_empty() {
            let terms = term::Terms::from_values(terms).ok()?;
            self.built.row(terms, range).ok()?;
        }
        Some(())
    }

    // The LP with the sum of its margins maximised.
    fn finish(self) -> Option<BuiltLp> {
        let margins = self.margins.iter().map(|margin| (margin.column, -1));
        let objective = term::Terms::from_values(margins).ok()?;
        let (built, _) = self.built.objective(objective).ok()?;
        Some(BuiltLp {
            model: built.build(),
            duals: self.duals,
            margins: self.margins,
        })
    }
}

// A dual point strictly inside every sign the model's steering sides ask for, found in floating
// point by an engine of its own over the model's dual: a column y_i per row that may move, boxed
// at ±2^h around the reading's largest multiplier, one-signed where one side of its row steers;
// a margin δ_v in [0, m] per sign-constrained dual, a row y_i ≥ δ_i (or −y_i ≥ δ_i) for each
// such row and a row Σ_i a_ij y_i + δ_j ≤ c_j (or ≥ for a lower steering side) for each column
// with one steering side, Σ_i a_ij y_i = c_j where both steer; maximising Σ δ_v. A margin of a
// unit or more on every v makes the point strictly signed with room to spare, which only the
// exact check afterwards trusts. Duals past 2^46 are sought on a grid 2^s coarser, each side
// c_j / 2^s rounded so the rows only tighten; an equality rounds, and the projection restores it
// exactly. A box too tight for the solve, or a try that ran out of its pivots, is tried again 2^6
// tighter, then looser; a try that ends in numerical trouble is the last, since the next box
// costs as much and ends so as well. Every try together takes no more than the caller's
// cap allows.
#[derive(Clone, Copy, Debug)]
struct Auxiliary;

impl Auxiliary {
    // The pivots each try may take per line of its LP, rows and columns together: a dual simplex
    // from the slack basis rarely takes more than a few per line.
    const PIVOTS_PER_LINE: u64 = 16;
    const HEADROOM: i32 = 6;
    const GRID: i32 = 46;
    // Margins as a share of the largest dual or cost, so a margin is felt at any scale.
    const MARGIN_SHARE: f64 = 65_536.0;
    // A margin below this share of its cap counts as one the LP could not open.
    const OPEN: f64 = 1e-9;

    // The point's duals by row in model units, zero on every row in `barred`, and whether every
    // margin came out open; declined where no try ends at an optimum within `cap` pivots in
    // all, or budget-exhausted when the caller's frame clock expires. The tries' pivots and
    // touched entries join `counters`; building each LP is a pass in `effort`.
    fn solve(
        model: &model::Model,
        barred: &[bool],
        (objective, largest): (&[(slot::Var, i64)], f64),
        cap: solve::Pivots,
        (counters, effort): (&mut counter::Counters, &mut effort::Effort),
        clock: &mut clock::DetClock,
    ) -> AuxiliaryOutcome {
        let Ok(column_count) = usize::try_from(model.columns()) else {
            return AuxiliaryOutcome::Declined;
        };
        let mut costs = vec![0_i64; column_count];
        for &(var, cost) in objective {
            if let Some(slot) = costs.get_mut(var.slot()) {
                *slot = cost;
            }
        }
        let exponent = if largest > 0.0 && largest.is_finite() {
            Auxiliary::ceil_log2(largest).saturating_add(Auxiliary::HEADROOM)
        } else {
            Auxiliary::HEADROOM
        }
        .clamp(4, 90);
        if !largest.is_finite() {
            return AuxiliaryOutcome::Declined;
        }

        if Auxiliary::exhausted(clock, effort) {
            return AuxiliaryOutcome::BudgetExhausted;
        }

        match Tries::new(u64::from(cap.get())).run(|offset, left| {
            if Auxiliary::exhausted(clock, effort) {
                return TryStep::stopped(Ending::Capped, true);
            }
            effort.scanned(model.pass().count());
            if Auxiliary::exhausted(clock, effort) {
                return TryStep::stopped(Ending::Capped, true);
            }
            let exponent = exponent.saturating_add(offset).clamp(2, 90);
            let Some(built) = Auxiliary::build(model, barred, &costs, (exponent, largest)) else {
                return TryStep::stopped(Ending::Unbuilt, false);
            };
            Auxiliary::attempt(built, (exponent, left), (&mut *counters, &*effort), clock)
        }) {
            TryOutcome::Found(point) => AuxiliaryOutcome::Found(point),
            TryOutcome::Declined => AuxiliaryOutcome::Declined,
            TryOutcome::BudgetExhausted => AuxiliaryOutcome::BudgetExhausted,
        }
    }

    fn exhausted(clock: &clock::DetClock, effort: &effort::Effort) -> bool {
        clock.is_frame_expired()
            || effort::Budget::from_clock(clock)
                .is_some_and(|b| b.exceeded(counter::Pass::NONE, effort))
    }

    // Solves the LP for one box exponent in an engine of its own, within `left` pivots.
    fn attempt(
        built: BuiltLp,
        (exponent, left): (i32, u64),
        (counters, effort): (&mut counter::Counters, &effort::Effort),
        clock: &mut clock::DetClock,
    ) -> TryStep<Point> {
        let lines = u64::from(built.model.rows()).saturating_add(u64::from(built.model.columns()));
        let pivots = u32::try_from(lines.saturating_mul(Auxiliary::PIVOTS_PER_LINE).min(left))
            .unwrap_or(u32::MAX);
        let mut inner =
            session::Session::new(Arc::new(built.model), policy::SimplexPolicy::default());
        let solved = inner.solve_with_clock(
            solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(pivots)),
                cutoff: None,
                bound: solve::Bound::Asked,
            },
            None,
            &mut *clock,
        );
        let ending = Ending::of(&solved);
        let found = match solved {
            Ok(solve::Outcome::Optimal(view)) => {
                let unit = (2.0_f64).powi((exponent - Auxiliary::GRID).max(0));
                let duals: Vec<f64> = built
                    .duals
                    .iter()
                    .map(|column| {
                        column.map_or(0.0, |column| view.value(column).unwrap_or(f64::NAN) * unit)
                    })
                    .collect();
                let open = built.margins.iter().all(|margin| {
                    view.value(margin.column)
                        .is_some_and(|value| value > Auxiliary::OPEN * margin.cap as f64)
                });
                Some(Point {
                    duals,
                    margins: if open { Margins::Open } else { Margins::Closed },
                })
            }
            _ => None,
        };
        let taken = inner.counters();
        counters.absorb(taken);
        TryStep {
            ending,
            budget_exhausted: Auxiliary::exhausted(clock, effort),
            found,
            taken: taken.pivots,
        }
    }

    // The LP for one box exponent: the model, each row's dual column (none where the row may not
    // move), and each margin with its cap.
    fn build(
        model: &model::Model,
        barred: &[bool],
        costs: &[i64],
        (exponent, largest): (i32, f64),
    ) -> Option<BuiltLp> {
        if !largest.is_finite() {
            return None;
        }
        let shift = (exponent - Auxiliary::GRID).max(0);
        let ymax = 1_i64.checked_shl(u32::try_from(exponent - shift).ok()?)?;
        let unit = (2.0_f64).powi(shift);
        let largest_cost = costs
            .iter()
            .map(|cost| cost.unsigned_abs())
            .max()
            .unwrap_or(0);
        let row_margin =
            Auxiliary::checked_i64(largest.max(1.0) / unit / Auxiliary::MARGIN_SHARE)?.max(1);
        let shifted_cost = u128::from(largest_cost)
            .checked_shr(u32::try_from(shift).ok()?)
            .unwrap_or(0);
        let column_margin =
            Auxiliary::checked_i64(shifted_cost as f64 / Auxiliary::MARGIN_SHARE)?.max(1);

        let mut draft = Draft {
            built: builder::Builder::new(),
            duals: Vec::new(),
            margins: Vec::new(),
        };
        for ((_, range), &barred) in model.ranges().iter().zip(barred) {
            if barred {
                draft.duals.push(None);
            } else {
                draft.add_dual(range.steering(), ymax, row_margin)?;
            }
        }
        let by_column = model.by_column();
        for ((column, &steering), &cost) in
            (0_u32..).zip(model.column_steering().values()).zip(costs)
        {
            if steering.any() {
                let entries = by_column.line(column)?;
                draft.add_column(entries, steering, (cost, unit, shift), column_margin)?;
            }
        }
        draft.finish()
    }

    // Converts a finite floating-point value to `i64` without saturating out-of-range values.
    fn checked_i64(value: f64) -> Option<i64> {
        const UPPER: f64 = -(i64::MIN as f64); // 2^63, exact in f64
        if !value.is_finite() || value < i64::MIN as f64 || value >= UPPER {
            return None;
        }
        Some(value as i64)
    }

    // ⌊cost / 2^shift⌋ computed in `i128` so `i64::MIN` never overflows.
    fn floor_div_pow2(cost: i64, shift: i32) -> Option<i64> {
        let shift = u32::try_from(shift).ok()?;
        if shift >= 127 {
            return Some(if cost < 0 { -1 } else { 0 });
        }
        i64::try_from(i128::from(cost) >> shift).ok()
    }

    // ⌈cost / 2^shift⌉ computed in `i128` so `i64::MIN` never overflows or flips sign.
    fn ceil_div_pow2(cost: i64, shift: i32) -> Option<i64> {
        let shift = u32::try_from(shift).ok()?;
        if shift >= 127 {
            return Some(if cost > 0 { 1 } else { 0 });
        }
        let widened = i128::from(cost);
        i64::try_from(-((-widened) >> shift)).ok()
    }

    // ⌈log₂ v⌉ of a positive finite value, from its exponent bits and whether any mantissa bit
    // is set.
    fn ceil_log2(value: f64) -> i32 {
        let bits = value.to_bits();
        let biased = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
        let fraction = bits & ((1_u64 << 52) - 1);
        let floor = biased - 1023;
        if fraction == 0 { floor } else { floor + 1 }
    }
}

// The box offsets still to try, as powers of two on the first box, and the pivots every try
// together may still take.
#[derive(Clone, Copy, Debug)]
struct Tries {
    left: u64,
}

struct TryStep<T> {
    ending: Ending,
    budget_exhausted: bool,
    found: Option<T>,
    taken: u64,
}

impl<T> TryStep<T> {
    // A try that ended before its engine took a pivot.
    fn stopped(ending: Ending, budget_exhausted: bool) -> TryStep<T> {
        TryStep {
            ending,
            budget_exhausted,
            found: None,
            taken: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TryOutcome<T> {
    Found(T),
    Declined,
    BudgetExhausted,
}

#[derive(Clone, Debug)]
enum AuxiliaryOutcome {
    Found(Point),
    Declined,
    BudgetExhausted,
}

impl Tries {
    // The first box, then 2^6 tighter, then 2^6 looser.
    const OFFSETS: [i32; 3] = [0, -6, 6];

    fn new(pivots: u64) -> Tries {
        Tries { left: pivots }
    }

    // Runs `once` at each box offset in turn with the pivots left, while any are left; `once`
    // gives how its try ended, whether the frame budget expired, what it found and the pivots
    // it took. The first point found is the answer; a budget exhaustion or an end that
    // `Ending::retries` does not name stops the tries immediately.
    fn run<T>(mut self, mut once: impl FnMut(i32, u64) -> TryStep<T>) -> TryOutcome<T> {
        for offset in Tries::OFFSETS {
            if self.left == 0 {
                break;
            }
            let step = once(offset, self.left);
            self.left = self.left.saturating_sub(step.taken);
            if let Some(found) = step.found {
                return TryOutcome::Found(found);
            }
            if step.budget_exhausted {
                return TryOutcome::BudgetExhausted;
            }
            if !step.ending.retries() {
                return TryOutcome::Declined;
            }
        }
        TryOutcome::Declined
    }
}

// How one try of the auxiliary LP ended: at an optimum, in numerical trouble, infeasible within
// its box, on its pivot cap, with no LP built for its box, or otherwise (an error or a cutoff it
// never asks for).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ending {
    Found,
    Numerical,
    Infeasible,
    Capped,
    Unbuilt,
    Failed,
}

impl Ending {
    fn of(solved: &Result<solve::Outcome<'_>, solve::Error>) -> Ending {
        match solved {
            Ok(solve::Outcome::Optimal(_)) => Ending::Found,
            Ok(solve::Outcome::Infeasible(_)) => Ending::Infeasible,
            Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Budget,
                ..
            })) => Ending::Capped,
            Ok(solve::Outcome::Unsolved(solve::Unsolved {
                cause: solve::Cause::Numerical(_),
                ..
            })) => Ending::Numerical,
            Ok(
                solve::Outcome::Cutoff(_)
                | solve::Outcome::Unsolved(solve::Unsolved {
                    cause: solve::Cause::Cancelled,
                    ..
                }),
            )
            | Err(_) => Ending::Failed,
        }
    }

    // Whether the next box is tried: after a box too tight, a try's cap or a box with no LP. A
    // point found needs no other, and trouble or a failure would only cost the same again.
    fn retries(self) -> bool {
        matches!(self, Ending::Infeasible | Ending::Capped | Ending::Unbuilt)
    }
}

#[cfg(test)]
mod tests {
    use crate::{session, solve};

    fn unsolved(cause: solve::Cause) -> Result<solve::Outcome<'static>, solve::Error> {
        Ok(solve::Outcome::Unsolved(solve::Unsolved {
            cause,
            bound: None,
        }))
    }

    // A try that ends in numerical trouble of any kind is the last one; one capped by its pivots is
    // tried again at the next box; an error stops the tries too.
    #[test]
    fn a_numerical_end_stops_the_tries_and_a_capped_one_does_not() {
        for trouble in [
            solve::Trouble::Singular,
            solve::Trouble::PivotInstability,
            solve::Trouble::Residual,
            solve::Trouble::Cleanup,
            solve::Trouble::Certificate,
            solve::Trouble::Vertex,
            solve::Trouble::Dual,
        ] {
            let ending = super::Ending::of(&unsolved(solve::Cause::Numerical(trouble)));
            assert_eq!(ending, super::Ending::Numerical);
            assert!(!ending.retries());
        }

        let capped = super::Ending::of(&unsolved(solve::Cause::Budget));
        assert_eq!(capped, super::Ending::Capped);
        assert!(capped.retries());

        let failed = super::Ending::of(&Err(solve::Error::Invariant(session::InvariantError {
            at: &"test",
        })));
        assert_eq!(failed, super::Ending::Failed);
        assert!(!failed.retries());
    }

    // Only a box too tight, a cap or a box with no LP built leaves the next box something to find;
    // a point found ends the tries.
    #[test]
    fn only_a_box_or_cap_end_tries_the_next_box() {
        let retried: Vec<super::Ending> = [
            super::Ending::Found,
            super::Ending::Numerical,
            super::Ending::Infeasible,
            super::Ending::Capped,
            super::Ending::Unbuilt,
            super::Ending::Failed,
        ]
        .into_iter()
        .filter(|ending| ending.retries())
        .collect();
        assert_eq!(
            retried,
            [
                super::Ending::Infeasible,
                super::Ending::Capped,
                super::Ending::Unbuilt,
            ]
        );
    }

    // Runs the tries over `endings` in turn, each taking `taken` pivots and finding a point only
    // where it ends `Found`; gives the answer and the offsets and allowances each try saw.
    fn run(pivots: u64, endings: &[super::Ending], taken: u64) -> (Option<i32>, Vec<(i32, u64)>) {
        let mut seen = Vec::new();
        let mut next = endings.iter();
        let found = match super::Tries::new(pivots).run(|offset, left| {
            seen.push((offset, left));
            let ending = *next.next().unwrap();
            super::TryStep {
                ending,
                budget_exhausted: false,
                found: (ending == super::Ending::Found).then_some(offset),
                taken,
            }
        }) {
            super::TryOutcome::Found(offset) => Some(offset),
            super::TryOutcome::Declined | super::TryOutcome::BudgetExhausted => None,
        };
        (found, seen)
    }

    // A first try that ends in numerical trouble is the only one: no second box is solved.
    #[test]
    fn a_numerical_end_is_the_last_try() {
        let (found, seen) = run(
            100,
            &[
                super::Ending::Numerical,
                super::Ending::Found,
                super::Ending::Found,
            ],
            10,
        );
        assert_eq!(found, None);
        assert_eq!(seen, [(0, 100)]);
        let (found, seen) = run(
            100,
            &[
                super::Ending::Capped,
                super::Ending::Numerical,
                super::Ending::Found,
            ],
            10,
        );
        assert_eq!(found, None);
        assert_eq!(seen, [(0, 100), (-6, 90)]);
        let (found, seen) = run(100, &[super::Ending::Failed, super::Ending::Found], 10);
        assert_eq!(found, None);
        assert_eq!(seen, [(0, 100)]);
    }

    // A box too tight, a cap or a box with no LP tries the next box, tighter then looser, under
    // what the earlier tries left of the allowance; a point found ends the tries.
    #[test]
    fn a_box_or_cap_end_tries_the_next_box_within_the_pivots_left() {
        let (found, seen) = run(
            100,
            &[
                super::Ending::Infeasible,
                super::Ending::Unbuilt,
                super::Ending::Found,
            ],
            10,
        );
        assert_eq!(found, Some(6));
        assert_eq!(seen, [(0, 100), (-6, 90), (6, 80)]);
        let (found, seen) = run(100, &[super::Ending::Found], 10);
        assert_eq!(found, Some(0));
        assert_eq!(seen, [(0, 100)]);
        let (found, seen) = run(
            15,
            &[
                super::Ending::Capped,
                super::Ending::Capped,
                super::Ending::Found,
            ],
            10,
        );
        assert_eq!(found, None);
        assert_eq!(seen, [(0, 15), (-6, 5)]);
        let (found, seen) = run(0, &[super::Ending::Found], 10);
        assert_eq!(found, None);
        assert!(seen.is_empty());
    }

    #[test]
    fn tries_run_stops_immediately_on_budget_exhaustion() {
        for ending in [
            super::Ending::Capped,
            super::Ending::Infeasible,
            super::Ending::Unbuilt,
        ] {
            let mut seen = Vec::new();
            let outcome = super::Tries::new(100).run(|offset, left| {
                seen.push((offset, left));
                super::TryStep {
                    ending,
                    budget_exhausted: true,
                    found: None::<i32>,
                    taken: 10,
                }
            });
            assert_eq!(outcome, super::TryOutcome::BudgetExhausted);
            assert_eq!(seen, [(0, 100)]);
        }
    }

    #[test]
    fn replace_objective_clears_cached_root_interior() {
        use std::sync::Arc;

        use crate::bound::shift;
        use crate::model::{builder, fixture, row};
        use crate::policy;

        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x, 1)]), row::Range::AtLeast(2))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1)])).unwrap();
        let mut sess = session::Session::new(Arc::new(b.build()), policy::SimplexPolicy::default());
        let obj_id = sess.body.state.costs().objective();
        sess.proofs.root.found = Some(super::CachedInterior {
            objective: obj_id,
            result: Err(shift::Declined::Unverified),
        });
        assert!(sess.proofs.root.found.is_some());
        sess.replace_objective(fixture::terms([(x, 3)])).unwrap();
        assert!(sess.proofs.root.found.is_none());
        assert!(sess.proofs.root.last.is_none());
    }

    #[test]
    fn shift_helpers_handle_i64_min_without_overflow_or_sign_flip() {
        assert_eq!(super::Auxiliary::ceil_div_pow2(i64::MIN, 0), Some(i64::MIN));
        assert_eq!(
            super::Auxiliary::ceil_div_pow2(i64::MIN, 1),
            Some(-(1_i64 << 62))
        );
        assert_eq!(
            super::Auxiliary::ceil_div_pow2(i64::MIN, 2),
            Some(-(1_i64 << 61))
        );
        assert_eq!(super::Auxiliary::ceil_div_pow2(i64::MIN, 63), Some(-1));
        assert_eq!(super::Auxiliary::ceil_div_pow2(i64::MIN, 127), Some(0));
        assert_eq!(
            super::Auxiliary::ceil_div_pow2(i64::MIN + 1, 1),
            Some(-(1_i64 << 62) + 1)
        );
        assert_eq!(
            super::Auxiliary::floor_div_pow2(i64::MIN, 1),
            Some(-(1_i64 << 62))
        );
        assert_eq!(super::Auxiliary::floor_div_pow2(i64::MIN, 127), Some(-1));
        assert_eq!(super::Auxiliary::ceil_div_pow2(3, 1), Some(2));
        assert_eq!(super::Auxiliary::ceil_div_pow2(-3, 1), Some(-1));
        assert_eq!(super::Auxiliary::floor_div_pow2(3, 1), Some(1));
        assert_eq!(super::Auxiliary::floor_div_pow2(-3, 1), Some(-2));
        assert_eq!(super::Auxiliary::checked_i64(f64::INFINITY), None);
        assert_eq!(super::Auxiliary::checked_i64(f64::NAN), None);
        assert_eq!(
            super::Auxiliary::checked_i64(i64::MIN as f64),
            Some(i64::MIN)
        );
        assert_eq!(super::Auxiliary::checked_i64(-(i64::MIN as f64)), None);
    }

    #[test]
    fn auxiliary_build_handles_i64_min_cost_and_rejects_non_finite_largest() {
        use milp_core::clock;
        use milp_core::index::Key as _;

        use crate::counter::{self, diagnostics};
        use crate::model::{builder, fixture, row};

        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x, 1)]), row::Range::Equal(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1)])).unwrap();
        let model = b.build();

        // Lower-steering column (x >= 0, no upper bound) builds Range::AtLeast(ceil(cost / 2^shift)).
        let mut lb = builder::Builder::new();
        let lx = lb
            .steered(
                crate::model::column::Bounds::new(0, 10).unwrap(),
                crate::model::column::Steering::of(
                    crate::model::column::SideRole::from_steering(true),
                    crate::model::column::SideRole::from_steering(false),
                ),
            )
            .unwrap();
        lb.row(fixture::terms([(lx, 1)]), row::Range::Equal(0))
            .unwrap();
        let (lb, _) = lb.objective(fixture::terms([(lx, 1)])).unwrap();
        let lower_model = lb.build();

        // With exponent 63 -> shift 17, ceil(i64::MIN / 2^17) == -2^46, unclipped by BOUND_LIMIT.
        let built =
            super::Auxiliary::build(&lower_model, &[false], &[i64::MIN], (63, 1.0)).unwrap();
        let row_range = built
            .model
            .ranges()
            .get(crate::slot::Row::from_slot(0))
            .unwrap();
        assert_eq!(row_range.lower(), -(1_i64 << 46));
        assert!(row_range.upper() > 0);

        // Non-finite largest and overflowing row_margin are declined cleanly.
        assert!(super::Auxiliary::build(&model, &[false], &[1], (47, f64::INFINITY)).is_none());
        assert!(super::Auxiliary::build(&model, &[false], &[1], (47, f64::NAN)).is_none());
        assert!(super::Auxiliary::build(&model, &[false], &[1], (90, 1e100)).is_none());

        let mut counters = counter::Counters::default();
        let mut effort = crate::bound::effort::Effort::default();
        let mut clock =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = diagnostics::Diagnostics::default();
        let outcome = super::Auxiliary::solve(
            &model,
            &[false],
            (&[(crate::slot::Var::from_slot(0), i64::MIN)], f64::INFINITY),
            solve::Pivots::new(100),
            (&mut counters, &mut effort),
            &mut clock,
        );
        assert!(matches!(outcome, super::AuxiliaryOutcome::Declined));
    }
}
