//! Project-and-shift for a safe dual bound.
//!
//! No exact basis solve: the auxiliary LP's duals are rounded as every bound's multipliers are, R* recomputed exactly, only the columns free on both sides projected with the correction's peeling and dense kernel in 3,584-bit integers, every sign and strict margin checked in integers (failing points refused, never repaired), λ exact over one common denominator of y′ and y*, every sign checked again after the step, and the bound exact or floored onto a dyadic grid in place of arbitrary precision.
//!
//! # References
//!
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

use std::cmp::Ordering;

use milp_exact::integer::Integer as _;
use milp_exact::{integer, value, vast, wide};

use crate::bound::{correction, effort, evaluation, kernel, multiplier, peeling};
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
            .filter(|(_, steering)| steering.lower.is_steering() && steering.upper.is_steering())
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
    fn strict(&self, model: &model::Model, barred: &[bool], effort: &mut effort::Effort) -> bool {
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
        let columns =
            reduced
                .iter()
                .zip(model.column_steering().values())
                .all(|(value, steering)| match (steering.lower, steering.upper) {
                    (column::SideRole::Steering, column::SideRole::Steering) => {
                        *value == vast::Vast::ZERO
                    }
                    (lower, upper) => Interior::kept(*value, lower, upper),
                });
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

    use crate::bound::{correction, effort, shift};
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
            value::Value::lowest(total, kept.exponent(), kept.combination().denominator()).unwrap();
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
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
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
