//! Exact non-dyadic row multipliers from free-column correction or root-bound shifting.
//!
//! No projection over a fixed basis: δ solves R_j − Σ_i a_ij δ_i = 0 only on the columns whose rounded R_j picks a steering side (and those free on both sides), over rows chosen from those columns' sparsity alone (`bound/peeling.rs`), so the deferred bound equals the eager one; no interior shift; a δ that makes another multiplier or reduced cost pick a steering side bars that row or adds that column and is solved again, at most 1,024 rounds (each round that does not hold adds a column or bars a row) and 2^24 kernel entry updates over all rounds of one run, a run past it refused for its kernels' work and left to a caller's shift; no correction found gives no bound, never a wrong one.
//!
//! # References
//!
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

use milp_exact::{integer, value, vast, wide};

use crate::bound::{effort, evaluation, kernel};
use crate::index::{self, Key as _};
use crate::model::{self, column, row};
use crate::{slot, state};

/// Exact non-zero row multipliers in model units behind a corrected or shifted safe dual bound.
///
/// Each [`value::Value`] is individually reduced to lowest terms. Returned by
/// [`crate::solve::solution::View::safe_correction`], [`crate::session::Session::correction`],
/// [`crate::session::Session::safe_bound_corrected`], and [`crate::session::Session::root_multipliers`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Correction {
    multipliers: Vec<(row::Id, value::Value)>,
    moved: u32,
}

impl Correction {
    pub(crate) fn new(multipliers: Vec<(row::Id, value::Value)>, moved: u32) -> Correction {
        Correction { multipliers, moved }
    }

    /// Returns the non-zero `(row, multiplier)` pairs in ascending [`row::Id`] order.
    pub fn multipliers(&self) -> &[(row::Id, value::Value)] {
        &self.multipliers
    }

    /// Returns the number of rows whose multipliers were adjusted by the correction or shift.
    pub fn moved(&self) -> u32 {
        self.moved
    }
}

// Corrects rounded multipliers Y whose reduced costs pick a steering side: it finds δ with
// R_j − Σ_i a_ij δ_i = 0 on every such column j and on every column free on both sides, from the
// model's rows and columns alone, so the deferred and eager bounds agree. A δ that makes another
// multiplier or reduced cost pick a steering side bars that row from moving or adds that column,
// and the system is solved again. A round that ends without a fixed point lists a column or bars
// a row it had not, so the rounds end within one more than the columns and rows they can add;
// a model that needs more than ROUNDS of them, or whose kernels together need more than
// KERNEL_WORK entry updates, gets no bound. No bound comes where no such δ is found. The rounds
// run in any checked integer; each run takes its own KERNEL_WORK. Whatever a run ends with, its
// work stays counted in the caller's effort, and a run given up for its kernels' work leaves the
// reading to a caller's shift.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Corrector;

// For rounded multipliers Y and reduced costs R over 2^E, and a correction δ over the least
// common denominator D of its entries, with M = δ·D: the corrected multipliers Y' = Y·D + M and
// reduced costs R' = R·D − Aᵀ M, both over 2^E·D. R' = 2^E·D·c − Aᵀ Y' holds by construction,
// so Σ_i min(Y'_i L_i, Y'_i U_i) + Σ_j min(R'_j l_j, R'_j u_j) over 2^E·D is a bound by weak
// duality wherever neither side picks a steering side. Each step counts what it did in the
// caller's effort as it goes: the values it brings to lowest terms as fraction operations, the
// entries it multiplies or adds as integer ones, the signs it scans as scanned entries.
#[derive(Clone, Debug)]
pub(crate) struct Corrected<I> {
    denominator: I,
    multipliers: Vec<I>,
    reduced: Vec<I>,
    moved: Vec<slot::Row>,
}

impl Corrector {
    // One steering column picking its side per round is the slowest growth, and a chain of them
    // took 69 rounds on a measured LP; the cap only stops a model with more such columns and
    // rows than this from spending more passes on its correction.
    const ROUNDS: u32 = 1024;

    // Total dense-kernel entry updates across all rounds of one correction run (twice one largest
    // kernel), preventing runaway work on uncorrectable systems so the caller's shift can handle
    // them instead.
    const KERNEL_WORK: u64 = 2 * kernel::LARGEST;

    // Runs the 384-bit correction first, and where that run is refused for anything but a steering
    // side picked again after torn solves that all stayed in range, runs the wide pass in the
    // correction-only 3,584-bit integer.
    pub(crate) fn bound(
        evaluation: &evaluation::Evaluation,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        steering: &index::Vec<slot::Var, column::Steering>,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<(value::Value, Option<Correction>, Option<listing::Widened>)> {
        let (scaled, reduced, common) = evaluation.parts();
        let held = match Corrector::correct_with_budget::<wide::Wide>(
            model,
            (rows, steering),
            (scaled, reduced),
            effort,
            budget,
        ) {
            Attempt::Held(corrected) => corrected
                .bound(model, boxes, common, effort)
                .map(|(value, correction)| (value, Some(correction), None)),
            Attempt::Steering => return None,
            Attempt::Refused => None,
        };
        if held.is_some() {
            return held;
        }
        if budget.is_some()
            && (effort.refusal() == Some(effort::Refusal::Allowance)
                || budget.is_some_and(|b| b.exceeded(model.pass(), effort)))
        {
            effort.refuse(effort::Refusal::Allowance);
            return None;
        }
        Widening::bound_with_budget(evaluation, model, (boxes, rows), steering, effort, budget)
    }

    // `scaled` and `reduced` are Y and R over 2^common; deactivated rows never move, since their
    // boxes come from the column boxes and may rest on a steering side the range does not mark.
    // `steering` holds each column's sides that steer in force over the reading's boxes.
    fn correct_with_budget<I: integer::Integer>(
        model: &model::Model,
        (rows, steering): (
            &state::domain::Rows,
            &index::Vec<slot::Var, column::Steering>,
        ),
        (scaled, reduced): (
            &index::Vec<slot::Row, i128>,
            &index::Vec<slot::Var, wide::Wide>,
        ),
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Attempt<I> {
        Corrector::rounds(model, (rows, steering), (scaled, reduced), effort, budget)
            .unwrap_or(Attempt::Refused)
    }

    fn rounds<I: integer::Integer>(
        model: &model::Model,
        (rows, steering): (
            &state::domain::Rows,
            &index::Vec<slot::Var, column::Steering>,
        ),
        (scaled, reduced): (
            &index::Vec<slot::Row, i128>,
            &index::Vec<slot::Var, wide::Wide>,
        ),
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<Attempt<I>> {
        let model_pass = model.pass();
        if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
            effort.refuse(effort::Refusal::Allowance);
            return None;
        }
        effort.scanned(u64::from(model.columns()).saturating_add(u64::from(model.rows())));
        let mut equations: Vec<bool> = reduced
            .values()
            .iter()
            .zip(steering.values())
            .map(|(value, steering)| {
                steering.picked(value.signum())
                    || (steering.lower.is_steering() && steering.upper.is_steering())
            })
            .collect();
        let mut barred: Vec<bool> = model
            .ranges()
            .iter()
            .map(|(row, range)| {
                let steering = range.steering();
                rows.deactivated(row)
                    || (steering.lower.is_steering() && steering.upper.is_steering())
            })
            .collect();

        let mut allowance = Corrector::KERNEL_WORK;
        // Whether a round's torn solve left the range: a wider integer may keep it, so a
        // steering side picked again after it is a refusal for the range, not the same at any
        // width.
        let mut unread = false;
        for _ in 0..Corrector::ROUNDS {
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            effort.scanned(u64::from(model.columns()));
            let listed: Vec<u32> = (0_u32..)
                .zip(&equations)
                .filter(|(_, listed)| **listed)
                .map(|(column, _)| column)
                .collect();
            let round_start_cap = budget.map_or(allowance, |b| {
                allowance.min(b.kernel_allowance::<I>(model_pass, effort))
            });
            let mut round_cap = round_start_cap;
            let (deltas, torn) = peeling::Peeling::<I>::new_with_budget(
                model,
                &listed,
                &barred,
                (reduced, &mut *effort),
                (model_pass, budget),
            )?
            .solve_with_budget((&mut round_cap, &mut *effort), (model_pass, budget))?;
            allowance = allowance.saturating_sub(round_start_cap.saturating_sub(round_cap));
            if budget.is_some()
                && (effort.refusal() == Some(effort::Refusal::Allowance)
                    || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
            {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            unread |= torn == peeling::Torn::Unread;
            let candidate = Corrected::new(model, scaled, reduced, &deltas, effort)?;
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }

            let mut changed = false;
            for row in candidate.picked_rows(model, effort)? {
                *barred.get_mut(row.slot())? = true;
                changed = true;
            }
            for column in candidate.picked_columns(steering, effort) {
                let listed = equations.get_mut(usize::try_from(column).ok()?)?;
                // A column of the system still picks a steering side: the solve did not hold.
                if *listed {
                    if unread {
                        return Some(Attempt::Refused);
                    }
                    effort.refuse(effort::Refusal::Steering);
                    return Some(Attempt::Steering);
                }
                *listed = true;
                changed = true;
            }
            if !changed {
                return Some(Attempt::Held(candidate));
            }
        }
        effort.refuse(effort::Refusal::Rounds);
        None
    }
}

impl<I: integer::Integer> Corrected<I> {
    pub(crate) fn new(
        model: &model::Model,
        scaled: &index::Vec<slot::Row, i128>,
        reduced: &index::Vec<slot::Var, wide::Wide>,
        deltas: &[(slot::Row, integer::Fraction<I>)],
        effort: &mut effort::Effort,
    ) -> Option<Corrected<I>> {
        // The common denominator and each delta's share of it are fraction operations; every
        // multiplier and reduced cost scaled to it and every entry a moved row changes, integer
        // ones.
        effort.fraction::<I>(effort::Effort::count(deltas.len().saturating_mul(2)));
        effort.integer::<I>(effort::Effort::count(
            scaled.values().len().saturating_add(reduced.values().len()),
        ));
        let mut denominator = I::ONE;
        for (_, delta) in deltas {
            let common = denominator.gcd(&delta.denominator())?;
            denominator = denominator
                .checked_mul(&integer::Division::exact(&delta.denominator(), &common)?)?;
        }

        let mut multipliers = scaled
            .values()
            .iter()
            .map(|&value| I::from_i128(value).checked_mul(&denominator))
            .collect::<Option<Vec<I>>>()?;
        let mut corrected = reduced
            .values()
            .iter()
            .map(|&value| I::from_wide(value).checked_mul(&denominator))
            .collect::<Option<Vec<I>>>()?;
        for &(row, delta) in deltas {
            let moved = delta.numerator().checked_mul(&integer::Division::exact(
                &denominator,
                &delta.denominator(),
            )?)?;
            let multiplier = multipliers.get_mut(row.slot())?;
            *multiplier = multiplier.checked_add(&moved)?;
            effort.integer::<I>(1);
            for (var, value) in model.by_row().line(u32::try_from(row.slot()).ok()?)? {
                effort.integer::<I>(1);
                let reduced = corrected.get_mut(var.slot())?;
                *reduced = reduced.checked_sub(&moved.checked_mul_i128(i128::from(value))?)?;
            }
        }

        Some(Corrected {
            denominator,
            multipliers,
            reduced: corrected,
            moved: deltas.iter().map(|&(row, _)| row).collect(),
        })
    }

    // Multipliers and reduced costs already over one denominator, which no correction moved.
    pub(crate) fn whole(denominator: I, multipliers: Vec<I>, reduced: Vec<I>) -> Corrected<I> {
        Corrected {
            denominator,
            multipliers,
            reduced,
            moved: Vec::new(),
        }
    }

    // Y' by row and R' by column, over 2^E·D.
    pub(crate) fn multipliers(&self) -> &[I] {
        &self.multipliers
    }

    pub(crate) fn reduced(&self) -> &[I] {
        &self.reduced
    }

    // Σ_i min(Y'_i L_i, Y'_i U_i) + Σ_j min(R'_j l_j, R'_j u_j) over the boxes, logicals after
    // the structurals: the bound times 2^E·D; none where the sum leaves the range.
    pub(crate) fn total(
        &self,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        effort: &mut effort::Effort,
    ) -> Option<I> {
        effort.integer::<I>(effort::Effort::count(
            self.multipliers.len().saturating_add(self.reduced.len()),
        ));
        let columns = usize::try_from(model.columns()).ok()?;
        let (structurals, logicals) = boxes.values().split_at_checked(columns)?;
        let mut total = I::ZERO;
        for (value, &bounds) in self
            .multipliers
            .iter()
            .zip(logicals)
            .chain(self.reduced.iter().zip(structurals))
        {
            total = total.checked_add(&Corrected::term(value, bounds)?)?;
        }
        Some(total)
    }

    // D, the common denominator of the correction.
    pub(crate) fn denominator(&self) -> I {
        self.denominator
    }

    // D, Y' by row and the number of rows the correction moved, the reduced costs dropped.
    pub(crate) fn into_multipliers(self) -> (I, Vec<I>, usize) {
        (self.denominator, self.multipliers, self.moved.len())
    }

    // The nonzero multipliers as values; none where one leaves 384 bits or the exponent 16.
    pub(crate) fn correction(
        &self,
        common: u16,
        effort: &mut effort::Effort,
    ) -> Option<Correction> {
        effort.scanned(effort::Effort::count(self.multipliers.len()));
        let mut multipliers = Vec::new();
        for (slot, &multiplier) in (0_u32..).zip(&self.multipliers) {
            if multiplier != I::ZERO {
                effort.fraction::<I>(1);
                multipliers.push((
                    row::Id::new(slot),
                    value::Value::lowest(multiplier, common, self.denominator)?,
                ));
            }
        }
        let moved = u32::try_from(self.moved.len()).ok()?;
        Some(Correction::new(multipliers, moved))
    }

    // The bound over the boxes with the multipliers behind it, each value in lowest terms; none
    // where a part leaves the integer's range, or a value 384 bits or the exponent 16 bits.
    fn bound(
        &self,
        model: &model::Model,
        boxes: &index::Vec<slot::Var, column::Bounds>,
        common: u16,
        effort: &mut effort::Effort,
    ) -> Option<(value::Value, Correction)> {
        let total = self.total(model, boxes, effort)?;
        effort.fraction::<I>(1);
        let value = value::Value::lowest(total, common, self.denominator)?;
        Some((value, self.correction(common, effort)?))
    }

    // The moved rows whose multiplier now picks a steering side of their range.
    fn picked_rows(
        &self,
        model: &model::Model,
        effort: &mut effort::Effort,
    ) -> Option<Vec<slot::Row>> {
        effort.scanned(effort::Effort::count(self.moved.len()));
        let mut picked = Vec::new();
        for &row in &self.moved {
            let sign = self.multipliers.get(row.slot())?.signum();
            if model.ranges().get(row)?.steering().picked(sign) {
                picked.push(row);
            }
        }
        Some(picked)
    }

    // The columns whose reduced cost now picks a side of their box that steers in force, from
    // each column's sides in force in `steering`.
    fn picked_columns(
        &self,
        steering: &index::Vec<slot::Var, column::Steering>,
        effort: &mut effort::Effort,
    ) -> Vec<u32> {
        effort.scanned(effort::Effort::count(self.reduced.len()));
        (0_u32..)
            .zip(self.reduced.iter().zip(steering.values()))
            .filter(|(_, (reduced, steering))| steering.picked(reduced.signum()))
            .map(|(column, _)| column)
            .collect()
    }

    // min(v·lower, v·upper).
    fn term(value: &I, bounds: column::Bounds) -> Option<I> {
        let bound = if value.is_negative() {
            bounds.upper()
        } else {
            bounds.lower()
        };
        value.checked_mul_i128(i128::from(bound))
    }
}

// What a run of the correction's rounds gave: corrected multipliers and reduced costs on which
// no steering side is picked, a column of the system that still picks one after rounds whose
// torn solves all ran within the range (the same at any width), or a refusal for the integer's
// range (a steering side picked again after a torn solve that left it among them), a
// contradiction, the size or work caps, or the rounds.
#[derive(Clone, Debug)]
enum Attempt<I> {
    Held(Corrected<I>),
    Steering,
    Refused,
}

// The correction-only wide pass. Its bound rests on rows and column boxes as the 384-bit one
// does: Y' = Y·D + M and R' = 2^E·D·c − Aᵀ Y' exactly, the bound Σ min(Y'L, Y'U) +
// Σ min(R'l, R'u) over sides no steering picks. Where that value fits 384 bits it is the bound
// itself. Where it does not, Y is first re-rounded toward zero onto a coarser grid, whose smaller
// R needs smaller minors, and corrected again in 384 bits; failing that, the wide value is
// floored onto the finest dyadic grid a 384-bit value holds, which only lowers a lower bound.
// A fine-grid bound hands out its multipliers as values where each fits one; else, and for a
// floored bound, whose list proves the exact value it lies below, the multipliers it was read
// from are kept as built, the reduced costs dropped, for a caller that asks for its list.
// Every pass and retry counts its work in the caller's effort, whatever it ends with. A pass that
// gives no bound leaves its cause in the effort: the last exit the fine grid's wide rounds
// refused, or the width where none was refused or the wide value would not carry.
#[derive(Clone, Copy, Debug)]
struct Widening;

impl Widening {
    // The coarser grids tried, in halvings of Y's grid.
    const COARSER: [u16; 2] = [8, 16];

    fn bound_with_budget(
        evaluation: &evaluation::Evaluation,
        model: &model::Model,
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        steering: &index::Vec<slot::Var, column::Steering>,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<(value::Value, Option<Correction>, Option<listing::Widened>)> {
        let model_pass = model.pass();
        if budget.is_some()
            && (effort.refusal() == Some(effort::Refusal::Allowance)
                || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
        {
            effort.refuse(effort::Refusal::Allowance);
            return None;
        }
        let (scaled, reduced, common) = evaluation.parts();
        effort.unrefused();
        let corrected = match Corrector::correct_with_budget::<vast::Vast>(
            model,
            (rows, steering),
            (scaled, reduced),
            effort,
            budget,
        ) {
            Attempt::Held(corrected) => corrected,
            Attempt::Steering => return None,
            Attempt::Refused => return Widening::refused(effort),
        };
        let Some(total) = corrected.total(model, boxes, effort) else {
            effort.refuse(effort::Refusal::Width);
            return None;
        };
        effort.fraction::<vast::Vast>(1);
        if let Some(value) = value::Value::lowest(total, common, corrected.denominator()) {
            // The list's values are read as they always were, so the effort is the same either
            // way; only where one leaves 384 bits are the multipliers themselves kept, moved, not
            // copied, the reduced costs dropped, and nothing more computed.
            return Some(match corrected.correction(common, effort) {
                Some(correction) => (value, Some(correction), None),
                None => (value, None, Some(listing::Widened::new(corrected, common))),
            });
        }

        for shift in Widening::COARSER {
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let Some(grid) = evaluation.coarser(model, shift, effort) else {
                continue;
            };
            let Attempt::Held(corrected) = Corrector::correct_with_budget::<wide::Wide>(
                model,
                (rows, steering),
                (&grid.scaled, &grid.reduced),
                effort,
                budget,
            ) else {
                if budget.is_some()
                    && (effort.refusal() == Some(effort::Refusal::Allowance)
                        || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
                {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                continue;
            };
            if let Some((value, correction)) = corrected.bound(model, boxes, grid.exponent, effort)
            {
                return Some((value, Some(correction), None));
            }
        }
        effort.fraction::<vast::Vast>(1);
        let floored = value::Value::floored(total, common, corrected.denominator());
        if floored.is_none() {
            effort.refuse(effort::Refusal::Width);
        }
        floored.map(|value| (value, None, Some(listing::Widened::new(corrected, common))))
    }

    // No bound from a pass the wide rounds refused: its last exit stands as the cause, or the
    // width where no exit set one, an exact step having left the range.
    fn refused(
        effort: &mut effort::Effort,
    ) -> Option<(value::Value, Option<Correction>, Option<listing::Widened>)> {
        if effort.refusal().is_none() {
            effort.refuse(effort::Refusal::Width);
        }
        None
    }
}

/// Multi-limb exact multiplier listings for wide-precision corrected safe bounds.
///
/// Keep the wide pass's multipliers where its bound has no 384-bit list, its value floored or a multiplier past 384 bits, and hand them out as limbs only when asked, because a caller that never asks must compute nothing new while one writing a proof needs every multiplier and the engine takes no big-integer dependency.
pub mod listing {
    use std::cmp::Ordering;
    use std::sync::Arc;

    use milp_exact::integer::{self, Integer as _};
    use milp_exact::vast;

    use crate::bound::correction;
    use crate::model::row;

    /// Exact multi-limb row multipliers in model units from a wide-precision free-column correction.
    ///
    /// Returned by [`crate::solve::solution::View::safe_wide_correction`] and
    /// [`crate::session::Session::wide_correction`] when a wide correction succeeded but its
    /// multipliers or exact bound exceeded 384-bit [`milp_exact::value::Value`] limits (for a floored
    /// bound, the listing proves the exact value lying at or above the floored value).
    ///
    /// All entries share one odd positive denominator and one binary exponent, reduced to lowest
    /// terms as a whole.
    #[must_use]
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Listing {
        multipliers: Vec<(row::Id, Entry)>,
        moved: u32,
    }

    impl Listing {
        /// Returns the non-zero `(row, multiplier)` entries in ascending [`row::Id`] order.
        pub fn multipliers(&self) -> &[(row::Id, Entry)] {
            &self.multipliers
        }

        /// Returns the number of rows whose multipliers were adjusted by the correction.
        pub fn moved(&self) -> u32 {
            self.moved
        }

        fn new(multipliers: Vec<(row::Id, Entry)>, moved: u32) -> Listing {
            Listing { multipliers, moved }
        }
    }

    /// One exact rational multiplier `sign * numerator / (2^exponent * denominator)` represented
    /// in little-endian 64-bit magnitude limbs inside a [`Listing`].
    ///
    /// `denominator` is odd, positive, and shared across every entry in its [`Listing`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Entry {
        sign: Ordering,
        numerator: Vec<u64>,
        exponent: u32,
        denominator: Arc<[u64]>,
    }

    impl Entry {
        /// Returns the sign of the multiplier (`Less` for negative, `Greater` for positive).
        pub fn sign(&self) -> Ordering {
            self.sign
        }

        /// Returns the little-endian 64-bit limbs of `|numerator|`, trimmed to the highest
        /// non-zero limb.
        pub fn numerator(&self) -> &[u64] {
            &self.numerator
        }

        /// Returns the binary exponent `e` in the shared denominator `2^e * denominator`.
        pub fn exponent(&self) -> u32 {
            self.exponent
        }

        /// Returns the little-endian 64-bit limbs of the shared odd positive denominator.
        pub fn denominator(&self) -> &[u64] {
            &self.denominator
        }

        fn new(
            sign: Ordering,
            numerator: Vec<u64>,
            (exponent, denominator): (u32, Arc<[u64]>),
        ) -> Entry {
            Entry {
                sign,
                numerator,
                exponent,
                denominator,
            }
        }
    }

    // The corrected multipliers Y' over 2^E·D the wide pass read a bound from, as built, with D, E
    // and the number of rows the correction moved; the reduced costs are not kept.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Widened {
        denominator: vast::Vast,
        multipliers: Vec<vast::Vast>,
        moved: usize,
        exponent: u16,
    }

    impl Widened {
        pub(crate) fn new(
            combination: correction::Corrected<vast::Vast>,
            exponent: u16,
        ) -> Widened {
            let (denominator, multipliers, moved) = combination.into_multipliers();
            Widened {
                denominator,
                multipliers,
                moved,
                exponent,
            }
        }

        // The nonzero multipliers Y'_i / (2^E·D) over one odd denominator and exponent, the list in
        // lowest terms as a whole: D's factors of two moved into the exponent, the odd common factor
        // of every numerator and D divided out, then the factors of two every numerator shares, as
        // far as the exponent goes. None where D is not positive. Nothing it does is counted.
        pub(crate) fn listing(&self) -> Option<Listing> {
            let denominator = self.denominator;
            if denominator.signum() != Ordering::Greater {
                return None;
            }
            let twos = denominator.trailing_zeros();
            let mut odd = denominator.floor_shr(twos);
            let mut exponent = u32::from(self.exponent).checked_add(twos)?;

            let nonzero: Vec<(row::Id, vast::Vast)> = (0_u32..)
                .zip(&self.multipliers)
                .filter(|(_, multiplier)| multiplier.signum() != Ordering::Equal)
                .map(|(slot, &multiplier)| (row::Id::new(slot), multiplier))
                .collect();
            let mut common = odd;
            for (_, multiplier) in &nonzero {
                common = common.gcd(multiplier)?;
            }
            odd = integer::Division::exact(&odd, &common)?;
            let shared = nonzero
                .iter()
                .map(|(_, multiplier)| multiplier.trailing_zeros())
                .min()
                .unwrap_or(0)
                .min(exponent);
            exponent -= shared;

            let denominator: Arc<[u64]> = Arc::from(odd.magnitude_limbs());
            let multipliers = nonzero
                .into_iter()
                .map(|(row, multiplier)| {
                    let numerator =
                        integer::Division::exact(&multiplier, &common)?.floor_shr(shared);
                    Some((
                        row,
                        Entry::new(
                            numerator.signum(),
                            numerator.magnitude_limbs(),
                            (exponent, Arc::clone(&denominator)),
                        ),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            let moved = u32::try_from(self.moved).ok()?;
            Some(Listing::new(multipliers, moved))
        }
    }
}

/// Solve the correction's system A_Fᵀ δ = R_F by peeling singletons off both sides before a dense kernel, because the free columns' rows are sparse and most such systems are triangular once a spare row may absorb an equation.
pub(super) mod peeling {
    use milp_exact::{integer, wide};

    use crate::bound::correction::peeling_system as system;
    use crate::bound::{effort, kernel};
    use crate::index::{self, Key as _};
    use crate::{counter, model, slot};

    // One equation Σ_i a_ij δ_i = R_j per column j of the system, in the unknowns δ_i of the rows
    // those columns meet that may move. An equation left with one live unknown fixes it from the
    // unknowns already known (forward); an unknown left in one live equation is kept for that
    // equation and solved after everything else in it (backward); what neither peels off is the
    // kernel, solved densely. Every unknown no step chooses is zero. Every step counts its work in
    // the caller's effort as it goes, so an exit keeps what was done: the bookkeeping's entries as
    // scanned ones, the exact arithmetic on the equations by its kind.
    #[derive(Clone, Debug)]
    pub(crate) struct Peeling<I> {
        equations: system::Equations<I>,
        appearances: system::Appearances,
        unknowns: index::Vec<system::UnknownId, system::Unknown>,
        equation_states: index::Vec<system::EquationId, system::EquationState>,
    }

    // How the correction's torn peeling ended: kept, rejected on an equation it fails, or unread
    // because a value, a sum or its kernel left the integer's range or found no solution.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Torn {
        Kept,
        Failed,
        Unread,
    }

    pub(crate) type Deltas<I> = Vec<(slot::Row, integer::Fraction<I>)>;

    impl<I: integer::Integer> Peeling<I> {
        // The system of the columns `equations`, over every row not `barred`, with R_j on the right.
        #[cfg(test)]
        pub(crate) fn new(
            model: &model::Model,
            equations: &[u32],
            barred: &[bool],
            (reduced, effort): (&index::Vec<slot::Var, wide::Wide>, &mut effort::Effort),
        ) -> Option<Peeling<I>> {
            Peeling::new_with_budget(
                model,
                equations,
                barred,
                (reduced, effort),
                (counter::Pass::over(0), None),
            )
        }

        pub(crate) fn new_with_budget(
            model: &model::Model,
            equations: &[u32],
            barred: &[bool],
            (reduced, effort): (&index::Vec<slot::Var, wide::Wide>, &mut effort::Effort),
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<Peeling<I>> {
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let mut unknown_of: Vec<Option<system::UnknownId>> =
                vec![None; usize::try_from(model.rows()).ok()?];
            let mut unknowns: index::Vec<system::UnknownId, system::Unknown> = index::Vec::new();
            let mut starts = vec![0];
            let mut terms = Vec::new();
            let mut rhs = Vec::new();

            for (col_idx, &column) in equations.iter().enumerate() {
                if (col_idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                for (row, coeff) in model.by_column().line(column)? {
                    effort.scanned(1);
                    if *barred.get(row.slot())? {
                        continue;
                    }
                    let slot = unknown_of.get_mut(row.slot())?;
                    let unknown = match *slot {
                        Some(unknown) => unknown,
                        None => {
                            let _ = u32::try_from(unknowns.values().len()).ok()?;
                            let id = unknowns.push(system::Unknown {
                                row,
                                live: 0,
                                state: system::SolveState::Pending,
                            });
                            *slot = Some(id);
                            id
                        }
                    };
                    let entry = unknowns.get_mut(unknown)?;
                    entry.live = entry.live.checked_add(1)?;
                    terms.push(system::Term { unknown, coeff });
                }
                starts.push(terms.len());
                effort.integer::<I>(1);
                rhs.push(integer::Fraction::integer(I::from_wide(
                    *reduced.get(slot::Var::from_slot(column))?,
                )));
            }

            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let equations = system::Equations::new(starts, terms, rhs);
            let appearances = system::Appearances::from_equations(&equations, &unknowns)?;
            let mut equation_states = index::Vec::new();
            for live in equations.lengths()? {
                let _ = u32::try_from(equation_states.values().len()).ok()?;
                equation_states.push(system::EquationState {
                    live,
                    state: system::SolveState::Pending,
                });
            }

            Some(Peeling {
                equations,
                appearances,
                unknowns,
                equation_states,
            })
        }

        // The nonzero δ_i by row, with how the torn solve ended; none where no solution was found or
        // a value leaves the range. Peeling with tears is tried first, and kept only if it satisfies
        // every equation; else the peeling without tears and its dense kernel. An equation every
        // unknown of which another step fixed is not checked on that second path: the caller
        // recomputes every reduced cost. `allowance` bounds the entry updates of both paths' kernels
        // together (`kernel::solve`).
        #[cfg(test)]
        pub(crate) fn solve(
            self,
            (allowance, effort): (&mut u64, &mut effort::Effort),
        ) -> Option<(Deltas<I>, Torn)> {
            self.solve_with_budget((allowance, effort), (counter::Pass::over(0), None))
        }

        pub(crate) fn solve_with_budget(
            self,
            (allowance, effort): (&mut u64, &mut effort::Effort),
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<(Deltas<I>, Torn)> {
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let torn = self.copied(effort).values(
                Tearing::On,
                (allowance, &mut *effort),
                (model_pass, budget),
            );
            if budget.is_some()
                && (effort.refusal() == Some(effort::Refusal::Allowance)
                    || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
            {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let ended = match torn.as_ref().map(|values| {
                self.equations
                    .satisfied_with_budget(values, effort, (model_pass, budget))
            }) {
                Some(Some(true)) => Torn::Kept,
                Some(Some(false)) => Torn::Failed,
                Some(None) | None => Torn::Unread,
            };
            if budget.is_some()
                && (effort.refusal() == Some(effort::Refusal::Allowance)
                    || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
            {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let values = match torn {
                Some(values) if ended == Torn::Kept => values,
                _ => self.copied(effort).values(
                    Tearing::Off,
                    (allowance, effort),
                    (model_pass, budget),
                )?,
            };

            Some((
                self.unknowns
                    .values()
                    .iter()
                    .zip(values.values().iter().copied())
                    .filter(|(_, value)| !value.is_zero())
                    .map(|(unknown, value)| (unknown.row, value))
                    .collect(),
                ended,
            ))
        }

        // A copy to solve on, its copying counted.
        fn copied(&self, effort: &mut effort::Effort) -> Peeling<I> {
            self.equations.copied(effort);
            let lists = self
                .unknowns
                .values()
                .len()
                .saturating_add(self.equation_states.values().len())
                .saturating_mul(2)
                .saturating_add(self.appearances.len());
            effort.scanned(u64::try_from(lists).unwrap_or(u64::MAX));
            self.clone()
        }

        // δ by unknown: the forward steps in order, the kernel, then the backward steps in reverse.
        fn values(
            mut self,
            tearing: Tearing,
            (allowance, effort): (&mut u64, &mut effort::Effort),
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<index::Vec<system::UnknownId, integer::Fraction<I>>> {
            let (forward, backward) = self.peel(tearing, effort, (model_pass, budget))?;
            let mut values = index::Vec::new();
            values.fill(self.unknowns.count(), integer::Fraction::ZERO);

            for (idx, &step) in forward.iter().enumerate() {
                if (idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                *values.get_mut(step.unknown)? = self.equations.fixed(step, &values, effort)?;
            }
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            self.kernel(&mut values, (allowance, effort), (model_pass, budget))?;
            if budget.is_some()
                && (effort.refusal() == Some(effort::Refusal::Allowance)
                    || budget.is_some_and(|b| b.exceeded(model_pass, effort)))
            {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            for (idx, &step) in backward.iter().rev().enumerate() {
                if (idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                *values.get_mut(step.unknown)? = self.equations.fixed(step, &values, effort)?;
            }
            Some(values)
        }

        // The forward and backward steps, in the order they were taken. When neither applies and
        // tears are on, a live unknown is fixed at zero while live unknowns outnumber live
        // equations: the one in the most live equations, the first of equal ones, among those whose
        // equations all keep another live unknown. That leaves a triangular system wherever the
        // spare rows allow one.
        fn peel(
            &mut self,
            tearing: Tearing,
            effort: &mut effort::Effort,
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<(Vec<system::Step>, Vec<system::Step>)> {
            effort.scanned(self.lists());
            let mut forward = Vec::new();
            let mut backward = Vec::new();
            let mut equations: Vec<system::EquationId> = self
                .equation_states
                .iter()
                .filter(|(_, state)| state.live == 1)
                .map(|(equation, _)| equation)
                .collect();
            equations.reverse();
            let mut unknowns: Vec<system::UnknownId> = self
                .unknowns
                .iter()
                .filter(|(_, unknown)| unknown.live == 1)
                .map(|(unknown, _)| unknown)
                .collect();
            unknowns.reverse();

            let mut steps = 0_u32;
            loop {
                if (steps & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                steps = steps.wrapping_add(1);
                effort.scanned(1);
                if let Some(equation) = equations.pop() {
                    let state = self.equation_states.get(equation)?;
                    if state.state.is_solved() || state.live != 1 {
                        continue;
                    }
                    let unknown = self.live_unknowns(equation)?.next()?;
                    self.remove_equation(equation, &mut unknowns, effort)?;
                    self.remove_unknown(unknown, &mut equations, effort)?;
                    forward.push(system::Step { equation, unknown });
                } else if let Some(unknown) = unknowns.pop() {
                    let state = self.unknowns.get(unknown)?;
                    if state.state.is_solved() || state.live != 1 {
                        continue;
                    }
                    let equation = self.live_equations(unknown)?.next()?;
                    let unknown = self.absorbing(equation, effort)?;
                    self.remove_unknown(unknown, &mut equations, effort)?;
                    self.remove_equation(equation, &mut unknowns, effort)?;
                    backward.push(system::Step { equation, unknown });
                } else if let (Tearing::On, Some(unknown)) = (tearing, self.tear(effort)?) {
                    if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                        effort.refuse(effort::Refusal::Allowance);
                        return None;
                    }
                    self.remove_unknown(unknown, &mut equations, effort)?;
                } else {
                    return Some((forward, backward));
                }
            }
        }

        // The unknown to fix at zero, if live unknowns outnumber live equations and one may go.
        // Called only once the singleton stacks are empty, so every live equation containing a live
        // unknown has `live >= 2` and every live unknown is spared.
        fn tear(&self, effort: &mut effort::Effort) -> Option<Option<system::UnknownId>> {
            effort.scanned(self.lists());
            let live_equations = self
                .equation_states
                .values()
                .iter()
                .filter(|state| !state.state.is_solved())
                .count();
            debug_assert!(
                self.equation_states
                    .values()
                    .iter()
                    .all(|state| state.state.is_solved() || state.live != 1)
            );
            let mut live_unknowns = 0_usize;
            let mut live_edges = 0_u64;
            let mut best: Option<(u32, system::UnknownId)> = None;
            for (unknown, state) in self.unknowns.iter() {
                let degree = state.live;
                if state.state.is_solved() || degree == 0 {
                    continue;
                }
                live_unknowns += 1;
                live_edges = live_edges.saturating_add(u64::from(degree));
                if best.is_none_or(|(most, _)| degree > most) {
                    best = Some((degree, unknown));
                }
            }
            effort.scanned(live_edges);
            Some(
                best.filter(|_| live_unknowns > live_equations)
                    .map(|(_, unknown)| unknown),
            )
        }

        // The equations still live that peeling left, solved together over their live unknowns: an
        // unknown already known is moved to the right-hand side, one exact operation per term.
        fn kernel(
            &mut self,
            values: &mut index::Vec<system::UnknownId, integer::Fraction<I>>,
            (allowance, effort): (&mut u64, &mut effort::Effort),
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<()> {
            effort.scanned(self.lists());
            let mut column_of: index::Vec<system::UnknownId, Option<u32>> = index::Vec::new();
            column_of.fill(self.unknowns.count(), None);
            let mut unknowns = Vec::new();
            for (unknown, state) in self.unknowns.iter() {
                if !state.state.is_solved() && state.live > 0 {
                    *column_of.get_mut(unknown)? = Some(u32::try_from(unknowns.len()).ok()?);
                    unknowns.push(unknown);
                }
            }

            let mut system = Vec::new();
            for (eq_idx, (equation, state)) in self.equation_states.iter().enumerate() {
                if (eq_idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                if state.state.is_solved() || state.live == 0 {
                    continue;
                }
                let mut terms = Vec::new();
                let mut rhs = self.equations.rhs(equation)?;
                let entries = self.equations.terms(equation)?;
                effort.scanned(effort::Effort::count(entries.len()));
                for &term in entries {
                    match *column_of.get(term.unknown)? {
                        None => {
                            effort.fraction::<I>(1);
                            rhs = rhs.checked_sub(values.get(term.unknown)?.scaled(term.coeff)?)?;
                        }
                        Some(column) => terms.push((column, term.coeff)),
                    }
                }
                system.push((terms, rhs));
            }
            if system.is_empty() {
                return Some(());
            }

            let solution = kernel::solve(
                &system,
                u32::try_from(unknowns.len()).ok()?,
                (allowance, effort),
            )?;
            for (unknown, value) in unknowns.into_iter().zip(solution) {
                *values.get_mut(unknown)? = value;
            }
            Some(())
        }

        // Of the equation's live unknowns that appear in no other live equation, the one with the
        // smallest coefficient, the first of equal ones: it divides the equation, so the
        // denominators stay small.
        fn absorbing(
            &self,
            equation: system::EquationId,
            effort: &mut effort::Effort,
        ) -> Option<system::UnknownId> {
            let terms = self.equations.terms(equation)?;
            effort.scanned(u64::try_from(terms.len()).ok()?);
            terms
                .iter()
                .filter_map(|&term| {
                    let state = self.unknowns.get(term.unknown)?;
                    let alone = !state.state.is_solved() && state.live == 1;
                    alone.then_some((term.coeff.unsigned_abs(), term.unknown))
                })
                .min()
                .map(|(_, unknown)| unknown)
        }

        // The equations' and the unknowns' lists, which a scan over both reads.
        fn lists(&self) -> u64 {
            let lists = self
                .equation_states
                .values()
                .len()
                .saturating_add(self.unknowns.values().len());
            u64::try_from(lists).unwrap_or(u64::MAX)
        }

        fn live_unknowns(
            &self,
            equation: system::EquationId,
        ) -> Option<impl Iterator<Item = system::UnknownId> + '_> {
            Some(self.equations.terms(equation)?.iter().filter_map(|&term| {
                (!self.unknowns.get(term.unknown)?.state.is_solved()).then_some(term.unknown)
            }))
        }

        fn live_equations(
            &self,
            unknown: system::UnknownId,
        ) -> Option<impl Iterator<Item = system::EquationId> + '_> {
            Some(
                self.appearances
                    .of(unknown)?
                    .iter()
                    .filter_map(|&equation| {
                        (!self.equation_states.get(equation)?.state.is_solved()).then_some(equation)
                    }),
            )
        }

        // Takes the equation out, so each of its live unknowns appears in one equation fewer.
        fn remove_equation(
            &mut self,
            equation: system::EquationId,
            unknowns: &mut Vec<system::UnknownId>,
            effort: &mut effort::Effort,
        ) -> Option<()> {
            self.equation_states.get_mut(equation)?.state = system::SolveState::Solved;
            let terms = self.equations.terms(equation)?;
            effort.scanned(u64::try_from(terms.len()).ok()?);
            for &term in terms {
                let entry = self.unknowns.get_mut(term.unknown)?;
                if entry.state.is_solved() {
                    continue;
                }
                entry.live = entry.live.checked_sub(1)?;
                if entry.live == 1 {
                    unknowns.push(term.unknown);
                }
            }
            Some(())
        }

        // Takes the unknown out, so each of its live equations has one live unknown fewer.
        fn remove_unknown(
            &mut self,
            unknown: system::UnknownId,
            equations: &mut Vec<system::EquationId>,
            effort: &mut effort::Effort,
        ) -> Option<()> {
            self.unknowns.get_mut(unknown)?.state = system::SolveState::Solved;
            let appearances = self.appearances.of(unknown)?;
            effort.scanned(u64::try_from(appearances.len()).ok()?);
            for &equation in appearances {
                let entry = self.equation_states.get_mut(equation)?;
                if entry.state.is_solved() {
                    continue;
                }
                entry.live = entry.live.checked_sub(1)?;
                if entry.live == 1 {
                    equations.push(equation);
                }
            }
            Some(())
        }
    }

    // Whether the correction's peeling may fix a spare unknown at zero when no singleton is left.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Tearing {
        On,
        Off,
    }

    #[cfg(test)]
    mod tests {
        use milp_exact::{vast, wide};

        use crate::bound::correction::peeling;
        use crate::bound::effort;
        use crate::model::{self, builder, column, fixture};
        use crate::{index, slot};

        const BOUND: i64 = column::Bounds::LIMIT;

        // n columns over n rows, every entry 34 to 35 bits from a fixed sequence: no singleton peels
        // off its system, and the kernel's minors grow about 35 bits a row.
        fn dense(size: u32) -> model::Model {
            let mut builder = builder::Builder::new();
            let columns: Vec<_> = (0..size)
                .map(|_| builder.column(fixture::bounds(-BOUND, BOUND)).unwrap())
                .collect();
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            for _ in 0..size {
                let line = columns.iter().map(|&column| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let magnitude = (1_i64 << 34) + i64::try_from(state >> 30).unwrap();
                    (
                        column,
                        if state & 1 == 0 {
                            magnitude
                        } else {
                            -magnitude
                        },
                    )
                });
                builder
                    .row(
                        fixture::terms(line.collect::<Vec<_>>()),
                        fixture::between(-BOUND, BOUND),
                    )
                    .unwrap();
            }
            let (builder, _) = builder
                .objective(fixture::terms([(*columns.first().unwrap(), 1)]))
                .unwrap();
            builder.build()
        }

        fn reduced(size: u32) -> index::Vec<slot::Var, wide::Wide> {
            let mut reduced = index::Vec::new();
            for column in 0..size {
                reduced.push(wide::Wide::from_i128(i128::from(column) + 1));
            }
            reduced
        }

        #[test]
        fn a_torn_solve_within_the_range_is_kept_and_one_past_it_is_not_read() {
            let size = 10;
            let model = dense(size);
            let equations: Vec<u32> = (0..size).collect();
            let barred = vec![false; size as usize];

            let effort = &mut effort::Effort::default();
            let narrow = peeling::Peeling::<wide::Wide>::new(
                &model,
                &equations,
                &barred,
                (&reduced(size), effort),
            )
            .unwrap();
            assert_eq!(narrow.solve((&mut { u64::MAX }, effort)), None);

            let wide = peeling::Peeling::<vast::Vast>::new(
                &model,
                &equations,
                &barred,
                (&reduced(size), effort),
            )
            .unwrap();
            let (deltas, torn) = wide.solve((&mut { u64::MAX }, effort)).unwrap();
            assert_eq!(torn, peeling::Torn::Kept);
            assert_eq!(deltas.len(), size as usize);

            let small = dense(2);
            let narrow = peeling::Peeling::<wide::Wide>::new(
                &small,
                &[0, 1],
                &[false, false],
                (&reduced(2), effort),
            )
            .unwrap();
            assert_eq!(
                narrow.solve((&mut { u64::MAX }, effort)).unwrap().1,
                peeling::Torn::Kept
            );
        }
    }
}

/// Store the free-column correction system A_Fᵀ δ = R_F in flat compressed rows and column-appearance lists with exact substitution and verification, because singleton peeling needs O(1) slice lookups and exact arithmetic without pointer-chasing.
mod peeling_system {
    use milp_exact::integer;

    use crate::bound::effort;
    use crate::index::{self, Key as _};
    use crate::{counter, slot};

    // Typed index of an unknown row delta inside a peeling system.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) struct UnknownId(u32);

    impl index::Key for UnknownId {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> UnknownId {
            UnknownId(slot)
        }
    }

    // Typed index of an equation column inside a peeling system.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) struct EquationId(u32);

    impl index::Key for EquationId {
        fn slot(self) -> usize {
            self.0 as usize
        }

        fn from_slot(slot: u32) -> EquationId {
            EquationId(slot)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum SolveState {
        Pending,
        Solved,
    }

    impl SolveState {
        pub(super) fn is_solved(self) -> bool {
            matches!(self, SolveState::Solved)
        }
    }

    // Per-unknown row identity and live peeling status.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Unknown {
        pub(super) row: slot::Row,
        pub(super) live: u32,
        pub(super) state: SolveState,
    }

    // Per-equation live unknown count and elimination status.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct EquationState {
        pub(super) live: u32,
        pub(super) state: SolveState,
    }

    // One peeling step pairing an equation with the unknown it solves for.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Step {
        pub(super) equation: EquationId,
        pub(super) unknown: UnknownId,
    }

    // One term a·δ_unknown of a peeling equation.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Term {
        pub(super) unknown: UnknownId,
        pub(super) coeff: i64,
    }

    // Flat CSR table mapping each unknown to the equations it appears in, in equation order.
    #[derive(Clone, Debug)]
    pub(super) struct Appearances {
        starts: Vec<usize>,
        equations: Vec<EquationId>,
    }

    impl Appearances {
        pub(super) fn from_equations<I: integer::Integer>(
            equations: &Equations<I>,
            unknowns: &index::Vec<UnknownId, Unknown>,
        ) -> Option<Appearances> {
            let mut starts = Vec::with_capacity(unknowns.values().len().saturating_add(1));
            let mut offset = 0_usize;
            starts.push(0);
            for unknown in unknowns.values() {
                offset = offset.checked_add(usize::try_from(unknown.live).ok()?)?;
                starts.push(offset);
            }

            let mut cursor = starts.get(..unknowns.values().len())?.to_vec();
            let mut flat = vec![EquationId(0); offset];
            for slot in 0..equations.count() {
                let equation = EquationId::from_slot(slot);
                for &term in equations.terms(equation)? {
                    let pos = cursor.get_mut(term.unknown.slot())?;
                    *flat.get_mut(*pos)? = equation;
                    *pos = pos.checked_add(1)?;
                }
            }

            Some(Appearances {
                starts,
                equations: flat,
            })
        }

        pub(super) fn of(&self, unknown: UnknownId) -> Option<&[EquationId]> {
            let start = *self.starts.get(unknown.slot())?;
            let end = *self.starts.get(unknown.slot().checked_add(1)?)?;
            self.equations.get(start..end)
        }

        pub(super) fn len(&self) -> usize {
            self.equations.len()
        }
    }

    // Equation e reads Σ a·δ_unknown = rhs[e] over `terms[starts[e]..starts[e + 1]]`.
    #[derive(Clone, Debug)]
    pub(super) struct Equations<I> {
        starts: Vec<usize>,
        terms: Vec<Term>,
        rhs: Vec<integer::Fraction<I>>,
    }

    impl<I: integer::Integer> Equations<I> {
        pub(super) fn new(
            starts: Vec<usize>,
            terms: Vec<Term>,
            rhs: Vec<integer::Fraction<I>>,
        ) -> Equations<I> {
            Equations { starts, terms, rhs }
        }

        pub(super) fn terms(&self, equation: EquationId) -> Option<&[Term]> {
            let start = *self.starts.get(equation.slot())?;
            let end = *self.starts.get(equation.slot().checked_add(1)?)?;
            self.terms.get(start..end)
        }

        pub(super) fn rhs(&self, equation: EquationId) -> Option<integer::Fraction<I>> {
            self.rhs.get(equation.slot()).copied()
        }

        // Each equation's term count.
        pub(super) fn lengths(&self) -> Option<Vec<u32>> {
            self.starts
                .windows(2)
                .map(|pair| match pair {
                    [start, end] => u32::try_from(end.checked_sub(*start)?).ok(),
                    _ => None,
                })
                .collect()
        }

        // The terms and the right-hand sides a copy copies: the terms as scanned entries, the
        // right-hand sides as integer operations, two integers each.
        pub(super) fn copied(&self, effort: &mut effort::Effort) {
            effort.scanned(effort::Effort::count(
                self.terms.len().saturating_add(self.starts.len()),
            ));
            effort.integer::<I>(effort::Effort::count(self.rhs.len().saturating_mul(2)));
        }

        // δ_unknown from its equation, every other unknown in it taken at its value so far: one
        // fraction operation per term, the division by its own coefficient among them.
        pub(super) fn fixed(
            &self,
            step: Step,
            values: &index::Vec<UnknownId, integer::Fraction<I>>,
            effort: &mut effort::Effort,
        ) -> Option<integer::Fraction<I>> {
            let mut rest = self.rhs(step.equation)?;
            let mut own = None;
            let terms = self.terms(step.equation)?;
            effort.fraction::<I>(effort::Effort::count(terms.len()));
            for &term in terms {
                if term.unknown == step.unknown {
                    own = Some(term.coeff);
                } else {
                    rest = rest.checked_sub(values.get(term.unknown)?.scaled(term.coeff)?)?;
                }
            }
            rest.divided(own?)
        }

        // Whether δ satisfies every equation; none where a sum leaves the range. The
        // correction-only type checks in integers over the values' least common denominator L,
        // Σ a·(x·L) · d = n · L for a right-hand side n / d, which is the same test with no gcd per
        // term. Over fractions each term and each equation's comparison is a fraction operation;
        // over the common denominator each value's step to it and back is, and each term and each
        // equation's comparison is an integer operation.
        pub(super) fn satisfied_with_budget(
            &self,
            values: &index::Vec<UnknownId, integer::Fraction<I>>,
            effort: &mut effort::Effort,
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<bool> {
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            if I::CORRECTION_ONLY {
                return self.satisfied_over_common(values, effort, (model_pass, budget));
            }
            for (slot, &rhs) in (0_u32..).zip(self.rhs.iter()) {
                if (slot & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                let terms = self.terms(EquationId::from_slot(slot))?;
                effort.fraction::<I>(effort::Effort::count(terms.len().saturating_add(1)));
                let mut sum = integer::Fraction::ZERO;
                for &term in terms {
                    sum = sum.checked_add(values.get(term.unknown)?.scaled(term.coeff)?)?;
                }
                if sum != rhs {
                    return Some(false);
                }
            }
            Some(true)
        }

        fn count(&self) -> u32 {
            u32::try_from(self.rhs.len()).unwrap_or(u32::MAX)
        }

        fn satisfied_over_common(
            &self,
            values: &index::Vec<UnknownId, integer::Fraction<I>>,
            effort: &mut effort::Effort,
            (model_pass, budget): (counter::Pass, Option<effort::Budget>),
        ) -> Option<bool> {
            effort.fraction::<I>(effort::Effort::count(
                values.values().len().saturating_mul(2),
            ));
            if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                effort.refuse(effort::Refusal::Allowance);
                return None;
            }
            let mut common = I::ONE;
            for (idx, value) in values.values().iter().enumerate() {
                if (idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                let shared = common.gcd(&value.denominator())?;
                common = common
                    .checked_mul(&integer::Division::exact(&value.denominator(), &shared)?)?;
            }
            let mut scaled = Vec::with_capacity(values.values().len());
            for (idx, value) in values.values().iter().enumerate() {
                if (idx & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                scaled.push(
                    value
                        .numerator()
                        .checked_mul(&integer::Division::exact(&common, &value.denominator())?)?,
                );
            }
            for (slot, &rhs) in (0_u32..).zip(self.rhs.iter()) {
                if (slot & 63) == 0 && budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                let terms = self.terms(EquationId::from_slot(slot))?;
                effort.integer::<I>(effort::Effort::count(terms.len().saturating_add(2)));
                let mut sum = I::ZERO;
                for &term in terms {
                    sum = sum.checked_add(
                        &scaled
                            .get(term.unknown.slot())?
                            .checked_mul_i128(i128::from(term.coeff))?,
                    )?;
                }
                if sum.checked_mul(&rhs.denominator())? != rhs.numerator().checked_mul(&common)? {
                    return Some(false);
                }
            }
            Some(true)
        }
    }
}
