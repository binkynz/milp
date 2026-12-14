//! Exact non-dyadic row multipliers from free-column correction or root-bound shifting.
//!
//! No projection over a fixed basis: δ solves R_j − Σ_i a_ij δ_i = 0 only on the columns whose rounded R_j picks a steering side (and those free on both sides), over rows chosen from those columns' sparsity alone (`bound/peeling.rs`), so the deferred bound equals the eager one; no interior shift; a δ that makes another multiplier or reduced cost pick a steering side bars that row or adds that column and is solved again, at most 1,024 rounds (each round that does not hold adds a column or bars a row) and 2^24 kernel entry updates over all rounds of one run, a run past it refused for its kernels' work and left to a caller's shift; no correction found gives no bound, never a wrong one.
//!
//! # References
//!
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

use milp_exact::{integer, value, vast, wide};

use crate::bound::{effort, evaluation, kernel, peeling};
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
