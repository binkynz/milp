//! Store the free-column correction system A_Fᵀ δ = R_F in flat compressed rows and column-appearance lists with exact substitution and verification, because singleton peeling needs O(1) slice lookups and exact arithmetic without pointer-chasing.

use milp_core::index::{self, Key as _};
use milp_exact::integer;

use crate::bound::effort;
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
            common =
                common.checked_mul(&integer::Division::exact(&value.denominator(), &shared)?)?;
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
