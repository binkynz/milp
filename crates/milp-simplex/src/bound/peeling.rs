//! Solve the correction's system A_Fᵀ δ = R_F by peeling singletons off both sides before a dense kernel, because the free columns' rows are sparse and most such systems are triangular once a spare row may absorb an equation.

mod system {
    //! Store the free-column correction system A_Fᵀ δ = R_F in flat compressed rows and column-appearance lists with exact substitution and verification, because singleton peeling needs O(1) slice lookups and exact arithmetic without pointer-chasing.

    use crate::bound::effort;
    use crate::exact::integer;
    use crate::index::Key as _;
    use crate::{index, slot};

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

    // Per-unknown row identity and live peeling status.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Unknown {
        pub(super) row: slot::Row,
        pub(super) live: u32,
        pub(super) done: bool,
    }

    // Per-equation live unknown count and elimination status.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct EquationState {
        pub(super) live: u32,
        pub(super) done: bool,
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
        pub(super) fn satisfied(
            &self,
            values: &index::Vec<UnknownId, integer::Fraction<I>>,
            effort: &mut effort::Effort,
        ) -> Option<bool> {
            if I::CORRECTION_ONLY {
                return self.satisfied_over_common(values, effort);
            }
            for (slot, &rhs) in (0_u32..).zip(self.rhs.iter()) {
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
        ) -> Option<bool> {
            effort.fraction::<I>(effort::Effort::count(
                values.values().len().saturating_mul(2),
            ));
            let mut common = I::ONE;
            for value in values.values() {
                let shared = common.gcd(&value.denominator())?;
                common = common
                    .checked_mul(&integer::Division::exact(&value.denominator(), &shared)?)?;
            }
            let scaled = values
                .values()
                .iter()
                .map(|value| {
                    value
                        .numerator()
                        .checked_mul(&integer::Division::exact(&common, &value.denominator())?)
                })
                .collect::<Option<Vec<I>>>()?;
            for (slot, &rhs) in (0_u32..).zip(self.rhs.iter()) {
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

use crate::bound::{effort, kernel};
use crate::exact::{integer, wide};
use crate::index::Key as _;
use crate::{index, model, slot};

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

impl<I: integer::Integer> Peeling<I> {
    // The system of the columns `equations`, over every row not `barred`, with R_j on the right.
    pub(crate) fn new(
        model: &model::Model,
        equations: &[u32],
        barred: &[bool],
        (reduced, effort): (&index::Vec<slot::Var, wide::Wide>, &mut effort::Effort),
    ) -> Option<Peeling<I>> {
        let mut unknown_of: Vec<Option<system::UnknownId>> =
            vec![None; usize::try_from(model.rows()).ok()?];
        let mut unknowns: index::Vec<system::UnknownId, system::Unknown> = index::Vec::new();
        let mut starts = vec![0];
        let mut terms = Vec::new();
        let mut rhs = Vec::new();

        for &column in equations {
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
                            done: false,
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

        let equations = system::Equations::new(starts, terms, rhs);
        let appearances = system::Appearances::from_equations(&equations, &unknowns)?;
        let mut equation_states = index::Vec::new();
        for live in equations.lengths()? {
            let _ = u32::try_from(equation_states.values().len()).ok()?;
            equation_states.push(system::EquationState { live, done: false });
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
    // together (`Kernel::solve`).
    pub(crate) fn solve(
        self,
        (allowance, effort): (&mut u64, &mut effort::Effort),
    ) -> Option<(Vec<(slot::Row, integer::Fraction<I>)>, Torn)> {
        let torn = self
            .copied(effort)
            .values(Tearing::On, (allowance, &mut *effort));
        let ended = match torn
            .as_ref()
            .map(|values| self.equations.satisfied(values, effort))
        {
            Some(Some(true)) => Torn::Kept,
            Some(Some(false)) => Torn::Failed,
            Some(None) | None => Torn::Unread,
        };
        let values = match torn {
            Some(values) if ended == Torn::Kept => values,
            _ => self
                .copied(effort)
                .values(Tearing::Off, (allowance, effort))?,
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
    ) -> Option<index::Vec<system::UnknownId, integer::Fraction<I>>> {
        let (forward, backward) = self.peel(tearing, effort)?;
        let mut values = index::Vec::new();
        values.fill(self.unknowns.count(), integer::Fraction::ZERO);

        for &step in &forward {
            *values.get_mut(step.unknown)? = self.equations.fixed(step, &values, effort)?;
        }
        self.kernel(&mut values, (allowance, effort))?;
        for &step in backward.iter().rev() {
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

        loop {
            effort.scanned(1);
            if let Some(equation) = equations.pop() {
                let state = self.equation_states.get(equation)?;
                if state.done || state.live != 1 {
                    continue;
                }
                let unknown = self.live_unknowns(equation)?.next()?;
                self.remove_equation(equation, &mut unknowns, effort)?;
                self.remove_unknown(unknown, &mut equations, effort)?;
                forward.push(system::Step { equation, unknown });
            } else if let Some(unknown) = unknowns.pop() {
                let state = self.unknowns.get(unknown)?;
                if state.done || state.live != 1 {
                    continue;
                }
                let equation = self.live_equations(unknown)?.next()?;
                let unknown = self.absorbing(equation, effort)?;
                self.remove_unknown(unknown, &mut equations, effort)?;
                self.remove_equation(equation, &mut unknowns, effort)?;
                backward.push(system::Step { equation, unknown });
            } else if let (Tearing::On, Some(unknown)) = (tearing, self.tear(effort)?) {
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
            .filter(|state| !state.done)
            .count();
        debug_assert!(
            self.equation_states
                .values()
                .iter()
                .all(|state| state.done || state.live != 1)
        );
        let mut live_unknowns = 0_usize;
        let mut live_edges = 0_u64;
        let mut best: Option<(u32, system::UnknownId)> = None;
        for (unknown, state) in self.unknowns.iter() {
            let degree = state.live;
            if state.done || degree == 0 {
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
    ) -> Option<()> {
        effort.scanned(self.lists());
        let mut column_of: index::Vec<system::UnknownId, Option<u32>> = index::Vec::new();
        column_of.fill(self.unknowns.count(), None);
        let mut unknowns = Vec::new();
        for (unknown, state) in self.unknowns.iter() {
            if !state.done && state.live > 0 {
                *column_of.get_mut(unknown)? = Some(u32::try_from(unknowns.len()).ok()?);
                unknowns.push(unknown);
            }
        }

        let mut system = Vec::new();
        for (equation, state) in self.equation_states.iter() {
            if state.done || state.live == 0 {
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

        let solution = kernel::Kernel::solve(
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
                let alone = !state.done && state.live == 1;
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
        Some(
            self.equations.terms(equation)?.iter().filter_map(|&term| {
                (!self.unknowns.get(term.unknown)?.done).then_some(term.unknown)
            }),
        )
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
                    (!self.equation_states.get(equation)?.done).then_some(equation)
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
        self.equation_states.get_mut(equation)?.done = true;
        let terms = self.equations.terms(equation)?;
        effort.scanned(u64::try_from(terms.len()).ok()?);
        for &term in terms {
            let entry = self.unknowns.get_mut(term.unknown)?;
            if entry.done {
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
        self.unknowns.get_mut(unknown)?.done = true;
        let appearances = self.appearances.of(unknown)?;
        effort.scanned(u64::try_from(appearances.len()).ok()?);
        for &equation in appearances {
            let entry = self.equation_states.get_mut(equation)?;
            if entry.done {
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
    use crate::bound::{effort, peeling};
    use crate::exact::{vast, wide};
    use crate::model::builder::fixture;
    use crate::model::{self, builder};
    use crate::{column, index, slot};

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
