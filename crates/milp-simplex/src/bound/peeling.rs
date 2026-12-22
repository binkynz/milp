//! Solve the correction's system A_Fᵀ δ = R_F by peeling singletons off both sides before a dense kernel, because the free columns' rows are sparse and most such systems are triangular once a spare row may absorb an equation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::index::{self, Key as _};
use milp_exact::{integer, wide};

use crate::bound::{effort, kernel, peeling_system as system};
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
    live: Live,
}

// The equations not yet solved, the unknowns still in one of them, and the entries they share.
#[derive(Clone, Copy, Debug)]
struct Live {
    equations: usize,
    unknowns: usize,
    entries: u64,
}

// An unknown queued for tearing by its live equations when queued, the first of equal ones ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Spare {
    live: u32,
    unknown: Reverse<system::UnknownId>,
}

// How the correction's torn peeling ended: kept, rejected on an equation it fails, refused by its
// kernel for a cause any width meets, or unread because a value, a sum or its kernel left the
// integer's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Torn {
    Kept,
    Failed,
    Refused,
    Unread,
}

// Why a system gave no δ: a refusal any wider integer meets again, neither solve having left the
// range, or one that a wider integer may not meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unsolved {
    AnyWidth,
    Range,
}

// δ by unknown.
type Values<I> = index::Vec<system::UnknownId, integer::Fraction<I>>;

pub(crate) type Deltas<I> = Vec<(slot::Row, integer::Fraction<I>)>;

impl<I: integer::Integer> Peeling<I> {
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

        let live = Live {
            equations: equation_states.values().len(),
            unknowns: unknowns.values().len(),
            entries: effort::Effort::count(appearances.len()),
        };

        Some(Peeling {
            equations,
            appearances,
            unknowns,
            equation_states,
            live,
        })
    }

    // The torn solve where it satisfies every equation, else the one without tears. The effort
    // keeps the last refusal, whichever solve made it.
    pub(crate) fn solve_with_budget(
        self,
        (allowance, effort): (&mut u64, &mut effort::Effort),
        (model_pass, budget): (counter::Pass, Option<effort::Budget>),
    ) -> Result<(Deltas<I>, Torn), Unsolved> {
        // Whether the caller's budget is spent, refused as such: the same wherever it is read.
        let spent = |effort: &mut effort::Effort| {
            let spent = budget.is_some_and(|b| {
                effort.refusal() == Some(effort::Refusal::Allowance)
                    || b.exceeded(model_pass, effort)
            });
            if spent {
                effort.refuse(effort::Refusal::Allowance);
            }
            spent
        };
        if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
            effort.refuse(effort::Refusal::Allowance);
            return Err(Unsolved::AnyWidth);
        }
        // Without a torn unknown, a solve without tears takes the same steps to the same end.
        let mut torn_any = false;
        let torn = effort.caused(|effort| {
            self.copied(effort).values(
                (Tearing::On, &mut torn_any),
                (allowance, effort),
                (model_pass, budget),
            )
        });
        if spent(effort) {
            return Err(Unsolved::AnyWidth);
        }
        let ended = match &torn {
            Ok(values) => {
                match self
                    .equations
                    .satisfied_with_budget(values, effort, (model_pass, budget))
                {
                    Some(true) => Torn::Kept,
                    Some(false) => Torn::Failed,
                    None => Torn::Unread,
                }
            }
            Err(cause) if cause.is_some_and(effort::Refusal::at_any_width) => Torn::Refused,
            Err(_) => Torn::Unread,
        };
        if spent(effort) {
            return Err(Unsolved::AnyWidth);
        }
        let solved = match torn {
            Ok(values) if ended == Torn::Kept || !torn_any => Ok(values),
            Err(cause) if !torn_any => Err(cause),
            _ => effort.caused(|effort| {
                self.copied(effort).values(
                    (Tearing::Off, &mut torn_any),
                    (allowance, effort),
                    (model_pass, budget),
                )
            }),
        };
        let values = solved.map_err(|cause| {
            if ended != Torn::Unread && cause.is_some_and(effort::Refusal::at_any_width) {
                Unsolved::AnyWidth
            } else {
                Unsolved::Range
            }
        })?;

        Ok((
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
    // `torn` is set where an unknown was torn.
    fn values(
        mut self,
        (tearing, torn): (Tearing, &mut bool),
        (allowance, effort): (&mut u64, &mut effort::Effort),
        (model_pass, budget): (counter::Pass, Option<effort::Budget>),
    ) -> Option<Values<I>> {
        let (forward, backward) = self.peel((tearing, torn), effort, (model_pass, budget))?;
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
        (tearing, torn): (Tearing, &mut bool),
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

        // Queued at the first tear, since most systems peel off without one.
        let mut spares: Option<BinaryHeap<Spare>> = None;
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
            } else if tearing == Tearing::On
                && let Some(unknown) =
                    self.tear(spares.get_or_insert_with(|| self.spares()), effort)
            {
                if budget.is_some_and(|b| b.exceeded(model_pass, effort)) {
                    effort.refuse(effort::Refusal::Allowance);
                    return None;
                }
                *torn = true;
                self.remove_unknown(unknown, &mut equations, effort)?;
            } else {
                return Some((forward, backward));
            }
        }
    }

    fn spares(&self) -> BinaryHeap<Spare> {
        self.unknowns
            .iter()
            .filter(|(_, state)| !state.state.is_solved() && state.live > 0)
            .map(|(unknown, state)| Spare {
                live: state.live,
                unknown: Reverse(unknown),
            })
            .collect()
    }

    // The unknown to fix at zero, if live unknowns outnumber live equations and one may go.
    // Called only once the singleton stacks are empty, so every live equation containing a live
    // unknown has `live >= 2` and every live unknown is spared. Live counts only fall, so a
    // queued count is at least the unknown's own, and the first entry still true is the most.
    // Counted as the scan over both lists and the live entries the choice stands for.
    fn tear(
        &self,
        spares: &mut BinaryHeap<Spare>,
        effort: &mut effort::Effort,
    ) -> Option<system::UnknownId> {
        effort.scanned(self.lists());
        debug_assert!(
            self.equation_states
                .values()
                .iter()
                .all(|state| state.state.is_solved() || state.live != 1)
        );
        effort.scanned(self.live.entries);
        if self.live.unknowns <= self.live.equations {
            return None;
        }
        while let Some(Spare { live, unknown }) = spares.pop() {
            let state = self.unknowns.get(unknown.0)?;
            if state.state.is_solved() || state.live == 0 {
                continue;
            }
            if state.live == live {
                return Some(unknown.0);
            }
            spares.push(Spare {
                live: state.live,
                unknown,
            });
        }
        None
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
        self.live.equations = self.live.equations.checked_sub(1)?;
        let terms = self.equations.terms(equation)?;
        effort.scanned(u64::try_from(terms.len()).ok()?);
        for &term in terms {
            let entry = self.unknowns.get_mut(term.unknown)?;
            if entry.state.is_solved() {
                continue;
            }
            entry.live = entry.live.checked_sub(1)?;
            self.live.entries = self.live.entries.checked_sub(1)?;
            if entry.live == 1 {
                unknowns.push(term.unknown);
            } else if entry.live == 0 {
                self.live.unknowns = self.live.unknowns.checked_sub(1)?;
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
        let entry = self.unknowns.get_mut(unknown)?;
        entry.state = system::SolveState::Solved;
        if entry.live > 0 {
            self.live.unknowns = self.live.unknowns.checked_sub(1)?;
            self.live.entries = self.live.entries.checked_sub(u64::from(entry.live))?;
        }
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
    use std::cmp::Reverse;

    use proptest::prelude::*;

    use milp_core::index::{self, Key as _};
    use milp_exact::{vast, wide};

    use crate::bound::{effort, peeling, peeling_system as system};
    use crate::model::{self, builder, column, fixture};
    use crate::{counter, slot};

    impl<I: milp_exact::integer::Integer> peeling::Peeling<I> {
        pub(crate) fn new(
            model: &model::Model,
            equations: &[u32],
            barred: &[bool],
            (reduced, effort): (&index::Vec<slot::Var, wide::Wide>, &mut effort::Effort),
        ) -> Option<peeling::Peeling<I>> {
            peeling::Peeling::new_with_budget(
                model,
                equations,
                barred,
                (reduced, effort),
                (counter::Pass::over(0), None),
            )
        }

        pub(crate) fn solve(
            self,
            (allowance, effort): (&mut u64, &mut effort::Effort),
        ) -> Option<(peeling::Deltas<I>, peeling::Torn)> {
            self.solve_with_budget((allowance, effort), (counter::Pass::over(0), None))
                .ok()
        }
    }

    const BOUND: i64 = column::Bounds::LIMIT;

    // n columns over n rows, every entry 34 to 35 bits from a fixed sequence: no singleton peels
    // off its system, and the kernel's minors grow about 35 bits a row.
    fn dense(size: u32) -> model::Model {
        dense_over(size, size)
    }

    fn dense_over(size: u32, rows: u32) -> model::Model {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..size)
            .map(|_| builder.column(fixture::bounds(-BOUND, BOUND)).unwrap())
            .collect();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..rows {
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

    // A model with the rows' coefficients, one column per entry; zeros are left out.
    fn model_of(rows: &[Vec<i64>]) -> model::Model {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..rows.first().unwrap().len())
            .map(|_| builder.column(fixture::bounds(-BOUND, BOUND)).unwrap())
            .collect();
        for row in rows {
            let line = columns.iter().copied().zip(row.iter().copied());
            let line: Vec<_> = line.filter(|&(_, value)| value != 0).collect();
            builder
                .row(fixture::terms(line), fixture::between(-BOUND, BOUND))
                .unwrap();
        }
        let (builder, _) = builder
            .objective(fixture::terms([(*columns.first().unwrap(), 1)]))
            .unwrap();
        builder.build()
    }

    fn run<I: milp_exact::integer::Integer>(
        model: &model::Model,
        rhs: &[i128],
        allowance: u64,
        effort: &mut effort::Effort,
    ) -> Result<(peeling::Deltas<I>, peeling::Torn), peeling::Unsolved> {
        let mut reduced = index::Vec::new();
        for &value in rhs {
            reduced.push(wide::Wide::from_i128(value));
        }
        let equations: Vec<u32> = (0..model.columns()).collect();
        let barred = vec![false; model.rows() as usize];
        peeling::Peeling::<I>::new(model, &equations, &barred, (&reduced, effort))
            .unwrap()
            .solve_with_budget((&mut { allowance }, effort), (counter::Pass::over(0), None))
    }

    // δ₀ + δ₁ = 1 and δ₀ + δ₁ = 2 with no spare unknown to tear: the one solve is refused, and
    // its two right-hand sides are read once.
    #[test]
    fn a_solve_that_tore_nothing_is_not_repeated() {
        let effort = &mut effort::Effort::default();
        let model = model_of(&[vec![1, 1], vec![1, 1]]);
        let solved = run::<wide::Wide>(&model, &[1, 2], u64::MAX, effort);
        assert_eq!(solved, Err(peeling::Unsolved::AnyWidth));
        assert_eq!(effort.refusal(), Some(effort::Refusal::Contradiction));
        assert_eq!(effort.narrow().fraction, 2);
    }

    // δ₀ + δ₁ + δ₂ = 1 and 2δ₀ + δ₁ + δ₂ = 5: with δ₀ torn the rest contradict each other at any
    // width, and the solve without tears gives δ₀ = 4.
    #[test]
    fn a_torn_kernel_that_contradicts_is_refused_not_unread() {
        let effort = &mut effort::Effort::default();
        let model = model_of(&[vec![1, 2], vec![1, 1], vec![1, 1]]);
        let (deltas, torn) = run::<wide::Wide>(&model, &[1, 5], u64::MAX, effort).unwrap();
        assert_eq!(torn, peeling::Torn::Refused);
        let (_, first) = *deltas.first().unwrap();
        assert_eq!(first.numerator().to_i128(), Some(4));
        assert_eq!(first.denominator().to_i128(), Some(1));
    }

    // Ten equations over eleven unknowns: the torn kernel leaves 384 bits, then the one without
    // tears is past the work left. The wider integer keeps the torn one, so the refusal is not
    // one of any width.
    #[test]
    fn a_refusal_after_a_torn_solve_left_the_range_is_one_for_the_range() {
        let model = dense_over(10, 11);
        let rhs: Vec<i128> = (1..=10).collect();
        let allowance = 10 * 10 * 11 + (10 * 10 * 12 - 1);
        let effort = &mut effort::Effort::default();
        let narrow = run::<wide::Wide>(&model, &rhs, allowance, effort);
        assert_eq!(narrow, Err(peeling::Unsolved::Range));
        assert_eq!(effort.refusal(), Some(effort::Refusal::Allowance));

        let (_, torn) = run::<vast::Vast>(&model, &rhs, allowance, effort).unwrap();
        assert_eq!(torn, peeling::Torn::Kept);
    }

    proptest! {
        // The queue tears what a scan of every unknown would: the one in the most live equations,
        // the first of equal ones, while unknowns outnumber equations, at the scan's count.
        #[test]
        fn the_queue_tears_the_unknown_a_scan_finds(
            rows in prop::collection::vec(prop::collection::vec(0_i64..=1, 5), 2..24),
            solved in prop::collection::vec(any::<bool>(), 5),
        ) {
            let model = model_of(&rows);
            let barred = vec![false; rows.len()];
            let effort = &mut effort::Effort::default();
            let mut system = peeling::Peeling::<wide::Wide>::new(
                &model,
                &[0, 1, 2, 3, 4],
                &barred,
                (&reduced(5), effort),
            )
            .unwrap();
            let mut spares = system.spares();
            let mut solved = (0_u32..).zip(solved);
            let mut equations = 5;
            while system.equation_states.values().iter().all(|state| state.state.is_solved() || state.live != 1) {
                let live = system.unknowns.iter().filter(|(_, u)| !u.state.is_solved() && u.live > 0);
                let live: Vec<_> = live.map(|(id, u)| (u.live, Reverse(id))).collect();
                let entries: u64 = live.iter().map(|&(degree, _)| u64::from(degree)).sum();
                let most = live.iter().max().filter(|_| live.len() > equations).map(|(_, id)| id.0);

                let before = effort.scan().count();
                let torn = system.tear(&mut spares, effort);
                prop_assert_eq!(torn, most);
                prop_assert_eq!(effort.scan().count() - before, system.lists() + entries);
                let Some(torn) = torn else { break };
                system.remove_unknown(torn, &mut Vec::new(), effort).unwrap();
                // An equation solved between two tears leaves queued counts behind.
                if let Some((equation, true)) = solved.next() {
                    let equation = system::EquationId::from_slot(equation);
                    system.remove_equation(equation, &mut Vec::new(), effort).unwrap();
                    equations -= 1;
                }
            }
        }
    }
}
