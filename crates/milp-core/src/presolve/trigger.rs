//! Decide from one read of the rows whether presolve has anything to do, because most problems have nothing to remove and should pay only that read.

use std::collections::{BTreeMap, BTreeSet};

use crate::model::{column, problem, row};
use crate::presolve::protected::guard;
use crate::presolve::settings;
use crate::presolve::working::reshape::cost;
use crate::presolve::working::row::{open, span};
use crate::presolve::working::{canonical, strengthen, substitute};
use crate::presolve::{protected, working};

// Whether one read of the rows and the objectives finds something presolve would remove or
// strengthen: a row no point of the boxes meets, a removable row every point meets or with at
// most one column left unfixed, a row whose sides may close some column's box to one value, a
// fixed column in a row or an objective, an unprotected column in no row that nothing ranks, or
// (when row strengthening is enabled) an open row with integer GCD > 1, a tightenable binary
// coefficient, a parallel open row pair, an implied-integer or implied-free equality candidate,
// or an unfixed unit-span or tight bounded integer column appearing in at least two distinct non-`Aside` rows. A row that
// only narrows boxes is no candidate: a problem with nothing to remove or strengthen is left
// exactly as it is. It may find a candidate the passes then leave as it is, never miss a
// reduction the first round would make. A problem with a free side always goes to the passes,
// which may give that side a bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Trigger {
    found: found::Found,
    entries: u64,
}

impl Trigger {
    pub(crate) fn read(
        problem: &problem::MipProblem,
        protected: &protected::Protected,
        costs: &[cost::Cost],
        strengthen_mode: settings::Strengthen,
    ) -> Trigger {
        let boxes: Vec<milp_simplex::column::Bounds> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.bounds())
            .collect();
        let opens = open::Open::read(problem);
        let kinds: Vec<column::Integrality> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.integrality())
            .collect();
        let fixed = |slot: usize| {
            boxes
                .get(slot)
                .is_some_and(|listed| listed.lower() == listed.upper())
                && !open::Open::at(&opens, slot).any()
        };
        let mut seen = vec![Seen::Unseen; boxes.len()];
        let mut probe_first_row: Vec<Option<u32>> = match strengthen_mode {
            settings::Strengthen::On => vec![None; boxes.len()],
            settings::Strengthen::Off => Vec::new(),
        };
        let mut seen_parallel: BTreeSet<u64> = BTreeSet::new();
        let mut entries = 0_u64;
        let mut found = match problem.boxed() {
            true => found::Found::Nothing,
            false => found::Found::Something,
        };
        for (id, listed) in problem.rows().iter() {
            // A row set aside is read by no pass, so it is no candidate and nothing is read.
            if protected.row(id.slot()) == guard::Guard::Aside {
                continue;
            }
            let row_entries = u64::try_from(listed.terms().len()).unwrap_or(0);
            entries = entries.saturating_add(row_entries);
            let (lower, upper) = working::Working::sides(listed.range());
            let open = protected.row(id.slot()) == guard::Guard::Open;
            let row_role = match open && lower.is_some() && lower == upper {
                true => RowRole::OpenEquality,
                false => RowRole::Other,
            };
            // The row's span and whether it names a fixed column, in the same read that marks
            // its columns as seen.
            let mut folds = false;
            let span = listed
                .terms()
                .iter()
                .try_fold(span::Span::new(), |span, (column, a)| {
                    if let Some(mark) = seen.get_mut(column.slot()) {
                        *mark = match (*mark, *a != 0, row_role) {
                            (Seen::Unseen, true, RowRole::OpenEquality) => Seen::OnceOpenEq(id),
                            (Seen::Unseen, true, RowRole::Other) => Seen::OnceOther(id),
                            (Seen::Unseen, false, _)
                            | (Seen::OnceOpenEq(_) | Seen::OnceOther(_) | Seen::Multiple, _, _) => {
                                Seen::Multiple
                            }
                        };
                    }
                    let bounds = boxes.get(column.slot())?;
                    let free = open::Open::at(&opens, column.slot());
                    folds |= bounds.lower() == bounds.upper() && !free.any();
                    span.with_open(*a, *bounds, free)
                });
            if found == found::Found::Something {
                continue;
            }
            if strengthen_mode == settings::Strengthen::On {
                for &(column, a) in listed.terms() {
                    if a == 0 {
                        continue;
                    }
                    let slot = column.slot();
                    let is_probe_eligible =
                        strengthen::RowMath::is_unit_span_integer(slot, &boxes, &opens, &kinds)
                            || (kinds.get(slot) == Some(&column::Integrality::Integer)
                                && !open::Open::at(&opens, slot).any()
                                && boxes.get(slot).is_some_and(|bounds| {
                                    i128::from(bounds.upper())
                                        .checked_sub(i128::from(bounds.lower()))
                                        .is_some_and(|width| {
                                            width > 0
                                                && width <= working::probe::MAX_SHAVE_PROBE_SPAN
                                        })
                                }));
                    if !is_probe_eligible {
                        continue;
                    }
                    if let Some(first) = probe_first_row.get_mut(slot) {
                        match *first {
                            None => *first = Some(id.get()),
                            Some(prev) if prev != id.get() => {
                                found = found::Found::Something;
                                break;
                            }
                            Some(_) => {}
                        }
                    }
                }
                if found == found::Found::Something {
                    continue;
                }
            }
            let between_droppable = open
                && span.is_some_and(|span| {
                    matches!((lower, upper), (Some(lo), Some(hi)) if lo < hi
                        && ((span.open().0 == 0 && span.least() >= lo)
                            || (span.open().1 == 0 && span.most() <= hi)))
                });
            let candidate = span.is_some_and(|span| {
                span.misses(lower, upper)
                    || span.fixes(lower, upper)
                    || (open && (span.within(lower, upper) || span.live() <= 1))
                    || folds
            }) || between_droppable;
            if candidate {
                found = found::Found::Something;
                continue;
            }
            if open && strengthen_mode == settings::Strengthen::On {
                entries = entries.saturating_add(row_entries);
                if let Some(span) = span
                    && Trigger::tightenable_coefficient(
                        listed.terms(),
                        lower,
                        upper,
                        &span,
                        &boxes,
                        &opens,
                        &kinds,
                    )
                {
                    found = found::Found::Something;
                    continue;
                }
                let raw_terms: Vec<(u32, i64)> = listed
                    .terms()
                    .iter()
                    .map(|(column, a)| (column.get(), *a))
                    .collect();
                if lower.is_some() && lower == upper {
                    entries = entries.saturating_add(row_entries);
                    if substitute::SubMath::detect_implied_integer(
                        &raw_terms, lower, upper, &boxes, &opens, &kinds,
                    )
                    .is_some()
                        || substitute::SubMath::has_implied_free_candidate(
                            &raw_terms,
                            lower,
                            upper,
                            &boxes,
                            &opens,
                            &kinds,
                            |slot| protected.column(slot),
                        )
                    {
                        found = found::Found::Something;
                        continue;
                    }
                }
                let Some(folded) =
                    strengthen::RowMath::fold(&raw_terms, lower, upper, &boxes, &opens)
                else {
                    continue;
                };
                if strengthen::RowMath::gcd_of_folded(&folded, &kinds).is_some() {
                    found = found::Found::Something;
                    continue;
                }
                entries = entries.saturating_add(row_entries);
                if let Some(canon) = canonical::Canonical::from_folded(folded, &kinds)
                    && !seen_parallel.insert(canonical::Canonical::hash_key(&canon.key))
                {
                    found = found::Found::Something;
                }
            }
        }
        for objective in problem.objectives().objectives() {
            entries = entries.saturating_add(u64::try_from(objective.terms().len()).unwrap_or(0));
            if objective
                .terms()
                .iter()
                .any(|(column, _)| fixed(column.slot()))
            {
                found = found::Found::Something;
            }
        }
        let empty = seen.iter().enumerate().any(|(slot, mark)| {
            *mark == Seen::Unseen
                && !fixed(slot)
                && protected.column(slot) == guard::Guard::Open
                && costs.get(slot) == Some(&cost::Cost::Free)
        });
        if empty {
            found = found::Found::Something;
        }
        if found == found::Found::Nothing && strengthen_mode == settings::Strengthen::On {
            let col_view = working::row::ColumnView {
                boxes: &boxes,
                opens: &opens,
                kinds: &kinds,
            };
            let mut cached_rows: BTreeMap<row::Id, (Vec<(u32, i64)>, Option<i128>, Option<i128>)> =
                BTreeMap::new();
            for (slot, &mark) in seen.iter().enumerate() {
                let Seen::OnceOpenEq(row_id) = mark else {
                    continue;
                };
                if fixed(slot)
                    || protected.column(slot) != guard::Guard::Open
                    || costs.get(slot) != Some(&cost::Cost::Free)
                {
                    continue;
                }
                let Ok(col_u32) = u32::try_from(slot) else {
                    continue;
                };
                let (row_terms, lower, upper) = match cached_rows.entry(row_id) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let Some(listed) = problem.rows().get(row_id) else {
                            continue;
                        };
                        let terms: Vec<(u32, i64)> = listed
                            .terms()
                            .iter()
                            .map(|(column, a)| (column.get(), *a))
                            .collect();
                        let (lower, upper) = working::Working::sides(listed.range());
                        entry.insert((terms, lower, upper))
                    }
                };
                entries = entries.saturating_add(u64::try_from(row_terms.len()).unwrap_or(0));
                if substitute::SubMath::extract_bound_substitution(
                    row_terms,
                    *lower,
                    *upper,
                    col_view,
                    col_u32,
                    substitute::Limits::Enforced,
                )
                .is_some()
                    || substitute::SubMath::extract_divisible_formula_with_cap(
                        row_terms,
                        *lower,
                        *upper,
                        col_view,
                        col_u32,
                        substitute::Limits::Enforced,
                        substitute::RowCap::Uncapped,
                    )
                    .is_some()
                {
                    found = found::Found::Something;
                    break;
                }
            }
        }

        Trigger { found, entries }
    }

    pub(crate) fn found(&self) -> found::Found {
        self.found
    }

    pub(crate) fn entries(&self) -> u64 {
        self.entries
    }

    fn tightenable_coefficient(
        terms: &[(column::Id, i64)],
        lower: Option<i128>,
        upper: Option<i128>,
        span: &span::Span,
        boxes: &[milp_simplex::column::Bounds],
        opens: &[open::Open],
        kinds: &[column::Integrality],
    ) -> bool {
        match (lower, upper) {
            (None, Some(u)) if span.open().1 == 0 => terms.iter().any(|&(column, a)| {
                strengthen::RowMath::is_unit_span_integer(column.slot(), boxes, opens, kinds)
                    && strengthen::RowMath::max_delta_at_most(span.most(), u, a).is_some()
            }),
            (Some(l), None) if span.open().0 == 0 => terms.iter().any(|&(column, a)| {
                strengthen::RowMath::is_unit_span_integer(column.slot(), boxes, opens, kinds)
                    && strengthen::RowMath::max_delta_at_least(span.least(), l, a).is_some()
            }),
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowRole {
    OpenEquality,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Unseen,
    OnceOpenEq(row::Id),
    OnceOther(row::Id),
    Multiple,
}

pub(crate) mod found {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Found {
        Nothing,
        Something,
    }
}
