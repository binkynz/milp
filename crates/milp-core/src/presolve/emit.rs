//! Write the reduced problem, its caller keys, and its merged runs once at the end from the working boxes and standing rows, because folding incrementally would rewrite rows repeatedly.

mod runs {
    //! Build carried caller keys and merged column runs in a dedicated emit submodule, because key projection and run ordering are self-contained postsolve metadata steps.

    use std::collections::BTreeMap;

    use crate::model::{column, key, problem, row};
    use crate::presolve::postsolve::map::run;
    use crate::presolve::postsolve::{self, map};
    use crate::presolve::working;

    pub(crate) struct Keys;

    impl Keys {
        // The reduced problem's keys: a kept column that stands alone keeps its original's key and the
        // column that holds a merged run's total has none, even for a run of one; a fixed or merged
        // column is gone with its key. A kept row keeps its own key, a row others were joined into
        // included, and a joined or removed row's key is gone. A problem with no keys keeps none.
        pub(crate) fn carried(original: &key::Keys, map: &map::Map, rows: usize) -> key::Keys {
            if original.is_empty() {
                return key::Keys::default();
            }
            let columns = (0_u32..)
                .zip(map.originals())
                .map(|(slot, listed)| match map.run(column::Id::new(slot)) {
                    Some(_) => None,
                    None => original.column(*listed),
                })
                .collect();
            let kept: BTreeMap<row::Id, row::Id> = (0_u32..)
                .zip(map.rows())
                .filter_map(|(slot, listed)| match listed {
                    postsolve::RowFate::Kept { row, .. } => Some((*row, row::Id::new(slot))),
                    postsolve::RowFate::Removed | postsolve::RowFate::Joined { .. } => None,
                })
                .collect();
            let rows = (0_u32..)
                .take(rows)
                .map(|slot| original.row(*kept.get(&row::Id::new(slot))?))
                .collect();

            key::Keys::new(columns, rows)
        }
    }

    pub(crate) struct Runs;

    impl Runs {
        // The merged runs whose first column is kept, in order of its reduced id: each run's columns
        // by tie coordinate and then id, which is the order the way back fills them, the first with
        // what is left of the summed box once the others' own are taken off.
        pub(crate) fn read(
            problem: &problem::MipProblem,
            working: &working::Working,
            fates: &[postsolve::Fate],
            merged: &[Option<(column::Id, i64)>],
        ) -> Option<Vec<run::Run>> {
            // Each column's first tie coordinate and its scale there, read once.
            let mut at: Vec<Option<(u32, i64)>> = vec![None; fates.len()];
            for entry in problem.tie().entries() {
                if let Some(listed) = at.get_mut(entry.column().slot())
                    && listed.is_none()
                {
                    *listed = Some((entry.coordinate().get(), entry.scale()));
                }
            }
            let coordinate = |column: column::Id| at.get(column.slot()).copied().flatten();
            let mut members: Vec<(column::Id, column::Id, i64)> = (0_u32..)
                .zip(merged)
                .filter_map(|(slot, listed)| {
                    let (into, upper) = (*listed)?;
                    Some((into, column::Id::new(slot), upper))
                })
                .collect();
            members.sort_unstable();
            let mut runs = members
                .chunk_by(|(one, _, _), (other, _, _)| one == other)
                .filter_map(|run| {
                    let (first, _, _) = run.first()?;
                    let head = match fates.get(first.slot())? {
                        postsolve::Fate::Kept(kept) => *kept,
                        postsolve::Fate::Fixed { .. }
                        | postsolve::Fate::Merged { .. }
                        | postsolve::Fate::Substituted(_) => return None,
                    };
                    let others: i64 = run.iter().map(|(_, _, upper)| *upper).sum();
                    let own = working
                        .boxes()
                        .get(first.slot())?
                        .upper()
                        .checked_sub(others);
                    Some(own.map(|own| {
                        let mut listed: Vec<(Option<(u32, i64)>, column::Id, i64)> = run
                            .iter()
                            .map(|(_, column, upper)| (coordinate(*column), *column, *upper))
                            .chain([(coordinate(*first), *first, own)])
                            .collect();
                        listed.sort_unstable();
                        run::Run::new(
                            head,
                            listed
                                .iter()
                                .map(|(at, column, upper)| (*column, *upper, *at))
                                .collect(),
                        )
                    }))
                })
                .collect::<Option<Vec<_>>>()?;
            runs.sort_by_key(run::Run::head);

            Some(runs)
        }
    }
}
mod validate {
    //! Verify fail-closed engine admissibility of emitted reduced problems with a zero-allocation fast path before falling back to engine construction, because presolve must never turn an admissible problem into an engine error.

    use milp_simplex::{coefficient, column as engine_column, row as engine_row};

    use crate::model::{column, objective, problem, row};
    use crate::presolve::{record, working};

    // Fail-closed engine admissibility: never emit a reduced problem whose engine build fails with
    // `Error::Engine` when the original problem was engine-admissible (leaving finite-box `Unreachable`
    // intact, which the search stage handles as infeasible, and skipping problems with no objectives).
    pub(crate) fn admissible(
        problem: &problem::MipProblem,
        reduced: &problem::MipProblem,
        working: &working::Working,
        shifted_rows: &[row::Id],
        shifted_objectives: &[usize],
    ) -> bool {
        if reduced.objectives().objectives().is_empty() {
            return true;
        }
        if problem.boxed() && !rewrote_structure(working) {
            if shifted_rows.is_empty() && shifted_objectives.is_empty() {
                return true;
            }
            if reduced.boxed() && shifted_boxed_fits(reduced, shifted_rows, shifted_objectives) {
                return true;
            }
        } else if reduced.boxed() && boxed_fits(reduced) {
            return true;
        }

        match reduced.engine() {
            Ok(_) | Err(problem::Error::Unreachable) => true,
            Err(problem::Error::Engine) => {
                matches!(problem.engine(), Err(problem::Error::Engine))
            }
            Err(_) => false,
        }
    }

    fn rewrote_structure(working: &working::Working) -> bool {
        working.records().iter().any(|listed| {
            matches!(
                listed,
                record::Record::RowScaled { .. }
                    | record::Record::SideDropped { .. }
                    | record::Record::CliqueSideDropped { .. }
                    | record::Record::CoefficientTightened { .. }
                    | record::Record::CliqueCoefficientTightened { .. }
                    | record::Record::ProbedCoefficientTightened { .. }
                    | record::Record::RowMerged { .. }
                    | record::Record::Substituted { .. }
                    | record::Record::BoundSubstituted { .. }
                    | record::Record::ProbedSubstituted { .. }
                    | record::Record::Merged { .. }
                    | record::Record::Joined { .. }
            )
        })
    }

    // Zero-allocation check for the subset of rows and objectives shifted by a nonzero folded constant
    // on a boxed, structurally unrewritten problem: unshifted lines keep their original terms inside
    // narrowed boxes and stay within the original engine-admissible activity interval.
    fn shifted_boxed_fits(
        reduced: &problem::MipProblem,
        shifted_rows: &[row::Id],
        shifted_objectives: &[usize],
    ) -> bool {
        let columns = reduced.columns();
        for &id in shifted_rows {
            let Some(listed) = reduced.rows().get(id) else {
                return false;
            };
            if !row_fits(columns, listed) {
                return false;
            }
        }
        for &idx in shifted_objectives {
            let Some(listed) = reduced.objectives().objectives().get(idx) else {
                return false;
            };
            if !objective_fits(columns, listed) {
                return false;
            }
        }

        true
    }

    // Zero-allocation sufficient check for any boxed reduced problem matching every structural,
    // coefficient, term-ordering, and clipped-activity guard of `MipProblem::engine`. Any unsorted
    // term list or boundary condition falls back to `reduced.engine()`.
    fn boxed_fits(reduced: &problem::MipProblem) -> bool {
        const MAX_COLUMNS: usize = 1 << 24;
        const MAX_ROWS: usize = 1 << 24;
        const MAX_OBJECTIVES: usize = 1 << 8;
        const MAX_NONZEROS: u64 = 1 << 30;

        let columns = reduced.columns();
        if columns.len() >= MAX_COLUMNS
            || reduced.rows().len() >= MAX_ROWS
            || reduced.objectives().objectives().len() >= MAX_OBJECTIVES
        {
            return false;
        }
        let mut nonzeros = 0_u64;
        for (_, listed) in reduced.rows().iter() {
            let added = u64::try_from(listed.terms().len()).ok();
            let Some(next) = added.and_then(|count| nonzeros.checked_add(count)) else {
                return false;
            };
            if next > MAX_NONZEROS {
                return false;
            }
            nonzeros = next;
            if !row_fits(columns, listed) {
                return false;
            }
        }
        for listed in reduced.objectives().objectives() {
            if !objective_fits(columns, listed) {
                return false;
            }
        }

        true
    }

    fn row_fits(columns: &column::Columns, listed: &row::Row) -> bool {
        let bound_limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
        let side_limit = engine_column::Bounds::LIMIT.unsigned_abs();
        let Some((act_lo, act_hi)) = line_activity(columns, listed.terms()) else {
            return false;
        };
        let (req_lo, req_hi) = match listed.range() {
            engine_row::Range::Equal(value) => {
                if value.unsigned_abs() > side_limit {
                    return false;
                }
                (i128::from(value), i128::from(value))
            }
            engine_row::Range::AtLeast(value) => {
                if value.unsigned_abs() > side_limit {
                    return false;
                }
                (i128::from(value), act_hi)
            }
            engine_row::Range::AtMost(value) => {
                if value.unsigned_abs() > side_limit {
                    return false;
                }
                (act_lo, i128::from(value))
            }
            engine_row::Range::Between(between) => {
                if between.lower().unsigned_abs() > side_limit
                    || between.upper().unsigned_abs() > side_limit
                {
                    return false;
                }
                (i128::from(between.lower()), i128::from(between.upper()))
            }
        };
        let lo = req_lo.max(act_lo);
        let hi = req_hi.min(act_hi);

        lo > hi || (lo.unsigned_abs() <= bound_limit && hi.unsigned_abs() <= bound_limit)
    }

    fn objective_fits(columns: &column::Columns, listed: &objective::Objective) -> bool {
        let bound_limit = i128::from(engine_column::Bounds::LIMIT).unsigned_abs();
        let Some((act_lo, act_hi)) = line_activity(columns, listed.terms()) else {
            return false;
        };

        act_lo.unsigned_abs() <= bound_limit && act_hi.unsigned_abs() <= bound_limit
    }

    fn line_activity(
        columns: &column::Columns,
        terms: &[(column::Id, i64)],
    ) -> Option<(i128, i128)> {
        let coeff_limit = coefficient::Coefficient::LIMIT.unsigned_abs();
        let mut prev: Option<column::Id> = None;
        let mut lower = 0_i128;
        let mut upper = 0_i128;
        for &(id, coeff) in terms {
            if prev.is_some_and(|prior| id <= prior) {
                return None;
            }
            prev = Some(id);
            if coeff == 0 || coeff.unsigned_abs() > coeff_limit {
                return None;
            }
            let finite = columns.get(id)?.finite()?;
            let a = i128::from(coeff);
            let lo = a.checked_mul(i128::from(finite.lower()))?;
            let hi = a.checked_mul(i128::from(finite.upper()))?;
            lower = lower.checked_add(lo.min(hi))?;
            upper = upper.checked_add(lo.max(hi))?;
        }

        Some((lower, upper))
    }
}

use crate::invariant;
use crate::model::{
    annotation, column, indicator, key, level, objective, priority, problem, row, tie,
};
use crate::presolve::postsolve::{self, map};
use crate::presolve::protected::guard;
use crate::presolve::working::row::{liveness, open};
use crate::presolve::{record, working};

// The reduced problem: every column kept but a fixed one presolve may remove, a dominated one, a
// dual-fixed one, and a merged one, each with its working box (a merged run's first column with
// the run's); every standing row with its fixed columns' values moved into its sides; every
// objective with its fixed columns' values moved into the offset of every level over it, so a
// level's value is the same number in both problems; the level rows over the reduced objective,
// the indicator records, the tie entries, the classes and the annotations of what is kept, a
// dominated or dual-fixed column's entry and a merged column's dropped, so a run is ranked by its
// first column's entry alone; the caller's keys of what is kept (`runs::Keys`). A column keeps a
// side that is still free as free, and only a column held at one value by two bounds is fixed.
// None when a side or an offset would leave its type, so the problem is left as it is.
pub(crate) struct Emit;

impl Emit {
    pub(crate) fn run(
        problem: &problem::MipProblem,
        working: &working::Working,
    ) -> Option<(problem::MipProblem, map::Map, u64)> {
        let boxes = working.boxes();
        let mut how: Vec<Option<record::Fixing>> = vec![None; boxes.len()];
        let mut merged: Vec<Option<(column::Id, i64)>> = vec![None; boxes.len()];
        for listed in working.records() {
            match listed {
                record::Record::Fixed {
                    column,
                    fixing:
                        fixing @ (record::Fixing::Chosen
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual),
                    ..
                } => {
                    if let Some(held) = how.get_mut(column.slot()) {
                        *held = Some(*fixing);
                    }
                }
                record::Record::Merged {
                    column,
                    into,
                    upper,
                } => {
                    if let Some(held) = merged.get_mut(column.slot()) {
                        *held = Some((*into, *upper));
                    }
                }
                record::Record::Fixed { .. }
                | record::Record::Tightened { .. }
                | record::Record::CliqueTightened { .. }
                | record::Record::ProbedTightened { .. }
                | record::Record::RowRemoved { .. }
                | record::Record::SideDropped { .. }
                | record::Record::CliqueSubsumedRemoved { .. }
                | record::Record::CliqueRowRemoved { .. }
                | record::Record::CliqueSideDropped { .. }
                | record::Record::RowScaled { .. }
                | record::Record::CoefficientTightened { .. }
                | record::Record::CliqueCoefficientTightened { .. }
                | record::Record::ProbedCoefficientTightened { .. }
                | record::Record::RowMerged { .. }
                | record::Record::ImpliedInteger { .. }
                | record::Record::Substituted { .. }
                | record::Record::BoundSubstituted { .. }
                | record::Record::ProbedSubstituted { .. }
                | record::Record::Joined { .. } => {}
            }
        }
        let mut next = 0_u32;
        let standing: Vec<Option<postsolve::Fate>> = (0_u32..)
            .zip(boxes)
            .map(|(slot, listed)| {
                let id = column::Id::new(slot);
                if merged.get(id.slot()).is_some_and(Option::is_some) {
                    return None;
                }
                if let Some(sub_idx) = working.substitution_of(id.slot()) {
                    return Some(postsolve::Fate::Substituted(sub_idx));
                }
                let fixed = working.settled(id.slot());
                let how_fixed = how.get(id.slot()).copied().flatten();
                let removable = match working.protected().column(id.slot()) {
                    guard::Guard::Open => true,
                    // A ranked column with a nonzero tie contribution at its fixed value stays
                    // kept at `[value, value]` (still folded out of every row and objective) so
                    // tie coordinate sums match the original problem without an offset.
                    guard::Guard::Ranked => {
                        matches!(
                            how_fixed,
                            Some(record::Fixing::Dominated | record::Fixing::Dual)
                        ) && (listed.lower() == 0
                            || problem
                                .tie()
                                .entries()
                                .iter()
                                .all(|entry| entry.column() != id || entry.scale() == 0))
                    }
                    guard::Guard::Kept | guard::Guard::Aside => false,
                };
                Some(match fixed && removable {
                    true => postsolve::Fate::Fixed {
                        value: listed.lower(),
                        fixing: how_fixed.unwrap_or(record::Fixing::Forced),
                    },
                    false => {
                        let kept = postsolve::Fate::Kept(column::Id::new(next));
                        next = next.saturating_add(1);
                        kept
                    }
                })
            })
            .collect();
        // A merged column follows the column that stands for it: into its reduced column, or to
        // 0 with it where that column was then held as dominated.
        let fates: Vec<postsolve::Fate> = standing
            .iter()
            .zip(&merged)
            .map(|(listed, merged)| match (listed, merged) {
                (Some(listed), _) => Some(*listed),
                (None, Some((into, upper))) => match standing.get(into.slot())? {
                    Some(postsolve::Fate::Kept(kept)) => Some(postsolve::Fate::Merged {
                        into: *kept,
                        upper: *upper,
                    }),
                    Some(postsolve::Fate::Fixed { .. }) => Some(postsolve::Fate::Fixed {
                        value: 0,
                        fixing: record::Fixing::Dominated,
                    }),
                    Some(postsolve::Fate::Merged { .. } | postsolve::Fate::Substituted(_))
                    | None => None,
                },
                (None, None) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let runs = runs::Runs::read(problem, working, &fates, &merged)?;
        // A fixed column's value, kept or not, moves into sides and offsets.
        let folded = |id: column::Id| {
            boxes
                .get(id.slot())
                .filter(|_| working.settled(id.slot()))
                .map(|listed| listed.lower())
        };
        let kept_id = |id: column::Id| match fates.get(id.slot()) {
            Some(postsolve::Fate::Kept(kept)) => Some(*kept),
            Some(
                postsolve::Fate::Fixed { .. }
                | postsolve::Fate::Merged { .. }
                | postsolve::Fate::Substituted(_),
            )
            | None => None,
        };
        let fold = |terms: &[(column::Id, i64)]| -> Option<(Vec<(column::Id, i64)>, i128)> {
            let mut constant = 0_i128;
            let mut left = Vec::with_capacity(terms.len());
            for (id, a) in terms {
                match folded(*id) {
                    Some(value) => {
                        constant = constant.checked_add(i128::from(*a) * i128::from(value))?;
                    }
                    None => left.push((kept_id(*id)?, *a)),
                }
            }
            Some((left, constant))
        };

        let mut written = 0_u64;
        let mut next_row = 0_u32;
        let mut row_fates = Vec::with_capacity(problem.rows().len());
        let mut kept_rows = Vec::new();
        let mut shifted_rows = Vec::new();
        for ((_, listed), standing) in problem.rows().iter().zip(working.rows()) {
            if standing.liveness() == liveness::Liveness::Removed {
                row_fates.push(postsolve::RowFate::Removed);
                continue;
            }
            // A row reads as the working problem holds it: original for untouched rows, or
            // rewritten terms and sides for rows strengthened by primal passes or column merges.
            let own: Vec<(column::Id, i64)> = standing
                .terms()
                .iter()
                .map(|(slot, a)| (column::Id::new(*slot), *a))
                .collect();
            let (terms, constant) = fold(&own)?;
            let lower = match standing.lower() {
                Some(value) => Some(i64::try_from(value.checked_sub(constant)?).ok()?),
                None => None,
            };
            let upper = match standing.upper() {
                Some(value) => Some(i64::try_from(value.checked_sub(constant)?).ok()?),
                None => None,
            };
            let range = match (lower, upper) {
                (Some(lo), Some(hi)) if lo == hi => milp_simplex::row::Range::Equal(lo),
                (Some(lo), Some(hi)) => milp_simplex::row::Range::between(lo, hi).ok()?,
                (Some(lo), None) => milp_simplex::row::Range::AtLeast(lo),
                (None, Some(hi)) => milp_simplex::row::Range::AtMost(hi),
                (None, None) => return None,
            };
            written = written.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            let row_id = row::Id::new(next_row);
            if constant != 0 {
                shifted_rows.push(row_id);
            }
            row_fates.push(postsolve::RowFate::Kept {
                row: row_id,
                constant,
            });
            next_row = next_row.saturating_add(1);
            kept_rows.push(row::Row::new(terms, range, listed.origin()));
        }
        // A joined row is carried by the row it was added into, which a join leaves standing and
        // a later join may itself add into another; the chain ends at a kept row.
        let joins: Vec<(row::Id, row::Id)> = working
            .records()
            .iter()
            .filter_map(|listed| match listed {
                record::Record::Joined { row, into } => Some((*row, *into)),
                record::Record::Tightened { .. }
                | record::Record::CliqueTightened { .. }
                | record::Record::ProbedTightened { .. }
                | record::Record::RowRemoved { .. }
                | record::Record::SideDropped { .. }
                | record::Record::CliqueSubsumedRemoved { .. }
                | record::Record::CliqueRowRemoved { .. }
                | record::Record::CliqueSideDropped { .. }
                | record::Record::RowScaled { .. }
                | record::Record::CoefficientTightened { .. }
                | record::Record::CliqueCoefficientTightened { .. }
                | record::Record::ProbedCoefficientTightened { .. }
                | record::Record::RowMerged { .. }
                | record::Record::ImpliedInteger { .. }
                | record::Record::Substituted { .. }
                | record::Record::BoundSubstituted { .. }
                | record::Record::ProbedSubstituted { .. }
                | record::Record::Fixed { .. }
                | record::Record::Merged { .. } => None,
            })
            .collect();
        for (row, into) in &joins {
            let mut at = *into;
            let mut steps = 0_usize;
            let carried = loop {
                match row_fates.get(at.slot()) {
                    Some(postsolve::RowFate::Kept { row, .. }) => break *row,
                    _ => match joins.iter().find(|(joined, _)| *joined == at) {
                        Some((_, next)) if steps < joins.len() => {
                            at = *next;
                            steps = steps.saturating_add(1);
                        }
                        _ => return None,
                    },
                }
            };
            *row_fates.get_mut(row.slot())? = postsolve::RowFate::Joined { into: carried };
        }
        let mut constants = Vec::with_capacity(working.objectives().len());
        let mut kept_objectives = Vec::with_capacity(constants.capacity());
        let mut shifted_objectives = Vec::new();
        for listed in working.objectives() {
            let mut folded_constant = 0_i128;
            let mut terms = Vec::with_capacity(listed.len());
            for (slot, a) in listed.iter() {
                let id = column::Id::new(slot);
                match folded(id) {
                    Some(value) => {
                        folded_constant =
                            folded_constant.checked_add(a.checked_mul(i128::from(value))?)?;
                    }
                    None => terms.push((kept_id(id)?, i64::try_from(a).ok()?)),
                }
            }
            if folded_constant != 0 {
                shifted_objectives.push(kept_objectives.len());
            }
            let total_constant = listed.offset().checked_add(folded_constant)?;
            written = written.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            constants.push(total_constant);
            kept_objectives.push(objective::Objective::new(terms));
        }
        let kept_row = |id: row::Id| match row_fates.get(id.slot()) {
            Some(postsolve::RowFate::Kept { row, .. }) => Some(*row),
            Some(postsolve::RowFate::Removed | postsolve::RowFate::Joined { .. }) | None => None,
        };
        let levels = problem
            .objectives()
            .levels()
            .map(|(_, listed)| {
                let constant = constants.get(listed.objective().slot()).copied()?;
                let row = match listed.row() {
                    Some(row) => Some(kept_row(row)?),
                    None => None,
                };
                Some(level::Level::new(
                    listed.objective(),
                    listed.offset().checked_add(constant)?,
                    listed.grid(),
                    listed.rule(),
                    row,
                    listed.position(),
                ))
            })
            .collect::<Option<Vec<level::Level>>>()?;
        let records = problem
            .indicators()
            .records()
            .iter()
            .map(|listed| {
                // Its row is protected, so one that is gone is a fault and the problem goes
                // unreduced. The row may have lost a fixed column's term, which is why no
                // reader takes the rule from the row's shape.
                let row = kept_row(listed.row())
                    .ok_or_else(|| invariant::Error::new(&"presolve::emit::indicator"));
                Some(indicator::Indicator::new(
                    kept_id(listed.literal())?,
                    kept_id(listed.forced())?,
                    row.ok()?,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        let entries = problem
            .tie()
            .entries()
            .iter()
            .filter_map(|listed| match fates.get(listed.column().slot()) {
                // A dominated or dual-fixed column removed here contributes 0 to every tie
                // coordinate, and a merged column's share is read on the entry of the column that
                // stands for it.
                Some(
                    postsolve::Fate::Fixed {
                        fixing: record::Fixing::Dominated | record::Fixing::Dual,
                        ..
                    }
                    | postsolve::Fate::Merged { .. },
                ) => None,
                Some(postsolve::Fate::Kept(kept)) => Some(Some(tie::Entry::new(
                    listed.coordinate(),
                    *kept,
                    listed.scale(),
                ))),
                Some(postsolve::Fate::Fixed { .. } | postsolve::Fate::Substituted(_)) | None => {
                    Some(None)
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let kept_slots: Vec<usize> = (0..fates.len())
            .filter(|slot| matches!(fates.get(*slot), Some(postsolve::Fate::Kept(_))))
            .collect();
        let row_slots: Vec<usize> = (0..row_fates.len())
            .filter(|slot| matches!(row_fates.get(*slot), Some(postsolve::RowFate::Kept { .. })))
            .collect();
        let classes = kept_slots
            .iter()
            .map(|slot| problem.priorities().classes().get(*slot).copied().flatten())
            .collect();
        let annotations = problem
            .annotations()
            .entries()
            .iter()
            .map(|entry| {
                let slots = match entry.target() {
                    annotation::Target::Columns => &kept_slots,
                    annotation::Target::Rows => &row_slots,
                };
                let kept = slots
                    .iter()
                    .map(|slot| entry.values().get(*slot).copied().flatten())
                    .collect();
                annotation::Entry::new(entry.key(), entry.target(), kept)
            })
            .collect();
        let kept_columns: Vec<_> = (0_u32..)
            .zip(boxes)
            .zip(working.integrality())
            .filter(|((slot, _), _)| {
                matches!(
                    fates.get(usize::try_from(*slot).unwrap_or(usize::MAX)),
                    Some(postsolve::Fate::Kept(_))
                )
            })
            .map(|((slot, listed), kind)| {
                let free =
                    open::Open::at(working.opens(), usize::try_from(slot).unwrap_or(usize::MAX));
                let side = |free: bool, value: i64| match free {
                    true => column::Side::Free,
                    false => column::Side::Finite(value),
                };
                match free.any() {
                    false => Some(column::Column::new(*listed, *kind)),
                    true => column::Column::sided(
                        side(free.lower, listed.lower()),
                        side(free.upper, listed.upper()),
                        *kind,
                    )
                    .ok(),
                }
            })
            .collect::<Option<Vec<_>>>()?;

        let rows_kept = kept_rows.len();
        let map = map::Map::new(fates, row_fates, runs, working.substitutions().to_vec());
        // The keys never decide whether the reduction is made: carried keys always fit the
        // reduced problem, and if they did not, the reduction is kept without them, which no key
        // table can refuse.
        let keys = runs::Keys::carried(problem.keys(), &map, rows_kept);
        let fits = keys.fits(kept_columns.len(), rows_kept);
        debug_assert!(fits, "carried keys do not fit the reduced problem");
        let keys = if fits { keys } else { key::Keys::default() };
        let reduced = problem::MipProblem::new(
            column::Columns::new(kept_columns),
            row::Rows::new(kept_rows),
            indicator::Indicators::new(records),
            objective::Objectives::new(kept_objectives, levels),
            tie::Order::new(entries),
            priority::Order::new(classes, problem.priorities().indicators()),
            annotation::Annotations::new(annotations),
        )
        .keyed(keys)
        .ok()?;
        if !validate::admissible(
            problem,
            &reduced,
            working,
            &shifted_rows,
            &shifted_objectives,
        ) {
            return None;
        }

        Some((reduced, map, written))
    }
}
