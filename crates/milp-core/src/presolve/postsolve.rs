//! Bidirectional postsolve mapping between original and presolved MIP problems.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.

pub(crate) mod map {
    //! Postsolve column/row maps, merged runs, and LIFO substitution recovery.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::model::column;
    use crate::presolve::postsolve;

    // Per original column its fate, per reduced column its original, per original row its fate, the
    // merged runs in order of their reduced column, and unit-pivot substitutions in substitution order.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Map {
        columns: Vec<postsolve::Fate>,
        originals: Vec<column::Id>,
        rows: Vec<postsolve::RowFate>,
        runs: Vec<run::Run>,
        substitutions: Vec<substitution::Substitution>,
    }

    impl Map {
        pub(crate) fn new(
            columns: Vec<postsolve::Fate>,
            rows: Vec<postsolve::RowFate>,
            runs: Vec<run::Run>,
            substitutions: Vec<substitution::Substitution>,
        ) -> Map {
            let originals = (0_u32..)
                .zip(&columns)
                .filter_map(|(slot, listed)| match listed {
                    postsolve::Fate::Kept(_) => Some(column::Id::new(slot)),
                    postsolve::Fate::Fixed { .. }
                    | postsolve::Fate::Merged { .. }
                    | postsolve::Fate::Substituted(_) => None,
                })
                .collect();

            Map {
                columns,
                originals,
                rows,
                runs,
                substitutions,
            }
        }

        pub(crate) fn columns(&self) -> &[postsolve::Fate] {
            &self.columns
        }

        pub(crate) fn originals(&self) -> &[column::Id] {
            &self.originals
        }

        pub(crate) fn runs(&self) -> &[run::Run] {
            &self.runs
        }

        pub(crate) fn substitutions(&self) -> &[substitution::Substitution] {
            &self.substitutions
        }

        // The run a reduced column holds the total of.
        pub(crate) fn run(&self, head: column::Id) -> Option<&run::Run> {
            self.runs
                .binary_search_by_key(&head, run::Run::head)
                .ok()
                .and_then(|at| self.runs.get(at))
        }

        pub(crate) fn rows(&self) -> &[postsolve::RowFate] {
            &self.rows
        }

        pub(crate) fn crush_row_substituted(
            &self,
            terms: &[(column::Id, i64)],
            range: row::Range,
        ) -> Option<(Vec<(column::Id, i64)>, row::Range)> {
            let mut coeffs: BTreeMap<u32, i128> = BTreeMap::new();
            for &(column, a) in terms {
                let entry = coeffs.entry(column.get()).or_insert(0);
                *entry = entry.checked_add(i128::from(a))?;
            }
            let mut constant = 0_i128;
            for sub in self.substitutions() {
                let Some(coeff) = coeffs.remove(&sub.column().get()) else {
                    continue;
                };
                if coeff == 0 {
                    continue;
                }
                constant = constant.checked_add(coeff.checked_mul(sub.rhs())?)?;
                for &(col, c) in sub.terms() {
                    let entry = coeffs.entry(col.get()).or_insert(0);
                    *entry = entry.checked_add(coeff.checked_mul(i128::from(c))?)?;
                }
            }
            let mut kept = Vec::with_capacity(coeffs.len());
            for (slot, coeff) in &coeffs {
                if *coeff == 0 {
                    continue;
                }
                let idx = usize::try_from(*slot).ok()?;
                match self.columns().get(idx)? {
                    postsolve::Fate::Kept(id) => kept.push((*id, i64::try_from(*coeff).ok()?)),
                    postsolve::Fate::Fixed { value, .. } => {
                        constant = constant.checked_add(coeff.checked_mul(i128::from(*value))?)?;
                    }
                    postsolve::Fate::Merged { .. } => {}
                    postsolve::Fate::Substituted(_) => return None,
                }
            }
            for run in self.runs() {
                let mut members = run
                    .members()
                    .iter()
                    .map(|(column, _)| coeffs.get(&column.get()).copied().unwrap_or(0));
                let first = members.next()?;
                if members.any(|a| a != first) {
                    return None;
                }
                let standing = kept.iter().any(|(id, _)| *id == run.head());
                if first != 0 && !standing {
                    kept.push((run.head(), i64::try_from(first).ok()?));
                }
            }

            Some((kept, postsolve::Postsolve::shifted(range, constant)?))
        }
    }

    pub(crate) mod run {
        use crate::model::column;

        // One run of merged columns: the reduced column that holds their total, the original columns in
        // the order the total fills them, each with its own upper bound (every lower bound is 0) and its
        // first tie coordinate and scale there, and, where they sit on different tie coordinates, the
        // lowest of those and the others, in order.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Run {
            head: column::Id,
            members: Vec<(column::Id, i64)>,
            ties: Vec<Option<(u32, i64)>>,
            low: Option<u32>,
            rest: Vec<u32>,
        }

        impl Run {
            pub(crate) fn new(
                head: column::Id,
                listed: Vec<(column::Id, i64, Option<(u32, i64)>)>,
            ) -> Run {
                let mut coordinates: Vec<u32> = listed
                    .iter()
                    .filter_map(|(_, _, tie)| tie.map(|(coordinate, _)| coordinate))
                    .collect();
                coordinates.sort_unstable();
                coordinates.dedup();
                let mut coordinates = coordinates.into_iter();

                Run {
                    head,
                    members: listed
                        .iter()
                        .map(|(column, upper, _)| (*column, *upper))
                        .collect(),
                    ties: listed.iter().map(|(_, _, tie)| *tie).collect(),
                    low: coordinates.next(),
                    rest: coordinates.collect(),
                }
            }

            pub(crate) fn head(&self) -> column::Id {
                self.head
            }

            pub(crate) fn members(&self) -> &[(column::Id, i64)] {
                &self.members
            }

            // A total over the run's columns, each filled to its own upper bound before the next. A
            // total past the run's box, which no point of the reduced problem holds, is left on the last
            // column rather than lost.
            pub(crate) fn split(&self, total: i64) -> Vec<(column::Id, i64)> {
                let mut left = total;
                let last = self.members.len().saturating_sub(1);

                (0_usize..)
                    .zip(&self.members)
                    .map(|(at, (column, upper))| {
                        let taken = match at == last {
                            true => left,
                            false => left.clamp(0, *upper),
                        };
                        left = left.saturating_sub(taken);
                        (*column, taken)
                    })
                    .collect()
            }

            // The same split of a floating-point total.
            pub(crate) fn split_relaxed(&self, total: f64) -> Vec<(column::Id, f64)> {
                let mut left = total;
                let last = self.members.len().saturating_sub(1);

                (0_usize..)
                    .zip(&self.members)
                    .map(|(at, (column, upper))| {
                        let taken = match at == last {
                            true => left,
                            false => left.clamp(0.0, *upper as f64),
                        };
                        left -= taken;
                        (*column, taken)
                    })
                    .collect()
            }

            // A rank's tie amounts as the reduced problem reads them: a run on several coordinates has
            // its amounts summed at the lowest and 0 at the others. An original split the way back would
            // not give, a later column holding some of the total while an earlier one is short of its
            // upper bound, ranks after the way back's own split of the same total in the original, so it
            // reads -1 at the run's next coordinate: after every reduced point that agrees with it up to
            // there, which reads 0 at it, and in the place the coordinates before give it otherwise.
            pub(crate) fn fold(&self, tie: &mut [i64]) {
                let Some((low, rest)) = self.folded() else {
                    return;
                };
                let slot = |coordinate: u32| usize::try_from(coordinate).unwrap_or(usize::MAX);
                let amount = |coordinate: u32| tie.get(slot(coordinate)).copied().unwrap_or(0);
                let mut short = false;
                let mut off = false;
                for ((_, upper), listed) in self.members.iter().zip(&self.ties) {
                    let Some((coordinate, scale)) = listed else {
                        continue;
                    };
                    let held = i128::from(amount(*coordinate));
                    off |= short && held != 0;
                    short |= held != i128::from(*scale).saturating_mul(i128::from(*upper));
                }
                let mut moved = 0_i64;
                for coordinate in rest {
                    if let Some(listed) = tie.get_mut(slot(*coordinate)) {
                        moved = moved.saturating_add(*listed);
                        *listed = 0;
                    }
                }
                if let Some(listed) = tie.get_mut(slot(low)) {
                    *listed = listed.saturating_add(moved);
                }
                if off && let Some(listed) = rest.first().and_then(|next| tie.get_mut(slot(*next)))
                {
                    *listed = -1;
                }
            }

            // The coordinate the run's whole amount is read at in the reduced problem, and the others
            // its columns were on, which read 0 there.
            fn folded(&self) -> Option<(u32, &[u32])> {
                match self.rest.is_empty() {
                    true => None,
                    false => Some((self.low?, &self.rest)),
                }
            }
        }
    }

    pub(crate) mod substitution {
        use crate::model::column;
        use crate::space::point;

        // One unit-pivot equality substitution `column = rhs + sum (j, c_j) * x_j` in original column ids,
        // applied in reverse (LIFO) order during postsolve so chained substitutions recover every column
        // in exact arithmetic.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Substitution {
            column: column::Id,
            rhs: i128,
            terms: Vec<(column::Id, i64)>,
        }

        impl Substitution {
            pub(crate) fn new(
                column: column::Id,
                rhs: i128,
                terms: Vec<(column::Id, i64)>,
            ) -> Substitution {
                Substitution { column, rhs, terms }
            }

            pub(crate) fn column(&self) -> column::Id {
                self.column
            }

            pub(crate) fn rhs(&self) -> i128 {
                self.rhs
            }

            pub(crate) fn terms(&self) -> &[(column::Id, i64)] {
                &self.terms
            }

            // Exact integer evaluation over original column values in i128, clamped to i64 only if an
            // out-of-range caller point exceeds i64.
            pub(crate) fn evaluate_i64(&self, values: &[i64]) -> i64 {
                let mut acc = self.rhs;
                for &(col, coeff) in &self.terms {
                    let val = values.get(col.slot()).copied().unwrap_or(0);
                    acc = acc.saturating_add(i128::from(coeff).saturating_mul(i128::from(val)));
                }
                match i64::try_from(acc) {
                    Ok(val) => val,
                    Err(_) if acc < 0 => i64::MIN,
                    Err(_) => i64::MAX,
                }
            }

            // Exact checked integer evaluation over original column values, returning `None` if a
            // referenced column is missing or the exact value overflows `i64`.
            pub(crate) fn try_evaluate_i64(&self, values: &[i64]) -> Option<i64> {
                let mut acc = self.rhs;
                for &(col, coeff) in &self.terms {
                    let val = *values.get(col.slot())?;
                    let term = i128::from(coeff).checked_mul(i128::from(val))?;
                    acc = acc.checked_add(term)?;
                }

                i64::try_from(acc).ok()
            }

            // Exact checked i128 evaluation over a complete original point.
            pub(crate) fn evaluate_checked(&self, point: &point::Point) -> Option<i128> {
                let mut acc = self.rhs;
                for &(col, coeff) in &self.terms {
                    let val = point.value(col)?;
                    let term = i128::from(coeff).checked_mul(i128::from(val))?;
                    acc = acc.checked_add(term)?;
                }

                Some(acc)
            }

            // Exact checked i128 evaluation for a scaled rational point `values[j] / scale`.
            pub(crate) fn evaluate_scaled(&self, values: &[i128], scale: i128) -> Option<i128> {
                let mut acc = self.rhs.checked_mul(scale)?;
                for &(col, coeff) in &self.terms {
                    let val = *values.get(col.slot())?;
                    let term = i128::from(coeff).checked_mul(val)?;
                    acc = acc.checked_add(term)?;
                }

                Some(acc)
            }

            // Floating-point evaluation for relaxed points.
            pub(crate) fn evaluate_f64(&self, values: &[f64]) -> f64 {
                let mut acc = self.rhs as f64;
                for &(col, coeff) in &self.terms {
                    let val = values.get(col.slot()).copied().unwrap_or(0.0);
                    acc += (coeff as f64) * val;
                }

                acc
            }
        }
    }
}

use std::borrow::Cow;

use milp_simplex::row as engine_row;

use crate::model::{column, row};
use crate::presolve::record;
use crate::space::{self, point, solution};

/// Bidirectional mapping between an original problem and its presolved form.
///
/// Maps reduced points (integral, scaled rational, or relaxed) back to original columns by
/// restoring fixed values, splitting merged runs in tie order, and evaluating substituted columns
/// in reverse (LIFO) order. Also crushes original points, linear rows, row multipliers, and
/// lexicographic ranks onto the reduced problem. An identity postsolve carries no map and costs
/// nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    map: Option<map::Map>,
    records: Vec<record::Record>,
}

/// Fate of an original column in the reduced problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fate {
    /// Column survived presolve under this reduced column identifier (possibly with equal bounds).
    Kept(column::Id),
    /// Column was removed at a single value for the recorded [`record::Fixing`] reason.
    Fixed {
        /// Value taken by the removed column.
        value: i64,
        /// Justification under which the column was fixed.
        fixing: record::Fixing,
    },
    /// Column was merged into a parallel run stood for by reduced column `into`.
    Merged {
        /// Reduced column holding the merged run's sum.
        into: column::Id,
        /// This original column's own upper bound (its lower bound is `0`).
        upper: i64,
    },
    /// Column was eliminated via an exact implied-free unit-pivot defining equality stored at
    /// this index in the postsolve substitution list.
    Substituted(u32),
}

/// Fate of an original row in the reduced problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowFate {
    /// Row survived presolve under reduced identifier `row`, with `constant` shifted from fixed
    /// columns into its sides.
    Kept {
        /// Reduced row identifier.
        row: row::Id,
        /// Sum of fixed column contributions subtracted from the row's sides.
        constant: i128,
    },
    /// Row was removed because active variable bounds already satisfied its range.
    Removed,
    /// Merged column's gate row was folded into the surviving reduced row `into`.
    Joined {
        /// Reduced row carrying the combined constraint.
        into: row::Id,
    },
}

impl Postsolve {
    /// Creates an identity postsolve representing an unreduced problem.
    pub fn identity() -> Postsolve {
        Postsolve {
            map: None,
            records: Vec::new(),
        }
    }

    /// Returns `true` when no reductions were applied and this mapping is the identity.
    pub fn is_identity(&self) -> bool {
        self.map.is_none()
    }

    /// Returns all reduction records applied during presolve, in application order.
    pub fn records(&self) -> &[record::Record] {
        &self.records
    }

    /// Returns the fate of original `column`, or `None` if `column` is out of range.
    pub fn status(&self, column: column::Id) -> Option<Fate> {
        match &self.map {
            None => Some(Fate::Kept(column)),
            Some(map) => map.columns().get(column.slot()).copied(),
        }
    }

    /// Returns the original column identifier corresponding to reduced `column`, or `None` if
    /// out of range.
    pub fn original(&self, column: column::Id) -> Option<column::Id> {
        match &self.map {
            None => Some(column),
            Some(map) => map.originals().get(column.slot()).copied(),
        }
    }

    /// Returns the original columns represented by reduced `column`, paired with each member's
    /// upper bound when `column` stands for a merged run (in uncrush fill order), or a single
    /// `(original, None)` entry otherwise.
    pub fn members(&self, column: column::Id) -> Vec<(column::Id, Option<i64>)> {
        match self.map.as_ref().and_then(|map| map.run(column)) {
            Some(run) => run
                .members()
                .iter()
                .map(|(member, upper)| (*member, Some(*upper)))
                .collect(),
            None => self
                .original(column)
                .map(|original| (original, None))
                .into_iter()
                .collect(),
        }
    }

    /// Returns the fate of original `row`, or `None` if `row` is out of range.
    pub fn row(&self, row: row::Id) -> Option<RowFate> {
        match &self.map {
            None => Some(RowFate::Kept { row, constant: 0 }),
            Some(map) => map.rows().get(row.slot()).copied(),
        }
    }

    /// Lifts a reduced integral `point` back to original column order, restoring fixed values,
    /// splitting merged runs, and evaluating substituted columns in reverse (LIFO) order.
    pub fn uncrush<'p>(&self, point: &'p point::Point) -> Cow<'p, point::Point> {
        let Some(map) = &self.map else {
            return Cow::Borrowed(point);
        };

        let mut values: Vec<i64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => point.value(*id).unwrap_or(0),
                Fate::Fixed { value, .. } => *value,
                Fate::Merged { .. } | Fate::Substituted(_) => 0,
            })
            .collect();
        for run in map.runs() {
            for (column, taken) in run.split(point.value(run.head()).unwrap_or(0)) {
                if let Some(value) = values.get_mut(column.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_i64(&values);
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        Cow::Owned(point::Point::new(values))
    }

    /// Lifts a reduced integral `point` back to original column order, returning `None` if a kept
    /// column is missing or any substituted column's exact LIFO recovery overflows `i64`.
    pub fn try_uncrush<'p>(&self, point: &'p point::Point) -> Option<Cow<'p, point::Point>> {
        let Some(map) = &self.map else {
            return Some(Cow::Borrowed(point));
        };

        let mut values: Vec<i64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => point.value(*id),
                Fate::Fixed { value, .. } => Some(*value),
                Fate::Merged { .. } | Fate::Substituted(_) => Some(0),
            })
            .collect::<Option<Vec<i64>>>()?;
        for run in map.runs() {
            for (column, taken) in run.split(point.value(run.head())?) {
                if let Some(value) = values.get_mut(column.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.try_evaluate_i64(&values)?;
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        Some(Cow::Owned(point::Point::new(values)))
    }

    /// Evaluates substituted columns selected by `should_settle` in reverse (LIFO) order over an
    /// original point's `values` slice.
    pub fn settle_substituted(
        &self,
        values: &mut [i64],
        should_settle: impl Fn(column::Id) -> bool,
    ) {
        let Some(map) = &self.map else {
            return;
        };
        for sub in map.substitutions().iter().rev() {
            if should_settle(sub.column()) {
                let evaluated = sub.evaluate_i64(values);
                if let Some(slot) = values.get_mut(sub.column().slot()) {
                    *slot = evaluated;
                }
            }
        }
    }

    /// Lifts a scaled rational point `values[j] / scale` (`scale > 0`) from reduced columns back
    /// to original columns via exact LIFO substitution evaluation, returning `None` if `scale <= 0`,
    /// merged runs are present, a column is missing, or any lifted numerator overflows `i64`.
    pub fn uncrush_scaled(&self, values: &[i64], scale: i64) -> Option<Vec<i64>> {
        if scale <= 0 {
            return None;
        }
        let Some(map) = &self.map else {
            return Some(values.to_vec());
        };
        if !map.runs().is_empty() {
            return None;
        }
        let scale_i128 = i128::from(scale);
        let mut lifted: Vec<i128> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => Some(i128::from(*values.get(id.slot())?)),
                Fate::Fixed { value, .. } => i128::from(*value).checked_mul(scale_i128),
                Fate::Substituted(_) => Some(0),
                Fate::Merged { .. } => None,
            })
            .collect::<Option<Vec<_>>>()?;
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_scaled(&lifted, scale_i128)?;
            if let Some(slot) = lifted.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        lifted.into_iter().map(|v| i64::try_from(v).ok()).collect()
    }

    /// Returns `true` when every original feasible point admits a reduced representation (false
    /// after any dominated fixing, dual fixing, or parallel column merge).
    pub fn keeps_every_point(&self) -> bool {
        self.map.as_ref().is_none_or(|map| {
            map.runs().is_empty()
                && !map.columns().iter().any(|listed| {
                    matches!(
                        listed,
                        Fate::Fixed {
                            fixing: record::Fixing::Dominated | record::Fixing::Dual,
                            ..
                        }
                    )
                })
                && !self.records.iter().any(|listed| {
                    matches!(
                        listed,
                        record::Record::Fixed {
                            fixing: record::Fixing::Dominated | record::Fixing::Dual,
                            ..
                        }
                    )
                })
        })
    }

    /// Returns `true` when reduced `column` carries the sum of a merged column run.
    pub fn stands(&self, column: column::Id) -> bool {
        self.map
            .as_ref()
            .is_some_and(|map| map.run(column).is_some())
    }

    /// Lifts a reduced floating-point `point` back to original column order.
    pub fn uncrush_relaxed(&self, point: point::Relaxed) -> point::Relaxed {
        let Some(map) = &self.map else {
            return point;
        };

        let mut values: Vec<f64> = map
            .columns()
            .iter()
            .map(|listed| match listed {
                Fate::Kept(id) => point.value(*id).unwrap_or(0.0),
                Fate::Fixed { value, .. } => *value as f64,
                Fate::Merged { .. } | Fate::Substituted(_) => 0.0,
            })
            .collect();
        for run in map.runs() {
            for (column, taken) in run.split_relaxed(point.value(run.head()).unwrap_or(0.0)) {
                if let Some(value) = values.get_mut(column.slot()) {
                    *value = taken;
                }
            }
        }
        for sub in map.substitutions().iter().rev() {
            let evaluated = sub.evaluate_f64(&values);
            if let Some(slot) = values.get_mut(sub.column().slot()) {
                *slot = evaluated;
            }
        }

        point::Relaxed::new(values)
    }

    /// Projects an original integral `point` onto the reduced columns, summing merged runs and
    /// returning `None` if `point` violates a forced/probed/dominated/dual fixing, breaks a
    /// defining substitution equality, or overflows `i64`.
    pub fn crush(&self, point: point::Point) -> Option<point::Point> {
        let Some(map) = &self.map else {
            return Some(point);
        };
        let broken = (0_u32..)
            .zip(map.columns())
            .any(|(slot, listed)| match listed {
                Fate::Fixed {
                    value,
                    fixing:
                        record::Fixing::Forced
                        | record::Fixing::Probed
                        | record::Fixing::Dominated
                        | record::Fixing::Dual,
                } => point.value(column::Id::new(slot)) != Some(*value),
                Fate::Fixed {
                    fixing: record::Fixing::Chosen,
                    ..
                }
                | Fate::Kept(_)
                | Fate::Merged { .. }
                | Fate::Substituted(_) => false,
            })
            || self.records.iter().any(|listed| match listed {
                record::Record::Fixed {
                    column,
                    value,
                    fixing: record::Fixing::Dominated | record::Fixing::Dual,
                } => point.value(*column) != Some(*value),
                _ => false,
            });
        if broken {
            return None;
        }
        for sub in map.substitutions() {
            let expected = sub.evaluate_checked(&point)?;
            let actual = i128::from(point.value(sub.column())?);
            if actual != expected {
                return None;
            }
        }

        let mut values = map
            .originals()
            .iter()
            .map(|id| point.value(*id))
            .collect::<Option<Vec<i64>>>()?;
        for run in map.runs() {
            let total = run.members().iter().try_fold(0_i64, |total, (column, _)| {
                total.checked_add(point.value(*column)?)
            })?;
            *values.get_mut(run.head().slot())? = total;
        }

        Some(point::Point::new(values))
    }

    /// Rewrites an original linear row `(terms, range)` over the reduced columns, expanding
    /// substitutions in forward order, folding fixed columns into the sides, and collapsing merged
    /// runs; returns `None` if any coefficient or side leaves `i64` or a merged run has unequal
    /// coefficients in `terms`.
    pub fn crush_row(
        &self,
        terms: &[(column::Id, i64)],
        range: engine_row::Range,
    ) -> Option<(Vec<(column::Id, i64)>, engine_row::Range)> {
        let Some(map) = &self.map else {
            return Some((terms.to_vec(), range));
        };
        if !map.substitutions().is_empty() {
            return map.crush_row_substituted(terms, range);
        }
        let coefficient = |column: column::Id| {
            terms
                .iter()
                .find(|(listed, _)| *listed == column)
                .map_or(0, |(_, a)| *a)
        };
        let mut constant = 0_i128;
        let mut kept = Vec::with_capacity(terms.len());
        for (column, a) in terms {
            match map.columns().get(column.slot())? {
                Fate::Kept(id) => kept.push((*id, *a)),
                Fate::Fixed { value, .. } => {
                    constant =
                        constant.checked_add(i128::from(*a).checked_mul(i128::from(*value))?)?;
                }
                // Read with its run below, on the column that stands for it.
                Fate::Merged { .. } => {}
                Fate::Substituted(_) => return None,
            }
        }
        for run in map.runs() {
            let mut members = run.members().iter().map(|(column, _)| coefficient(*column));
            let first = members.next()?;
            if members.any(|a| a != first) {
                return None;
            }
            let standing = kept.iter().any(|(id, _)| *id == run.head());
            if first != 0 && !standing {
                kept.push((run.head(), first));
            }
        }

        Some((kept, Postsolve::shifted(range, constant)?))
    }

    /// Projects a per-original-row slice of values onto the surviving reduced rows.
    pub fn crush_multipliers<T: Clone>(&self, values: &[T]) -> Vec<T> {
        let Some(map) = &self.map else {
            return values.to_vec();
        };

        map.rows()
            .iter()
            .zip(values)
            .filter_map(|(listed, value)| match listed {
                RowFate::Kept { .. } => Some(value.clone()),
                RowFate::Removed | RowFate::Joined { .. } => None,
            })
            .collect()
    }

    /// Projects an original lexicographic `rank` onto the reduced problem, folding merged run tie
    /// coordinates to match the reduced problem's tie representation.
    pub fn crush_rank(&self, rank: &solution::Rank) -> solution::Rank {
        let Some(map) = &self.map else {
            return rank.clone();
        };
        if map.runs().is_empty() {
            return rank.clone();
        }
        let mut tie = rank.tie().to_vec();
        for listed in map.runs() {
            listed.fold(&mut tie);
        }

        solution::Rank::new(rank.levels().to_vec(), tie)
    }

    pub(crate) fn new(map: map::Map, records: Vec<record::Record>) -> Postsolve {
        Postsolve {
            map: Some(map),
            records,
        }
    }

    // A range less a constant on both sides; none when a side leaves i64.
    pub(crate) fn shifted(range: engine_row::Range, constant: i128) -> Option<engine_row::Range> {
        let less = |side: i64| i64::try_from(i128::from(side).checked_sub(constant)?).ok();

        match range {
            engine_row::Range::Equal(value) => Some(engine_row::Range::Equal(less(value)?)),
            engine_row::Range::AtLeast(value) => Some(engine_row::Range::AtLeast(less(value)?)),
            engine_row::Range::AtMost(value) => Some(engine_row::Range::AtMost(less(value)?)),
            engine_row::Range::Between(between) => {
                engine_row::Range::between(less(between.lower())?, less(between.upper())?).ok()
            }
        }
    }
}

impl space::Uncrush for Postsolve {
    fn uncrush(&self, point: &point::Point) -> point::Point {
        Postsolve::uncrush(self, point).into_owned()
    }
}
