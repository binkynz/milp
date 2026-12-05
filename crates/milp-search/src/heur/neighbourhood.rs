//! Relaxation-induced (RINS), relaxation-enforced (RENS), local branching, and proximity
//! search sub-problem constructions.
//!
//! # References
//!
//! - Timo Berthold (2014). RENS: the optimal rounding. Mathematical Programming Computation 6(1):33-54.
//! - Matteo Fischetti, Andrea Lodi (2003). Local branching. Mathematical Programming 98(1-3):23-47.
//! - Matteo Fischetti, Michele Monaci (2014). Proximity search for 0-1 mixed-integer convex programming. Journal of Heuristics 20(6):709-731.

use std::cmp::Reverse;

use milp_core::model::{column, key, level, objective, problem, ratio, row};
use milp_core::space::point;
use milp_simplex::{column as engine_column, row as engine_row};

/// Set of integer-column fixings where an incumbent point and a relaxed reference point agree.
///
/// Floating-point agreement only chooses which integer columns to fix; the resulting child problem
/// narrows bounds only, so every feasible point of the child is feasible for the parent problem.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Neighbourhood {
    fixed: Vec<(column::Id, i64)>,
    integers: usize,
}

impl Neighbourhood {
    // How far the relaxation's value may lie from the held point's for the two to agree; the
    // relaxation is floating point, so an exact match is not asked for.
    const AGREE: f64 = 1e-6;

    /// Builds a neighborhood by fixing non-singleton integer columns where `point` and `reference`
    /// agree within `1e-6`; returns `None` if either point is missing a column or `point` lies
    /// outside an integer column's bounds.
    pub fn of(
        problem: &problem::MipProblem,
        point: &point::Point,
        reference: &point::Relaxed,
    ) -> Option<Neighbourhood> {
        let mut fixed = Vec::new();
        let mut integers = 0_usize;
        for (id, listed) in problem.columns().iter() {
            if listed.integrality() != column::Integrality::Integer {
                continue;
            }
            let value = point.value(id)?;
            let lower = listed.bounds().lower();
            let upper = listed.bounds().upper();
            if value < lower || value > upper {
                return None;
            }
            if lower == upper {
                continue;
            }
            integers = integers.saturating_add(1);
            let relaxed = reference.value(id)?;
            // Rounded to the nearest f64, which only chooses what to fix.
            let held = value as f64;
            if (relaxed - held).abs() <= Self::AGREE {
                fixed.push((id, value));
            }
        }

        Some(Neighbourhood { fixed, integers })
    }

    /// Builds a neighborhood by fixing non-singleton integer columns where `point` agrees within
    /// `1e-6` with every relaxed point in `references`; returns `None` if `references` is empty,
    /// any point is missing a column, or `point` lies outside an integer column's bounds.
    pub fn of_many(
        problem: &problem::MipProblem,
        point: &point::Point,
        references: &[&point::Relaxed],
    ) -> Option<Neighbourhood> {
        if references.is_empty() {
            return None;
        }
        let mut fixed = Vec::new();
        let mut integers = 0_usize;
        for (id, listed) in problem.columns().iter() {
            if listed.integrality() != column::Integrality::Integer {
                continue;
            }
            let value = point.value(id)?;
            let lower = listed.bounds().lower();
            let upper = listed.bounds().upper();
            if value < lower || value > upper {
                return None;
            }
            if lower == upper {
                continue;
            }
            integers = integers.saturating_add(1);
            let held = value as f64;
            let mut agrees = true;
            for reference in references {
                let relaxed = reference.value(id)?;
                if !relaxed.is_finite() || (relaxed - held).abs() > Self::AGREE {
                    agrees = false;
                    break;
                }
            }
            if agrees {
                fixed.push((id, value));
            }
        }

        Some(Neighbourhood { fixed, integers })
    }

    /// Builds a neighborhood like [`Neighbourhood::of`], greedily fixing additional disagreed
    /// integer columns in ascending `|x_lp - x_inc|` order (ties by canonical column id) up to
    /// `min(ceil(floor * integers), integers - 1)` when strict agreement falls below `floor`.
    pub fn soft_of(
        problem: &problem::MipProblem,
        point: &point::Point,
        reference: &point::Relaxed,
        floor: ratio::Ratio,
    ) -> Option<Neighbourhood> {
        let mut fixed = Vec::new();
        let mut disagreed = Vec::new();
        let mut integers = 0_usize;
        for (id, listed) in problem.columns().iter() {
            if listed.integrality() != column::Integrality::Integer {
                continue;
            }
            let value = point.value(id)?;
            let lower = listed.bounds().lower();
            let upper = listed.bounds().upper();
            if value < lower || value > upper {
                return None;
            }
            if lower == upper {
                continue;
            }
            integers = integers.saturating_add(1);
            let relaxed = reference.value(id)?;
            if !relaxed.is_finite() {
                return None;
            }
            let held = value as f64;
            let distance = (relaxed - held).abs();
            if distance <= Self::AGREE {
                fixed.push((id, value));
            } else {
                disagreed.push((distance, id, value));
            }
        }

        let target = usize::try_from(
            u128::from(floor.numerator())
                .saturating_mul(u128::try_from(integers).unwrap_or(u128::MAX))
                .div_ceil(u128::from(floor.denominator().get())),
        )
        .unwrap_or(usize::MAX)
        .min(integers.saturating_sub(1));
        if fixed.len() < target && !disagreed.is_empty() {
            disagreed
                .sort_by(|(ld, lid, _), (rd, rid, _)| ld.total_cmp(rd).then_with(|| lid.cmp(rid)));
            let take = target.saturating_sub(fixed.len());
            fixed.extend(disagreed.into_iter().take(take).map(|(_, id, v)| (id, v)));
            fixed.sort_by_key(|(id, _)| *id);
        }

        Some(Neighbourhood { fixed, integers })
    }

    /// Creates a neighborhood directly from a sorted list of `(column, value)` integer fixings out
    /// of `integers` non-singleton integer columns.
    pub fn fixing(fixed: Vec<(column::Id, i64)>, integers: usize) -> Neighbourhood {
        Neighbourhood { fixed, integers }
    }

    /// Returns the fixed integer columns and their values in canonical column order.
    pub fn fixed(&self) -> &[(column::Id, i64)] {
        &self.fixed
    }

    /// Returns the count of non-singleton integer columns in the problem.
    pub fn integers(&self) -> usize {
        self.integers
    }

    /// Returns the number of non-singleton integer columns left free in the neighborhood.
    pub fn free(&self) -> usize {
        self.integers.saturating_sub(self.fixed.len())
    }

    /// Returns `true` when at least `floor` of the non-singleton integer columns are fixed and at
    /// least one integer column remains free.
    pub fn reaches(&self, floor: ratio::Ratio) -> bool {
        let fixed = u128::try_from(self.fixed.len()).unwrap_or(u128::MAX);
        let integers = u128::try_from(self.integers).unwrap_or(u128::MAX);
        let floor = u128::from(floor.numerator())
            .saturating_mul(integers)
            .div_ceil(u128::from(floor.denominator().get()));

        self.free() > 0 && fixed >= floor
    }

    /// Builds a copy of `problem` with every fixed column locked to its neighborhood value,
    /// returning `None` if a fixed bound or rebuilt problem is invalid.
    pub fn child(&self, problem: &problem::MipProblem) -> Option<problem::MipProblem> {
        let mut fixing = self.fixed.iter().peekable();
        let columns = problem
            .columns()
            .iter()
            .map(
                |(id, listed)| match fixing.next_if(|(fixed, _)| *fixed == id) {
                    Some((_, value)) => engine_column::Bounds::new(*value, *value)
                        .ok()
                        .map(|fixed| column::Column::new(fixed, listed.integrality())),
                    None => Some(*listed),
                },
            )
            .collect::<Option<Vec<_>>>()?;

        problem::MipProblem::new(
            column::Columns::new(columns),
            problem.rows().clone(),
            problem.indicators().clone(),
            problem.objectives().clone(),
            problem.tie().clone(),
            problem.priorities().clone(),
            problem.annotations().clone(),
        )
        .keyed(problem.keys().clone())
        .ok()
    }
}

/// Integer-column bound narrowings derived from an LP relaxation optimum (RENS, Berthold 2014).
///
/// Integral relaxation entries within `1e-6` of an integer inside the column's bounds are fixed
/// to that integer; fractional entries are narrowed to `[floor(x), ceil(x)]` clamped to the
/// original bounds. Because only integer bounds are narrowed, every feasible point of
/// [`Rens::child`] is feasible for the parent problem.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rens {
    narrowed: Vec<Narrowing>,
    fixed: usize,
    tightened: usize,
    integers: usize,
}

impl Rens {
    // How close a relaxed entry must lie to an integer to fix the column at that integer.
    const AGREE: f64 = 1e-6;
    // Exact IEEE-754 bounds for integer `f64` values representable as `i64`: `[-2^63, 2^63)`.
    const MIN_I64_F64: f64 = i64::MIN as f64;
    const PAST_MAX_I64_F64: f64 = -(i64::MIN as f64);

    /// Builds a RENS neighborhood from `reference` over `problem`.
    ///
    /// Returns `None` if `reference` is missing any non-singleton integer column or carries a
    /// non-finite value on one.
    pub fn of(problem: &problem::MipProblem, reference: &point::Relaxed) -> Option<Rens> {
        Rens::of_floor(problem, reference, ratio::Ratio::ZERO)
    }

    /// Builds a RENS neighborhood from `reference` over `problem`, greedily fixing additional
    /// nearly-integral integer columns when fewer than `floor` satisfy `|x - round(x)| <= 1e-6`.
    ///
    /// Unfixed non-singleton integer columns are ranked by ascending `|x - target|` (where
    /// `target` is `round(x)` clamped to `[lower, upper]`) with canonical column-id tie-breaking,
    /// fixing up to `min(ceil(floor * integers), integers - 1)` columns so at least one integer
    /// column remains free. Returns `None` if `reference` is missing any non-singleton integer
    /// column or carries a non-finite value on one.
    pub fn of_floor(
        problem: &problem::MipProblem,
        reference: &point::Relaxed,
        floor: ratio::Ratio,
    ) -> Option<Rens> {
        let ncols = problem.columns().len();
        let mut cost_abs = vec![0_u64; ncols];
        if let Some(listed) = problem.objectives().level(level::Id::new(0))
            && let Some(obj) = problem.objectives().objective(listed.objective())
        {
            for (col, coeff) in obj.terms() {
                if let Some(entry) = cost_abs.get_mut(col.slot()) {
                    *entry = (*entry).max(coeff.unsigned_abs());
                }
            }
        }
        let mut couplings = vec![Coupling::Uncoupled; ncols];
        for (_, row) in problem.rows().iter() {
            let has_continuous = row.terms().iter().any(|(col, _)| {
                problem
                    .columns()
                    .get(*col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Continuous)
            });
            if !has_continuous {
                continue;
            }
            for (col, _) in row.terms() {
                if let Some(c) = problem.columns().get(*col)
                    && c.integrality() == column::Integrality::Integer
                    && c.bounds().lower() >= 0
                    && c.bounds().upper() <= 1
                    && let Some(entry) = couplings.get_mut(col.slot())
                {
                    *entry = Coupling::IndicatorOpener;
                }
            }
        }

        let mut narrowed = Vec::new();
        let mut candidates = Vec::new();
        let mut fixed = 0_usize;
        let mut tightened = 0_usize;
        let mut integers = 0_usize;
        for (id, listed) in problem.columns().iter() {
            if listed.integrality() != column::Integrality::Integer {
                continue;
            }
            let lower = listed.bounds().lower();
            let upper = listed.bounds().upper();
            if lower == upper {
                continue;
            }
            integers = integers.saturating_add(1);
            let relaxed = reference.value(id)?;
            if !relaxed.is_finite() {
                return None;
            }
            let nearest = relaxed.round();
            if (relaxed - nearest).abs() <= Self::AGREE
                && let Some(value) = Self::exact_i64(nearest)
                && (lower..=upper).contains(&value)
            {
                narrowed.push(Narrowing {
                    column: id,
                    lower: value,
                    upper: value,
                });
                fixed = fixed.saturating_add(1);
                continue;
            }
            let lo = Self::clamped_i64(relaxed.floor(), lower, upper);
            let hi = Self::clamped_i64(relaxed.ceil(), lower, upper);
            let mut narrowed_slot = None;
            if lo <= hi && (lo > lower || hi < upper) {
                narrowed_slot = Some(narrowed.len());
                narrowed.push(Narrowing {
                    column: id,
                    lower: lo,
                    upper: hi,
                });
                if lo == hi {
                    fixed = fixed.saturating_add(1);
                    continue;
                }
                tightened = tightened.saturating_add(1);
            }
            let target = Self::clamped_i64(nearest, lower, upper);
            let distance = (relaxed - target as f64).abs();
            candidates.push(RelaxedCandidate {
                column: id,
                target,
                distance,
                coupling: couplings
                    .get(id.slot())
                    .copied()
                    .unwrap_or(Coupling::Uncoupled),
                cost_abs: cost_abs.get(id.slot()).copied().unwrap_or(0),
                narrowed_slot,
            });
        }

        let required = u128::from(floor.numerator())
            .saturating_mul(u128::try_from(integers).unwrap_or(u128::MAX))
            .div_ceil(u128::from(floor.denominator().get()));
        let required = usize::try_from(required)
            .unwrap_or(usize::MAX)
            .min(integers.saturating_sub(1));
        if fixed < required {
            let needed = required.saturating_sub(fixed);
            candidates.sort_by(|left, right| {
                left.distance
                    .total_cmp(&right.distance)
                    .then_with(|| left.coupling.cmp(&right.coupling))
                    .then_with(|| Reverse(left.cost_abs).cmp(&Reverse(right.cost_abs)))
                    .then_with(|| left.column.cmp(&right.column))
            });
            for candidate in candidates.into_iter().take(needed) {
                match candidate.narrowed_slot {
                    Some(slot) => {
                        if let Some(entry) = narrowed.get_mut(slot) {
                            entry.lower = candidate.target;
                            entry.upper = candidate.target;
                            tightened = tightened.saturating_sub(1);
                            fixed = fixed.saturating_add(1);
                        }
                    }
                    None => {
                        narrowed.push(Narrowing {
                            column: candidate.column,
                            lower: candidate.target,
                            upper: candidate.target,
                        });
                        fixed = fixed.saturating_add(1);
                    }
                }
            }
            narrowed.sort_by_key(|entry| entry.column);
        }

        Some(Rens {
            narrowed,
            fixed,
            tightened,
            integers,
        })
    }

    /// Returns the number of non-singleton integer columns fixed to a single value.
    pub fn fixed(&self) -> usize {
        self.fixed
    }

    /// Returns the number of non-singleton integer columns strictly narrowed to a non-singleton
    /// `[floor, ceil]` interval.
    pub fn tightened(&self) -> usize {
        self.tightened
    }

    /// Returns the count of non-singleton integer columns in the problem.
    pub fn integers(&self) -> usize {
        self.integers
    }

    /// Returns the number of non-singleton integer columns not fixed to a single value.
    pub fn free(&self) -> usize {
        self.integers.saturating_sub(self.fixed)
    }

    /// Returns `true` when at least `floor` of the non-singleton integer columns are fixed, at
    /// least one bound narrowing occurred, and at least one integer column remains free.
    pub fn reaches(&self, floor: ratio::Ratio) -> bool {
        let fixed = u128::try_from(self.fixed).unwrap_or(u128::MAX);
        let integers = u128::try_from(self.integers).unwrap_or(u128::MAX);
        let required = u128::from(floor.numerator())
            .saturating_mul(integers)
            .div_ceil(u128::from(floor.denominator().get()));

        self.free() > 0 && (self.fixed > 0 || self.tightened > 0) && fixed >= required
    }

    /// Builds a copy of `problem` with every RENS-narrowed integer column restricted to its
    /// narrowed bounds, returning `None` if a bound or rebuilt problem is invalid.
    pub fn child(&self, problem: &problem::MipProblem) -> Option<problem::MipProblem> {
        let mut narrowed = self.narrowed.iter().peekable();
        let columns = problem
            .columns()
            .iter()
            .map(
                |(id, listed)| match narrowed.next_if(|entry| entry.column == id) {
                    Some(entry)
                        if listed.integrality() == column::Integrality::Integer
                            && entry.lower >= listed.bounds().lower()
                            && entry.upper <= listed.bounds().upper() =>
                    {
                        engine_column::Bounds::new(entry.lower, entry.upper)
                            .ok()
                            .map(|bounds| column::Column::new(bounds, listed.integrality()))
                    }
                    Some(_) => None,
                    None => Some(*listed),
                },
            )
            .collect::<Option<Vec<_>>>()?;
        if narrowed.peek().is_some() {
            return None;
        }

        problem::MipProblem::new(
            column::Columns::new(columns),
            problem.rows().clone(),
            problem.indicators().clone(),
            problem.objectives().clone(),
            problem.tie().clone(),
            problem.priorities().clone(),
            problem.annotations().clone(),
        )
        .keyed(problem.keys().clone())
        .and_then(|built| built.with_families(problem.families().clone()))
        .ok()
    }

    fn exact_i64(value: f64) -> Option<i64> {
        if value.is_finite() && (Self::MIN_I64_F64..Self::PAST_MAX_I64_F64).contains(&value) {
            Some(value as i64)
        } else {
            None
        }
    }

    fn clamped_i64(value: f64, lower: i64, upper: i64) -> i64 {
        if value < Self::MIN_I64_F64 {
            lower
        } else if value >= Self::PAST_MAX_I64_F64 {
            upper
        } else {
            (value as i64).clamp(lower, upper)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Narrowing {
    column: column::Id,
    lower: i64,
    upper: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Coupling {
    Uncoupled,
    IndicatorOpener,
}

#[derive(Clone, Copy, Debug)]
struct RelaxedCandidate {
    column: column::Id,
    target: i64,
    distance: f64,
    coupling: Coupling,
    cost_abs: u64,
    narrowed_slot: Option<usize>,
}

/// Local-branching neighborhood child MIP constrained by a binary Hamming ball (Fischetti & Lodi 2003).
pub struct LocalBranching;

impl LocalBranching {
    /// Counts non-singleton binary columns in `problem`.
    pub fn binaries(problem: &problem::MipProblem) -> usize {
        problem
            .columns()
            .iter()
            .filter(|(_, col)| {
                col.integrality() == column::Integrality::Integer
                    && col.bounds().lower() == 0
                    && col.bounds().upper() == 1
            })
            .count()
    }

    /// Builds a copy of `problem` appending the single exact local-branching constraint
    /// `sum_{j in B, x*_j == 1} (-x_j) + sum_{j in B, x*_j == 0} x_j <= k - |{j in B : x*_j == 1}|`
    /// around `point`, returning `(child_mip, binary_count)` or `None` if no non-singleton binary
    /// columns exist, `k == 0 || k >= |B|`, or `point` is invalid on `B`.
    pub fn child(
        problem: &problem::MipProblem,
        point: &point::Point,
        k: usize,
    ) -> Option<(problem::MipProblem, usize)> {
        if k == 0 {
            return None;
        }
        let mut terms = Vec::new();
        let mut ones = 0_usize;
        for (id, col) in problem.columns().iter() {
            if col.integrality() != column::Integrality::Integer
                || col.bounds().lower() != 0
                || col.bounds().upper() != 1
            {
                continue;
            }
            let value = point.value(id)?;
            match value {
                0 => terms.push((id, 1_i64)),
                1 => {
                    terms.push((id, -1_i64));
                    ones = ones.saturating_add(1);
                }
                _ => return None,
            }
        }
        let binaries = terms.len();
        if binaries == 0 || k >= binaries {
            return None;
        }
        let rhs = i64::try_from(k)
            .ok()?
            .checked_sub(i64::try_from(ones).ok()?)?;
        let tag = row::Tag::new(u32::try_from(problem.rows().len()).unwrap_or(u32::MAX));
        let cut = row::Row::new(
            terms,
            engine_row::Range::AtMost(rhs),
            row::Origin::Model(tag),
        );
        let child = append_row(problem, cut, problem.objectives().clone())?;

        Some((child, binaries))
    }
}

/// Proximity-search sub-MIP replacing the active level's objective with Hamming distance to a
/// reference point under an explicit exact objective-cutoff row (Fischetti & Monaci 2014).
pub struct Proximity;

impl Proximity {
    /// Builds a proximity-search child MIP over `problem` at `level` around binary reference
    /// `point` enforcing `c^T x <= target_linear`, returning `(child_mip, binary_count)`.
    pub fn child(
        problem: &problem::MipProblem,
        point: &point::Point,
        level: level::Id,
        target_linear: i128,
    ) -> Option<(problem::MipProblem, usize)> {
        let listed = problem.objectives().level(level)?;
        let obj = problem.objectives().objective(listed.objective())?;
        if obj.terms().is_empty() {
            return None;
        }
        let cutoff_rhs = i64::try_from(target_linear).ok()?;
        let cutoff_row = row::Row::new(
            obj.terms().to_vec(),
            engine_row::Range::AtMost(cutoff_rhs),
            row::Origin::Level(level),
        );

        let mut hamming_terms = Vec::new();
        let mut ones = 0_usize;
        for (id, col) in problem.columns().iter() {
            if col.integrality() != column::Integrality::Integer
                || col.bounds().lower() != 0
                || col.bounds().upper() != 1
            {
                continue;
            }
            let value = point.value(id)?;
            match value {
                0 => hamming_terms.push((id, 1_i64)),
                1 => {
                    hamming_terms.push((id, -1_i64));
                    ones = ones.saturating_add(1);
                }
                _ => return None,
            }
        }
        let binaries = hamming_terms.len();
        if binaries == 0 {
            return None;
        }
        let ones_i128 = i128::try_from(ones).ok()?;
        let mut objectives = problem.objectives().objectives().to_vec();
        let new_obj_id = objective::Id::new(u32::try_from(objectives.len()).ok()?);
        objectives.push(objective::Objective::new(hamming_terms));
        let mut levels: Vec<level::Level> =
            problem.objectives().levels().map(|(_, lvl)| *lvl).collect();
        let slot = levels.get_mut(level.slot())?;
        *slot = level::Level::new(
            new_obj_id,
            ones_i128,
            Some(1),
            level::Rule::Exact,
            None,
            listed.position(),
        );
        let child = append_row(
            problem,
            cutoff_row,
            objective::Objectives::new(objectives, levels),
        )?;

        Some((child, binaries))
    }
}

fn append_row(
    problem: &problem::MipProblem,
    added: row::Row,
    objectives: objective::Objectives,
) -> Option<problem::MipProblem> {
    let rows = row::Rows::new(
        problem
            .rows()
            .iter()
            .map(|(_, listed)| listed.clone())
            .chain([added])
            .collect(),
    );
    let keys = if problem.keys().is_empty() {
        key::Keys::default()
    } else {
        let mut row_keys = problem.keys().rows().to_vec();
        row_keys.push(None);
        key::Keys::new(problem.keys().columns().to_vec(), row_keys)
    };

    problem::MipProblem::new(
        problem.columns().clone(),
        rows,
        problem.indicators().clone(),
        objectives,
        problem.tie().clone(),
        problem.priorities().clone(),
        problem.annotations().clone(),
    )
    .keyed(keys)
    .ok()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::control::work;
    use milp_core::model::{builder, column, level, ratio, row};
    use milp_core::space::{lazy, point};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::heur::neighbourhood;

    fn build_mixed_problem() -> milp_core::model::problem::MipProblem {
        let mut b = builder::Builder::new();
        let b0 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let b1 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let g0 = b
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let fixed_col = b
            .column(
                engine_column::Bounds::new(3, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let cont = b
            .column(
                engine_column::Bounds::new(0, 100).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        b.row(
            vec![(b0, 2), (b1, 3), (g0, 1), (fixed_col, 1), (cont, 1)],
            engine_row::Range::AtLeast(6),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let obj = b.objective(vec![(b0, 1), (b1, 2), (g0, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        b.build()
    }

    #[test]
    fn rens_fixes_integral_and_tightens_fractional_general_integers() {
        let problem = build_mixed_problem();
        // b0 near 1, b1 fractional (binary stays [0, 1]), g0 = 3.4 -> [3, 4],
        // fixed_col skipped, cont untouched.
        let reference = point::Relaxed::new(vec![1.0 - 5e-7, 0.4, 3.4, 3.0, 12.75]);
        let rens = neighbourhood::Rens::of(&problem, &reference).unwrap();

        assert_eq!(rens.integers(), 3);
        assert_eq!(rens.fixed(), 1);
        assert_eq!(rens.tightened(), 1);
        assert_eq!(rens.free(), 2);
        assert!(rens.reaches(ratio::Ratio::new(1, 4).unwrap()));
        assert!(rens.reaches(ratio::Ratio::new(1, 3).unwrap()));
        assert!(!rens.reaches(ratio::Ratio::new(1, 2).unwrap()));

        let child = rens.child(&problem).unwrap();
        assert_eq!(
            child.columns().get(column::Id::new(0)).unwrap().bounds(),
            engine_column::Bounds::new(1, 1).unwrap()
        );
        assert_eq!(
            child.columns().get(column::Id::new(1)).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );
        assert_eq!(
            child.columns().get(column::Id::new(2)).unwrap().bounds(),
            engine_column::Bounds::new(3, 4).unwrap()
        );
        assert_eq!(
            child.columns().get(column::Id::new(3)).unwrap().bounds(),
            engine_column::Bounds::new(3, 3).unwrap()
        );
        assert_eq!(
            child.columns().get(column::Id::new(4)).unwrap().bounds(),
            engine_column::Bounds::new(0, 100).unwrap()
        );
    }

    #[test]
    fn rens_clamps_out_of_range_and_huge_bounds_without_overflow() {
        let mut b = builder::Builder::new();
        let limit = engine_column::Bounds::LIMIT;
        let wide = b
            .column(
                engine_column::Bounds::new(-limit, limit).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let bounded = b
            .column(
                engine_column::Bounds::new(2, 5).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let low = b
            .column(
                engine_column::Bounds::new(-10, -2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let free_col = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = b
            .objective(vec![(wide, 1), (bounded, 1), (low, 1)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        // Huge out-of-range f64 values clamp safely to original bounds without overflow or lo > hi.
        let reference = point::Relaxed::new(vec![1e30, 5.6, -1e30, 0.5]);
        let rens = neighbourhood::Rens::of(&problem, &reference).unwrap();
        assert_eq!(rens.integers(), 4);
        assert_eq!(rens.fixed(), 3);
        assert_eq!(rens.tightened(), 0);
        assert_eq!(rens.free(), 1);
        assert!(rens.reaches(ratio::Ratio::new(1, 2).unwrap()));

        let child = rens.child(&problem).unwrap();
        assert_eq!(
            child.columns().get(wide).unwrap().bounds(),
            engine_column::Bounds::new(limit, limit).unwrap()
        );
        assert_eq!(
            child.columns().get(bounded).unwrap().bounds(),
            engine_column::Bounds::new(5, 5).unwrap()
        );
        assert_eq!(
            child.columns().get(low).unwrap().bounds(),
            engine_column::Bounds::new(-10, -10).unwrap()
        );
        assert_eq!(
            child.columns().get(free_col).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );

        // Exact limit value fixes cleanly inside [-LIMIT, LIMIT].
        let at_limit = point::Relaxed::new(vec![limit as f64, 3.2, -5.0, 0.5]);
        let rens_limit = neighbourhood::Rens::of(&problem, &at_limit).unwrap();
        assert_eq!(rens_limit.fixed(), 2);
        assert_eq!(rens_limit.tightened(), 1);
        let child_limit = rens_limit.child(&problem).unwrap();
        assert_eq!(
            child_limit.columns().get(wide).unwrap().bounds(),
            engine_column::Bounds::new(limit, limit).unwrap()
        );
        assert_eq!(
            child_limit.columns().get(bounded).unwrap().bounds(),
            engine_column::Bounds::new(3, 4).unwrap()
        );
        assert_eq!(
            child_limit.columns().get(low).unwrap().bounds(),
            engine_column::Bounds::new(-5, -5).unwrap()
        );
    }

    #[test]
    fn rens_rejects_non_finite_or_missing_relaxed_entries() {
        let problem = build_mixed_problem();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let reference = point::Relaxed::new(vec![1.0, bad, 3.4, 3.0, 0.0]);
            assert!(neighbourhood::Rens::of(&problem, &reference).is_none());
        }
        let short = point::Relaxed::new(vec![1.0]);
        assert!(neighbourhood::Rens::of(&problem, &short).is_none());
    }

    #[test]
    fn rens_reaches_requires_free_column_and_narrowing() {
        let problem = build_mixed_problem();
        // All integer columns integral -> free() == 0 -> reaches is false.
        let all_int = point::Relaxed::new(vec![1.0, 0.0, 4.0, 3.0, 1.0]);
        let rens = neighbourhood::Rens::of(&problem, &all_int).unwrap();
        assert_eq!(rens.free(), 0);
        assert!(!rens.reaches(ratio::Ratio::ZERO));

        // No column narrowed at all -> reaches is false even at floor 0.
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let binaries = b.build();
        let half = point::Relaxed::new(vec![0.5, 0.5]);
        let none_narrowed = neighbourhood::Rens::of(&binaries, &half).unwrap();
        assert_eq!(none_narrowed.fixed(), 0);
        assert_eq!(none_narrowed.tightened(), 0);
        assert!(!none_narrowed.reaches(ratio::Ratio::ZERO));
    }

    #[test]
    fn rens_child_bounds_are_always_a_subset_of_parent_bounds() {
        let problem = build_mixed_problem();
        let reference = point::Relaxed::new(vec![0.0, 0.6, 2.7, 3.0, 5.5]);
        let rens = neighbourhood::Rens::of(&problem, &reference).unwrap();
        let child = rens.child(&problem).unwrap();

        for (id, parent_col) in problem.columns().iter() {
            let child_col = child.columns().get(id).unwrap();
            assert_eq!(child_col.integrality(), parent_col.integrality());
            assert!(child_col.bounds().lower() >= parent_col.bounds().lower());
            assert!(child_col.bounds().upper() <= parent_col.bounds().upper());
            assert!(child_col.bounds().lower() <= child_col.bounds().upper());
        }
        assert_eq!(child.rows().len(), problem.rows().len());
    }

    struct TestFamily {
        id: lazy::Id,
        support: [column::Id; 1],
    }

    impl lazy::LazyFamily for TestFamily {
        fn id(&self) -> lazy::Id {
            self.id
        }

        fn capabilities(&self) -> lazy::Capabilities {
            lazy::Capabilities::IntegralOnly
        }

        fn support(&self) -> &[column::Id] {
            &self.support
        }

        fn owned(&self) -> &[column::Id] {
            &[]
        }

        fn check(&self, _point: &point::Point, _meter: &mut work::Meter) -> lazy::Verdict {
            lazy::Verdict::Holds
        }

        fn complete(&self, point: &point::Point, _meter: &mut work::Meter) -> Option<point::Point> {
            Some(point.clone())
        }

        fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

        fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
            None
        }
    }

    #[test]
    fn rens_child_preserves_lazy_families_and_rejects_mismatched_problems() {
        let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(TestFamily {
            id: lazy::Id::new(0),
            support: [column::Id::new(0)],
        });
        let problem = build_mixed_problem()
            .with_families(lazy::Families::new(vec![Arc::clone(&family)]))
            .unwrap();
        let reference = point::Relaxed::new(vec![1.0, 0.4, 3.4, 3.0, 12.75]);
        let rens = neighbourhood::Rens::of(&problem, &reference).unwrap();

        let child = rens.child(&problem).unwrap();
        assert_eq!(child.families(), problem.families());
        assert_eq!(child.families().len(), 1);

        // Mismatched problem with fewer columns leaves unapplied narrowings -> None.
        let mut short = builder::Builder::new();
        let x0 = short
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = short.objective(vec![(x0, 1)]).unwrap();
        short
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        assert!(rens.child(&short.build()).is_none());

        // Mismatched problem where a narrowed column is continuous or has tighter bounds -> None.
        let mut continuous = builder::Builder::new();
        let c0 = continuous
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let _c1 = continuous
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let _c2 = continuous
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = continuous.objective(vec![(c0, 1)]).unwrap();
        continuous
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        assert!(rens.child(&continuous.build()).is_none());

        let mut tighter = builder::Builder::new();
        let t0 = tighter
            .column(
                engine_column::Bounds::new(0, 0).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let _t1 = tighter
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let _t2 = tighter
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = tighter.objective(vec![(t0, 1)]).unwrap();
        tighter
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        assert!(rens.child(&tighter.build()).is_none());
    }

    #[test]
    fn rens_of_floor_greedily_fixes_most_nearly_integral_columns_when_strict_falls_short() {
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = b
            .column(
                engine_column::Bounds::new(0, 10).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x3 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let obj = b
            .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        // None within 1e-6: distances are x0: 0.25, x1: 0.375, x2: 0.125 (round=3), x3: 0.25 (exact tie -> x0 wins).
        let reference = point::Relaxed::new(vec![0.25, 0.375, 3.125, 0.75]);
        let floor = ratio::Ratio::new(1, 2).unwrap();

        let strict = neighbourhood::Rens::of(&problem, &reference).unwrap();
        assert_eq!(strict.fixed(), 0);
        assert_eq!(strict.tightened(), 1);
        assert!(!strict.reaches(floor));

        let relaxed = neighbourhood::Rens::of_floor(&problem, &reference, floor).unwrap();
        assert_eq!(relaxed.integers(), 4);
        assert_eq!(relaxed.fixed(), 2);
        assert_eq!(relaxed.tightened(), 0);
        assert_eq!(relaxed.free(), 2);
        assert!(relaxed.reaches(floor));

        let child = relaxed.child(&problem).unwrap();
        // x2 (dist 0.125 -> 3) and x0 (dist 0.25, earlier id than x3 -> 0) fixed; x1, x3 stay free.
        assert_eq!(
            child.columns().get(x0).unwrap().bounds(),
            engine_column::Bounds::new(0, 0).unwrap()
        );
        assert_eq!(
            child.columns().get(x1).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );
        assert_eq!(
            child.columns().get(x2).unwrap().bounds(),
            engine_column::Bounds::new(3, 3).unwrap()
        );
        assert_eq!(
            child.columns().get(x3).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );

        // Even at floor = 1/1, at least one integer column stays free.
        let full = ratio::Ratio::new(1, 1).unwrap();
        let capped = neighbourhood::Rens::of_floor(&problem, &reference, full).unwrap();
        assert_eq!(capped.fixed(), 3);
        assert_eq!(capped.free(), 1);
        assert!(!capped.reaches(full));
    }

    #[test]
    fn rens_of_floor_prefers_non_indicator_high_cost_variables_on_distance_ties() {
        let mut b = builder::Builder::new();
        let ind = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let cheap = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let pricey = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let cont = b
            .column(
                engine_column::Bounds::new(0, 100).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        b.row(
            vec![(cont, 1), (ind, -100)],
            engine_row::Range::AtMost(0),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let obj = b
            .objective(vec![(ind, 1), (cheap, 1), (pricey, 50)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        // All three integers sit equally fractional at 0.25. `ind` couples to continuous `cont`
        // (left free), and between `cheap` (cost 1) and `pricey` (cost 50), `pricey` is fixed.
        let reference = point::Relaxed::new(vec![0.25, 0.25, 0.25, 10.0]);
        let rens =
            neighbourhood::Rens::of_floor(&problem, &reference, ratio::Ratio::new(1, 3).unwrap())
                .unwrap();
        let child = rens.child(&problem).unwrap();
        assert_eq!(
            child.columns().get(ind).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );
        assert_eq!(
            child.columns().get(cheap).unwrap().bounds(),
            engine_column::Bounds::new(0, 1).unwrap()
        );
        assert_eq!(
            child.columns().get(pricey).unwrap().bounds(),
            engine_column::Bounds::new(0, 0).unwrap()
        );
    }

    #[test]
    fn soft_rins_local_branching_and_proximity_build_valid_child_mips() {
        let mut b = builder::Builder::new();
        let x0 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x3 = b
            .column(
                engine_column::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        b.row(
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            engine_row::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let obj = b
            .objective(vec![(x0, 5), (x1, 4), (x2, 3), (x3, 2)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let incumbent = point::Point::new(vec![1, 0, 0, 0]);
        let relaxed = point::Relaxed::new(vec![0.1, 0.25, 0.4, 0.8]);
        let floor = ratio::Ratio::new(1, 2).unwrap();

        let soft =
            neighbourhood::Neighbourhood::soft_of(&problem, &incumbent, &relaxed, floor).unwrap();
        assert_eq!(soft.fixed(), &[(x1, 0), (x2, 0)]);
        assert!(soft.reaches(floor));

        let (lb_mip, binaries) =
            neighbourhood::LocalBranching::child(&problem, &incumbent, 2).unwrap();
        assert_eq!(binaries, 4);
        assert_eq!(lb_mip.rows().len(), 2);
        let lb_row = lb_mip.rows().get(row::Id::new(1)).unwrap();
        assert_eq!(lb_row.range(), engine_row::Range::AtMost(1));

        let (prox_mip, prox_bins) =
            neighbourhood::Proximity::child(&problem, &incumbent, level::Id::new(0), 4).unwrap();
        assert_eq!(prox_bins, 4);
        assert_eq!(prox_mip.rows().len(), 2);
        assert_eq!(
            prox_mip.rows().get(row::Id::new(1)).unwrap().range(),
            engine_row::Range::AtMost(4)
        );
        let prox_level = prox_mip.objectives().level(level::Id::new(0)).unwrap();
        assert_eq!(prox_level.offset(), 1);
    }
}
