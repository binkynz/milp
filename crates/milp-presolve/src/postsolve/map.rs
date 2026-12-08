//! Postsolve column/row maps, merged column runs, and LIFO substitution recovery.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use num_traits::ToPrimitive as _;

use milp_core::domain;
use milp_core::model::column;
use milp_core::space::point;
use milp_exact::{integer, number};

use crate::postsolve;

/// Bidirectional column/row correspondence and elimination stack between original and reduced
/// problems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Map {
    columns: Vec<postsolve::Fate>,
    originals: Vec<column::Id>,
    rows: Vec<postsolve::RowFate>,
    runs: Vec<Run>,
    substitutions: Vec<Substitution>,
}

impl Map {
    pub(crate) fn new(
        columns: Vec<postsolve::Fate>,
        rows: Vec<postsolve::RowFate>,
        runs: Vec<Run>,
        substitutions: Vec<Substitution>,
    ) -> Self {
        let originals = (0_u32..)
            .zip(&columns)
            .filter_map(|(slot, listed)| match listed {
                postsolve::Fate::Kept(_) => Some(column::Id::new(slot)),
                postsolve::Fate::Fixed { .. }
                | postsolve::Fate::Merged { .. }
                | postsolve::Fate::Substituted(_) => None,
            })
            .collect();

        Self {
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

    pub(crate) fn runs(&self) -> &[Run] {
        &self.runs
    }

    pub(crate) fn substitutions(&self) -> &[Substitution] {
        &self.substitutions
    }

    pub(crate) fn run(&self, head: column::Id) -> Option<&Run> {
        self.runs
            .binary_search_by_key(&head, Run::head)
            .ok()
            .and_then(|at| self.runs.get(at))
    }

    pub(crate) fn rows(&self) -> &[postsolve::RowFate] {
        &self.rows
    }

    pub(crate) fn crush_row_substituted(
        &self,
        terms: &[(column::Id, i64)],
        range: domain::Range,
    ) -> Option<(Vec<(column::Id, i64)>, domain::Range)> {
        let mut coeffs: BTreeMap<u32, i128> = BTreeMap::new();
        for &(col, a) in terms {
            let entry = coeffs.entry(col.get()).or_insert(0);
            *entry = entry.checked_add(i128::from(a))?;
        }
        let mut row_scale = 1_i128;
        let mut constant = 0_i128;
        for sub in self.substitutions() {
            let Some(coeff) = coeffs.remove(&sub.column().get()) else {
                continue;
            };
            if coeff == 0 {
                continue;
            }
            let denom = i128::from(sub.denom());
            if denom <= 0 {
                return None;
            }
            let g = integer::gcd_u128(coeff.unsigned_abs(), denom.unsigned_abs());
            let g_i128 = i128::try_from(g).ok()?;
            let row_mult = denom / g_i128;
            let sub_mult = coeff / g_i128;
            if row_mult != 1 {
                row_scale = row_scale.checked_mul(row_mult)?;
                constant = constant.checked_mul(row_mult)?;
                for value in coeffs.values_mut() {
                    *value = value.checked_mul(row_mult)?;
                }
            }
            constant = constant.checked_add(sub_mult.checked_mul(sub.rhs())?)?;
            for &(col, c) in sub.terms() {
                let entry = coeffs.entry(col.get()).or_insert(0);
                *entry = entry.checked_add(sub_mult.checked_mul(i128::from(c))?)?;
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
                .map(|(col, _)| coeffs.get(&col.get()).copied().unwrap_or(0));
            let first = members.next()?;
            if members.any(|a| a != first) {
                return None;
            }
            let standing = kept.iter().any(|(id, _)| *id == run.head());
            if first != 0 && !standing {
                kept.push((run.head(), i64::try_from(first).ok()?));
            }
        }

        Some((
            kept,
            postsolve::Postsolve::scaled_shifted(range, row_scale, constant)?,
        ))
    }
}

/// Single column entry within a parallel-merged [`Run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunMember {
    pub(crate) column: column::Id,
    pub(crate) upper: i64,
    pub(crate) tie: Option<(u32, i64)>,
}

/// One run of parallel columns merged into a single representative column `head`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    head: column::Id,
    members: Vec<(column::Id, i64)>,
    ties: Vec<Option<(u32, i64)>>,
    low: Option<u32>,
    rest: Vec<u32>,
}

impl Run {
    pub(crate) fn new(head: column::Id, mut listed: Vec<RunMember>) -> Self {
        listed.sort_by_key(|m| (m.tie.map(|(coordinate, _)| coordinate), m.column));
        let mut coordinates: Vec<u32> = listed
            .iter()
            .filter_map(|m| m.tie.map(|(coordinate, _)| coordinate))
            .collect();
        coordinates.dedup();
        let mut coordinates = coordinates.into_iter();

        Self {
            head,
            members: listed.iter().map(|m| (m.column, m.upper)).collect(),
            ties: listed.iter().map(|m| m.tie).collect(),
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

    pub(crate) fn split(&self, total: i64) -> Vec<(column::Id, i64)> {
        let mut left = total;
        let last = self.members.len().saturating_sub(1);

        (0_usize..)
            .zip(&self.members)
            .map(|(at, (col, upper))| {
                let taken = match at == last {
                    true => left,
                    false => left.clamp(0, *upper),
                };
                left = left.saturating_sub(taken);
                (*col, taken)
            })
            .collect()
    }

    pub(crate) fn split_rational(
        &self,
        total: number::Rational,
    ) -> Vec<(column::Id, number::Rational)> {
        let mut left = total;
        let last = self.members.len().saturating_sub(1);

        (0_usize..)
            .zip(&self.members)
            .map(|(at, (col, upper))| {
                let taken = if at == last {
                    left.clone()
                } else {
                    let zero = number::Rational::zero();
                    let cap = number::Rational::from(*upper);
                    if left <= zero {
                        zero
                    } else if left >= cap {
                        cap
                    } else {
                        left.clone()
                    }
                };
                left = &left - &taken;
                (*col, taken)
            })
            .collect()
    }

    pub(crate) fn split_relaxed(&self, total: f64) -> Vec<(column::Id, f64)> {
        let mut left = total;
        let last = self.members.len().saturating_sub(1);

        (0_usize..)
            .zip(&self.members)
            .map(|(at, (col, upper))| {
                let cap = (*upper).to_f64().unwrap_or(f64::MAX);
                let taken = match at == last {
                    true => left,
                    false => left.clamp(0.0, cap),
                };
                left -= taken;
                (*col, taken)
            })
            .collect()
    }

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
        if off && let Some(listed) = rest.first().and_then(|next| tie.get_mut(slot(*next))) {
            *listed = -1;
        }
    }

    fn folded(&self) -> Option<(u32, &[u32])> {
        match self.rest.is_empty() {
            true => None,
            false => Some((self.low?, &self.rest)),
        }
    }
}

/// One affine equality substitution `denom * column = rhs + sum (j, c_j) * x_j` (`denom >= 1`)
/// in original column coordinates, evaluated in reverse (LIFO) order during postsolve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Substitution {
    column: column::Id,
    denom: i64,
    rhs: i128,
    terms: Vec<(column::Id, i64)>,
}

impl Substitution {
    pub(crate) fn new(
        column: column::Id,
        denom: i64,
        rhs: i128,
        terms: Vec<(column::Id, i64)>,
    ) -> Self {
        Self {
            column,
            denom: denom.max(1),
            rhs,
            terms,
        }
    }

    pub(crate) fn column(&self) -> column::Id {
        self.column
    }

    pub(crate) fn denom(&self) -> i64 {
        self.denom
    }

    pub(crate) fn rhs(&self) -> i128 {
        self.rhs
    }

    pub(crate) fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    fn accumulate_checked(&self, value_at: impl Fn(column::Id) -> Option<i128>) -> Option<i128> {
        let mut acc = self.rhs;
        for &(col, coeff) in &self.terms {
            let val = value_at(col)?;
            let term = i128::from(coeff).checked_mul(val)?;
            acc = acc.checked_add(term)?;
        }

        Some(acc)
    }

    pub(crate) fn evaluate_i64(&self, values: &[i64]) -> i64 {
        let mut acc = self.rhs;
        for &(col, coeff) in &self.terms {
            let val = values.get(col.slot()).copied().unwrap_or(0);
            acc = acc.saturating_add(i128::from(coeff).saturating_mul(i128::from(val)));
        }
        let divided = acc / i128::from(self.denom);
        match i64::try_from(divided) {
            Ok(val) => val,
            Err(_) if divided < 0 => i64::MIN,
            Err(_) => i64::MAX,
        }
    }

    pub(crate) fn try_evaluate_i64(&self, values: &[i64]) -> Option<i64> {
        let acc = self.accumulate_checked(|col| values.get(col.slot()).copied().map(i128::from))?;

        i64::try_from(acc / i128::from(self.denom)).ok()
    }

    pub(crate) fn evaluate_checked(&self, pt: &point::Point) -> Option<i128> {
        let acc = self.accumulate_checked(|col| pt.value(col).map(i128::from))?;
        let denom = i128::from(self.denom);

        (acc % denom == 0).then_some(acc / denom)
    }

    pub(crate) fn evaluate_scaled(&self, values: &[i128], scale: i128) -> Option<i128> {
        let mut acc = self.rhs.checked_mul(scale)?;
        for &(col, coeff) in &self.terms {
            let val = *values.get(col.slot())?;
            let term = i128::from(coeff).checked_mul(val)?;
            acc = acc.checked_add(term)?;
        }
        let denom = i128::from(self.denom);

        (acc % denom == 0).then_some(acc / denom)
    }

    pub(crate) fn evaluate_rational(
        &self,
        values: &[number::Rational],
    ) -> Option<number::Rational> {
        let mut acc = number::Rational::from(self.rhs);
        for &(col, coeff) in &self.terms {
            let val = values.get(col.slot())?;
            if coeff != 0 && !val.is_zero() {
                acc = acc + number::Rational::from(coeff) * val;
            }
        }
        if self.denom == 1 {
            return Some(acc);
        }

        acc.checked_div(&number::Rational::from(self.denom))
    }

    pub(crate) fn evaluate_f64(&self, values: &[f64]) -> f64 {
        let mut acc = self.rhs.to_f64().unwrap_or(0.0);
        for &(col, coeff) in &self.terms {
            let val = values.get(col.slot()).copied().unwrap_or(0.0);
            acc += coeff.to_f64().unwrap_or(0.0) * val;
        }
        if self.denom == 1 {
            return acc;
        }

        acc / self.denom.to_f64().unwrap_or(1.0)
    }
}
