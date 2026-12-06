//! Exact rational Markowitz linear-system fallback for [`super::lp_vertex`].
//!
//! # References
//!
//! - Harry M. Markowitz (1957), "The elimination form of the inverse and its application to
//!   linear programming", Management Science 3(3):255-269.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Zero as _};

use milp_exact::{dixon, rational};

pub(super) struct RationalSystem {
    unknowns: usize,
    equations: Vec<(BTreeMap<usize, BigRational>, BigRational)>,
}

impl RationalSystem {
    const MARKOWITZ_SEARCH: usize = 8;

    pub(super) fn new(unknowns: usize) -> RationalSystem {
        RationalSystem {
            unknowns,
            equations: Vec::new(),
        }
    }

    pub(super) fn add(
        &mut self,
        mut coeffs: BTreeMap<usize, BigRational>,
        rhs: BigRational,
    ) -> bool {
        coeffs.retain(|_, v| !v.is_zero());
        if coeffs.is_empty() || coeffs.keys().any(|&c| c >= self.unknowns) {
            return false;
        }
        self.equations.push((coeffs, rhs));
        true
    }

    pub(super) fn solve_scaled(&self) -> Option<dixon::ScaledSolution> {
        if self.unknowns == 0 {
            return self
                .equations
                .is_empty()
                .then(|| (Vec::new(), BigInt::one()));
        }
        if self.equations.len() != self.unknowns {
            return None;
        }
        if let Some(sol) = dixon::solve_rational_equations_scaled(self.unknowns, &self.equations) {
            return Some(sol);
        }
        let sol = self.solve_gaussian()?;
        let den = rational::Rational::common_denom(sol.iter());
        let nums = sol
            .iter()
            .map(|v| rational::Rational::scale_to(v, &den))
            .collect();
        Some((nums, den))
    }

    fn solve_gaussian(&self) -> Option<Vec<BigRational>> {
        let one = BigRational::from_integer(BigInt::from(1));
        let neg_one = BigRational::from_integer(BigInt::from(-1));

        let mut rows: Vec<Option<(BTreeMap<usize, BigRational>, BigRational)>> =
            self.equations.iter().cloned().map(Some).collect();
        let mut col_rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.unknowns];
        let mut row_order: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut col_order: BTreeSet<(usize, usize)> = BTreeSet::new();

        for (r, (coeffs, _)) in self.equations.iter().enumerate() {
            row_order.insert((coeffs.len(), r));
            for &c in coeffs.keys() {
                col_rows.get_mut(c)?.insert(r);
            }
        }
        for (c, set) in col_rows.iter().enumerate() {
            col_order.insert((set.len(), c));
        }

        let mut eliminated: Vec<(usize, BTreeMap<usize, BigRational>, BigRational)> =
            Vec::with_capacity(self.unknowns);

        for _ in 0..self.unknowns {
            let (pr, pc) = Self::select_pivot(&rows, &col_rows, &row_order, &col_order)?;
            let (mut coeffs, mut rhs) = rows.get_mut(pr)?.take()?;
            row_order.remove(&(coeffs.len(), pr));
            for &c in coeffs.keys() {
                let set = col_rows.get_mut(c)?;
                col_order.remove(&(set.len(), c));
                set.remove(&pr);
                if c != pc {
                    col_order.insert((set.len(), c));
                }
            }
            let pivot_val = coeffs.remove(&pc)?;
            if pivot_val.is_zero() {
                return None;
            }
            if pivot_val == neg_one {
                for v in coeffs.values_mut() {
                    *v = -v.clone();
                }
                rhs = -rhs;
            } else if pivot_val != one {
                for v in coeffs.values_mut() {
                    *v = v.clone() / &pivot_val;
                }
                rhs /= &pivot_val;
            }

            let affected = std::mem::take(col_rows.get_mut(pc)?);
            for other_r in affected {
                let (other_coeffs, other_rhs) = rows.get_mut(other_r)?.as_mut()?;
                row_order.remove(&(other_coeffs.len(), other_r));
                let factor = other_coeffs.remove(&pc)?;
                if factor == one {
                    *other_rhs -= &rhs;
                } else if factor == neg_one {
                    *other_rhs += &rhs;
                } else {
                    *other_rhs -= &factor * &rhs;
                }
                for (&col, val) in &coeffs {
                    let delta = if factor == one {
                        val.clone()
                    } else if factor == neg_one {
                        -val
                    } else {
                        &factor * val
                    };
                    match other_coeffs.entry(col) {
                        Entry::Occupied(mut occ) => {
                            *occ.get_mut() -= delta;
                            if occ.get().is_zero() {
                                occ.remove();
                                let set = col_rows.get_mut(col)?;
                                col_order.remove(&(set.len(), col));
                                set.remove(&other_r);
                                col_order.insert((set.len(), col));
                            }
                        }
                        Entry::Vacant(vac) => {
                            if !delta.is_zero() {
                                vac.insert(-delta);
                                let set = col_rows.get_mut(col)?;
                                col_order.remove(&(set.len(), col));
                                set.insert(other_r);
                                col_order.insert((set.len(), col));
                            }
                        }
                    }
                }
                row_order.insert((other_coeffs.len(), other_r));
            }
            eliminated.push((pc, coeffs, rhs));
        }

        let mut sol = vec![BigRational::zero(); self.unknowns];
        for (pc, coeffs, rhs) in eliminated.into_iter().rev() {
            let mut val = rhs;
            for (c, coeff) in coeffs {
                val -= coeff * sol.get(c)?;
            }
            *sol.get_mut(pc)? = val;
        }

        Some(sol)
    }

    fn select_pivot(
        rows: &[Option<(BTreeMap<usize, BigRational>, BigRational)>],
        col_rows: &[BTreeSet<usize>],
        row_order: &BTreeSet<(usize, usize)>,
        col_order: &BTreeSet<(usize, usize)>,
    ) -> Option<(usize, usize)> {
        let &(r_len, r_idx) = row_order.iter().next()?;
        let &(c_len, c_idx) = col_order.iter().next()?;
        if r_len == 0 || c_len == 0 {
            return None;
        }
        if r_len == 1 {
            let (coeffs, _) = rows.get(r_idx)?.as_ref()?;
            let &pc = coeffs.keys().next()?;
            return Some((r_idx, pc));
        }
        if c_len == 1 {
            let &pr = col_rows.get(c_idx)?.iter().next()?;
            return Some((pr, c_idx));
        }
        #[derive(Clone, Copy)]
        struct PivotCandidate {
            score: usize,
            row: usize,
            col: usize,
        }

        let mut best: Option<PivotCandidate> = None;
        for &(len, r) in row_order.iter().take(Self::MARKOWITZ_SEARCH) {
            let (coeffs, _) = rows.get(r)?.as_ref()?;
            for &c in coeffs.keys() {
                let col_len = col_rows.get(c)?.len();
                let cand = PivotCandidate {
                    score: len
                        .saturating_sub(1)
                        .saturating_mul(col_len.saturating_sub(1)),
                    row: r,
                    col: c,
                };
                if best.is_none_or(|prev| {
                    (cand.score, cand.row, cand.col) < (prev.score, prev.row, prev.col)
                }) {
                    best = Some(cand);
                }
            }
        }
        best.map(|cand| (cand.row, cand.col))
    }
}
