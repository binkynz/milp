//! Generalized upper bound (GUB) link epigraph and literal-elimination cuts.

use std::collections::BTreeMap;
use std::iter;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use crate::env as separate;
use crate::exact;

#[derive(Clone, Copy)]
struct TargetBoundSpec {
    col: column::Id,
    is_int: bool,
    coeff: i128,
    min_cy: Option<ScaledBound>,
    max_cy: Option<ScaledBound>,
}

#[derive(Clone, Copy)]
struct GubFormInput<'a> {
    clique: &'a structure::CliqueRecord,
    spec: TargetBoundSpec,
    upper: i128,
    weights: &'a [i128],
    rows: &'a [(pf::RowPremise, i128)],
    fixed_cols: &'a [(pf::ColumnPremise, i128)],
    validity_scope: validity::Validity,
    min_viol: f64,
    min_eff: f64,
}

impl GubFormInput<'_> {
    fn finalize(
        &self,
        env: &separate::SeparationEnv<'_>,
        deriv: &exact::Derivation,
        cols: Vec<(pf::ColumnPremise, i128)>,
        round_mode: pf::RoundMode,
    ) -> Option<cut::Cut> {
        let proof = pf::CutProof::combined(
            env.scope.guard(self.validity_scope),
            pf::CombinedProof::new(self.rows.to_vec(), cols, 1, round_mode),
        );
        super::finalize_cut(env, deriv, proof, self.min_viol, self.min_eff)
    }
}

pub(super) fn emit_gub_link_cuts(
    env: &separate::SeparationEnv<'_>,
    min_viol: f64,
    min_eff: f64,
    work: &mut u64,
    found: &mut Vec<cut::Cut>,
) {
    if env.is_certified_vipr() {
        return;
    }

    for link in env.model.structure.gubs.links() {
        if env.must_stop(*work) {
            break;
        }
        *work = work.saturating_add(1);
        if let Some(form) = GubLinkRow::read(env, link) {
            form.emit_cuts(env, min_viol, min_eff, found);
        }
    }
}

/// Column bound on the target scaled by its row coefficient.
type ScaledBound = (i128, domain::Side, i64);

/// Linear row `lo <= coeff * y - sum weights_j * lit_j <= hi` linking target `y` to the literals of
/// one clique.
struct GubLinkRow<'a> {
    clique: &'a structure::CliqueRecord,
    target: column::Id,
    target_is_int: bool,
    coeff: i128,
    weights: Vec<i128>,
    lo: Option<i128>,
    hi: Option<i128>,
    /// Smallest and largest value of `coeff * y` over the target's bounds.
    target_range: [Option<ScaledBound>; 2],
    fixed_cols: Vec<(pf::ColumnPremise, i128)>,
    row_id: constraint::Id,
    row_sides: exact::BoundSides,
    clique_premise: Option<(pf::RowPremise, i128)>,
    validity: validity::Validity,
}

impl<'a> GubLinkRow<'a> {
    fn read(env: &separate::SeparationEnv<'a>, link: &structure::GubLink) -> Option<Self> {
        if !env.is_active(link.validity) {
            return None;
        }
        let row_id = link.support?;
        let clique = env.model.structure.cliques.record(link.clique_index)?;
        if clique.members.len() < 2 || !env.is_active(clique.validity) {
            return None;
        }
        let lineage = env.scope.lineage;
        let validity = separate::join_validity(env.scope.validity, link.validity, lineage)
            .and_then(|v| separate::join_validity(v, clique.validity, lineage))?;
        let target_sides = *env.relaxation.col_sides.get(link.target.slot())?;
        let all_binary = clique
            .members
            .iter()
            .all(|lit| lit.column != link.target && env.is_binary(lit.column));
        if !all_binary {
            return None;
        }
        let constraint::ConstraintKind::Linear(lin) =
            env.model.problem.constraints().get(row_id)?.kind()
        else {
            return None;
        };
        let row_sides = *env.relaxation.row_sides.get(row_id.slot())?;

        let split = SplitTerms::read(env, lin.terms(), link.target, clique)?;
        let (weights, literal_shift) = split.literal_weights(clique)?;
        let shift = split.fixed_shift.checked_add(literal_shift)?;
        let shifted = |bound: Option<i64>| match bound {
            Some(b) => i128::from(b).checked_sub(shift).map(Some),
            None => Some(None),
        };
        let mut form = Self {
            clique,
            target: link.target,
            target_is_int: separate::is_integer_column(env.model.problem, link.target),
            coeff: split.target_coeff,
            weights,
            lo: shifted(row_sides.exact_lower())?,
            hi: shifted(row_sides.exact_upper())?,
            target_range: [None; 2],
            fixed_cols: split.fixed_cols,
            row_id,
            row_sides,
            clique_premise: clique.support.and_then(|crow| clique_premise(env, crow)),
            validity,
        };
        form.reduce_by_gcd();
        form.target_range = scaled_range(form.coeff, target_sides);

        Some(form)
    }

    /// Divides the row by the common divisor of its coefficients when both sides stay integral.
    fn reduce_by_gcd(&mut self) {
        let coeffs = iter::once(self.coeff).chain(self.weights.iter().copied());
        let gcd = integer::gcd_all_i128(coeffs);
        if gcd > 1
            && let Ok(g) = i128::try_from(gcd)
            && self.lo.is_none_or(|l| l % g == 0)
            && self.hi.is_none_or(|u| u % g == 0)
        {
            self.coeff /= g;
            for w in &mut self.weights {
                *w /= g;
            }
            self.lo = self.lo.map(|l| l / g);
            self.hi = self.hi.map(|u| u / g);
        }
    }

    fn rows(&self, side: domain::Side) -> Option<Vec<(pf::RowPremise, i128)>> {
        let bound = match side {
            domain::Side::Upper => self.row_sides.exact_upper()?,
            domain::Side::Lower => self.row_sides.exact_lower()?,
        };
        let row = (pf::RowPremise::problem(self.row_id, side, 1, bound), 1_i128);

        Some(iter::once(row).chain(self.clique_premise).collect())
    }

    fn emit_cuts(
        &self,
        env: &separate::SeparationEnv<'_>,
        min_viol: f64,
        min_eff: f64,
        found: &mut Vec<cut::Cut>,
    ) {
        let [min_cy, max_cy] = self.target_range;
        let mut emit = |spec, upper, weights: &[i128], rows: &[(pf::RowPremise, i128)]| {
            let input = GubFormInput {
                clique: self.clique,
                spec,
                upper,
                weights,
                rows,
                fixed_cols: &self.fixed_cols,
                validity_scope: self.validity,
                min_viol,
                min_eff,
            };
            emit_literal_fixings(env, &input, found);
            found.extend(gub_epigraph_cut(env, &input));
        };

        if let Some(upper) = self.hi
            && let Some(rows) = self.rows(domain::Side::Upper)
        {
            let spec = self.target_spec(self.coeff, min_cy, max_cy);
            emit(spec, upper, &self.weights, &rows);
        }
        if let Some(lower) = self.lo
            && let (Some(coeff), Some(upper)) = (self.coeff.checked_neg(), lower.checked_neg())
            && let Some(rows) = self.rows(domain::Side::Lower)
            && let Some(weights) = self
                .weights
                .iter()
                .map(|w| w.checked_neg())
                .collect::<Option<Vec<i128>>>()
        {
            let negate = |(v, side, raw): ScaledBound| Some((v.checked_neg()?, side, raw));
            let spec = self.target_spec(coeff, max_cy.and_then(negate), min_cy.and_then(negate));
            emit(spec, upper, &weights, &rows);
        }
    }

    const fn target_spec(
        &self,
        coeff: i128,
        min_cy: Option<ScaledBound>,
        max_cy: Option<ScaledBound>,
    ) -> TargetBoundSpec {
        TargetBoundSpec {
            col: self.target,
            is_int: self.target_is_int,
            coeff,
            min_cy,
            max_cy,
        }
    }
}

/// Row terms split into the target, the clique literals, and fixed columns.
struct SplitTerms {
    target_coeff: i128,
    binary_coeffs: BTreeMap<column::Id, i128>,
    fixed_shift: i128,
    fixed_cols: Vec<(pf::ColumnPremise, i128)>,
}

impl SplitTerms {
    /// Splits `terms`, or returns `None` when the row misses the target or has a free column
    /// outside the clique.
    fn read(
        env: &separate::SeparationEnv<'_>,
        terms: &[(column::Id, i64)],
        target: column::Id,
        clique: &structure::CliqueRecord,
    ) -> Option<Self> {
        let mut out = Self {
            target_coeff: 0,
            binary_coeffs: BTreeMap::new(),
            fixed_shift: 0,
            fixed_cols: Vec::new(),
        };
        for &(col, coeff) in terms.iter().filter(|&&(_, coeff)| coeff != 0) {
            let coeff = i128::from(coeff);
            if col == target {
                out.target_coeff = coeff;
            } else if let Some(value) = env.fixed_value(col) {
                let product = coeff.checked_mul(i128::from(value))?;
                out.fixed_shift = out.fixed_shift.checked_add(product)?;
                let premise = pf::ColumnPremise::new(col, domain::Side::Lower, value);
                out.fixed_cols.push((premise, coeff.abs()));
            } else if clique.members.iter().any(|m| m.column == col) {
                out.binary_coeffs.insert(col, coeff);
            } else {
                return None;
            }
        }

        (out.target_coeff != 0).then_some(out)
    }

    /// Moves the binaries to the right-hand side as clique literals, returning one weight per
    /// member and the constant that complemented literals leave behind.
    fn literal_weights(&self, clique: &structure::CliqueRecord) -> Option<(Vec<i128>, i128)> {
        let mut weights = Vec::with_capacity(clique.members.len());
        let mut shift = 0_i128;
        for lit in &clique.members {
            let coeff = self.binary_coeffs.get(&lit.column).copied().unwrap_or(0);
            weights.push(match lit.polarity {
                structure::BinaryPolarity::One => coeff.checked_neg()?,
                structure::BinaryPolarity::Zero => {
                    shift = shift.checked_add(coeff)?;
                    coeff
                }
            });
        }

        Some((weights, shift))
    }
}

/// Smallest and largest value of `coeff * y` over the exact bounds in `sides`.
fn scaled_range(coeff: i128, sides: exact::BoundSides) -> [Option<ScaledBound>; 2] {
    let scaled = |side: domain::Side, bound: Option<i64>| {
        let raw = bound?;
        Some((coeff.checked_mul(i128::from(raw))?, side, raw))
    };
    let lower = scaled(domain::Side::Lower, sides.exact_lower());
    let upper = scaled(domain::Side::Upper, sides.exact_upper());
    if coeff > 0 {
        [lower, upper]
    } else {
        [upper, lower]
    }
}

fn clique_premise(
    env: &separate::SeparationEnv<'_>,
    row: constraint::Id,
) -> Option<(pf::RowPremise, i128)> {
    let sides = env.relaxation.row_sides.get(row.slot())?;
    let (side, bound) = match sides.exact_upper() {
        Some(hi) => (domain::Side::Upper, hi),
        None => (domain::Side::Lower, sides.exact_lower()?),
    };

    Some((pf::RowPremise::problem(row, side, 1, bound), 1))
}

fn push_gub_literal_term(
    env: &separate::SeparationEnv<'_>,
    lit: structure::BinaryLiteral,
    coeff: i128,
    raw_terms: &mut Vec<(column::Id, i128)>,
    final_upper: &mut i128,
    cols: &mut Vec<(pf::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff == 0 {
        return Some(());
    }
    let (lt, lc) = separate::literal_restore(lit, coeff)?;
    *final_upper = final_upper.checked_sub(lc)?;
    raw_terms.push(lt);
    let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
    separate::push_local_binary_premises(env.model.problem, lit.column, is_neg, coeff.abs(), cols);
    Some(())
}

/// Emits direct clique-literal elimination when the minimum `c * y` already exceeds `upper + w_j`.
fn emit_literal_fixings(
    env: &separate::SeparationEnv<'_>,
    input: &GubFormInput<'_>,
    found: &mut Vec<cut::Cut>,
) {
    let Some((min_cy, min_side, min_raw)) = input.spec.min_cy else {
        return;
    };
    let target_bound = pf::ColumnPremise::new(input.spec.col, min_side, min_raw);
    let fix_literal = |lit: structure::BinaryLiteral, weight: i128| {
        if min_cy <= input.upper.checked_add(weight)? {
            return None;
        }
        let (term, constant) = separate::literal_restore(lit, 1)?;
        let deriv = exact::Derivation::raw_exact(vec![term], 0_i128.checked_sub(constant)?)?;
        let mut cols = input.fixed_cols.to_vec();
        cols.push((target_bound, 1_i128));
        let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
        separate::push_local_binary_premises(env.model.problem, lit.column, is_neg, 1, &mut cols);

        input.finalize(env, &deriv, cols, pf::RoundMode::IntegerRounded)
    };
    for (&lit, &weight) in input.clique.members.iter().zip(input.weights) {
        found.extend(fix_literal(lit, weight));
    }
}

/// Builds the epigraph cut that lifts the target bound of each clique literal, or `None` when
/// rounding and the target's own bound tighten nothing.
fn gub_epigraph_cut(
    env: &separate::SeparationEnv<'_>,
    input: &GubFormInput<'_>,
) -> Option<cut::Cut> {
    let GubFormInput {
        clique,
        spec,
        upper,
        weights,
        ..
    } = *input;
    let c_abs = spec.coeff.abs();
    if c_abs == 0 {
        return None;
    }
    let cap_tightens_any = spec.max_cy.is_some_and(|(u_y, _, _)| {
        u_y < upper
            || weights
                .iter()
                .any(|&w_j| upper.checked_add(w_j).is_some_and(|v| u_y < v))
    });
    if !(spec.is_int && c_abs > 1) && !cap_tightens_any {
        return None;
    }

    let effective_cap = |raw: i128, used_flag: &mut bool| -> i128 {
        let capped = match spec.max_cy {
            Some((u_y, _, _)) if u_y < raw => {
                *used_flag = true;
                u_y
            }
            _ => raw,
        };
        if spec.is_int {
            capped.div_euclid(c_abs)
        } else {
            capped
        }
    };

    let y_coeff = if spec.is_int {
        spec.coeff.signum()
    } else {
        spec.coeff
    };
    let mut raw_terms = Vec::with_capacity(clique.members.len().saturating_add(1));
    raw_terms.push((spec.col, y_coeff));
    let mut cols = input.fixed_cols.to_vec();
    let mut used_max_bound = false;
    let base_rhs = match clique.sense {
        structure::CliqueSense::ExactlyOne => 0_i128,
        structure::CliqueSense::AtMostOne => effective_cap(upper, &mut used_max_bound),
    };
    let mut final_upper = base_rhs;
    for (&lit, &w_j) in clique.members.iter().zip(weights) {
        let cap = effective_cap(upper.checked_add(w_j)?, &mut used_max_bound);
        let coeff = cap.checked_sub(base_rhs)?.checked_neg()?;
        push_gub_literal_term(env, lit, coeff, &mut raw_terms, &mut final_upper, &mut cols)?;
    }
    if used_max_bound && let Some((_, max_side, max_raw)) = spec.max_cy {
        cols.push((pf::ColumnPremise::new(spec.col, max_side, max_raw), 1));
    }

    let deriv = exact::Derivation::raw_exact(raw_terms, final_upper)?;
    let round_mode = if spec.is_int {
        pf::RoundMode::IntegerRounded
    } else {
        pf::RoundMode::Exact
    };

    input.finalize(env, &deriv, cols, round_mode)
}
