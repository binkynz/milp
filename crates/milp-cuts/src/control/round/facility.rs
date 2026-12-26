//! Projection of rows onto binaries by substituting two-column linking rows.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::problem::{self, column};
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::cut_proof as cp;

use crate::env as separate;
use crate::exact;

/// Term lists already present as rows, keyed by right-hand side.
type SeenRows = BTreeMap<i128, BTreeSet<Vec<(column::Id, i128)>>>;

/// Linking row `a_var * var + a_bin * bin <= rhs` that can replace `var`.
#[derive(Clone, Copy)]
struct FacilityVarSub {
    bin: column::Id,
    var_is_binary: bool,
    a_var: i128,
    a_bin: i128,
    rhs: i128,
    row: cp::RowPremise,
    mult: i128,
    validity: validity::Validity,
}

/// Substitutes linking rows into the rows of `bases` and returns the new covering rows over
/// binaries, with the scan operations spent.
pub(super) fn project_facility_bases(
    prob: &problem::Problem,
    col_sides: &[exact::BoundSides],
    bases: &[separate::BaseInequality],
    scope: separate::SeparationScope<'_>,
    op_limit: u64,
    cancel: Option<&clock::CancelToken>,
) -> (Vec<separate::BaseInequality>, u64) {
    let mut projector = Projector {
        prob,
        col_sides,
        scope,
        op_limit,
        cancel,
        ops: 0,
        subs_by_var: BTreeMap::new(),
        seen: SeenRows::new(),
    };
    projector.collect_substitutions(bases);
    if projector.subs_by_var.is_empty() || !projector.index_binary_rows(bases) {
        return (Vec::new(), projector.ops);
    }
    let mut projected = Vec::new();
    for base in bases {
        if projector.is_stopped() {
            break;
        }
        projected.extend(projector.project(base));
    }

    (projected, projector.ops)
}

struct Projector<'a> {
    prob: &'a problem::Problem,
    col_sides: &'a [exact::BoundSides],
    scope: separate::SeparationScope<'a>,
    op_limit: u64,
    cancel: Option<&'a clock::CancelToken>,
    ops: u64,
    subs_by_var: BTreeMap<column::Id, Vec<FacilityVarSub>>,
    seen: SeenRows,
}

impl Projector<'_> {
    fn is_stopped(&self) -> bool {
        clock::CancelToken::any_cancelled(self.cancel) || self.ops >= self.op_limit
    }

    const fn charge(&mut self, ops: u64) {
        self.ops = self.ops.saturating_add(ops);
    }

    fn is_binary(&self, col: column::Id) -> bool {
        separate::is_binary_column(self.prob, self.col_sides, col)
    }

    /// Indexes the linking rows by the column they replace. A binary is replaced only by a hub of
    /// at least two others, and never when it is a hub itself.
    fn collect_substitutions(&mut self, bases: &[separate::BaseInequality]) {
        let mut hub_degree: BTreeMap<column::Id, usize> = BTreeMap::new();
        for base in bases {
            if self.is_stopped() {
                break;
            }
            self.charge(1);
            let Some((var, sub)) = self.read_substitution(base) else {
                continue;
            };
            if sub.var_is_binary {
                *hub_degree.entry(sub.bin).or_insert(0) += 1;
            }
            self.subs_by_var.entry(var).or_default().push(sub);
        }

        let degree_of = |col: &column::Id| hub_degree.get(col).copied().unwrap_or(0);
        self.subs_by_var.retain(|var, subs| {
            let is_hub = degree_of(var) > 0;
            subs.retain(|sub| !sub.var_is_binary || (!is_hub && degree_of(&sub.bin) >= 2));
            !subs.is_empty()
        });
    }

    fn read_substitution(
        &mut self,
        base: &separate::BaseInequality,
    ) -> Option<(column::Id, FacilityVarSub)> {
        let [first, second] = base.two_terms()?;
        let &[(row, mult)] = base.rows.as_slice() else {
            return None;
        };
        if mult <= 0 || first.1 == 0 || second.1 == 0 {
            return None;
        }
        let validity =
            separate::join_validity(base.validity, self.scope.validity, self.scope.lineage)?;
        let rhs = base.derivation.upper();
        // A two-term base costs its two binary checks plus up to two ordered-map inserts.
        self.charge(2);

        let (var_is_binary, (var, a_var), (bin, a_bin)) =
            match (self.is_binary(first.0), self.is_binary(second.0)) {
                (false, true) => (false, first, second),
                (true, false) => (false, second, first),
                (true, true) if rhs == 0 && first.1 > 0 && second.1 < 0 => (true, first, second),
                (true, true) if rhs == 0 && second.1 > 0 && first.1 < 0 => (true, second, first),
                _ => return None,
            };

        Some((
            var,
            FacilityVarSub {
                bin,
                var_is_binary,
                a_var,
                a_bin,
                rhs,
                row,
                mult,
                validity,
            },
        ))
    }

    /// Records the rows already over binaries only. Returns `false` when stopped early.
    fn index_binary_rows(&mut self, bases: &[separate::BaseInequality]) -> bool {
        for base in bases {
            if self.is_stopped() {
                return false;
            }
            let len = base.derivation.len();
            self.charge(exact::sweep_ops(len));
            if len >= 2 && base.derivation.terms().all(|(col, _)| self.is_binary(col)) {
                // The key copy plus the ordered-set insert comparing keys term by term.
                self.charge(util::sat_u64(len));
                self.seen
                    .entry(base.derivation.upper())
                    .or_default()
                    .insert(base.derivation.terms().collect());
            }
        }

        true
    }

    /// Rewrites `base` over binaries, or returns `None` unless that gives a new covering row.
    fn project(&mut self, base: &separate::BaseInequality) -> Option<separate::BaseInequality> {
        let len = base.derivation.len();
        if len < 2 {
            return None;
        }
        self.charge(util::sat_u64(len.saturating_add(base.rows.len())));
        let mut row = ProjectedRow {
            terms: BTreeMap::new(),
            upper: base.derivation.upper(),
            rows: base.rows.clone(),
            validity: separate::join_validity(
                base.validity,
                self.scope.validity,
                self.scope.lineage,
            )?,
        };
        let mut substituted = 0_usize;
        let mut eliminates_non_binary = false;
        for (col, coeff) in base.derivation.terms() {
            let is_binary = self.is_binary(col);
            let subs = self.subs_by_var.get(&col).map_or(&[][..], Vec::as_slice);
            self.ops = self.ops.saturating_add(util::sat_u64(subs.len()));
            if let Some((scale, sub)) = best_substitution(subs, coeff, is_binary) {
                row.substitute(sub, scale, self.scope)?;
                substituted = substituted.saturating_add(1);
                eliminates_non_binary |= !is_binary;
            } else if is_binary || self.is_fixed_integer(col) {
                row.add_term(col, coeff)?;
            } else {
                return None;
            }
        }
        if substituted < 2 && !eliminates_non_binary {
            return None;
        }

        let terms: Vec<(column::Id, i128)> = row
            .terms
            .into_iter()
            .filter(|&(_, coeff)| coeff != 0)
            .collect();
        let binaries = terms
            .iter()
            .filter(|&&(col, _)| self.is_binary(col))
            .count();
        let is_covering = row.upper < 0 && terms.iter().all(|&(_, coeff)| coeff < 0);
        if binaries < 2 || !is_covering {
            return None;
        }
        if !self
            .seen
            .entry(row.upper)
            .or_default()
            .insert(terms.clone())
        {
            return None;
        }
        let derivation = exact::Derivation::new(terms, row.upper)?;

        Some(separate::BaseInequality::new(
            derivation,
            row.rows,
            row.validity,
        ))
    }

    fn is_fixed_integer(&self, col: column::Id) -> bool {
        separate::is_integer_column(self.prob, col)
            && self
                .col_sides
                .get(col.slot())
                .is_some_and(|sides| sides.fixed_value().is_some())
    }
}

/// Row under projection, with the premises of every substitution made so far.
struct ProjectedRow {
    terms: BTreeMap<column::Id, i128>,
    upper: i128,
    rows: Vec<(cp::RowPremise, i128)>,
    validity: validity::Validity,
}

impl ProjectedRow {
    /// Adds `scale` times the linking row of `sub`, which cancels the replaced term.
    fn substitute(
        &mut self,
        sub: &FacilityVarSub,
        scale: i128,
        scope: separate::SeparationScope<'_>,
    ) -> Option<()> {
        self.validity = separate::join_validity(self.validity, sub.validity, scope.lineage)?;
        self.upper = self.upper.checked_add(scale.checked_mul(sub.rhs)?)?;
        self.rows.push((sub.row, scale.checked_mul(sub.mult)?));

        self.add_term(sub.bin, scale.checked_mul(sub.a_bin)?)
    }

    fn add_term(&mut self, col: column::Id, coeff: i128) -> Option<()> {
        let sum = self.terms.entry(col).or_insert(0);
        *sum = sum.checked_add(coeff)?;

        Some(())
    }
}

/// The linking row that cancels `coeff` exactly at an integer scale, preferring scale one, then the
/// smallest binary coefficient, then the lowest binary.
fn best_substitution(
    subs: &[FacilityVarSub],
    coeff: i128,
    is_binary: bool,
) -> Option<(i128, &FacilityVarSub)> {
    if is_binary && coeff > 0 {
        return None;
    }
    subs.iter()
        .filter(|sub| (coeff < 0 && sub.a_var > 0) || (coeff > 0 && sub.a_var < 0))
        .filter_map(|sub| {
            let magnitude = coeff.checked_abs()?;
            let divisor = sub.a_var.checked_abs()?;
            if magnitude % divisor != 0 {
                return None;
            }
            let scale = magnitude / divisor;
            let scaled_bin = scale.checked_mul(sub.a_bin)?;
            Some(((scale != 1, scaled_bin.unsigned_abs(), sub.bin), scale, sub))
        })
        .min_by_key(|&(rank, _, _)| rank)
        .map(|(_, scale, sub)| (scale, sub))
}
