//! Power-of-two dynamism relaxation and unbounded-remainder substitution for [`super::Derivation`].

use std::borrow::Cow;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cut, cut_proof as pf};
use milp_model::policy;

use super::coarsen;
use crate::env as separate;

/// Largest power-of-two shift tried when relaxing coefficients.
const MAX_RELAX_SHIFT: u32 = 80;

/// One coefficient split as `quotient * div + remainder`, with the column bound that absorbs the
/// remainder: a lower bound when it is positive, an upper bound when it is negative.
struct RemainderStep {
    quotient: i128,
    remainder: i128,
    side: domain::Side,
    bound: i64,
}

impl RemainderStep {
    /// Rounds `floor * div + remainder` (`0 < remainder < div`) towards the available bound that
    /// moves the right-hand side least, preferring the lower bound on ties.
    fn cheapest(floor: i128, remainder: i128, div: i128, sides: super::BoundSides) -> Option<Self> {
        let excess = remainder.checked_sub(div)?;
        let cost = |rem: i128, bound: i64| {
            rem.unsigned_abs()
                .saturating_mul(i128::from(bound).unsigned_abs())
        };
        match (sides.exact_lower(), sides.exact_upper()) {
            (Some(lower), upper)
                if upper.is_none_or(|upper| cost(remainder, lower) <= cost(excess, upper)) =>
            {
                Some(Self {
                    quotient: floor,
                    remainder,
                    side: domain::Side::Lower,
                    bound: lower,
                })
            }
            (_, Some(upper)) => Some(Self {
                quotient: floor.checked_add(1)?,
                remainder: excess,
                side: domain::Side::Upper,
                bound: upper,
            }),
            (_, None) => None,
        }
    }
}

/// Guard of one relaxation step: the guard of `proof` joined with the substituted relations and,
/// when a premise rests on a local column bound, with the node.
fn step_guard(
    ctx: &super::FallbackContext<'_>,
    proof: &pf::CutProof,
    substituted: Option<validity::Validity>,
    premises: &[(pf::ColumnPremise, i128)],
) -> Option<validity::ValidityGuard> {
    let mut guard = proof.guard();
    if let Some(validity) = substituted {
        let joined = validity::ValidityGuard::from_authorized(validity, false);
        guard = guard.join(joined, ctx.lineage)?;
    }
    let uses_local_bound = premises.iter().any(|&(premise, weight)| {
        weight != 0
            && !separate::column_bound_is_global(
                ctx.problem,
                premise.column,
                premise.side,
                premise.value,
            )
    });
    if uses_local_bound {
        let node = validity::ValidityGuard::from_authorized(ctx.node_validity?, false);
        guard = guard.join(node, ctx.lineage)?;
    }

    Some(guard)
}

impl super::Derivation {
    /// Converts into an exact [`cut::Cut`] while guaranteeing coefficient dynamism is at most
    /// `max_dynamism` using safe power-of-two upward relaxation over column bounds.
    #[must_use]
    pub fn into_cut_bounded_dynamism(
        &self,
        slot: cut::SeparatorSlot,
        problem: &problem::Problem,
        col_sides: &[super::BoundSides],
        proof: pf::CutProof,
        max_dynamism: u128,
    ) -> Option<cut::Cut> {
        self.build_cut_bounded_dynamism_with_fallback(
            slot,
            super::FallbackContext {
                problem,
                bound_sides: col_sides,
                lineage: None,
                node_validity: None,
                certified: policy::CertifiedMode::Off,
            },
            proof,
            max_dynamism,
            |_, _| None,
        )
    }

    /// Relaxes and finalizes a dynamism-bounded cut, using `fallback` to substitute `(None, None)`
    /// remainder columns from exact VUB/VLB relations when needed.
    pub(crate) fn build_cut_bounded_dynamism_with_fallback(
        &self,
        slot: cut::SeparatorSlot,
        ctx: super::FallbackContext<'_>,
        proof: pf::CutProof,
        max_dynamism: u128,
        mut fallback: impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<cut::Cut> {
        if max_dynamism == 0 || self.terms.is_empty() {
            return None;
        }
        let (reduced, gcd_proof) = self.gcd_reduce_with_proof(&ctx, proof)?;
        let built =
            reduced.relax_until_bounded(slot, &ctx, &gcd_proof, max_dynamism, &mut fallback)?;

        ctx.certify(built)
    }

    /// Returns the cut of the smallest power-of-two relaxation that fits the LP engine with
    /// dynamism at most `max_dynamism`.
    pub(super) fn relax_until_bounded(
        &self,
        slot: cut::SeparatorSlot,
        ctx: &super::FallbackContext<'_>,
        proof: &pf::CutProof,
        max_dynamism: u128,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<cut::Cut> {
        (self.least_shift(ctx.bound_sides)..=MAX_RELAX_SHIFT).find_map(|shift| {
            self.relax_by_divisor(slot, ctx, proof, 1_i128 << shift, fallback)
                .filter(|cut| cut.dynamism().is_some_and(|d| d <= max_dynamism))
        })
    }

    /// A shift below which every relaxation leaves some coefficient too large for the LP engine.
    ///
    /// Rounding moves a quotient by at most one, unless a column without bounds makes the
    /// relaxation substitute another relation first, which can change any coefficient.
    fn least_shift(&self, bound_sides: &[super::BoundSides]) -> u32 {
        let largest = self.terms.iter().map(|&(_, c)| c.unsigned_abs()).max();
        let excess = largest.unwrap_or(0) / (super::MAX_ENGINE_COEFF + 2);
        if excess == 0 {
            return 0;
        }
        let is_free = |sides: &super::BoundSides| {
            sides.exact_lower().is_none() && sides.exact_upper().is_none()
        };
        let substitutes = self
            .terms
            .iter()
            .any(|&(col, _)| bound_sides.get(col.slot()).is_none_or(is_free));

        if substitutes { 0 } else { excess.ilog2() }
    }

    /// Divides every coefficient by `div`, moving remainders into the right-hand side.
    fn relax_by_divisor(
        &self,
        slot: cut::SeparatorSlot,
        ctx: &super::FallbackContext<'_>,
        proof: &pf::CutProof,
        div: i128,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<cut::Cut> {
        let sub = self.substitute_unbounded_remainders(
            ctx.bound_sides,
            div,
            proof,
            ctx.lineage,
            fallback,
        )?;
        let mut premises = sub.extra_cols;
        let scaled = sub
            .deriv
            .absorb_remainders(ctx.bound_sides, div, &mut premises)?;
        let all_integer = scaled.all_integer(ctx.problem);
        let has_remainder = scaled.upper.rem_euclid(div) != 0;
        let floor = scaled.upper.div_euclid(div);
        let relaxed = Self {
            terms: scaled.terms,
            upper: if all_integer {
                floor
            } else {
                floor.checked_add(i128::from(has_remainder))?
            },
        };
        let (terms, upper) = relaxed.engine_row()?;

        let guard = step_guard(ctx, proof, sub.validity, &premises)?;
        let step_proof = proof.clone().narrow_validity(guard, ctx.lineage)?;
        let relaxed_proof = coarsen::update_proof_for_coarsening(
            step_proof,
            div,
            coarsen::CoarsenSpec::new(has_remainder && all_integer, all_integer),
            &sub.extra_rows,
            &premises,
            ctx.certified,
        )?;

        cut::Cut::new(slot, terms, upper, relaxed_proof)
    }

    /// Rounds every coefficient to a multiple of `div` and returns the quotients over the still
    /// unscaled right-hand side, recording each column bound used in `premises`.
    fn absorb_remainders(
        &self,
        bound_sides: &[super::BoundSides],
        div: i128,
        premises: &mut Vec<(pf::ColumnPremise, i128)>,
    ) -> Option<Self> {
        if div == 1 {
            return (!self.terms.is_empty()).then(|| self.clone());
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        let mut upper = self.upper;
        for &(col, coeff) in &self.terms {
            let floor = coeff.div_euclid(div);
            let remainder = coeff - floor.checked_mul(div)?;
            let quotient = if remainder == 0 {
                floor
            } else {
                let sides = bound_sides.get(col.slot())?;
                let step = RemainderStep::cheapest(floor, remainder, div, *sides)?;
                let bound = i128::from(step.bound);
                let weight = step.remainder.checked_abs()?;
                let delta = weight.checked_mul(bound)?;
                upper = match step.side {
                    domain::Side::Lower => upper.checked_sub(delta)?,
                    domain::Side::Upper => upper.checked_add(delta)?,
                };
                premises.push((pf::ColumnPremise::new(col, step.side, step.bound), weight));
                step.quotient
            };
            if quotient != 0 {
                terms.push((col, quotient));
            }
        }

        Self::raw_exact(terms, upper)
    }

    fn substitute_unbounded_remainders(
        &self,
        bound_sides: &[super::BoundSides],
        divisor: i128,
        proof: &pf::CutProof,
        lineage: Option<&space_node::Lineage>,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<super::SubstitutedRemainders<'_>> {
        let needs_sub = divisor > 1
            && self.terms.iter().any(|&(col, coeff)| {
                coeff.rem_euclid(divisor) != 0
                    && bound_sides
                        .get(col.slot())
                        .is_some_and(|s| s.exact_lower().is_none() && s.exact_upper().is_none())
            });
        if !needs_sub {
            return Some(super::SubstitutedRemainders {
                deriv: Cow::Borrowed(self),
                extra_rows: Vec::new(),
                extra_cols: Vec::new(),
                validity: Some(proof.validity()),
            });
        }

        let mut working_terms: BTreeMap<column::Id, i128> = self.terms.iter().copied().collect();
        let mut working_upper = self.upper;
        let mut extra_rows = Vec::new();
        let mut extra_cols = Vec::new();
        let mut joined_validity = proof.validity();

        for &(col, coeff) in &self.terms {
            let sides = bound_sides.get(col.slot())?;
            if sides.exact_lower().is_some() || sides.exact_upper().is_some() {
                continue;
            }
            let r_lo = coeff.rem_euclid(divisor);
            if r_lo == 0 {
                continue;
            }
            let r_hi = r_lo.checked_sub(divisor)?;
            let sub = fallback(col, domain::Side::Upper)
                .or_else(|| fallback(col, domain::Side::Lower))?;
            let bin_sides = bound_sides.get(sub.binary.slot())?;
            if bin_sides.exact_lower().is_none() && bin_sides.exact_upper().is_none() {
                return None;
            }
            let next_val = match lineage {
                Some(lin) => joined_validity.join_along(sub.validity, lin),
                None => joined_validity.join(sub.validity),
            }?;
            joined_validity = next_val;

            let (weight, target_coeff, bin_delta, upper_delta) = match sub.side {
                domain::Side::Upper => {
                    // Add `(-r_hi) * (col - factor * bin <= offset)` -> col moves to `(q_lo + 1) * divisor`.
                    let w = r_hi.checked_neg()?;
                    let tc = coeff.checked_add(w)?;
                    let bd = r_hi.checked_mul(sub.factor)?;
                    let ud = w.checked_mul(sub.offset)?;
                    (w, tc, bd, ud)
                }
                domain::Side::Lower => {
                    // Add `r_lo * (-col + factor * bin <= -offset)` -> col moves to `q_lo * divisor`.
                    let w = r_lo;
                    let tc = coeff.checked_sub(w)?;
                    let bd = w.checked_mul(sub.factor)?;
                    let ud = w.checked_mul(sub.offset)?.checked_neg()?;
                    (w, tc, bd, ud)
                }
            };
            if target_coeff == 0 {
                working_terms.remove(&col);
            } else {
                working_terms.insert(col, target_coeff);
            }
            if bin_delta != 0 {
                let entry = working_terms.entry(sub.binary).or_insert(0);
                *entry = entry.checked_add(bin_delta)?;
                if *entry == 0 {
                    working_terms.remove(&sub.binary);
                }
            }
            working_upper = working_upper.checked_add(upper_delta)?;
            for (rp, rw) in sub.row_premises {
                extra_rows.push((rp, rw.checked_mul(weight)?));
            }
            for (cp, cw) in sub.col_premises {
                extra_cols.push((cp, cw.checked_mul(weight)?));
            }
        }

        let raw: Vec<(column::Id, i128)> = working_terms.into_iter().collect();
        let deriv = Self::raw_exact(raw, working_upper)?;

        Some(super::SubstitutedRemainders {
            deriv: Cow::Owned(deriv),
            extra_rows,
            extra_cols,
            validity: Some(joined_validity),
        })
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_model::kernel::{cut, cut_proof as pf};
    use milp_model::policy;

    use crate::exact;

    #[test]
    fn build_cut_with_fallback_refuses_global_leak_on_local_coarsening() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x1, 1), (x0, 1)],
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Minimize,
            [(x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut local_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = local_sides.get_mut(x0.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(1, 10).expect("local x0"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);

        let huge_coeff = (1_i128 << 41) + 1;
        let deriv =
            exact::Derivation::raw_exact(vec![(x1, huge_coeff), (x0, 1)], huge_coeff).expect("d");
        let global_proof = pf::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            pf::CombinedProof::new(
                vec![(pf::RowPremise::problem(r0, domain::Side::Upper, 1, 10), 1)],
                Vec::new(),
                1,
                pf::RoundMode::Exact,
            ),
        );

        // Without node_validity, coarsening refuses to consume local x0 >= 1 for a Global cut.
        assert!(
            deriv
                .build_cut_with_fallback(
                    cut::SeparatorSlot::Mir,
                    exact::FallbackContext {
                        problem: &prob,
                        bound_sides: &local_sides,
                        lineage: None,
                        node_validity: None,
                        certified: policy::CertifiedMode::Off,
                    },
                    global_proof.clone(),
                    |_, _| None,
                )
                .is_none()
        );

        // With root-level scoped validity, coarsening narrows AllLevels to the root's Reach
        // while preserving Region::Global.
        let root_level_val =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let root_cut = deriv
            .build_cut_with_fallback(
                cut::SeparatorSlot::Mir,
                exact::FallbackContext {
                    problem: &prob,
                    bound_sides: &local_sides,
                    lineage: Some(&lineage),
                    node_validity: Some(root_level_val),
                    certified: policy::CertifiedMode::Off,
                },
                global_proof.clone(),
                |_, _| None,
            )
            .expect("root-level coarsened cut");
        assert_eq!(root_cut.validity(), root_level_val);

        // With node_validity = Some(local_val), coarsening succeeds and downgrades validity.
        let cut = deriv
            .build_cut_with_fallback(
                cut::SeparatorSlot::Mir,
                exact::FallbackContext {
                    problem: &prob,
                    bound_sides: &local_sides,
                    lineage: Some(&lineage),
                    node_validity: Some(local_val),
                    certified: policy::CertifiedMode::Off,
                },
                global_proof,
                |_, _| None,
            )
            .expect("coarsened local cut");
        assert_eq!(cut.validity(), local_val);
        assert_ne!(cut.validity().region(), validity::Region::Global);
    }

    #[test]
    fn shifts_below_the_least_leave_a_coefficient_too_large() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 1).expect("x0");
        let x1 = b.add_integer(0, 1).expect("x1");
        b.add_level(
            objective::Sense::Minimize,
            [(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let sides = exact::read_col_bound_sides(&prob);
        let free = [exact::BoundSides::new(
            domain::Bounds::new(0, 1).expect("bounds"),
            exact::SideAuthority::Steering,
            exact::SideAuthority::Steering,
        ); 2];
        let context = exact::FallbackContext {
            problem: &prob,
            bound_sides: &sides,
            lineage: None,
            node_validity: None,
            certified: policy::CertifiedMode::Off,
        };
        let guard = validity::ValidityGuard::global();
        let proof = pf::CutProof::uncertified(guard);
        for bits in [0, 39, 40, 41, 42, 43, 60, 100] {
            for offset in [-3, -1, 0, 1, 2, 3] {
                for sign in [-1, 1] {
                    let coeff = sign * ((1_i128 << bits) + offset);
                    let raw = vec![(x0, coeff), (x1, 1)];
                    let Some(deriv) = exact::Derivation::raw_exact(raw, 1) else {
                        continue;
                    };
                    let fits = |shift: u32| {
                        let div = 1_i128 << shift;
                        deriv
                            .relax_by_divisor(
                                cut::SeparatorSlot::Mir,
                                &context,
                                &proof,
                                div,
                                &mut |_, _| None,
                            )
                            .is_some()
                    };
                    let first = (0..=super::MAX_RELAX_SHIFT).find(|&shift| fits(shift));
                    let least = deriv.least_shift(&sides);
                    assert!(first.is_some_and(|first| least <= first && first <= least + 2));
                    assert_eq!(deriv.least_shift(&free), 0);
                }
            }
        }
    }
}
