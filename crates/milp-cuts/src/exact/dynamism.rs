//! Power-of-two dynamism relaxation and unbounded-remainder substitution for [`super::Derivation`].

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{self, column};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cut, cut_proof as pf};
use milp_model::policy;

use super::coarsen;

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
        let (reduced, gcd_div, gcd_mode) = self.gcd_reduce(ctx.problem)?;
        let all_reduced_int = reduced.all_integer(ctx.problem);
        let gcd_proof = coarsen::update_proof_for_coarsening(
            &proof,
            gcd_div,
            coarsen::CoarsenSpec {
                step: if gcd_mode == pf::RoundMode::IntegerRounded {
                    coarsen::CoarsenStep::Rounded
                } else {
                    coarsen::CoarsenStep::Exact
                },
                target: if all_reduced_int {
                    coarsen::TargetIntegrality::AllInteger
                } else {
                    coarsen::TargetIntegrality::Mixed
                },
            },
            &[],
            &[],
            ctx.certified,
        )?;

        let built = reduced.build_cut_bounded_dynamism_with_fallback_inner(
            slot,
            ctx,
            gcd_proof,
            max_dynamism,
            &mut fallback,
        )?;
        if matches!(ctx.certified, policy::CertifiedMode::Vipr) {
            return super::verify_vipr_cut(&ctx, built);
        }
        Some(built)
    }

    pub(super) fn build_cut_bounded_dynamism_with_fallback_inner(
        &self,
        slot: cut::SeparatorSlot,
        ctx: super::FallbackContext<'_>,
        proof: pf::CutProof,
        max_dynamism: u128,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<cut::Cut> {
        if max_dynamism == 0 || self.terms.is_empty() {
            return None;
        }
        let coeff_safe = 1_u128 << 40;
        let rhs_safe = u128::from(domain::BOUND_LIMIT.unsigned_abs());
        for shift in 0..=80_u32 {
            let div = 1_i128 << shift;
            let Some(sub_res) = self.substitute_unbounded_remainders(
                ctx.bound_sides,
                div,
                &proof,
                ctx.lineage,
                fallback,
            ) else {
                continue;
            };
            let mut scaled = Vec::with_capacity(sub_res.deriv.terms.len());
            let mut rhs = sub_res.deriv.upper;
            let mut extra_cols = sub_res.extra_cols;
            let mut failed = false;
            for &(col, c) in &sub_res.deriv.terms {
                let q_lo = c.div_euclid(div);
                let Some(prod_lo) = q_lo.checked_mul(div) else {
                    failed = true;
                    break;
                };
                let r_lo = c - prod_lo;
                if r_lo == 0 {
                    if q_lo != 0 {
                        scaled.push((col, q_lo));
                    }
                    continue;
                }
                let Some(sides) = ctx.bound_sides.get(col.slot()) else {
                    failed = true;
                    break;
                };
                let (q, rem, side, bound_val) = match (sides.exact_lower(), sides.exact_upper()) {
                    (Some(lo), Some(hi)) => {
                        let lo_cost = r_lo
                            .unsigned_abs()
                            .saturating_mul(i128::from(lo).unsigned_abs());
                        let Some(r_hi) = r_lo.checked_sub(div) else {
                            failed = true;
                            break;
                        };
                        let hi_cost = r_hi
                            .unsigned_abs()
                            .saturating_mul(i128::from(hi).unsigned_abs());
                        if lo_cost <= hi_cost {
                            (q_lo, r_lo, domain::Side::Lower, lo)
                        } else {
                            let Some(q_hi) = q_lo.checked_add(1) else {
                                failed = true;
                                break;
                            };
                            (q_hi, r_hi, domain::Side::Upper, hi)
                        }
                    }
                    (Some(lo), None) => (q_lo, r_lo, domain::Side::Lower, lo),
                    (None, Some(hi)) => {
                        let Some(r_hi) = r_lo.checked_sub(div) else {
                            failed = true;
                            break;
                        };
                        let Some(q_hi) = q_lo.checked_add(1) else {
                            failed = true;
                            break;
                        };
                        (q_hi, r_hi, domain::Side::Upper, hi)
                    }
                    (None, None) => {
                        failed = true;
                        break;
                    }
                };
                if rem > 0 {
                    let Some(delta) = rem.checked_mul(i128::from(bound_val)) else {
                        failed = true;
                        break;
                    };
                    let Some(next) = rhs.checked_sub(delta) else {
                        failed = true;
                        break;
                    };
                    rhs = next;
                    extra_cols.push((pf::ColumnPremise::new(col, side, bound_val), rem));
                } else {
                    let Some(abs_r) = rem.checked_neg() else {
                        failed = true;
                        break;
                    };
                    let Some(delta) = abs_r.checked_mul(i128::from(bound_val)) else {
                        failed = true;
                        break;
                    };
                    let Some(next) = rhs.checked_add(delta) else {
                        failed = true;
                        break;
                    };
                    rhs = next;
                    extra_cols.push((pf::ColumnPremise::new(col, side, bound_val), abs_r));
                }
                if q != 0 {
                    scaled.push((col, q));
                }
            }
            if failed || scaled.is_empty() {
                continue;
            }
            let rhs_rem = rhs.rem_euclid(div);
            let all_scaled_int = scaled.iter().all(|&(c, _)| {
                ctx.problem
                    .columns()
                    .get(c)
                    .is_some_and(|info| info.integrality() == column::Integrality::Integer)
            });
            let rhs_q = if all_scaled_int {
                rhs.div_euclid(div)
            } else {
                let Some(ceil_q) = rhs.div_euclid(div).checked_add(i128::from(rhs_rem != 0)) else {
                    continue;
                };
                ceil_q
            };
            let max_term_abs = scaled
                .iter()
                .map(|&(_, coeff)| coeff.unsigned_abs())
                .max()
                .unwrap_or(0);
            if max_term_abs > coeff_safe || rhs_q.unsigned_abs() > rhs_safe {
                continue;
            }
            let Some(cand) = Self::raw_exact(scaled, rhs_q) else {
                continue;
            };
            let terms_i64: Vec<(column::Id, i64)> = cand
                .terms
                .iter()
                .filter_map(|&(col, c)| i64::try_from(c).ok().map(|v| (col, v)))
                .collect();
            let Ok(rhs_i64) = i64::try_from(cand.upper) else {
                continue;
            };
            if terms_i64.len() != cand.terms.len() {
                continue;
            }
            let mut step_guard = proof.guard();
            if let Some(val) = sub_res.validity {
                let val = validity::ValidityGuard::from_authorized(val, false);
                let Some(joined) = step_guard.join(val, ctx.lineage) else {
                    continue;
                };
                step_guard = joined;
            }
            let uses_local_bound = extra_cols.iter().any(|&(col_prem, weight)| {
                weight != 0
                    && !crate::env::column_bound_is_global(
                        ctx.problem,
                        col_prem.column,
                        col_prem.side,
                        col_prem.value,
                    )
            });
            if uses_local_bound {
                let Some(node_val) = ctx.node_validity else {
                    continue;
                };
                let node_val = validity::ValidityGuard::from_authorized(node_val, false);
                let Some(joined) = step_guard.join(node_val, ctx.lineage) else {
                    continue;
                };
                step_guard = joined;
            }
            let Some(step_proof) = proof.clone().narrow_validity(step_guard, ctx.lineage) else {
                continue;
            };
            let Some(updated_proof) = coarsen::update_proof_for_coarsening(
                &step_proof,
                div,
                coarsen::CoarsenSpec {
                    step: if rhs_rem != 0 && all_scaled_int {
                        coarsen::CoarsenStep::Rounded
                    } else {
                        coarsen::CoarsenStep::Exact
                    },
                    target: if all_scaled_int {
                        coarsen::TargetIntegrality::AllInteger
                    } else {
                        coarsen::TargetIntegrality::Mixed
                    },
                },
                &sub_res.extra_rows,
                &extra_cols,
                ctx.certified,
            ) else {
                continue;
            };
            if let Some(cut) = cut::Cut::new(slot, terms_i64, rhs_i64, updated_proof)
                && cut.dynamism().is_some_and(|d| d <= max_dynamism)
            {
                return Some(cut);
            }
        }

        None
    }

    fn substitute_unbounded_remainders(
        &self,
        bound_sides: &[super::BoundSides],
        divisor: i128,
        proof: &pf::CutProof,
        lineage: Option<&space_node::Lineage>,
        fallback: &mut impl FnMut(column::Id, domain::Side) -> Option<super::RemainderSub>,
    ) -> Option<super::SubstitutedRemainders> {
        let needs_sub = divisor > 1
            && self.terms.iter().any(|&(col, coeff)| {
                coeff.rem_euclid(divisor) != 0
                    && bound_sides
                        .get(col.slot())
                        .is_some_and(|s| s.exact_lower().is_none() && s.exact_upper().is_none())
            });
        if !needs_sub {
            return Some(super::SubstitutedRemainders {
                deriv: self.clone(),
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
            deriv,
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
}
