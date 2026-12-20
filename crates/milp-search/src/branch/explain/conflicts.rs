//! Structural clique conflict explanation ensuring only global, all-levels cliques produce
//! reusable conflict clauses.

use milp_model::kernel::{model, structure, trail as kernel_trail};

use crate::branch::{trail, validity_guard};

pub(super) fn explain_clique_conflict(
    km: &model::Model,
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    clique_index: usize,
) -> Option<(Vec<kernel_trail::Literal>, bool)> {
    let rec = st.cliques.records().get(clique_index)?;
    if !validity_guard::is_global_all_levels(rec.validity) {
        return None;
    }

    let mut true_members = Vec::new();
    let mut non_false_count = 0_usize;
    for &member in &rec.members {
        if !km
            .columns()
            .get(member.column.slot())
            .is_some_and(|c| c.binary)
        {
            return None;
        }
        let cbox = branch_trail.box_of(member.column)?;
        let lit = member.to_trail_literal();
        if lit.holds_in(cbox) {
            true_members.push(member);
        }
        if !lit.falsified_by(cbox) {
            non_false_count = non_false_count.saturating_add(1);
        }
    }

    if true_members.len() > 1 {
        let mut lits = Vec::with_capacity(2);
        let mut tainted = false;
        for member in true_members {
            let lit = member.to_trail_literal();
            if branch_trail.origin_of(member.column, lit.side) == trail::BoxOrigin::Steered {
                continue;
            }
            tainted |= branch_trail.is_sym_tainted(member.column, lit.side);
            lits.push(member.negated().to_trail_literal());
            if lits.len() == 2 {
                break;
            }
        }
        return (lits.len() == 2).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    if rec.sense == structure::CliqueSense::ExactlyOne && non_false_count == 0 {
        let mut lits = Vec::with_capacity(rec.members.len());
        let mut tainted = false;
        for &member in &rec.members {
            let lit = member.to_trail_literal();
            let falsified_side = lit.side.other();
            if branch_trail.origin_of(member.column, falsified_side) == trail::BoxOrigin::Steered {
                return None;
            }
            tainted |= branch_trail.is_sym_tainted(member.column, falsified_side);
            lits.push(lit);
        }
        return (!lits.is_empty()).then(|| (kernel_trail::normalize_disjunction(&lits), tainted));
    }

    None
}
