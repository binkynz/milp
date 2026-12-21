//! Variable-lower-bound (VLB) lookup and premise resolution for MIR base transformation.

use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof, structure};

use super::transform;
use crate::{env as separate, vub};

pub(super) struct ContinuousTerm {
    pub(super) col: column::Id,
    pub(super) coeff: i128,
    pub(super) val: f64,
    pub(super) bound_room: f64,
}

pub(super) struct ResolvedVlb {
    pub(super) entry: structure::VubEntry,
    pub(super) validity: validity::Validity,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) bin_delta: i128,
    pub(super) off_delta: i128,
}

pub(super) fn try_resolve_vlb(
    env: &separate::SeparationEnv<'_>,
    term: ContinuousTerm,
    mode: transform::PremiseMode,
    validity: validity::Validity,
) -> Option<ResolvedVlb> {
    let vlbs = env.vlbs()?;
    let candidates = vub::ranked_vlbs_of_col(
        vlbs,
        term.col,
        env.relaxation.point,
        env.scope.level,
        env.scope.lineage,
    );
    for vlb in candidates {
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vlb.binary) {
            continue;
        }
        let y_val = env
            .relaxation
            .point
            .get(vlb.binary.slot())
            .copied()
            .unwrap_or(0.0);
        // Works uniformly for both `factor > 0` (`y`) and `factor < 0` (`1 - y`).
        let room = term.val - ((vlb.factor as f64) * y_val + (vlb.offset as f64));
        if !room.is_finite() || room < -1e-6 || room.max(0.0) >= term.bound_room {
            continue;
        }
        let Some(next_val) = separate::join_validity(validity, vlb.validity, env.scope.lineage)
        else {
            continue;
        };
        let (Some(bin_delta), Some(off_delta)) = (
            term.coeff.checked_mul(vlb.factor),
            term.coeff.checked_mul(vlb.offset),
        ) else {
            continue;
        };
        if mode == transform::PremiseMode::Exact {
            let Some(abs_coeff) = term.coeff.checked_abs() else {
                continue;
            };
            if let Some((vlb_rows, row_val)) = env.derived_vlb_premise(*vlb)
                && !vlb_rows.is_empty()
            {
                let Some(joined) = separate::join_validity(next_val, row_val, env.scope.lineage)
                else {
                    continue;
                };
                let Some(scaled_rows) = vlb_rows
                    .into_iter()
                    .map(|(rp, w)| abs_coeff.checked_mul(w).map(|sw| (rp, sw)))
                    .collect::<Option<Vec<_>>>()
                else {
                    continue;
                };
                return Some(ResolvedVlb {
                    entry: *vlb,
                    validity: joined,
                    row_premises: scaled_rows,
                    bin_delta,
                    off_delta,
                });
            }
            if !env.is_certified_vipr() {
                return Some(ResolvedVlb {
                    entry: *vlb,
                    validity: next_val,
                    row_premises: Vec::new(),
                    bin_delta,
                    off_delta,
                });
            }
            continue;
        }
        return Some(ResolvedVlb {
            entry: *vlb,
            validity: next_val,
            row_premises: Vec::new(),
            bin_delta,
            off_delta,
        });
    }

    None
}
