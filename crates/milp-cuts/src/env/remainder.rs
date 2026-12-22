//! Exact variable-bound remainder substitution lookup for dynamism coarsening.

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::structure;

use crate::{exact, vub};

fn join_local_binary_validity(
    env: &super::SeparationEnv<'_>,
    bin: column::Id,
    base_val: validity::Validity,
) -> Option<validity::Validity> {
    if super::is_global_binary_column(env.model.problem, bin) {
        return Some(base_val);
    }
    super::join_validity(base_val, env.scope.validity, env.scope.lineage)
}

pub(crate) fn lookup_remainder_sub(
    env: &super::SeparationEnv<'_>,
    bases: &[super::BaseInequality],
    col: column::Id,
    side: domain::Side,
) -> Option<exact::RemainderSub> {
    if side == domain::Side::Upper {
        for &vub_entry in env.vubs().entries_of(col) {
            if vub_entry.factor == 0
                || !structure::is_valid_at(vub_entry.validity, env.scope.level, env.scope.lineage)
                || !super::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    vub_entry.binary,
                )
            {
                continue;
            }
            let Some((rows, row_val)) = vub::find_vub_row_premise(env, bases, vub_entry) else {
                continue;
            };
            let Some(raw_val) =
                super::join_validity(vub_entry.validity, row_val, env.scope.lineage)
            else {
                continue;
            };
            let Some(val) = join_local_binary_validity(env, vub_entry.binary, raw_val) else {
                continue;
            };
            let Some(vub_mag) = vub_entry.factor.checked_abs() else {
                continue;
            };
            let mut col_premises = Vec::new();
            super::push_local_binary_premises(
                env.model.problem,
                vub_entry.binary,
                vub_entry.factor < 0,
                vub_mag,
                &mut col_premises,
            );
            return Some(exact::RemainderSub {
                side: domain::Side::Upper,
                binary: vub_entry.binary,
                factor: vub_entry.factor,
                offset: vub_entry.offset,
                row_premises: rows,
                col_premises,
                validity: val,
            });
        }
    } else if let Some(vlbs) = env.vlbs() {
        for &vlb_entry in vlbs.entries_of(col) {
            if vlb_entry.factor == 0
                || !structure::is_valid_at(vlb_entry.validity, env.scope.level, env.scope.lineage)
                || !super::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    vlb_entry.binary,
                )
            {
                continue;
            }
            let Some((rows, row_val)) = env.derived_vlb_premise(vlb_entry) else {
                continue;
            };
            let Some(raw_val) =
                super::join_validity(vlb_entry.validity, row_val, env.scope.lineage)
            else {
                continue;
            };
            let Some(val) = join_local_binary_validity(env, vlb_entry.binary, raw_val) else {
                continue;
            };
            let Some(vlb_mag) = vlb_entry.factor.checked_abs() else {
                continue;
            };
            let mut col_premises = Vec::new();
            super::push_local_binary_premises(
                env.model.problem,
                vlb_entry.binary,
                vlb_entry.factor < 0,
                vlb_mag,
                &mut col_premises,
            );
            return Some(exact::RemainderSub {
                side: domain::Side::Lower,
                binary: vlb_entry.binary,
                factor: vlb_entry.factor,
                offset: vlb_entry.offset,
                row_premises: rows,
                col_premises,
                validity: val,
            });
        }
    }

    for base in bases {
        if !structure::is_valid_at(base.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let mut iter = base.derivation.terms();
        let (Some((c0, a0)), Some((c1, a1)), None) = (iter.next(), iter.next(), iter.next()) else {
            continue;
        };
        let (a_var, bin, a_bin) = if c0 == col {
            (a0, c1, a1)
        } else if c1 == col {
            (a1, c0, a0)
        } else {
            continue;
        };
        if !super::is_binary_column(env.model.problem, env.relaxation.col_sides, bin) {
            continue;
        }
        let Some(val) = join_local_binary_validity(env, bin, base.validity) else {
            continue;
        };
        let mut col_premises = Vec::new();
        match (side, a_var) {
            (domain::Side::Upper, 1) => {
                // `col + a_bin * bin <= upper` => `col <= (-a_bin) * bin + upper`.
                let factor = a_bin.checked_neg()?;
                let mag = factor.checked_abs()?;
                super::push_local_binary_premises(
                    env.model.problem,
                    bin,
                    factor < 0,
                    mag,
                    &mut col_premises,
                );
                return Some(exact::RemainderSub {
                    side: domain::Side::Upper,
                    binary: bin,
                    factor,
                    offset: base.derivation.upper(),
                    row_premises: base.rows.clone(),
                    col_premises,
                    validity: val,
                });
            }
            (domain::Side::Lower, -1) => {
                // `-col + a_bin * bin <= upper` => `col >= a_bin * bin - upper`.
                let offset = base.derivation.upper().checked_neg()?;
                let mag = a_bin.checked_abs()?;
                super::push_local_binary_premises(
                    env.model.problem,
                    bin,
                    a_bin < 0,
                    mag,
                    &mut col_premises,
                );
                return Some(exact::RemainderSub {
                    side: domain::Side::Lower,
                    binary: bin,
                    factor: a_bin,
                    offset,
                    row_premises: base.rows.clone(),
                    col_premises,
                    validity: val,
                });
            }
            _ => {}
        }
    }

    None
}
