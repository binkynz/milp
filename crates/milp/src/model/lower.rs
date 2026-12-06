//! Lowering pipeline from [`model::Builder`] to immutable [`model::Model`] instances.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::{builder as inner_builder, column, level, row as core_row};
use milp_core::space::lazy as core_lazy;
use milp_core::{domain, invariant};
use milp_exact::integer;

use crate::model;
use crate::solve::{self, lazy as lazy_adapter};

impl model::Builder {
    /// Finalizes and validates the immutable [`model::Model`].
    pub fn build(self) -> Result<model::Model, model::BuildError> {
        if self.levels.is_empty() {
            return Err(model::BuildError::NoObjective);
        }

        let mut pb = inner_builder::Builder::new();
        let mut names = Vec::with_capacity(self.vars.len());
        for var in &self.vars {
            let lower = match var.bounds.lower() {
                Some(lo) => column::Side::Finite(lo),
                None => column::Side::Free,
            };
            let upper = match var.bounds.upper() {
                Some(hi) => column::Side::Finite(hi),
                None => column::Side::Free,
            };
            let kind = match var.kind {
                model::VarKind::Integer => column::Integrality::Integer,
                model::VarKind::Continuous => column::Integrality::Continuous,
            };
            let col = column::Column::sided(lower, upper, kind).map_err(|_| {
                model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::model::column_bounds",
                )))
            })?;
            pb.sided(col)
                .map_err(|e| model::BuildError::Invariant(solve::InvariantError::new(e)))?;
            names.push(var.name.clone());
        }

        let user_row_count = self.rows.len();
        for (idx, row) in self.rows.iter().enumerate() {
            let row_tag = core_row::Tag::new(u32::try_from(idx).unwrap_or(u32::MAX));
            let row_id = pb
                .row_domain(
                    row.terms.clone(),
                    row.range,
                    core_row::Origin::Model(row_tag),
                )
                .map_err(|err| match err {
                    inner_builder::Error::Unreachable => model::BuildError::UnreachableRow,
                    inner_builder::Error::Invariant(e) => {
                        model::BuildError::Invariant(solve::InvariantError::new(e))
                    }
                    _ => model::BuildError::UnreachableRow,
                })?;
            if let Some(native) = row.indicator {
                pb.indicator(native.literal, native.forced, row_id)
                    .map_err(|e| model::BuildError::Invariant(solve::InvariantError::new(e)))?;
            }
        }

        let mut senses = Vec::with_capacity(self.levels.len());
        let level_count = self.levels.len();
        for (idx, pending) in self.levels.iter().enumerate() {
            let is_last = idx + 1 == level_count;
            let pos = match is_last {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            let min_terms: Vec<(column::Id, i64)> = match pending.sense {
                model::Sense::Minimize => pending.terms.clone(),
                model::Sense::Maximize => pending
                    .terms
                    .iter()
                    .map(|&(id, c)| Ok((id, c.checked_neg().ok_or(model::BuildError::Overflow)?)))
                    .collect::<Result<_, model::BuildError>>()?,
            };
            let min_offset: i128 = match pending.sense {
                model::Sense::Minimize => i128::from(pending.offset),
                model::Sense::Maximize => -i128::from(pending.offset),
            };
            let grid = self.derive_grid(&min_terms, min_offset);
            let obj_id = pb
                .objective(min_terms.clone())
                .map_err(|e| model::BuildError::Invariant(solve::InvariantError::new(e)))?;
            let level_slot = u32::try_from(idx).map_err(|_| model::BuildError::TooManyItems {
                kind: "objective levels",
            })?;
            let level_row = match (!is_last, min_terms.is_empty()) {
                (true, false) => {
                    self.maybe_add_level_row(&mut pb, level::Id::new(level_slot), &min_terms)?
                }
                _ => None,
            };
            let hold_rule = match pending.hold {
                model::HoldRule::Exact => level::Rule::Exact,
                model::HoldRule::AbsoluteTolerance(amount) => level::Rule::Absolute {
                    amount: i128::from(amount),
                },
                model::HoldRule::RelativeTolerance(ratio) => level::Rule::Tolerance {
                    numerator: ratio.numerator(),
                    denominator: ratio.denominator().get(),
                },
            };
            pb.level(level::Level::new(
                obj_id, min_offset, grid, hold_rule, level_row, pos,
            ))
            .map_err(|e| model::BuildError::Invariant(solve::InvariantError::new(e)))?;
            senses.push(pending.sense);
        }

        for entry in self.ties {
            pb.tie(entry)
                .map_err(|e| model::BuildError::Invariant(solve::InvariantError::new(e)))?;
        }

        let mut owned_global: BTreeSet<model::Var> = BTreeSet::new();
        let mut lazy_specs = Vec::with_capacity(self.lazy_families.len());
        let vars = &self.vars;
        for (idx, pending) in self.lazy_families.into_iter().enumerate() {
            let support = pending.family.support();
            let owned = pending.family.owned();
            let mut support_set = BTreeSet::new();
            for &v in support {
                let info = vars
                    .get(v.index())
                    .ok_or(model::BuildError::UnknownVar(v))?;
                if info.kind != model::VarKind::Integer {
                    return Err(model::BuildError::InvalidLazyFamily {
                        reason: "lazy family support() may only reference integer variables",
                    });
                }
                support_set.insert(v);
            }
            let mut local_owned = BTreeSet::new();
            for &v in owned {
                let info = vars
                    .get(v.index())
                    .ok_or(model::BuildError::UnknownVar(v))?;
                if info.kind != model::VarKind::Integer {
                    return Err(model::BuildError::InvalidLazyFamily {
                        reason: "lazy family owned() may only reference integer variables",
                    });
                }
                if support_set.contains(&v) {
                    return Err(model::BuildError::InvalidLazyFamily {
                        reason: "lazy family support() and owned() must be disjoint",
                    });
                }
                if !local_owned.insert(v) {
                    return Err(model::BuildError::InvalidLazyFamily {
                        reason: "lazy family owned() must not contain duplicate variables",
                    });
                }
                if !owned_global.insert(v) {
                    return Err(model::BuildError::InvalidLazyFamily {
                        reason: "variable is owned by more than one lazy family",
                    });
                }
            }
            let id_u32 = u32::try_from(idx).map_err(|_| model::BuildError::TooManyItems {
                kind: "lazy families",
            })?;
            lazy_specs.push(lazy_adapter::FamilySpec::new(
                core_lazy::Id::new(id_u32),
                pending.family,
            ));
        }

        let base_problem = Arc::new(pb.build());

        Ok(model::Model::from_parts(
            base_problem,
            user_row_count,
            senses,
            names,
            lazy_specs,
        ))
    }

    fn derive_grid(&self, terms: &[(column::Id, i64)], min_offset: i128) -> Option<i128> {
        let mut gcd: u128 = 0;
        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let var = self.vars.get(col.slot())?;
            if var.kind != model::VarKind::Integer {
                return None;
            }
            gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
        }
        gcd = integer::gcd_u128(gcd, min_offset.unsigned_abs());
        let step = if gcd == 0 { 1 } else { gcd };

        i128::try_from(step).ok()
    }

    fn maybe_add_level_row(
        &self,
        pb: &mut inner_builder::Builder,
        level_id: level::Id,
        terms: &[(column::Id, i64)],
    ) -> Result<Option<core_row::Id>, model::BuildError> {
        let mut max_act: i128 = 0;
        for &(col, coeff) in terms {
            let Some(var) = self.vars.get(col.slot()) else {
                return Ok(None);
            };
            let side = match coeff > 0 {
                true => var.bounds.upper(),
                false => var.bounds.lower(),
            };
            let Some(bound) = side else {
                return Ok(None);
            };
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(bound)) else {
                return Ok(None);
            };
            let Some(next) = max_act.checked_add(prod) else {
                return Ok(None);
            };
            max_act = next;
        }
        let Ok(upper) = i64::try_from(max_act) else {
            return Ok(None);
        };
        if upper.unsigned_abs() > model::Bounds::MAX.unsigned_abs() {
            return Ok(None);
        }
        let row_id = pb
            .row_domain(
                terms.to_vec(),
                domain::Range::AtMost(upper),
                core_row::Origin::Level(level_id),
            )
            .map_err(|err| match err {
                inner_builder::Error::Unreachable => model::BuildError::UnreachableRow,
                inner_builder::Error::Invariant(e) => {
                    model::BuildError::Invariant(solve::InvariantError::new(e))
                }
                _ => model::BuildError::UnreachableRow,
            })?;

        Ok(Some(row_id))
    }
}
