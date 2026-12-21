//! Live basis tableau view and dual multiplier extraction for [`session::LpSession`].

use milp_core::problem;
use milp_simplex::{model as simplex_model, solve};

use crate::lp_bridge::{basis, session};

/// Origin of a tableau row mapped back to canonical MIP problem or dynamic rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LpTableauRowOrigin {
    /// Original model constraint (`Linear` or `Cardinality`).
    Problem(problem::constraint::Id),
    /// Appended dynamic cutting-plane row in this [`session::LpSession`].
    Dynamic(basis::DynamicRowId),
}

/// Basic variable identity read from an optimal basis header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LpTableauBasic {
    /// Structural MIP column.
    Column(problem::column::Id),
    /// Original model constraint logical slack/surplus variable.
    ProblemRow(problem::constraint::Id),
}

/// Opaque basis position handle bound to one [`LpTableau`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LpTableauPosition<'e>(solve::tableau::Position<'e>);

impl LpTableauPosition<'_> {
    /// Returns the deterministic basis row slot index.
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.0.get()
    }
}

/// Scoped bridge view of an active simplex basis tableau hiding `milp_simplex` types.
pub struct LpTableau<'e> {
    tab: solve::tableau::Tableau<'e>,
    s_col_to_mip: Vec<Option<problem::column::Id>>,
    s_row_to_origin: Vec<Option<(simplex_model::row::Id, LpTableauRowOrigin)>>,
    col_statuses: Vec<Option<basis::BasisStatus>>,
    constraint_row_statuses: Vec<Option<basis::BasisStatus>>,
    dynamic_row_statuses: Vec<(basis::DynamicRowId, basis::BasisStatus)>,
}

impl<'e> LpTableau<'e> {
    /// Returns cached basis statuses indexed by canonical MIP column slot.
    #[must_use]
    pub fn col_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.col_statuses
    }

    /// Returns cached basis statuses indexed by canonical constraint identifier slot.
    #[must_use]
    pub fn constraint_row_statuses(&self) -> &[Option<basis::BasisStatus>] {
        &self.constraint_row_statuses
    }

    /// Returns cached dynamic cut row statuses paired with their [`basis::DynamicRowId`].
    #[must_use]
    pub fn dynamic_row_statuses(&self) -> &[(basis::DynamicRowId, basis::BasisStatus)] {
        &self.dynamic_row_statuses
    }

    /// Returns basis header entries mapped back to canonical columns and problem rows.
    #[must_use]
    pub fn header(&self) -> Vec<(LpTableauPosition<'e>, Option<LpTableauBasic>)> {
        self.tab
            .header()
            .into_iter()
            .map(|(pos, basic)| {
                let mapped = match basic {
                    solve::tableau::Basic::Column(sc) => self
                        .s_col_to_mip
                        .get(usize::try_from(sc.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .map(LpTableauBasic::Column),
                    solve::tableau::Basic::Logical(sr) => self
                        .s_row_to_origin
                        .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                        .copied()
                        .flatten()
                        .and_then(|(_, orig)| match orig {
                            LpTableauRowOrigin::Problem(cid) => {
                                Some(LpTableauBasic::ProblemRow(cid))
                            }
                            LpTableauRowOrigin::Dynamic(_) => None,
                        }),
                };
                (LpTableauPosition(pos), mapped)
            })
            .collect()
    }

    /// Returns the dual steepest-edge weight of `pos`, when available.
    #[must_use]
    pub fn edge_weight(&self, pos: &LpTableauPosition<'e>) -> Option<f64> {
        self.tab.edge_weight(&pos.0)
    }

    /// Computes one `B^{-1}` row for `pos`, returning mapped `(origin, rho)` nonzeros.
    pub fn inverse_row(
        &mut self,
        pos: &LpTableauPosition<'e>,
    ) -> Option<Vec<(LpTableauRowOrigin, f64)>> {
        let mut raw = Vec::new();
        self.tab.inverse_row(&pos.0, &mut raw).ok()?;
        let out = raw
            .into_iter()
            .filter_map(|(sr, rho)| {
                self.s_row_to_origin
                    .get(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    .copied()
                    .flatten()
                    .map(|(_, orig)| (orig, rho))
            })
            .collect();

        Some(out)
    }
}

impl session::LpSession {
    /// Extracts floating-point dual multipliers for canonical linear rows in model order.
    pub fn row_duals(&mut self, prob: &problem::Problem) -> Option<Vec<f64>> {
        let tab = self.simplex.tableau()?;
        let mut linear_idx = 0_usize;
        let mut duals = Vec::with_capacity(self.lowered.linear_row_map.len());
        for (_, con) in prob.constraints().iter() {
            if matches!(con.kind(), problem::constraint::ConstraintKind::Linear(_)) {
                let dual = self
                    .lowered
                    .linear_row_map
                    .get(linear_idx)
                    .copied()
                    .flatten()
                    .and_then(|sr| tab.dual(sr))
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                duals.push(dual);
                linear_idx = linear_idx.saturating_add(1);
            }
        }

        Some(duals)
    }

    /// Captures a read/inverse-row tableau view over the current settled basis, mapping all
    /// simplex IDs cleanly back to canonical MIP problem and dynamic cut identifiers.
    pub fn tableau(&mut self, prob: &problem::Problem) -> Option<LpTableau<'_>> {
        let num_s_cols = usize::try_from(self.lowered.simplex_model.columns()).unwrap_or(0);
        let num_s_rows = usize::try_from(self.simplex.model().rows()).unwrap_or(0);

        let mut s_col_to_mip = vec![None; num_s_cols];
        for (col_id, _) in prob.columns().iter() {
            if let Some(&sc) = self.lowered.col_map.get(col_id.slot())
                && let Some(dst) =
                    s_col_to_mip.get_mut(usize::try_from(sc.get()).unwrap_or(usize::MAX))
            {
                *dst = Some(col_id);
            }
        }

        let mut s_row_to_origin = vec![None; num_s_rows];
        let mut linear_idx = 0_usize;
        let mut card_idx = 0_usize;
        for (cid, con) in prob.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(_) => {
                    if let Some(Some(sr)) = self.lowered.linear_row_map.get(linear_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    linear_idx = linear_idx.saturating_add(1);
                }
                problem::constraint::ConstraintKind::Cardinality(_) => {
                    if let Some(Some(sr)) = self.lowered.card_row_map.get(card_idx).copied()
                        && let Some(dst) =
                            s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
                    {
                        *dst = Some((sr, LpTableauRowOrigin::Problem(cid)));
                    }
                    card_idx = card_idx.saturating_add(1);
                }
                _ => {}
            }
        }
        for entry in &self.cuts.cuts {
            if !entry.active {
                continue;
            }
            let sr = entry.row;
            if let Some(dst) =
                s_row_to_origin.get_mut(usize::try_from(sr.get()).unwrap_or(usize::MAX))
            {
                *dst = Some((
                    sr,
                    LpTableauRowOrigin::Dynamic(basis::DynamicRowId::from_simplex(sr)),
                ));
            }
        }

        let col_map = &self.lowered.col_map;
        let tab = self.simplex.tableau()?;
        let mut col_statuses = vec![None; prob.columns().len()];
        for (slot, dst) in col_statuses.iter_mut().enumerate() {
            *dst = col_map
                .get(slot)
                .and_then(|&sc| tab.status(sc))
                .map(basis::BasisStatus::from_simplex);
        }

        let mut constraint_row_statuses = vec![None; prob.constraints().len()];
        let mut dynamic_row_statuses = Vec::new();
        for (sr, orig) in s_row_to_origin.iter().flatten().copied() {
            match orig {
                LpTableauRowOrigin::Problem(cid) => {
                    if let Some(dst) = constraint_row_statuses.get_mut(cid.slot()) {
                        *dst = tab.row_status(sr).map(basis::BasisStatus::from_simplex);
                    }
                }
                LpTableauRowOrigin::Dynamic(dyn_id) => {
                    if let Some(st) = tab.row_status(sr) {
                        dynamic_row_statuses.push((dyn_id, basis::BasisStatus::from_simplex(st)));
                    }
                }
            }
        }

        Some(LpTableau {
            tab,
            s_col_to_mip,
            s_row_to_origin,
            col_statuses,
            constraint_row_statuses,
            dynamic_row_statuses,
        })
    }
}
