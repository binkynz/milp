//! Numerically safe Gomory mixed-integer cuts from optimal LP session tableau rows.
//!
//! Reads basis headers and `B^{-1}` rows strictly through [`session::LpTableau`],
//! scales rational multipliers into exact bounded integers, reconciles node vs. level bound
//! authorities, applies exact `i128` complemented MIR rounding, and attaches full proof metadata.
//!
//! # References
//!
//! - Ralph E. Gomory (1960). An algorithm for the mixed integer problem. Research Memorandum
//!   RM-2597, The RAND Corporation, Santa Monica.
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe
//!   Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a
//!   rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

pub(crate) mod tableau;

mod derive;
mod multipliers;

use std::collections::BTreeMap;

use milp_core::problem::{column, constraint};
use milp_core::row_origin;
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{cut, structure};
use milp_model::lp_bridge::{basis, session};

use crate::env as separate;
use crate::families::gomory::tableau as gomory_tableau;
use crate::settings;

pub(super) const BOUND_MAGNITUDE_LIMIT: i64 = 1_i64 << 50;

/// Smooth row-count taper for extra Gomory cut support allowance above `max_support`.
struct SupportBudgetPolicy {
    full_bonus_rows: usize,
    floor_bonus_rows: usize,
    floor_divisor: usize,
}

impl SupportBudgetPolicy {
    const FULL_BONUS_ROWS: usize = 512;
    const FLOOR_BONUS_ROWS: usize = 2_048;
    const FLOOR_DIVISOR: usize = 4;

    const DEFAULT: Self = Self {
        full_bonus_rows: Self::FULL_BONUS_ROWS,
        floor_bonus_rows: Self::FLOOR_BONUS_ROWS,
        floor_divisor: Self::FLOOR_DIVISOR,
    };

    fn bonus(&self, rows: usize, cols: usize) -> usize {
        let floor_bonus = cols / self.floor_divisor.max(1);
        if rows <= self.full_bonus_rows || self.floor_bonus_rows <= self.full_bonus_rows {
            cols
        } else if rows >= self.floor_bonus_rows {
            floor_bonus
        } else {
            let span = u64::try_from(self.floor_bonus_rows.saturating_sub(self.full_bonus_rows))
                .unwrap_or(u64::MAX)
                .max(1);
            let remaining = u64::try_from(self.floor_bonus_rows.saturating_sub(rows)).unwrap_or(0);
            let extra = u64::try_from(cols.saturating_sub(floor_bonus)).unwrap_or(u64::MAX);
            let taper = u128::from(extra).saturating_mul(u128::from(remaining)) / u128::from(span);

            floor_bonus.saturating_add(usize::try_from(taper).unwrap_or(usize::MAX))
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CandidateRow {
    position_slot: u32,
    var: gomory_tableau::TableauVar,
    score: f64,
}

/// Active LP session row mapping associating appended [`basis::DynamicRowId`] handles
/// with pool cut snapshots during tableau separation.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct TableauRowMapping<'a> {
    /// Appended active cut mapping dynamic session row handles to [`separate::ActiveCutSnapshot`].
    pub active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
}

impl<'a> TableauRowMapping<'a> {
    /// Constructs a [`TableauRowMapping`] with appended active cut mappings.
    #[must_use]
    pub const fn new(
        active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
    ) -> Self {
        Self { active_cut_rows }
    }

    /// Creates an empty [`TableauRowMapping`] with zero appended cut rows.
    #[must_use]
    pub const fn empty() -> Self {
        Self::new(Vec::new())
    }
}

/// Separates exact Gomory mixed-integer cuts from an optimal [`session::LpSession`] tableau.
#[must_use]
pub fn separate_session(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }

    let cfg = env.control.settings.gomory;
    let away = crate::settings::ppm_to_f64(cfg.away);
    let max_cand = cfg.candidates.as_usize();

    let mut active_cuts: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> =
        BTreeMap::new();
    let mut dynamic_to_cut: BTreeMap<basis::DynamicRowId, row_origin::RowRef> = BTreeMap::new();
    for (dyn_id, snap) in &mapping.active_cut_rows {
        dynamic_to_cut.insert(*dyn_id, snap.row_ref);
        if structure::is_valid_at(snap.validity, env.scope.level, env.scope.lineage)
            && (cfg.scope == settings::GomoryScope::Node
                || snap.validity.region() == validity::Region::Global)
        {
            active_cuts.insert(snap.row_ref, snap.clone());
        }
    }

    let col_statuses: Vec<Option<basis::BasisStatus>>;
    let row_statuses: Vec<Option<basis::BasisStatus>>;
    let mut candidates = Vec::new();
    let mut inv_rows: Vec<(CandidateRow, Vec<(gomory_tableau::TableauRowOrigin, f64)>)> =
        Vec::new();
    let mut work: u64;

    {
        let Some(mut tab) = lp_session.tableau(env.model.problem) else {
            return separate::SeparationResult::completed(Vec::new(), 0);
        };
        col_statuses = tab.col_statuses().to_vec();
        row_statuses = tab.constraint_row_statuses().to_vec();

        let header = tab.header();
        let header_budget = env
            .control
            .budget
            .checked_div(3)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(64));
        work = 0;
        let mut positions = Vec::new();

        for (scan_idx, (pos, basic)) in header.into_iter().enumerate() {
            if scan_idx % 8 == 0 {
                work = work.saturating_add(1);
                if work >= header_budget || env.is_cancelled() {
                    break;
                }
            }
            let pos_slot = pos.slot();
            positions.push((pos_slot, pos));
            let Some(basic_var) = basic else {
                continue;
            };
            let (var, frac, weight) = match basic_var {
                session::LpTableauBasic::Column(col) => {
                    let Some(cdef) = env.model.problem.columns().get(col) else {
                        continue;
                    };
                    if cdef.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let val = env.relaxation.point.get(col.slot()).copied().unwrap_or(0.0);
                    let frac = (val - val.round()).abs();
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::Column(col),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
                session::LpTableauBasic::ProblemRow(cid) => {
                    let Some(con) = env.model.problem.constraints().get(cid) else {
                        continue;
                    };
                    let terms = match con.kind() {
                        constraint::ConstraintKind::Linear(lin) => lin.terms().to_vec(),
                        constraint::ConstraintKind::Cardinality(card) => {
                            card.columns().iter().map(|&c| (c, 1_i64)).collect()
                        }
                        _ => continue,
                    };
                    // Copy, integrality sweep, gcd fold, and activity sum each touch every term.
                    work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    if terms.is_empty()
                        || !terms.iter().all(|&(c, _)| {
                            env.model.problem.columns().get(c).is_some_and(|col| {
                                col.integrality() == column::Integrality::Integer
                            })
                        })
                    {
                        continue;
                    }
                    let gcd_u64 = terms.iter().fold(0_u64, |acc, &(_, v)| {
                        integer::gcd_u64(acc, v.unsigned_abs())
                    });
                    let div_f = (gcd_u64.max(1)) as f64;
                    let act: f64 = terms
                        .iter()
                        .map(|&(c, v)| {
                            (v as f64) * env.relaxation.point.get(c.slot()).copied().unwrap_or(0.0)
                        })
                        .sum();
                    let scaled = act / div_f;
                    let frac = (scaled - scaled.round()).abs();
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::ProblemRow(cid),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
            };
            let score = frac / weight.max(1e-6).sqrt();
            candidates.push(CandidateRow {
                position_slot: pos_slot,
                var,
                score,
            });
        }

        candidates.sort_by(|l, r| {
            r.score
                .total_cmp(&l.score)
                .then_with(|| l.position_slot.cmp(&r.position_slot))
        });
        candidates.truncate(max_cand);

        let inv_budget = env
            .control
            .budget
            .saturating_mul(3)
            .checked_div(5)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(128));
        let pos_map: BTreeMap<u32, session::LpTableauPosition<'_>> =
            positions.into_iter().collect();
        for cand in &candidates {
            if env.is_cancelled() || work >= inv_budget {
                break;
            }
            let Some(pos_ref) = pos_map.get(&cand.position_slot) else {
                continue;
            };
            if let Some(raw_buf) = tab.inverse_row(pos_ref)
                && !raw_buf.is_empty()
            {
                work = work
                    .saturating_add(u64::try_from(raw_buf.len()).unwrap_or(0).saturating_mul(2));
                let mut mapped = Vec::with_capacity(raw_buf.len());
                for (orig, rho_val) in raw_buf {
                    match orig {
                        session::LpTableauRowOrigin::Problem(cid) => {
                            mapped.push((gomory_tableau::TableauRowOrigin::Problem(cid), rho_val));
                        }
                        session::LpTableauRowOrigin::Dynamic(dyn_id) => {
                            if let Some(&rref) = dynamic_to_cut.get(&dyn_id) {
                                mapped.push((gomory_tableau::TableauRowOrigin::Cut(rref), rho_val));
                            }
                        }
                    }
                }
                if !mapped.is_empty() {
                    inv_rows.push((*cand, mapped));
                }
            }
        }
    }

    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    }

    let max_support_cfg = cfg.max_support.as_usize();
    let rows_cnt = env.model.problem.constraints().linear_count();
    let cols_cnt = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget.nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows_cnt
        .max(1)
        .saturating_add(cols_cnt)
        .saturating_mul(nnz_mult);
    let support_bonus = SupportBudgetPolicy::DEFAULT.bonus(rows_cnt, cols_cnt);
    let limits = gomory_tableau::GomoryLimits {
        away_rhs: crate::settings::ppm_to_f64(cfg.away_rhs),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: max_support_cfg.saturating_add(support_bonus).min(nnz_cap),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_cuts,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };

    // Level-scoped Gomory cuts read the model's own column boxes; build that view once per pass
    // (one sweep over the columns) instead of once per rounding trial.
    let level_sides = if inv_rows.is_empty() {
        None
    } else {
        derive::level_bound_sides(env, &mut work)
    };
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);

    let mut cuts = Vec::new();
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    for (cand, raw_rho) in inv_rows {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if let Some(c) =
            derive::derive_gmi_cut(&ctx, cand, &raw_rho, bound_sides, &mut row_norms, &mut work)
        {
            cuts.push(c);
        }
        if work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

/// Derives a single numerically safe Gomory mixed-integer cut directly from an explicit
/// `B^{-1}` row multiplier vector `(TableauRowOrigin, f64)` and basis status snapshot.
#[must_use]
pub fn separate_explicit_row(
    env: &separate::SeparationEnv<'_>,
    basic_var: gomory_tableau::TableauVar,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    col_statuses: &[Option<basis::BasisStatus>],
    row_statuses: &[Option<basis::BasisStatus>],
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
) -> Option<cut::Cut> {
    let cfg = env.control.settings.gomory;
    let active_map: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> = active_cuts
        .iter()
        .filter(|ac| {
            structure::is_valid_at(ac.validity, env.scope.level, env.scope.lineage)
                && (cfg.scope == settings::GomoryScope::Node
                    || ac.validity.region() == validity::Region::Global)
        })
        .map(|ac| (ac.row_ref, ac.clone()))
        .collect();
    let max_support_cfg = cfg.max_support.as_usize();
    let rows_cnt = env.model.problem.constraints().linear_count();
    let cols_cnt = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget.nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows_cnt
        .max(1)
        .saturating_add(cols_cnt)
        .saturating_mul(nnz_mult);
    let support_bonus = SupportBudgetPolicy::DEFAULT.bonus(rows_cnt, cols_cnt);
    let limits = gomory_tableau::GomoryLimits {
        away_rhs: crate::settings::ppm_to_f64(cfg.away_rhs),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: max_support_cfg.saturating_add(support_bonus).min(nnz_cap),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_map,
        col_statuses,
        row_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };
    let mut work = 0_u64;
    let level_sides = derive::level_bound_sides(env, &mut work);
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    derive::derive_gmi_cut(
        &ctx,
        CandidateRow {
            position_slot: 0,
            var: basic_var,
            score: 1.0,
        },
        raw_rho,
        bound_sides,
        &mut row_norms,
        &mut work,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::domain;
    use milp_core::problem::{builder, constraint, objective};
    use milp_model::kernel::structure;
    use milp_model::lp_bridge::basis;

    use crate::env as separate;
    use crate::exact;
    use crate::families::gomory;
    use crate::families::gomory::tableau as gomory_tableau;

    #[test]
    fn support_budget_policy_scales_smoothly_with_columns_without_truncation_cliff() {
        let low_row_medium_wide = gomory::SupportBudgetPolicy::DEFAULT.bonus(126, 2_700);
        assert_eq!(low_row_medium_wide, 2_700);

        let small_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(100, 127_000);
        assert_eq!(small_rows_wide_cols, 127_000);

        let mid_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(512, 127_000);
        assert_eq!(mid_rows_wide_cols, 127_000);

        let large_rows_mod_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 8_000);
        assert_eq!(large_rows_mod_cols, 2_000);

        let large_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 20_000);
        assert_eq!(large_rows_wide_cols, 5_000);

        let large_rows_wider_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 40_000);
        assert_eq!(large_rows_wider_cols, 10_000);
    }

    #[test]
    fn derive_gmi_cut_preserves_zero_work_when_primary_succeeds() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 1.0,
        };
        let mut row_norms = BTreeMap::new();
        let mut work_via_derive = 0_u64;
        let cut = gomory::derive::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            &col_sides,
            &mut row_norms,
            &mut work_via_derive,
        )
        .expect("primary cut");
        assert!(
            row_norms.is_empty(),
            "primary success must not inspect row norms"
        );
        assert!(cut.efficacy(&point) > 0.0);
        assert!(work_via_derive > 0);
    }

    #[test]
    fn gomory_does_not_double_count_restored_slack_row_premise() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 1.0,
        };
        let mut row_norms = BTreeMap::new();
        let mut work = 0_u64;
        let cut = gomory::derive::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            &col_sides,
            &mut row_norms,
            &mut work,
        )
        .expect("cut");
        if let milp_model::kernel::cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence
        {
            let r0_count = comb
                .rows
                .iter()
                .filter(|&&(rp, _)| {
                    matches!(
                        rp,
                        milp_model::kernel::cut_proof::RowPremise::Problem { constraint, .. }
                            if constraint == r0
                    )
                })
                .count();
            assert_eq!(
                r0_count, 1,
                "row premise r0 must appear exactly once: {:?}",
                comb.rows
            );
        } else {
            panic!("expected CombinedProof");
        }
    }
}
