//! Zero-half (`{0, 1/2}`) Chvátal-Gomory cuts via `u64`-packed min-slack GF(2) elimination.
//!
//! Tracks exact row combinations using fixed-width `u64` bitsets over participating base rows and
//! recomputes overlapping row slacks from per-row initial slack values rather than summing slacks
//! blindly across cancelling mod-2 combinations.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). `{0, 1/2}`-Chvátal-Gomory cuts. Mathematical
//!   Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate
//!   `{0, 1/2}`-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

mod elim;
mod emit;

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::column;
use milp_core::util;

use crate::env as separate;
use crate::exact;

const MAX_DYNAMISM: u128 = 1_000_000;
const MIN_ELIM_BUDGET: u64 = 4_096;
const ELIM_COST_ROW_DIVISOR: u64 = 32;
const SLACK_PRUNE_TOL: f64 = 1.0 - 1e-6;
const INT_BOUND_TOL: f64 = 1e-6;
const SHIFT_DIST_TOL: f64 = 1e-6;
const MIN_ODD_DEGREE: usize = 2;

#[derive(Clone, Debug)]
struct ParityRow {
    col_words: Vec<u64>,
    base_words: Vec<u64>,
    base_count: usize,
    rhs_odd: bool,
    slack: f64,
}

/// Parity rows with the bases and initial slacks that their `base_words` bits index.
struct ParitySystem<'a> {
    rows: Vec<ParityRow>,
    bases: Vec<&'a separate::BaseInequality>,
    init_slacks: Vec<f64>,
    base_words_len: usize,
}

/// Bound shift of every integer column of the screened bases, with its distance at the point.
type Shifts = BTreeMap<column::Id, (exact::Shift, f64)>;

struct ScreenedBase<'a> {
    base: &'a separate::BaseInequality,
    slack: f64,
    adj_rhs: i128,
}

/// Separates violated `{0, 1/2}` Chvátal-Gomory cuts using min-slack GF(2) elimination.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let mut work = 0_u64;
    let mut shifts = Shifts::new();
    let Some(screened) = screen_bases(env, bases, &mut shifts, &mut work) else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };
    if screened.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }
    let Some(odd_deg) = count_odd_degrees(env, &screened, &mut work) else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };
    let (selected_bases, odd_cols) =
        select_matrix_rows(env, screened, &shifts, &odd_deg, &mut work);
    if selected_bases.is_empty() {
        return separate::SeparationResult::completed(Vec::new(), work);
    }
    let Some(system) = build_parity_system(env, &selected_bases, &shifts, &odd_cols, &mut work)
    else {
        return separate::SeparationResult::cancelled(Vec::new(), work);
    };

    // Min-slack GF(2) column-pivot elimination collecting violated combinations under DetClock.
    let candidate_sets = elim::eliminate_mod2(
        env,
        system.rows,
        &system.init_slacks,
        odd_cols.len(),
        system.base_words_len,
        &mut work,
    );

    let mut cuts = Vec::new();
    let mut emit_scratch = emit::EmitScratch::default();
    let emit_ctx = emit::EmitContext {
        all_bases: bases,
        usable_bases: &system.bases,
        shifts: &shifts,
        min_eff: env.control.settings.structural.min_efficacy.approximate(),
    };
    for (_, set) in candidate_sets {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= env.control.budget {
            break;
        }
        if let Some(cut_obj) =
            emit::emit_combined_half_cut(env, &emit_ctx, &set, &mut emit_scratch, &mut work)
        {
            cuts.push(cut_obj);
        }
    }

    if env.is_cancelled() {
        separate::SeparationResult::cancelled(cuts, work)
    } else {
        separate::SeparationResult::completed(cuts, work)
    }
}

/// Collects the bases usable modulo 2 by ascending slack, or returns `None` once cancelled.
fn screen_bases<'a>(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'a>,
    shifts: &mut Shifts,
    work: &mut u64,
) -> Option<Vec<ScreenedBase<'a>>> {
    let max_base_len = env.control.settings.structural.max_base_len.as_usize();
    let mut screened: Vec<ScreenedBase<'_>> = Vec::new();
    let mut skipped = 0_usize;
    for base in bases {
        if env.is_cancelled() {
            return None;
        }
        if base.derivation.is_empty() || base.derivation.len() > max_base_len {
            skipped = skipped.saturating_add(1);
            if skipped.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
        } else {
            *work = work.saturating_add(util::sat_u64(base.derivation.len()));
            screened.extend(emit::screen_base_for_mod2(env, base, shifts));
        }
        if *work >= env.control.budget {
            break;
        }
    }
    screened.sort_by(|l, r| {
        l.slack
            .total_cmp(&r.slack)
            .then_with(|| l.base.derivation.len().cmp(&r.base.derivation.len()))
    });

    Some(screened)
}

/// Picks bases while the elimination they imply stays affordable, with the odd columns they span.
fn select_matrix_rows<'a>(
    env: &separate::SeparationEnv<'_>,
    screened: Vec<ScreenedBase<'a>>,
    shifts: &Shifts,
    odd_deg: &BTreeMap<column::Id, usize>,
    work: &mut u64,
) -> (Vec<ScreenedBase<'a>>, Vec<column::Id>) {
    let max_rows = env.control.settings.structural.zerohalf_max_rows.as_usize();
    let elim_budget = if env.control.budget == u64::MAX {
        u64::MAX
    } else {
        (env.control.budget / 2).max(MIN_ELIM_BUDGET.min(env.control.budget))
    };
    let elim_cost = |rows: usize, cols: usize| {
        let rows = util::sat_u64(rows);
        rows.saturating_mul(util::sat_u64(cols))
            .saturating_mul(1_u64.saturating_add(rows / ELIM_COST_ROW_DIVISOR))
    };

    let mut selected: Vec<ScreenedBase<'_>> = Vec::new();
    let mut active_odd: BTreeSet<column::Id> = BTreeSet::new();
    for (idx, screened_base) in screened.into_iter().enumerate() {
        if env.must_stop(*work) || selected.len() >= max_rows {
            break;
        }
        if idx.is_multiple_of(8) {
            *work = work.saturating_add(1);
        }
        let Some(odd_cols) = unpinned_odd_cols(env, screened_base.base, shifts, odd_deg) else {
            continue;
        };
        let new_cols = odd_cols
            .iter()
            .filter(|col| !active_odd.contains(col))
            .count();
        let next_rows = selected.len().saturating_add(1);
        let next_cols = active_odd.len().saturating_add(new_cols);
        if !selected.is_empty() && elim_cost(next_rows, next_cols) > elim_budget {
            if elim_cost(next_rows, active_odd.len()) > elim_budget {
                break;
            }
            continue;
        }
        active_odd.extend(odd_cols);
        selected.push(screened_base);
    }

    (selected, active_odd.into_iter().collect())
}

/// Odd columns of `base` that need a matrix column, or `None` when one can neither cancel against
/// another base nor be pinned to a bound.
fn unpinned_odd_cols(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    shifts: &Shifts,
    odd_deg: &BTreeMap<column::Id, usize>,
) -> Option<Vec<column::Id>> {
    let mut odd_cols = Vec::new();
    for (col, coeff) in base.derivation.terms() {
        if coeff.rem_euclid(2) == 0 || !separate::is_integer_column(env.model.problem, col) {
            continue;
        }
        let can_cancel = odd_deg.get(&col).is_some_and(|&deg| deg >= MIN_ODD_DEGREE);
        match shifts.get(&col) {
            None if can_cancel => odd_cols.push(col),
            None => return None,
            Some(&(_, dist)) if can_cancel && dist > SHIFT_DIST_TOL => odd_cols.push(col),
            Some(_) => {}
        }
    }

    Some(odd_cols)
}

/// Counts, per integer column, the screened bases where its coefficient is odd. Bases left once
/// the budget is spent are not counted; `None` means cancelled.
fn count_odd_degrees(
    env: &separate::SeparationEnv<'_>,
    screened: &[ScreenedBase<'_>],
    work: &mut u64,
) -> Option<BTreeMap<column::Id, usize>> {
    let mut odd_deg: BTreeMap<column::Id, usize> = BTreeMap::new();
    for sb in screened {
        if env.is_cancelled() {
            return None;
        }
        if *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(
            u64::try_from(sb.base.derivation.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) != 0 && separate::is_integer_column(env.model.problem, col) {
                *odd_deg.entry(col).or_insert(0) += 1;
            }
        }
    }

    Some(odd_deg)
}

/// Packs `selected` bases into parity rows over `odd_cols`, folding pinned odd columns into the
/// right-hand side. Stops adding rows once the budget is spent; `None` means cancelled.
fn build_parity_system<'a>(
    env: &separate::SeparationEnv<'_>,
    selected: &[ScreenedBase<'a>],
    shifts: &Shifts,
    odd_cols: &[column::Id],
    work: &mut u64,
) -> Option<ParitySystem<'a>> {
    let col_words_len = odd_cols.len().div_ceil(64);
    let base_words_len = selected.len().div_ceil(64).max(1);

    let mut rows = Vec::new();
    let mut bases: Vec<&separate::BaseInequality> = Vec::new();
    let mut init_slacks: Vec<f64> = Vec::new();

    for sb in selected {
        if env.is_cancelled() {
            return None;
        }
        if *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(
            u64::try_from(sb.base.derivation.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut excluded_dist = 0.0_f64;
        let mut col_words = vec![0_u64; col_words_len];
        let mut rhs = sb.adj_rhs;
        let mut valid = true;

        for (col, coeff) in sb.base.derivation.terms() {
            if coeff.rem_euclid(2) == 0 || !separate::is_integer_column(env.model.problem, col) {
                continue;
            }
            if let Ok(slot) = odd_cols.binary_search(&col) {
                if let Some(word) = col_words.get_mut(slot / 64) {
                    *word |= 1_u64 << (slot & 63);
                }
                continue;
            }
            // Excluded odd integer column (`dist <= 1e-6` or `odd_deg < 2`): fold into RHS parity & slack.
            let Some(&(shift, dist)) = shifts.get(&col) else {
                valid = false;
                break;
            };
            let Some((_, constant)) = shift.apply(coeff) else {
                valid = false;
                break;
            };
            let Some(next_rhs) = rhs.checked_sub(constant) else {
                valid = false;
                break;
            };
            rhs = next_rhs;
            excluded_dist += dist;
        }
        let total_slack = sb.slack + excluded_dist;
        if !valid || !total_slack.is_finite() || total_slack >= SLACK_PRUNE_TOL {
            continue;
        }
        let rhs_odd = rhs.rem_euclid(2) != 0;
        if col_words.iter().all(|&w| w == 0) && !rhs_odd {
            continue;
        }
        let base_idx = bases.len();
        bases.push(sb.base);
        init_slacks.push(total_slack);
        let mut base_words = vec![0_u64; base_words_len];
        if let Some(word) = base_words.get_mut(base_idx / 64) {
            *word |= 1_u64 << (base_idx & 63);
        }
        rows.push(ParityRow {
            col_words,
            base_words,
            base_count: 1,
            rhs_odd,
            slack: total_slack,
        });
    }

    Some(ParitySystem {
        rows,
        bases,
        init_slacks,
        base_words_len,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::structure;
    use milp_model::kernel::{cut, cut_proof};
    use milp_model::policy;

    use crate::env as separate;
    use crate::exact;
    use crate::families::zerohalf;
    use crate::settings;

    fn run_zerohalf(mut pb: builder::Builder, point: &[f64]) -> Vec<cut::Cut> {
        let first_col = pb.add_binary().expect("dummy obj col");
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col, 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("lvl");
        let prob = pb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let scope = separate::SeparationScope::root(prob.validity(), lvl);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            scope,
        );

        zerohalf::separate(&env, separate::BaseSlices::new(&bases)).cuts
    }

    #[test]
    fn bounded_general_int_midpoint_complements_into_cut() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 4).unwrap();
        let x1 = pb.add_integer(0, 4).unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[3.5, 0.75, 0.0]);
        let c = cuts.first().expect("expected general-integer midpoint cut");
        assert!(c.efficacy(&[3.5, 0.75, 0.0]) > 0.1);
        for v0 in 0..=4 {
            for v1 in 0..=4 {
                if v0 + 2 * v1 <= 5 {
                    let act: i64 = c
                        .terms()
                        .iter()
                        .map(|&(id, val)| val * if id == x0 { v0 } else { v1 })
                        .sum();
                    assert!(act <= c.upper());
                }
            }
        }
        assert_eq!(
            c.proof().as_combined().expect("combined").round,
            cut_proof::RoundMode::IntegerRounded
        );
    }

    #[test]
    fn multi_row_gf2_lu_cancels_odd_variable() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 4).unwrap();
        let x1 = pb.add_integer(0, 4).unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[1.5, 1.5, 0.0]);
        assert!(
            cuts.iter().any(|c| c.efficacy(&[1.5, 1.5, 0.0]) > 0.1),
            "expected multi-row GF(2) elimination cut (x0 <= 1), got: {cuts:?}"
        );
        for v0 in 0..=4 {
            for v1 in 0..=4 {
                if v0 + v1 <= 3 && v0 - v1 <= 0 {
                    for c in &cuts {
                        let act: i64 = c
                            .terms()
                            .iter()
                            .map(|&(id, val)| val * if id == x0 { v0 } else { v1 })
                            .sum();
                        assert!(act <= c.upper());
                    }
                }
            }
        }
    }

    #[test]
    fn zerohalf_handles_high_slack_row_above_045_and_bound_pinned_odd_columns() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().unwrap();
        let x1 = pb.add_binary().unwrap();
        let x2 = pb.add_binary().unwrap();
        // x0 + x1 + x2 <= 1? No: x0 + x1 + x2 <= 2 with x0=0.6, x1=0.6, x2=0.0 (slack = 0.8 < 1.0 - 1e-6,
        // x2 pinned at 0, odd_deg(x0)=1, odd_deg(x1)=1 -> wait, x0+x1 <= 1 has slack 0; test two rows):
        // Row 0: x0 + x1 + x2 <= 1 at [0.25, 0.25, 0.0] (slack = 0.5 > 0.45, x2 pinned at 0).
        // Row 1: x0 - x1 <= 0 at [0.25, 0.25, 0.0] (slack = 0.0).
        // Combined: 2*x0 + x2 <= 1 -> x0 <= 0? Wait: if x2=0, (1,1,0) violates row 0; (0,0,0) ok; (0,1,0) ok.
        // Better: Row 0: x0 + x1 + x2 <= 1 at [0.2, 0.2, 0.0] (slack = 0.6 > 0.45)
        // Row 1: x0 + x1 - x2 <= 1? No, Row 1: x0 - x1 <= 0 -> 2*x0 + x2 <= 1, x2 >= 0 -> 2*x0 <= 1 -> x0 <= 0!
        // Check feasible points: x0=1 requires x1>=1 (from row 1), so x0+x1+x2 >= 2 > 1! So x0 <= 0 is VALID!
        // And at x0 = 0.2, x0 <= 0 is violated with slack 0.6 > 0.45!
        pb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        pb.add_linear_domain(
            vec![(x0, 1), (x1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();

        let cuts = run_zerohalf(pb, &[0.2, 0.2, 0.0, 0.0]);
        assert!(
            cuts.iter().any(|c| c.efficacy(&[0.2, 0.2, 0.0, 0.0]) > 0.1),
            "expected cut with slack 0.6 > 0.45 and pinned x2, got: {cuts:?}"
        );
    }

    #[test]
    fn zerohalf_separates_beyond_256_rows_and_64_sets_when_budget_allows() {
        // Build 140 disjoint violated 2-row pairs (280 rows > 256) yielding 140 cuts (> 64).
        let mut pb = builder::Builder::new();
        let mut point = Vec::new();
        let mut first_col = None;
        for i in 0..140_u32 {
            let a = pb.add_integer(0, 4).unwrap();
            let b = pb.add_integer(0, 4).unwrap();
            if first_col.is_none() {
                first_col = Some(a);
            }
            pb.add_linear_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(i * 2)),
            )
            .unwrap();
            pb.add_linear_domain(
                vec![(a, 1), (b, -1)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(i * 2 + 1)),
            )
            .unwrap();
            point.push(1.5);
            point.push(1.5);
        }
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(first_col.expect("col"), 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = pb.build().unwrap();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let mut cfg = settings::CutSettings::default();
        cfg.structural.zerohalf_max_rows = milp_model::policy::PositiveCount::const_new(512);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_control(separate::PassControl::new(cfg, 1_000_000, None));

        let res = zerohalf::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            res.cuts.len() > 64,
            "expected > 64 cuts across 280 rows when zerohalf_max_rows = 512, got {}",
            res.cuts.len()
        );
    }

    #[test]
    fn zerohalf_preserves_pre_gcd_scale_divisor_four_on_4x0_4x1_le_5() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_integer(0, 5).expect("x0");
        let x1 = pb.add_integer(0, 5).expect("x1");
        pb.add_linear_domain(
            vec![(x0, 4), (x1, 4)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        let lvl = pb
            .add_level(
                objective::Sense::Maximize,
                [(x0, 1), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
        let prob = pb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let stores = structure::Structure::new();
        let point = [1.25_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        )
        .with_certified(milp_model::policy::CertifiedMode::Vipr);

        let res = zerohalf::separate(&env, separate::BaseSlices::new(&bases));
        let cut_obj = res.cuts.first().expect("expected zerohalf cut");
        assert_eq!(cut_obj.terms(), &[(x0, 1), (x1, 1)]);
        assert_eq!(cut_obj.upper(), 1);
        match &cut_obj.proof().evidence {
            cut_proof::ProofEvidence::Combined(comb) => {
                assert_eq!(
                    comb.divisor, 4,
                    "pre-GCD scale 2 times GCD factor 2 must produce divisor 4, got {}",
                    comb.divisor
                );
                assert_eq!(comb.round, cut_proof::RoundMode::IntegerRounded);
            }
            other => panic!("expected CombinedProof, got {other:?}"),
        }
    }

    #[test]
    fn pivot_search_scan_is_charged_even_without_pivots() {
        let mut pb = builder::Builder::new();
        let x0 = pb.add_binary().expect("x0");
        let lvl = pb
            .add_level(
                objective::Sense::Minimize,
                [(x0, 0)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
        let prob = pb.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let stores = structure::Structure::new();
        let point = [0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &stores),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), lvl),
        );

        let num_rows = 64_usize;
        let num_cols = 4_usize;
        let rows: Vec<zerohalf::ParityRow> = (0..num_rows)
            .map(|r| zerohalf::ParityRow {
                col_words: vec![0_u64],
                base_words: vec![1_u64 << (r & 63)],
                base_count: 1,
                rhs_odd: false,
                slack: 0.0,
            })
            .collect();
        let init_slacks = vec![0.0_f64; num_rows];
        let mut work = 0_u64;
        let _ = zerohalf::elim::eliminate_mod2(&env, rows, &init_slacks, num_cols, 1, &mut work);
        // 64 rows / 8 = 8 ops per column scanned, even when every column has zero hits.
        let min_scan_work = u64::try_from(num_cols * (num_rows / 8)).expect("work");
        assert!(
            work >= min_scan_work,
            "expected pivot search scan to charge >= {min_scan_work} ops, got {work}"
        );
    }

    /// Problem data for driving the separator stages under an explicit budget and cancel token.
    struct Fixture {
        problem: problem::Problem,
        level: objective::LevelId,
        col_sides: Vec<exact::BoundSides>,
        row_sides: Vec<exact::BoundSides>,
        bases: Vec<separate::BaseInequality>,
        stores: structure::Structure,
        point: Vec<f64>,
    }

    impl Fixture {
        /// `rows` over integer columns in `[0, 4]`, each `terms <= rhs`.
        fn new(point: &[f64], rows: &[(&[(u32, i64)], i64)]) -> Self {
            let mut b = builder::Builder::new();
            for _ in point {
                b.add_integer(0, 4).expect("column");
            }
            for (tag, (terms, rhs)) in (0_u32..).zip(rows) {
                b.add_linear_domain(
                    terms
                        .iter()
                        .map(|&(c, a)| (column::Id::new(c), a))
                        .collect(),
                    domain::Range::AtMost(*rhs),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .expect("row");
            }
            let level = b
                .add_level(
                    objective::Sense::Minimize,
                    [(column::Id::new(0), 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("level");
            let problem = b.build().expect("problem");
            let row_sides = exact::read_row_bound_sides(&problem);

            Self {
                level,
                col_sides: exact::read_col_bound_sides(&problem),
                bases: separate::collect_base_inequalities(
                    &problem,
                    &row_sides,
                    problem.validity(),
                ),
                row_sides,
                stores: structure::Structure::new(),
                point: point.to_vec(),
                problem,
            }
        }

        fn env<'a>(
            &'a self,
            cfg: settings::CutSettings,
            budget: u64,
            cancel: Option<&'a clock::CancelToken>,
        ) -> separate::SeparationEnv<'a> {
            separate::SeparationEnv::new(
                separate::ModelContext::new(&self.problem, &self.stores),
                separate::RelaxationState::new(&self.col_sides, &self.row_sides, &self.point),
                separate::SeparationScope::root(self.problem.validity(), self.level),
            )
            .with_control(separate::PassControl::new(cfg, budget, cancel))
        }
    }

    /// Forty copies of `x0 + x1 + x2 <= 1` with slack `0.1`.
    fn forty_odd_rows() -> Fixture {
        let row: (&[(u32, i64)], i64) = (&[(0, 1), (1, 1), (2, 1)], 1);
        Fixture::new(&[0.3, 0.3, 0.3], &[row; 40])
    }

    #[test]
    fn skipped_bases_charge_one_op_per_eight_and_stop_at_the_budget() {
        let fx = forty_odd_rows();
        assert_eq!(fx.bases.len(), 40);
        let mut cfg = settings::CutSettings::default();
        cfg.structural.max_base_len = policy::PositiveCount::const_new(2);
        for (budget, want) in [(1_000, 5), (5, 5), (2, 2), (1, 1)] {
            let res = zerohalf::separate(
                &fx.env(cfg, budget, None),
                separate::BaseSlices::new(&fx.bases),
            );
            assert_eq!(res.work, want, "budget {budget}");
            assert_eq!(res.status, separate::SeparationStatus::Completed);
            assert!(res.cuts.is_empty());
        }
    }

    #[test]
    fn budget_spent_on_screening_charges_nothing_further() {
        let fx = forty_odd_rows();
        // Three terms per base: the tenth base spends the budget, and later stages add nothing.
        let res = zerohalf::separate(
            &fx.env(Default::default(), 30, None),
            separate::BaseSlices::new(&fx.bases),
        );
        assert_eq!(res.work, 30);
        assert_eq!(res.status, separate::SeparationStatus::Completed);
        assert!(res.cuts.is_empty());
    }

    #[test]
    fn degree_count_and_parity_packing_stop_at_the_budget_and_on_cancel() {
        let fx = forty_odd_rows();
        let ample = fx.env(Default::default(), 1_000, None);
        let mut shifts = std::collections::BTreeMap::new();
        let screened: Vec<_> = fx
            .bases
            .iter()
            .filter_map(|base| zerohalf::emit::screen_base_for_mod2(&ample, base, &mut shifts))
            .collect();
        assert_eq!(screened.len(), 40);
        let cols: Vec<_> = (0..3).map(column::Id::new).collect();

        // Each base charges one operation; a stage that starts at the budget does nothing.
        for (budget, start, bases) in [(1_000, 0, 40), (7, 0, 7), (7, 4, 3), (7, 7, 0), (7, 9, 0)] {
            let env = fx.env(Default::default(), budget, None);
            let mut work = start;
            let deg = zerohalf::count_odd_degrees(&env, &screened, &mut work).expect("live");
            assert_eq!(work, start + bases, "degrees at {start}/{budget}");
            let want = usize::try_from(bases).expect("count");
            assert!(
                cols.iter()
                    .all(|c| deg.get(c).copied().unwrap_or(0) == want)
            );

            let mut work = start;
            let system = zerohalf::build_parity_system(&env, &screened, &shifts, &cols, &mut work)
                .expect("live");
            assert_eq!(work, start + bases, "parity rows at {start}/{budget}");
            assert_eq!(system.rows.len(), want);
            assert_eq!(system.bases.len(), want);
            assert_eq!(system.init_slacks.len(), want);
        }

        let token = clock::CancelToken::new();
        token.cancel();
        let env = fx.env(Default::default(), 1_000, Some(&token));
        let mut work = 3;
        assert!(zerohalf::count_odd_degrees(&env, &screened, &mut work).is_none());
        assert!(
            zerohalf::build_parity_system(&env, &screened, &shifts, &cols, &mut work).is_none()
        );
        assert_eq!(work, 3, "a cancelled stage charges nothing");
    }
}
