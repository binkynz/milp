//! Exact `i128` LP-free trivial component solver (unconstrained variables & bounded tiny integer blocks).
//!
//! Solves disconnected zero-constraint variables to exact lexicographic optimality
//! and resolves tiny finite-domain pure-integer blocks (`linear + indicator + cardinality`)
//! cleanly when objective levels use exact holds and domains contain `<= 256` combinations.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, problem, space};

use super::{component, record, working};

pub(super) const TINY_BLOCK_MAX_COLS: usize = 4;
const TINY_BLOCK_MAX_ENUM_POINTS: usize = 256;

/// Attempts to solve all eligible trivial disconnected components in `ws` directly
/// without calling any simplex LP solver.
pub(super) fn solve_trivial_components(
    ws: &mut working::Working,
    problem: &problem::Problem,
    decomp: &component::Decomposition,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<record::ComponentReport, record::Contradiction> {
    let mut solved_trivial = 0_usize;
    let levels: Vec<_> = problem.objectives().levels().map(|(_, lvl)| lvl).collect();
    let (active_objs, can_solve_lex) = if levels.is_empty() {
        let mut fallback = Vec::with_capacity(ws.form.objectives.len());
        for i in 0..ws.form.objectives.len() {
            if let Ok(slot) = u32::try_from(i) {
                fallback.push(problem::objective::ObjectiveId::new(slot));
            }
        }
        (fallback, true)
    } else {
        let exact_holds = levels
            .iter()
            .all(|lvl| lvl.rule() == problem::objective::HoldRule::exact());
        let unit_grid = levels.iter().all(|lvl| lvl.grid().is_none_or(|g| g <= 1));
        let single_level = levels.len() <= 1;
        let mut active = Vec::with_capacity(levels.len());
        for lvl in &levels {
            if lvl.objective().slot() >= ws.form.objectives.len() {
                return Ok(record::ComponentReport {
                    total_components: decomp.components.len(),
                    solved_trivial: 0,
                });
            }
            active.push(lvl.objective());
        }
        (active, (exact_holds || single_level) && unit_grid)
    };

    if matches!(acceptance, space::Acceptance::Refusing) || !can_solve_lex {
        return Ok(record::ComponentReport {
            total_components: decomp.components.len(),
            solved_trivial: 0,
        });
    }

    for comp in &decomp.components {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if !component_eligible(ws, comp) {
            continue;
        }

        if comp.rows.is_empty() && comp.indicators.is_empty() && comp.cardinalities.is_empty() {
            if solve_zero_constraint_component(ws, comp, &active_objs, clock)? {
                solved_trivial = solved_trivial.saturating_add(1);
                ws.log.counts.trivial_blocks_solved =
                    ws.log.counts.trivial_blocks_solved.saturating_add(1);
            }
            continue;
        }

        if comp.cols.len() <= TINY_BLOCK_MAX_COLS
            && solve_tiny_integer_component(ws, comp, &active_objs, clock)?
        {
            solved_trivial = solved_trivial.saturating_add(1);
            ws.log.counts.trivial_blocks_solved =
                ws.log.counts.trivial_blocks_solved.saturating_add(1);
        }
    }

    Ok(record::ComponentReport {
        total_components: decomp.components.len(),
        solved_trivial,
    })
}

fn component_eligible(ws: &working::Working, comp: &component::Component) -> bool {
    if comp.cols.is_empty() {
        return false;
    }
    for &slot in &comp.cols {
        let idx = slot as usize;
        if ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
        {
            return false;
        }
    }
    for &r_idx in &comp.rows {
        if ws
            .form
            .rows
            .get(r_idx)
            .is_some_and(|r| r.guard == working::Guard::Protected)
        {
            return false;
        }
    }
    for &i_idx in &comp.indicators {
        if ws
            .form
            .indicators
            .get(i_idx)
            .is_some_and(|ind| ind.guard == working::Guard::Protected)
        {
            return false;
        }
    }
    for &k_idx in &comp.cardinalities {
        if ws
            .form
            .cardinalities
            .get(k_idx)
            .is_some_and(|c| c.guard == working::Guard::Protected)
        {
            return false;
        }
    }

    true
}

fn solve_zero_constraint_component(
    ws: &mut working::Working,
    comp: &component::Component,
    active_objs: &[problem::objective::ObjectiveId],
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    for &slot in &comp.cols {
        let idx = slot as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        clock.record(clock::CounterFamily::Scan, 1);

        // Lexicographic sign of column across active levels in priority order:
        // first non-zero coefficient fixes direction.
        let mut first_sign: i128 = 0;
        for &obj_id in active_objs {
            if let Some(obj) = ws.form.objectives.get(obj_id.slot()) {
                let c = obj.terms.get(&slot).copied().unwrap_or(0);
                if c != 0 {
                    first_sign = c;
                    break;
                }
            }
        }

        let target = if first_sign > 0 {
            if o.lower_open {
                continue; // Unbounded ray candidate: keep column so downstream solver proves unbounded!
            }
            b.lower()
        } else if first_sign < 0 {
            if o.upper_open {
                continue;
            }
            b.upper()
        } else if !o.lower_open && !o.upper_open {
            if b.lower() <= 0 && 0 <= b.upper() {
                0
            } else {
                b.lower()
            }
        } else if !o.lower_open {
            b.lower()
        } else if !o.upper_open {
            b.upper()
        } else {
            0
        };

        match ws.fix_column(slot, target, record::Fixing::TrivialBlock, None) {
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(slot),
                        row: None,
                    },
                ));
            }
            working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
        }
        if let Some(elim) = ws.cols.eliminated.get_mut(idx)
            && !*elim
        {
            *elim = true;
            ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
        }
    }

    Ok(comp.cols.iter().all(|&s| ws.fixed_value(s).is_some()))
}

fn solve_tiny_integer_component(
    ws: &mut working::Working,
    comp: &component::Component,
    active_objs: &[problem::objective::ObjectiveId],
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut domain_sizes = 1_usize;
    let mut ranges = Vec::with_capacity(comp.cols.len());
    for &slot in &comp.cols {
        let idx = slot as usize;
        let (Some(&b), Some(&o), Some(&kind)) = (
            ws.cols.boxes.get(idx),
            ws.cols.opens.get(idx),
            ws.cols.kinds.get(idx),
        ) else {
            return Ok(false);
        };
        if !matches!(kind, problem::column::Integrality::Integer) || !o.both_bounded() {
            return Ok(false);
        }
        let span = i128::from(b.upper())
            .saturating_sub(i128::from(b.lower()))
            .saturating_add(1);
        let Ok(span_usize) = usize::try_from(span) else {
            return Ok(false);
        };
        domain_sizes = domain_sizes.saturating_mul(span_usize);
        if domain_sizes > TINY_BLOCK_MAX_ENUM_POINTS {
            return Ok(false);
        }
        ranges.push((slot, b.lower(), b.upper()));
    }

    clock.record(
        clock::CounterFamily::Polish,
        u64::try_from(domain_sizes).unwrap_or(u64::MAX),
    );

    let mut current = vec![0_i64; ranges.len()];
    let mut best_rank: Option<Vec<i128>> = None;
    let mut best_point: Option<Vec<i64>> = None;

    if enum_block_dfs(
        ws,
        comp,
        active_objs,
        &ranges,
        0,
        &mut current,
        &mut best_rank,
        &mut best_point,
    )
    .is_err()
    {
        return Ok(false);
    }

    let Some(opt_point) = best_point else {
        let witness = comp
            .rows
            .iter()
            .find_map(|&r| {
                ws.form
                    .rows
                    .get(r)
                    .and_then(|rw| rw.orig_id)
                    .map(record::RowRef::Original)
            })
            .or_else(|| {
                comp.indicators
                    .first()
                    .and_then(|&i| ws.form.indicators.get(i).and_then(|ind| ind.orig_id))
                    .map(record::RowRef::Original)
            })
            .or_else(|| {
                comp.cardinalities
                    .first()
                    .and_then(|&k| ws.form.cardinalities.get(k).and_then(|c| c.orig_id))
                    .map(record::RowRef::Original)
            })
            .or_else(|| comp.rows.first().and_then(|&r| ws.row_ref(r)))
            .unwrap_or(record::RowRef::Synthetic(u32::MAX));
        let c = record::Contradiction::Row {
            row: witness,
            least: 0,
            most: 0,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    };

    for (pos, &(slot, _, _)) in ranges.iter().enumerate() {
        let val = opt_point.get(pos).copied().unwrap_or(0);
        match ws.fix_column(slot, val, record::Fixing::TrivialBlock, None) {
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(slot),
                        row: None,
                    },
                ));
            }
            working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => {}
        }
        if let Some(elim) = ws.cols.eliminated.get_mut(slot as usize)
            && !*elim
        {
            *elim = true;
            ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
        }
    }

    for &r_idx in &comp.rows {
        if ws.retire_row(r_idx) {
            ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
        }
    }
    for &i_idx in &comp.indicators {
        if ws.retire_indicator(i_idx) {
            ws.log.counts.special.indicators_reduced =
                ws.log.counts.special.indicators_reduced.saturating_add(1);
        }
    }
    for &k_idx in &comp.cardinalities {
        if ws.retire_cardinality(k_idx) {
            ws.log.counts.special.cardinalities_reduced = ws
                .log
                .counts
                .special
                .cardinalities_reduced
                .saturating_add(1);
        }
    }

    Ok(true)
}

#[derive(Clone, Copy, Debug)]
struct ExactOverflow;

#[expect(clippy::too_many_arguments, reason = "recursive block DFS state")]
fn enum_block_dfs(
    ws: &working::Working,
    comp: &component::Component,
    active_objs: &[problem::objective::ObjectiveId],
    ranges: &[(u32, i64, i64)],
    depth: usize,
    current: &mut [i64],
    best_rank: &mut Option<Vec<i128>>,
    best_point: &mut Option<Vec<i64>>,
) -> Result<(), ExactOverflow> {
    if depth == ranges.len() {
        if !block_point_feasible(ws, comp, ranges, current)? {
            return Ok(());
        }
        let rank = eval_lex_rank(ws, active_objs, ranges, current)?;
        if best_rank.as_ref().is_none_or(|b| &rank < b) {
            *best_rank = Some(rank);
            *best_point = Some(current.to_vec());
        }
        return Ok(());
    }
    let Some(&(_, lo, hi)) = ranges.get(depth) else {
        return Ok(());
    };
    for v in lo..=hi {
        if let Some(slot) = current.get_mut(depth) {
            *slot = v;
        }
        enum_block_dfs(
            ws,
            comp,
            active_objs,
            ranges,
            depth.saturating_add(1),
            current,
            best_rank,
            best_point,
        )?;
    }

    Ok(())
}

fn block_point_feasible(
    ws: &working::Working,
    comp: &component::Component,
    ranges: &[(u32, i64, i64)],
    vals: &[i64],
) -> Result<bool, ExactOverflow> {
    let val_of = |slot: u32| -> i64 {
        if let Ok(pos) = ranges.binary_search_by_key(&slot, |&(s, _, _)| s) {
            vals.get(pos).copied().unwrap_or(0)
        } else {
            ws.fixed_value(slot).unwrap_or(0)
        }
    };

    for &r_idx in &comp.rows {
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        let act = row
            .terms
            .iter()
            .try_fold(0_i128, |acc, &(s, a)| {
                let prod = i128::from(a).checked_mul(i128::from(val_of(s)))?;
                acc.checked_add(prod)
            })
            .ok_or(ExactOverflow)?;
        if row.lower.is_some_and(|lo| act < lo) || row.upper.is_some_and(|hi| act > hi) {
            return Ok(false);
        }
    }

    for &i_idx in &comp.indicators {
        let Some(ind) = ws.form.indicators.get(i_idx) else {
            continue;
        };
        if !ind.live {
            continue;
        }
        let lit_active = ind.active_on.matches_i64(val_of(ind.literal));
        let act = ind
            .terms
            .iter()
            .try_fold(0_i128, |acc, &(s, a)| {
                let prod = i128::from(a).checked_mul(i128::from(val_of(s)))?;
                acc.checked_add(prod)
            })
            .ok_or(ExactOverflow)?;
        let payload_sat =
            ind.lower.is_none_or(|lo| act >= lo) && ind.upper.is_none_or(|hi| act <= hi);
        if ind.mode.includes_if() && lit_active && !payload_sat {
            return Ok(false);
        }
        if ind.mode.includes_only_if() && payload_sat && !lit_active {
            return Ok(false);
        }
    }

    for &k_idx in &comp.cardinalities {
        let Some(card) = ws.form.cardinalities.get(k_idx) else {
            continue;
        };
        if !card.live {
            continue;
        }
        let mut sum = 0_u32;
        for &s in &card.columns {
            if val_of(s) != 0 {
                sum = sum.saturating_add(1);
            }
        }
        let ok = match card.sense {
            problem::constraint::CardinalitySense::AtMost => sum <= card.rhs,
            problem::constraint::CardinalitySense::AtLeast => sum >= card.rhs,
            problem::constraint::CardinalitySense::Equal => sum == card.rhs,
        };
        if !ok {
            return Ok(false);
        }
    }

    Ok(true)
}

fn eval_lex_rank(
    ws: &working::Working,
    active_objs: &[problem::objective::ObjectiveId],
    ranges: &[(u32, i64, i64)],
    vals: &[i64],
) -> Result<Vec<i128>, ExactOverflow> {
    active_objs
        .iter()
        .map(|obj_id| {
            let obj = ws.form.objectives.get(obj_id.slot()).ok_or(ExactOverflow)?;
            ranges
                .iter()
                .enumerate()
                .try_fold(0_i128, |acc, (i, &(slot, _, _))| {
                    let c = obj.terms.get(&slot).copied().unwrap_or(0);
                    let v = i128::from(vals.get(i).copied().unwrap_or(0));
                    let prod = c.checked_mul(v)?;
                    acc.checked_add(prod)
                })
                .ok_or(ExactOverflow)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};

    use crate::{component, trivial, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn tiny_integer_component_activity_overflow_falls_back_safely() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(1, 2).expect("x0");
        let x1 = b.add_integer(1, 2).expect("x1");
        let mut fixed_cols = Vec::with_capacity(2_050);
        for _ in 0..2_050_usize {
            fixed_cols.push(
                b.add_integer(domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                    .expect("fixed"),
            );
        }
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(3), tag)
            .expect("row");
        b.objective(vec![(x0, 1), (x1, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Induce exact `i128` activity overflow via un-folded fixed terms within valid `Bounds::LIMIT`.
        let mut overflow_terms = Vec::with_capacity(2_052);
        overflow_terms.push((0_u32, 1_i64));
        overflow_terms.push((1_u32, 1_i64));
        for i in 0..fixed_cols.len() {
            if let Ok(slot) = u32::try_from(i.saturating_add(2)) {
                overflow_terms.push((slot, i64::MAX));
            }
        }
        if let Some(row) = ws.form.rows.get_mut(0) {
            row.terms = overflow_terms;
        }
        let decomp = component::decompose(&ws, &mut clk);
        let report = trivial::solve_trivial_components(
            &mut ws,
            &prob,
            &decomp,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("i128 overflow must fall back with Ok(false), not false infeasibility");
        assert_eq!(report.solved_trivial, 0);
        assert!(ws.fixed_value(0).is_none());
    }

    #[test]
    fn tiny_integer_component_objective_overflow_falls_back_safely() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(1, 2).expect("x0");
        let x1 = b.add_integer(1, 2).expect("x1");
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(3), tag)
            .expect("row");
        b.objective(vec![(x0, -1), (x1, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Set objective coeff so `(x0=2, x1=1)` overflows `i128` while `(x0=1, x1=2)` does not;
        // fallback must refuse to fix the suboptimal point.
        if let Some(obj) = ws.form.objectives.get_mut(0) {
            obj.terms.insert(0, -(i128::MAX / 2) - 10);
            obj.terms.insert(1, 1);
        }
        let decomp = component::decompose(&ws, &mut clk);
        let report = trivial::solve_trivial_components(
            &mut ws,
            &prob,
            &decomp,
            space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("objective overflow must fall back safely");
        assert_eq!(report.solved_trivial, 0);
        assert!(ws.fixed_value(0).is_none());
        assert!(ws.fixed_value(1).is_none());
    }

    #[test]
    fn trivial_solver_respects_level_priority_unreferenced_objectives_and_grid() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(1));

        // 1. Reversed priority order on zero-constraint component: obj0 = x, obj1 = -x,
        //    levels = [obj1 (Exact), obj0 (Exact)] => true optimum is x = 1.
        let mut b1 = problem::builder::Builder::new();
        let x1 = b1.add_binary().expect("x1");
        let o1_0 = b1.objective(vec![(x1, 1)]).expect("o1_0");
        let o1_1 = b1.objective(vec![(x1, -1)]).expect("o1_1");
        b1.level(problem::objective::Level::new(
            o1_1,
            0,
            None,
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Earlier,
        ))
        .expect("lvl0");
        b1.level(problem::objective::Level::new(
            o1_0,
            0,
            None,
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Last,
        ))
        .expect("lvl1");
        let prob1 = b1.build().expect("prob1");
        let mut clk1 = test_clock();
        let mut ws1 = working::Working::from_problem(&prob1, None, &mut clk1).expect("ws1");
        let decomp1 = component::decompose(&ws1, &mut clk1);
        let rep1 = trivial::solve_trivial_components(
            &mut ws1,
            &prob1,
            &decomp1,
            space::Acceptance::Every,
            None,
            &mut clk1,
        )
        .expect("ok");
        assert_eq!(rep1.solved_trivial, 1);
        assert_eq!(ws1.fixed_value(0), Some(1));

        // 2. Reversed priority order + unreferenced objective on tiny integer block.
        let mut b2 = problem::builder::Builder::new();
        let x2 = b2.add_binary().expect("x2");
        let y2 = b2.add_binary().expect("y2");
        b2.add_linear_domain(vec![(x2, 1), (y2, 1)], domain::Range::AtMost(1), tag)
            .expect("r2");
        let _unref = b2.objective(vec![(x2, 100)]).expect("unref");
        let o2_1 = b2.objective(vec![(x2, -1)]).expect("o2_1");
        let o2_2 = b2.objective(vec![(y2, -1)]).expect("o2_2");
        b2.level(problem::objective::Level::new(
            o2_1,
            0,
            None,
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Earlier,
        ))
        .expect("lvl2_0");
        b2.level(problem::objective::Level::new(
            o2_2,
            0,
            None,
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Last,
        ))
        .expect("lvl2_1");
        let prob2 = b2.build().expect("prob2");
        let mut clk2 = test_clock();
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        let decomp2 = component::decompose(&ws2, &mut clk2);
        let rep2 = trivial::solve_trivial_components(
            &mut ws2,
            &prob2,
            &decomp2,
            space::Acceptance::Every,
            None,
            &mut clk2,
        )
        .expect("ok");
        assert_eq!(rep2.solved_trivial, 1);
        assert_eq!(ws2.fixed_value(0), Some(1));
        assert_eq!(ws2.fixed_value(1), Some(0));

        // 3. Earlier level with grid > 1 must decline solving.
        let mut b3 = problem::builder::Builder::new();
        let x3 = b3.add_binary().expect("x3");
        let o3_0 = b3.objective(vec![(x3, 1)]).expect("o3_0");
        let o3_1 = b3.objective(vec![(x3, -1)]).expect("o3_1");
        b3.level(problem::objective::Level::new(
            o3_0,
            0,
            Some(2),
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Earlier,
        ))
        .expect("lvl3_0");
        b3.level(problem::objective::Level::new(
            o3_1,
            0,
            None,
            problem::objective::HoldRule::exact(),
            None,
            problem::objective::Position::Last,
        ))
        .expect("lvl3_1");
        let prob3 = b3.build().expect("prob3");
        let mut clk3 = test_clock();
        let mut ws3 = working::Working::from_problem(&prob3, None, &mut clk3).expect("ws3");
        let decomp3 = component::decompose(&ws3, &mut clk3);
        let rep3 = trivial::solve_trivial_components(
            &mut ws3,
            &prob3,
            &decomp3,
            space::Acceptance::Every,
            None,
            &mut clk3,
        )
        .expect("ok");
        assert_eq!(rep3.solved_trivial, 0);
        assert!(ws3.fixed_value(0).is_none());
    }
}
