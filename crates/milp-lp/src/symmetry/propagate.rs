//! Root and search-node symmetry-breaking propagators: block `S_k` orbitopal fixing, general
//! `Omega`-lex propagation, and dynamic orbital fixing on `tie-fixing` components.
//!
//! # References
//!
//! - Volker Kaibel, Matthias Peinhardt, Marc E. Pfetsch (2011). Orbitopal fixing. Discrete
//!   Optimization 8(4):595-610.
//! - Jasper van Doornmalen, Christopher Hojny (2025). A unified framework for symmetry handling.
//!   Mathematical Programming Computation 17:1-58.
//! - François Margot (2002). Pruning by isomorphism in branch-and-cut. Mathematical
//!   Programming 94(1):71-90.
//! - James Ostrowski, Jeff Linderoth, Fabrizio Rossi, Stefano Smriglio (2011). Orbital branching.
//!   Mathematical Programming 126(1):147-178.

use milp_core::domain;
use milp_core::model::column;

use crate::symmetry::{factors, graph};

/// Reason classification for a bound narrowing emitted by symmetry propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropagateReason {
    /// Static canonical lexicographic or orbitopal symmetry-breaking order deduction.
    Order,
    /// Dynamic orbital symmetry deduction conditioned on the active branching stabilizer.
    Symmetry,
}

/// One exact integer bound tightening derived by [`propagate_symmetry`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tightening {
    /// Target column narrowed.
    pub column: column::Id,
    /// Bound side narrowed (`Lower` or `Upper`).
    pub side: domain::Side,
    /// Tightened integer endpoint.
    pub value: i64,
    /// Justification kind (`Order` vs `Symmetry`).
    pub reason: PropagateReason,
}

/// Outcome returned by [`propagate_symmetry`] at a root or tree node.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymmetryOutcome {
    /// No symmetry component narrowed any column bound.
    Unchanged,
    /// One or more column bounds narrowed cleanly.
    Narrowed(Vec<Tightening>),
    /// Active tree node (`depth >= 1`) proved symmetry-dominated / infeasible under canonical rules.
    Pruned,
}

/// Inputs passed to [`propagate_symmetry`] describing the current node's bounds and history.
#[non_exhaustive]
pub struct PropagationContext<'a> {
    /// Node decision depth (`0` at root; propagation is tighten-only at depth `0`).
    pub depth: u32,
    /// Branching bound deltas applied along the root-to-node path in decision order.
    pub branch_deltas: &'a [(column::Id, domain::Side, i64)],
    /// Active global fixings valid at the current lexicographic level.
    pub global_fixings: &'a [(column::Id, domain::Side, i64)],
    /// Columns tightened on this node by non-branch, non-symmetry reductions (e.g., reduced costs,
    /// conflict clauses, or strong probes) whose values may break component symmetry dynamically.
    pub extra_stabilized_cols: &'a [column::Id],
}

impl<'a> PropagationContext<'a> {
    /// Builds a [`PropagationContext`] for node symmetry propagation.
    #[must_use]
    pub const fn new(
        depth: u32,
        branch_deltas: &'a [(column::Id, domain::Side, i64)],
        global_fixings: &'a [(column::Id, domain::Side, i64)],
        extra_stabilized_cols: &'a [column::Id],
    ) -> Self {
        Self {
            depth,
            branch_deltas,
            global_fixings,
            extra_stabilized_cols,
        }
    }
}

/// Applies symmetry propagation across all components of `model`, returning narrowings or `Pruned`.
///
/// Updates `work_bounds` in place for all valid tightenings emitted in [`SymmetryOutcome::Narrowed`].
#[must_use]
pub fn propagate_symmetry(
    model: &factors::SymmetryModel,
    work_bounds: &mut [domain::Bounds],
    ctx: &PropagationContext<'_>,
) -> SymmetryOutcome {
    if model.is_empty() {
        return SymmetryOutcome::Unchanged;
    }

    let mut emitted: Vec<Tightening> = Vec::new();
    for comp in model.components() {
        if let factors::ComponentMethod::Orbital { generators } = &comp.method {
            if ctx.depth == 0 {
                continue;
            }
            if propagate_orbital(
                comp,
                generators,
                work_bounds,
                ctx.branch_deltas,
                ctx.global_fixings,
                ctx.extra_stabilized_cols,
                &mut emitted,
            ) {
                return SymmetryOutcome::Pruned;
            }
            continue;
        }

        // Static `Orbitopal` and `Lex` are disabled on a component if post-detection global
        // fixings asymmetrically broke that component's root verification box symmetry.
        if has_asymmetric_global_fixing(comp, ctx.global_fixings) {
            continue;
        }

        let conflict = match &comp.method {
            factors::ComponentMethod::Orbitopal(spec) => {
                propagate_orbitopal(spec, ctx.depth, work_bounds, &mut emitted)
            }
            factors::ComponentMethod::Lex { rules } => {
                propagate_lex(rules, ctx.depth, work_bounds, &mut emitted)
            }
            factors::ComponentMethod::Orbital { .. } => false,
        };
        if conflict && ctx.depth >= 1 {
            return SymmetryOutcome::Pruned;
        }
    }

    if emitted.is_empty() {
        SymmetryOutcome::Unchanged
    } else {
        SymmetryOutcome::Narrowed(emitted)
    }
}

fn has_asymmetric_global_fixing(
    comp: &factors::SymmetryComponent,
    global_fixings: &[(column::Id, domain::Side, i64)],
) -> bool {
    if global_fixings.is_empty() || comp.root_boxes.is_empty() {
        return false;
    }

    let mut global_boxes: Vec<(column::Id, graph::ColumnBox)> = comp.root_boxes.clone();
    let mut any_changed = false;
    for &(col, side, val) in global_fixings {
        if let Ok(idx) = global_boxes.binary_search_by_key(&col, |&(c, _)| c)
            && let Some((_, b)) = global_boxes.get_mut(idx)
        {
            match side {
                domain::Side::Lower if val > b.lower => {
                    b.lower = val;
                    any_changed = true;
                }
                domain::Side::Upper if val < b.upper => {
                    b.upper = val;
                    any_changed = true;
                }
                _ => {}
            }
        }
    }
    if !any_changed {
        return false;
    }

    match &comp.method {
        factors::ComponentMethod::Orbitopal(spec) => !spec.matrix.iter().all(|row_cols| {
            let b0 = row_cols.first().and_then(|c| {
                global_boxes
                    .binary_search_by_key(c, |&(k, _)| k)
                    .ok()
                    .and_then(|idx| global_boxes.get(idx).map(|&(_, bx)| bx))
            });
            row_cols.iter().all(|c| {
                global_boxes
                    .binary_search_by_key(c, |&(k, _)| k)
                    .ok()
                    .and_then(|idx| global_boxes.get(idx).map(|&(_, bx)| Some(bx) == b0))
                    .unwrap_or(false)
            })
        }),
        factors::ComponentMethod::Lex { rules } => rules.iter().any(|rule| {
            rule.pairs.iter().any(|p| {
                let b_from = global_boxes
                    .binary_search_by_key(&p.col, |&(k, _)| k)
                    .ok()
                    .and_then(|idx| global_boxes.get(idx).map(|&(_, bx)| bx));
                let b_to = global_boxes
                    .binary_search_by_key(&p.image_col, |&(k, _)| k)
                    .ok()
                    .and_then(|idx| global_boxes.get(idx).map(|&(_, bx)| bx));
                b_from != b_to
            })
        }),
        factors::ComponentMethod::Orbital { .. } => false,
    }
}

fn apply_bound(
    work_bounds: &mut [domain::Bounds],
    col: column::Id,
    side: domain::Side,
    value: i64,
    reason: PropagateReason,
    emitted: &mut Vec<Tightening>,
) -> ApplyStatus {
    let Some(cur) = work_bounds.get(col.slot()).copied() else {
        return ApplyStatus::Unchanged;
    };
    let (next_lo, next_hi, changed) = match side {
        domain::Side::Lower => {
            if value <= cur.lower() {
                return ApplyStatus::Unchanged;
            }
            (value, cur.upper(), true)
        }
        domain::Side::Upper => {
            if value >= cur.upper() {
                return ApplyStatus::Unchanged;
            }
            (cur.lower(), value, true)
        }
    };
    if !changed {
        return ApplyStatus::Unchanged;
    }
    if next_lo > next_hi {
        return ApplyStatus::Conflict;
    }
    let Ok(next) = domain::Bounds::new(next_lo, next_hi) else {
        return ApplyStatus::Conflict;
    };
    if let Some(slot) = work_bounds.get_mut(col.slot()) {
        *slot = next;
    }
    emitted.push(Tightening {
        column: col,
        side,
        value,
        reason,
    });

    ApplyStatus::Changed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApplyStatus {
    Unchanged,
    Changed,
    Conflict,
}

fn propagate_orbitopal(
    spec: &factors::OrbitopalSpec,
    depth: u32,
    work_bounds: &mut [domain::Bounds],
    emitted: &mut Vec<Tightening>,
) -> bool {
    let max_rounds = spec.rows.saturating_add(spec.cols).saturating_add(4);
    for _ in 0..max_rounds {
        let mut progress = false;

        // Packing prefix staircase: for rows `0..=r` all packing (`sum_c x_{r',c} <= 1`),
        // `x_{r,c} = 1` requires `c` strictly increasing witness rows `r_0 < r_1 < ... < r_{c-1} < r`
        // with `ub[matrix[r_j][j]] == 1`.
        for (r, &all_pack) in spec.prefix_all_packing.iter().enumerate() {
            if !all_pack {
                continue;
            }
            let Some(row_cols) = spec.matrix.get(r) else {
                continue;
            };
            for (c, &col) in row_cols.iter().enumerate().skip(1) {
                let is_ub_zero = work_bounds.get(col.slot()).is_some_and(|b| b.upper() <= 0);
                if is_ub_zero {
                    continue;
                }
                if !has_packing_staircase_witness(spec, work_bounds, r, c) {
                    match apply_bound(
                        work_bounds,
                        col,
                        domain::Side::Upper,
                        0,
                        PropagateReason::Order,
                        emitted,
                    ) {
                        ApplyStatus::Conflict => return depth >= 1,
                        ApplyStatus::Changed => progress = true,
                        ApplyStatus::Unchanged => {}
                    }
                }
            }
        }

        // Adjacent column lexicographic order `B_c >=_lex B_{c+1}`.
        for c in 0..spec.cols.saturating_sub(1) {
            let mut pairs = Vec::with_capacity(spec.rows);
            for r in 0..spec.rows {
                let Some(row_cols) = spec.matrix.get(r) else {
                    break;
                };
                if let (Some(&left), Some(&right)) = (row_cols.get(c), row_cols.get(c + 1)) {
                    pairs.push(factors::LexPair {
                        col: left,
                        image_col: right,
                        both_integer: true,
                        tau_sign: 1,
                    });
                }
            }
            let rule = factors::LexRule { pairs };
            match propagate_lex_rule(&rule, work_bounds, emitted) {
                LexOutcome::Conflict => return depth >= 1,
                LexOutcome::Changed => progress = true,
                LexOutcome::Unchanged => {}
            }
        }

        if !progress {
            break;
        }
    }

    false
}

fn has_packing_staircase_witness(
    spec: &factors::OrbitopalSpec,
    work_bounds: &[domain::Bounds],
    target_row: usize,
    target_col: usize,
) -> bool {
    let mut prev_row_search_start = 0_usize;
    for j in 0..target_col {
        let mut found = None;
        for rr in prev_row_search_start..target_row {
            if let Some(&col) = spec.matrix.get(rr).and_then(|row_cols| row_cols.get(j))
                && work_bounds.get(col.slot()).is_some_and(|b| b.upper() >= 1)
            {
                found = Some(rr);
                break;
            }
        }
        let Some(matched_row) = found else {
            return false;
        };
        prev_row_search_start = matched_row.saturating_add(1);
    }

    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LexOutcome {
    Unchanged,
    Changed,
    Conflict,
}

fn propagate_lex(
    rules: &[factors::LexRule],
    depth: u32,
    work_bounds: &mut [domain::Bounds],
    emitted: &mut Vec<Tightening>,
) -> bool {
    for _ in 0..4 {
        let mut progress = false;
        for rule in rules {
            match propagate_lex_rule(rule, work_bounds, emitted) {
                LexOutcome::Conflict => return depth >= 1,
                LexOutcome::Changed => progress = true,
                LexOutcome::Unchanged => {}
            }
        }
        if !progress {
            break;
        }
    }

    false
}

fn tau_interval(b: domain::Bounds, sign: i8) -> (i128, i128) {
    if sign >= 0 {
        (i128::from(b.lower()), i128::from(b.upper()))
    } else {
        (-i128::from(b.upper()), -i128::from(b.lower()))
    }
}

fn apply_tau_lower(
    work_bounds: &mut [domain::Bounds],
    col: column::Id,
    sign: i8,
    tau_min: i128,
    emitted: &mut Vec<Tightening>,
) -> ApplyStatus {
    if sign >= 0 {
        let Ok(v) = i64::try_from(tau_min) else {
            return if tau_min > i128::from(i64::MAX) {
                ApplyStatus::Conflict
            } else {
                ApplyStatus::Unchanged
            };
        };
        apply_bound(
            work_bounds,
            col,
            domain::Side::Lower,
            v,
            PropagateReason::Order,
            emitted,
        )
    } else {
        let neg = -tau_min;
        let Ok(v) = i64::try_from(neg) else {
            return if neg < i128::from(i64::MIN) {
                ApplyStatus::Conflict
            } else {
                ApplyStatus::Unchanged
            };
        };
        apply_bound(
            work_bounds,
            col,
            domain::Side::Upper,
            v,
            PropagateReason::Order,
            emitted,
        )
    }
}

fn apply_tau_upper(
    work_bounds: &mut [domain::Bounds],
    col: column::Id,
    sign: i8,
    tau_max: i128,
    emitted: &mut Vec<Tightening>,
) -> ApplyStatus {
    if sign >= 0 {
        let Ok(v) = i64::try_from(tau_max) else {
            return if tau_max < i128::from(i64::MIN) {
                ApplyStatus::Conflict
            } else {
                ApplyStatus::Unchanged
            };
        };
        apply_bound(
            work_bounds,
            col,
            domain::Side::Upper,
            v,
            PropagateReason::Order,
            emitted,
        )
    } else {
        let neg = -tau_max;
        let Ok(v) = i64::try_from(neg) else {
            return if neg > i128::from(i64::MAX) {
                ApplyStatus::Conflict
            } else {
                ApplyStatus::Unchanged
            };
        };
        apply_bound(
            work_bounds,
            col,
            domain::Side::Lower,
            v,
            PropagateReason::Order,
            emitted,
        )
    }
}

fn propagate_lex_rule(
    rule: &factors::LexRule,
    work_bounds: &mut [domain::Bounds],
    emitted: &mut Vec<Tightening>,
) -> LexOutcome {
    let mut changed = false;
    let mut alpha = 0_usize;

    while alpha < rule.pairs.len() {
        let Some(&pair) = rule.pairs.get(alpha) else {
            break;
        };
        let (Some(ba), Some(bb)) = (
            work_bounds.get(pair.col.slot()).copied(),
            work_bounds.get(pair.image_col.slot()).copied(),
        ) else {
            return LexOutcome::Unchanged;
        };
        let (mut a_lo, mut a_hi) = tau_interval(ba, pair.tau_sign);
        let (mut b_lo, mut b_hi) = tau_interval(bb, pair.tau_sign);

        if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
            alpha = alpha.saturating_add(1);
            continue;
        }

        if a_hi < b_lo {
            return LexOutcome::Conflict;
        }

        match apply_tau_lower(work_bounds, pair.col, pair.tau_sign, b_lo, emitted) {
            ApplyStatus::Conflict => return LexOutcome::Conflict,
            ApplyStatus::Changed => changed = true,
            ApplyStatus::Unchanged => {}
        }
        match apply_tau_upper(work_bounds, pair.image_col, pair.tau_sign, a_hi, emitted) {
            ApplyStatus::Conflict => return LexOutcome::Conflict,
            ApplyStatus::Changed => changed = true,
            ApplyStatus::Unchanged => {}
        }

        let (Some(ba2), Some(bb2)) = (
            work_bounds.get(pair.col.slot()).copied(),
            work_bounds.get(pair.image_col.slot()).copied(),
        ) else {
            break;
        };
        (a_lo, a_hi) = tau_interval(ba2, pair.tau_sign);
        (b_lo, b_hi) = tau_interval(bb2, pair.tau_sign);

        if a_lo > b_hi {
            break;
        }
        if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
            alpha = alpha.saturating_add(1);
            continue;
        }

        // Look ahead along the suffix assuming `a_alpha == b_alpha`.
        let mut force_strict = false;
        for next_pair in rule.pairs.get(alpha.saturating_add(1)..).unwrap_or(&[]) {
            let (Some(nb_a), Some(nb_b)) = (
                work_bounds.get(next_pair.col.slot()).copied(),
                work_bounds.get(next_pair.image_col.slot()).copied(),
            ) else {
                break;
            };
            let (_, ak_hi) = tau_interval(nb_a, next_pair.tau_sign);
            let (bk_lo, _) = tau_interval(nb_b, next_pair.tau_sign);
            if ak_hi > bk_lo {
                break;
            }
            if ak_hi < bk_lo {
                force_strict = true;
                break;
            }
        }

        if force_strict && pair.both_integer {
            match apply_tau_lower(
                work_bounds,
                pair.col,
                pair.tau_sign,
                b_lo.saturating_add(1),
                emitted,
            ) {
                ApplyStatus::Conflict => return LexOutcome::Conflict,
                ApplyStatus::Changed => changed = true,
                ApplyStatus::Unchanged => {}
            }
            match apply_tau_upper(
                work_bounds,
                pair.image_col,
                pair.tau_sign,
                a_hi.saturating_sub(1),
                emitted,
            ) {
                ApplyStatus::Conflict => return LexOutcome::Conflict,
                ApplyStatus::Changed => changed = true,
                ApplyStatus::Unchanged => {}
            }
        }
        break;
    }

    if changed {
        LexOutcome::Changed
    } else {
        LexOutcome::Unchanged
    }
}

fn propagate_orbital(
    comp: &factors::SymmetryComponent,
    generators: &[factors::OrbitalGenerator],
    work_bounds: &mut [domain::Bounds],
    branch_deltas: &[(column::Id, domain::Side, i64)],
    global_fixings: &[(column::Id, domain::Side, i64)],
    extra_stabilized_cols: &[column::Id],
    emitted: &mut Vec<Tightening>,
) -> bool {
    let n = comp.columns.len();
    if n < 2 || generators.is_empty() {
        return false;
    }

    let col_idx = |col: column::Id| comp.columns.binary_search(&col).ok();
    let mut stabilized = vec![false; n];

    // Any column in `comp` narrowed by post-detection global fixings or non-branch deductions
    // breaks stabilizer symmetry dynamically and must be stabilized before walking branch steps.
    for &(col, side, val) in global_fixings {
        if let Some(idx) = col_idx(col)
            && let Some((_, root_box)) = comp.root_boxes.get(idx)
        {
            let tightened = match side {
                domain::Side::Lower => val > root_box.lower,
                domain::Side::Upper => val < root_box.upper,
            };
            if tightened && let Some(s) = stabilized.get_mut(idx) {
                *s = true;
            }
        }
    }
    for &col in extra_stabilized_cols {
        if let Some(idx) = col_idx(col)
            && let Some(s) = stabilized.get_mut(idx)
        {
            *s = true;
        }
    }

    // Walk branching choices chronologically from root to node:
    // on `Upper` branches (`col <= value`, whose sibling is `col >= value + 1`), tighten every
    // column in `col`'s active stabilizer orbit `O_{G_stab}(col)` to `<= value`, then stabilize
    // `col` before descending to the next branch.
    for &(col, side, value) in branch_deltas {
        let Some(seed_idx) = col_idx(col) else {
            continue;
        };

        if side == domain::Side::Upper {
            let orbit = compute_stabilizer_orbit(comp, generators, &stabilized, seed_idx);
            for member_idx in orbit {
                let Some(&member_col) = comp.columns.get(member_idx) else {
                    continue;
                };
                if member_col == col {
                    continue;
                }
                match apply_bound(
                    work_bounds,
                    member_col,
                    domain::Side::Upper,
                    value,
                    PropagateReason::Symmetry,
                    emitted,
                ) {
                    ApplyStatus::Conflict => return true,
                    ApplyStatus::Changed | ApplyStatus::Unchanged => {}
                }
            }
        }

        if let Some(s) = stabilized.get_mut(seed_idx) {
            *s = true;
        }
    }

    false
}

fn compute_stabilizer_orbit(
    comp: &factors::SymmetryComponent,
    generators: &[factors::OrbitalGenerator],
    stabilized: &[bool],
    seed_idx: usize,
) -> Vec<usize> {
    let active_gens: Vec<&factors::OrbitalGenerator> = generators
        .iter()
        .filter(|generator| {
            generator.mapping.iter().all(|&(from, _)| {
                !comp
                    .columns
                    .binary_search(&from)
                    .ok()
                    .and_then(|idx| stabilized.get(idx).copied())
                    .unwrap_or(false)
            })
        })
        .collect();

    let mut visited = vec![false; comp.columns.len()];
    let mut queue = Vec::new();
    if let Some(slot) = visited.get_mut(seed_idx) {
        *slot = true;
    }
    queue.push(seed_idx);

    let mut head = 0_usize;
    while let Some(&cur_idx) = queue.get(head) {
        head = head.saturating_add(1);
        let Some(&cur_col) = comp.columns.get(cur_idx) else {
            continue;
        };
        for &generator in &active_gens {
            if let Ok(pos) = generator
                .mapping
                .binary_search_by_key(&cur_col, |&(f, _)| f)
                && let Some(&(_, img_col)) = generator.mapping.get(pos)
                && let Ok(img_idx) = comp.columns.binary_search(&img_col)
                && let Some(slot) = visited.get_mut(img_idx)
                && !*slot
            {
                *slot = true;
                queue.push(img_idx);
            }
        }
    }

    queue
}
