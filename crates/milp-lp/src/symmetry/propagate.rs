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

/// Default deterministic operation limit per [`propagate_symmetry`] call.
pub const DEFAULT_PROPAGATION_WORK_CAP: u64 = 65_536;

const MAX_LEX_ROUNDS: usize = 4;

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

/// Per-component execution summary recorded by [`propagate_symmetry_with_statuses`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComponentStepStatus {
    /// Component did not run (clean, gated at depth 0, or propagation work budget exhausted).
    #[default]
    Skipped,
    /// Component ran and yielded zero bound tightenings and no pruning conflict.
    ZeroYield,
    /// Component ran and produced one or more bound tightenings or proved pruning.
    Productive,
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
    /// Optional per-component dirty flags; `None` scans all components, `Some` skips unmodified ones.
    pub dirty_components: Option<&'a [bool]>,
    /// Deterministic per-call operation budget capping symmetry propagation work.
    pub work_cap: u64,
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
            dirty_components: None,
            work_cap: DEFAULT_PROPAGATION_WORK_CAP,
        }
    }

    /// Restricts propagation to components marked dirty in `dirty_components`.
    #[must_use]
    pub const fn with_dirty_components(mut self, dirty_components: Option<&'a [bool]>) -> Self {
        self.dirty_components = dirty_components;
        self
    }

    /// Sets the deterministic operation budget for this propagation call.
    #[must_use]
    pub const fn with_work_cap(mut self, work_cap: u64) -> Self {
        self.work_cap = work_cap;
        self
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
    propagate_symmetry_with_work(model, work_bounds, ctx).0
}

/// Applies symmetry propagation like [`propagate_symmetry`] and returns exact operations charged.
///
/// Updates `work_bounds` in place for all valid tightenings emitted in [`SymmetryOutcome::Narrowed`].
#[must_use]
pub fn propagate_symmetry_with_work(
    model: &factors::SymmetryModel,
    work_bounds: &mut [domain::Bounds],
    ctx: &PropagationContext<'_>,
) -> (SymmetryOutcome, u64) {
    propagate_symmetry_inner(model, work_bounds, ctx, None)
}

/// Applies symmetry propagation like [`propagate_symmetry_with_work`] and writes per-component
/// execution statuses into `statuses` (resized to `model.component_count()`).
///
/// Updates `work_bounds` in place for all valid tightenings emitted in [`SymmetryOutcome::Narrowed`].
#[must_use]
pub fn propagate_symmetry_with_statuses(
    model: &factors::SymmetryModel,
    work_bounds: &mut [domain::Bounds],
    ctx: &PropagationContext<'_>,
    statuses: &mut Vec<ComponentStepStatus>,
) -> (SymmetryOutcome, u64) {
    propagate_symmetry_inner(model, work_bounds, ctx, Some(statuses))
}

fn propagate_symmetry_inner(
    model: &factors::SymmetryModel,
    work_bounds: &mut [domain::Bounds],
    ctx: &PropagationContext<'_>,
    mut statuses: Option<&mut Vec<ComponentStepStatus>>,
) -> (SymmetryOutcome, u64) {
    if let Some(st) = statuses.as_deref_mut() {
        st.resize(model.component_count(), ComponentStepStatus::Skipped);
        st.fill(ComponentStepStatus::Skipped);
    }
    if model.is_empty() || ctx.work_cap == 0 {
        return (SymmetryOutcome::Unchanged, 0);
    }

    let mut emitted: Vec<Tightening> = Vec::new();
    let mut ops = 0_u64;
    let work_cap = ctx.work_cap;

    for (comp_idx, comp) in model.components().iter().enumerate() {
        if ops >= work_cap {
            break;
        }
        ops = ops.saturating_add(1);

        let is_dirty = ctx
            .dirty_components
            .and_then(|flags| flags.get(comp_idx).copied())
            .unwrap_or(true);
        let force_packing_orbitopal = matches!(
            &comp.method,
            factors::ComponentMethod::Orbitopal(spec)
                if spec.prefix_all_packing.first().copied().unwrap_or(false)
        );
        if !is_dirty && !force_packing_orbitopal {
            continue;
        }

        if let factors::ComponentMethod::Orbital {
            direction,
            generators,
            col_gen_offsets,
            col_gen_edges,
        } = &comp.method
        {
            if ctx.depth == 0 {
                continue;
            }
            let emitted_before = emitted.len();
            let view = OrbitalComponentView {
                model,
                comp_idx,
                comp,
                direction: *direction,
                generators,
                col_gen_offsets,
                col_gen_edges,
            };
            let conflict = propagate_orbital(&view, work_bounds, ctx, &mut emitted, &mut ops);
            if let Some(slot) = statuses.as_deref_mut().and_then(|s| s.get_mut(comp_idx)) {
                *slot = if conflict || emitted.len() > emitted_before {
                    ComponentStepStatus::Productive
                } else {
                    ComponentStepStatus::ZeroYield
                };
            }
            if conflict {
                return (SymmetryOutcome::Pruned, ops);
            }
            continue;
        }

        // Static `Orbitopal` and `Lex` are disabled on a component if post-detection global
        // fixings asymmetrically broke that component's root verification box symmetry.
        if has_asymmetric_global_fixing(model, comp_idx, comp, ctx.global_fixings, &mut ops) {
            continue;
        }
        if ops >= work_cap {
            break;
        }

        let emitted_before = emitted.len();
        let conflict = match &comp.method {
            factors::ComponentMethod::Orbitopal(spec) => propagate_orbitopal(
                spec,
                ctx.depth,
                work_bounds,
                &mut emitted,
                &mut ops,
                work_cap,
            ),
            factors::ComponentMethod::Lex { rules } => propagate_lex(
                rules,
                ctx.depth,
                work_bounds,
                &mut emitted,
                &mut ops,
                work_cap,
            ),
            factors::ComponentMethod::Orbital { .. } => false,
        };
        if let Some(slot) = statuses.as_deref_mut().and_then(|s| s.get_mut(comp_idx)) {
            *slot = if (conflict && ctx.depth >= 1) || emitted.len() > emitted_before {
                ComponentStepStatus::Productive
            } else {
                ComponentStepStatus::ZeroYield
            };
        }
        if conflict && ctx.depth >= 1 {
            return (SymmetryOutcome::Pruned, ops);
        }
    }

    let outcome = if emitted.is_empty() {
        SymmetryOutcome::Unchanged
    } else {
        SymmetryOutcome::Narrowed(emitted)
    };

    (outcome, ops)
}

fn has_asymmetric_global_fixing(
    model: &factors::SymmetryModel,
    comp_idx: usize,
    comp: &factors::SymmetryComponent,
    global_fixings: &[(column::Id, domain::Side, i64)],
    ops: &mut u64,
) -> bool {
    if global_fixings.is_empty() || comp.root_boxes.is_empty() {
        return false;
    }

    let mut any_changed = false;
    for &(col, side, val) in global_fixings {
        *ops = ops.saturating_add(1);
        if let Some((c_idx, local_idx)) = model.locate_column(col)
            && c_idx == comp_idx
            && let Some(&(_, root_box)) = comp.root_boxes.get(local_idx)
        {
            let tightened = match side {
                domain::Side::Lower => val > root_box.lower,
                domain::Side::Upper => val < root_box.upper,
            };
            if tightened {
                any_changed = true;
                break;
            }
        }
    }
    if !any_changed {
        return false;
    }

    *ops = ops.saturating_add(u64::try_from(comp.root_boxes.len()).unwrap_or(u64::MAX));
    let mut global_boxes: Vec<graph::ColumnBox> =
        comp.root_boxes.iter().map(|&(_, bx)| bx).collect();
    for &(col, side, val) in global_fixings {
        if let Some((c_idx, local_idx)) = model.locate_column(col)
            && c_idx == comp_idx
            && let Some(bx) = global_boxes.get_mut(local_idx)
        {
            match side {
                domain::Side::Lower if val > bx.lower => bx.lower = val,
                domain::Side::Upper if val < bx.upper => bx.upper = val,
                _ => {}
            }
        }
    }

    let box_of = |col: column::Id| -> Option<graph::ColumnBox> {
        let (c_idx, local_idx) = model.locate_column(col)?;
        if c_idx != comp_idx {
            return None;
        }
        global_boxes.get(local_idx).copied()
    };

    match &comp.method {
        factors::ComponentMethod::Orbitopal(spec) => !spec.matrix.iter().all(|row_cols| {
            let b0 = row_cols.first().and_then(|&c| box_of(c));
            row_cols.iter().all(|&c| box_of(c) == b0 && b0.is_some())
        }),
        factors::ComponentMethod::Lex { rules } => rules.iter().any(|rule| {
            rule.pairs
                .iter()
                .any(|p| box_of(p.col) != box_of(p.image_col))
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
    ops: &mut u64,
    work_cap: u64,
) -> bool {
    let max_rounds = spec.rows.saturating_add(spec.cols).saturating_add(4);
    for _ in 0..max_rounds {
        if *ops >= work_cap {
            break;
        }
        let mut progress = false;

        // Packing prefix staircase: for rows `0..=r` all packing (`sum_c x_{r',c} <= 1`),
        // `x_{r,c} = 1` requires `c` strictly increasing witness rows `r_0 < r_1 < ... < r_{c-1} < r`
        // with `ub[matrix[r_j][j]] == 1`.
        for (r, &all_pack) in spec.prefix_all_packing.iter().enumerate() {
            if !all_pack || *ops >= work_cap {
                break;
            }
            let Some(row_cols) = spec.matrix.get(r) else {
                continue;
            };
            for (c, &col) in row_cols.iter().enumerate().skip(1) {
                if *ops >= work_cap {
                    break;
                }
                *ops = ops.saturating_add(1);
                let is_ub_zero = work_bounds.get(col.slot()).is_some_and(|b| b.upper() <= 0);
                if is_ub_zero {
                    continue;
                }
                if !has_packing_staircase_witness(spec, work_bounds, r, c, ops) {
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

        // Adjacent column lexicographic order `B_c >=_lex B_{c+1}` (precomputed adjacent rules).
        for rule in &spec.adjacent_rules {
            if *ops >= work_cap {
                break;
            }
            match propagate_lex_rule(rule, work_bounds, emitted, ops, work_cap) {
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
    ops: &mut u64,
) -> bool {
    let mut prev_row_search_start = 0_usize;
    for j in 0..target_col {
        let mut found = None;
        for rr in prev_row_search_start..target_row {
            *ops = ops.saturating_add(1);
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
    ops: &mut u64,
    work_cap: u64,
) -> bool {
    for _ in 0..MAX_LEX_ROUNDS {
        if *ops >= work_cap {
            break;
        }
        let mut progress = false;
        for rule in rules {
            if *ops >= work_cap {
                break;
            }
            match propagate_lex_rule(rule, work_bounds, emitted, ops, work_cap) {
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
    ops: &mut u64,
    work_cap: u64,
) -> LexOutcome {
    let mut changed = false;
    let mut alpha = 0_usize;

    while alpha < rule.pairs.len() && *ops < work_cap {
        *ops = ops.saturating_add(1);
        let Some(&pair) = rule.pairs.get(alpha) else {
            break;
        };
        let (Some(ba), Some(bb)) = (
            work_bounds.get(pair.col.slot()).copied(),
            work_bounds.get(pair.image_col.slot()).copied(),
        ) else {
            return if changed {
                LexOutcome::Changed
            } else {
                LexOutcome::Unchanged
            };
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
            if *ops >= work_cap {
                break;
            }
            *ops = ops.saturating_add(1);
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

struct OrbitalComponentView<'a> {
    model: &'a factors::SymmetryModel,
    comp_idx: usize,
    comp: &'a factors::SymmetryComponent,
    direction: factors::OrbitalDirection,
    generators: &'a [factors::OrbitalGenerator],
    col_gen_offsets: &'a [u32],
    col_gen_edges: &'a [(u32, u32)],
}

struct OrbitalState {
    stabilized: Vec<bool>,
    gen_active: Vec<bool>,
    active_gen_count: usize,
    visited_stamp: Vec<u32>,
    stamp: u32,
    queue: Vec<usize>,
}

impl OrbitalState {
    fn new(num_comp_cols: usize, num_gens: usize) -> Self {
        Self {
            stabilized: vec![false; num_comp_cols],
            gen_active: vec![true; num_gens],
            active_gen_count: num_gens,
            visited_stamp: vec![0; num_comp_cols],
            stamp: 0,
            queue: Vec::new(),
        }
    }

    fn stabilize_local(
        &mut self,
        view: &OrbitalComponentView<'_>,
        local_idx: usize,
        ops: &mut u64,
    ) {
        if self.stabilized.get(local_idx).copied().unwrap_or(true) {
            return;
        }
        if let Some(slot) = self.stabilized.get_mut(local_idx) {
            *slot = true;
        }
        let Some(start) = view
            .col_gen_offsets
            .get(local_idx)
            .and_then(|&v| usize::try_from(v).ok())
        else {
            return;
        };
        let Some(end) = view
            .col_gen_offsets
            .get(local_idx.saturating_add(1))
            .and_then(|&v| usize::try_from(v).ok())
        else {
            return;
        };
        for &(gen_u32, to_u32) in view.col_gen_edges.get(start..end).unwrap_or(&[]) {
            *ops = ops.saturating_add(1);
            if usize::try_from(to_u32).ok() == Some(local_idx) {
                continue;
            }
            if let Ok(gen_idx) = usize::try_from(gen_u32)
                && let Some(active) = self.gen_active.get_mut(gen_idx)
                && *active
            {
                *active = false;
                self.active_gen_count = self.active_gen_count.saturating_sub(1);
            }
        }
    }
}

fn propagate_orbital(
    view: &OrbitalComponentView<'_>,
    work_bounds: &mut [domain::Bounds],
    ctx: &PropagationContext<'_>,
    emitted: &mut Vec<Tightening>,
    ops: &mut u64,
) -> bool {
    let n = view.comp.columns.len();
    if n < 2 || view.generators.is_empty() {
        return false;
    }

    let (canonical_side, apply_side) = match view.direction {
        factors::OrbitalDirection::Upper => (domain::Side::Upper, domain::Side::Upper),
        factors::OrbitalDirection::Lower => (domain::Side::Lower, domain::Side::Lower),
    };
    let mut state = OrbitalState::new(n, view.generators.len());
    let work_cap = ctx.work_cap;

    // Any column in `comp` narrowed by post-detection global fixings or non-branch deductions
    // breaks stabilizer symmetry dynamically and must be stabilized before walking branch steps.
    for &(col, side, val) in ctx.global_fixings {
        *ops = ops.saturating_add(1);
        if let Some((c_idx, local_idx)) = view.model.locate_column(col)
            && c_idx == view.comp_idx
            && let Some((_, root_box)) = view.comp.root_boxes.get(local_idx)
        {
            let tightened = match side {
                domain::Side::Lower => val > root_box.lower,
                domain::Side::Upper => val < root_box.upper,
            };
            if tightened {
                state.stabilize_local(view, local_idx, ops);
            }
        }
        if state.active_gen_count == 0 || *ops >= work_cap {
            return false;
        }
    }
    for &col in ctx.extra_stabilized_cols {
        *ops = ops.saturating_add(1);
        if let Some((c_idx, local_idx)) = view.model.locate_column(col)
            && c_idx == view.comp_idx
        {
            state.stabilize_local(view, local_idx, ops);
        }
        if state.active_gen_count == 0 || *ops >= work_cap {
            return false;
        }
    }

    // Walk branching choices chronologically from root to node:
    // on ONLY the canonical branch side (`Upper` => `col <= value`, `Lower` => `col >= value`),
    // tighten every member of `col`'s active stabilizer orbit `O_{G_stab}(col)` in that same
    // direction, then stabilize `col` on both branch sides before descending.
    for &(col, side, value) in ctx.branch_deltas {
        if state.active_gen_count == 0 || *ops >= work_cap {
            break;
        }
        *ops = ops.saturating_add(1);
        let Some((c_idx, seed_local)) = view.model.locate_column(col) else {
            continue;
        };
        if c_idx != view.comp_idx {
            continue;
        }
        if state.stabilized.get(seed_local).copied().unwrap_or(true) {
            continue;
        }

        if side == canonical_side
            && tighten_stabilizer_orbit(
                view,
                &mut state,
                seed_local,
                (apply_side, value),
                work_bounds,
                emitted,
                (ops, work_cap),
            )
        {
            return true;
        }

        state.stabilize_local(view, seed_local, ops);
    }

    false
}

fn tighten_stabilizer_orbit(
    view: &OrbitalComponentView<'_>,
    state: &mut OrbitalState,
    seed_local: usize,
    target: (domain::Side, i64),
    work_bounds: &mut [domain::Bounds],
    emitted: &mut Vec<Tightening>,
    budget: (&mut u64, u64),
) -> bool {
    let (apply_side, value) = target;
    let (ops, work_cap) = budget;
    let stamp = match state.stamp.checked_add(1) {
        Some(next) => {
            state.stamp = next;
            next
        }
        None => {
            state.visited_stamp.fill(0);
            state.stamp = 1;
            1
        }
    };
    state.queue.clear();
    if let Some(slot) = state.visited_stamp.get_mut(seed_local) {
        *slot = stamp;
    }
    state.queue.push(seed_local);

    let mut head = 0_usize;
    while let Some(&cur_local) = state.queue.get(head) {
        if *ops >= work_cap {
            break;
        }
        head = head.saturating_add(1);
        let Some(start) = view
            .col_gen_offsets
            .get(cur_local)
            .and_then(|&v| usize::try_from(v).ok())
        else {
            continue;
        };
        let Some(end) = view
            .col_gen_offsets
            .get(cur_local.saturating_add(1))
            .and_then(|&v| usize::try_from(v).ok())
        else {
            continue;
        };
        for &(gen_u32, to_u32) in view.col_gen_edges.get(start..end).unwrap_or(&[]) {
            if *ops >= work_cap {
                break;
            }
            *ops = ops.saturating_add(1);
            let Ok(gen_idx) = usize::try_from(gen_u32) else {
                continue;
            };
            if !state.gen_active.get(gen_idx).copied().unwrap_or(false) {
                continue;
            }
            let Ok(to_local) = usize::try_from(to_u32) else {
                continue;
            };
            let Some(visit_slot) = state.visited_stamp.get_mut(to_local) else {
                continue;
            };
            if *visit_slot == stamp {
                continue;
            }
            *visit_slot = stamp;
            state.queue.push(to_local);

            if let Some(&member_col) = view.comp.columns.get(to_local) {
                match apply_bound(
                    work_bounds,
                    member_col,
                    apply_side,
                    value,
                    PropagateReason::Symmetry,
                    emitted,
                ) {
                    ApplyStatus::Conflict => return true,
                    ApplyStatus::Changed | ApplyStatus::Unchanged => {}
                }
            }
        }
    }

    false
}
