//! Symmetry component decomposition, canonical `Omega` walk order, and per-component method
//! assignment (`Orbitopal`, `Lex`, or `Orbital`).
//!
//! Enforces strict component separation: moved columns partition into connected generator-support
//! components, and each component is assigned at most one symmetry-handling method.
//!
//! # References
//!
//! - Volker Kaibel, Marc E. Pfetsch (2008). Packing and partitioning orbitopes. Mathematical
//!   Programming 114(1):1-36.
//! - Volker Kaibel, Matthias Peinhardt, Marc E. Pfetsch (2011). Orbitopal fixing. Discrete
//!   Optimization 8(4):595-610.
//! - Christopher Hojny, Marc E. Pfetsch (2019). Polytopes associated with symmetry handling.
//!   Mathematical Programming 175(1):197-240.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::clock;
use milp_core::domain;
use milp_core::model::{column, problem, row};

use crate::symmetry::{graph, verify};

const MAX_CLOSURE_POWER_ORDER: usize = 16;
const MAX_CLOSURE_PRODUCT_STEPS: usize = 256;
const MAX_CLOSURE_EXTRA_CONJ_OPS: usize = 64;
const MAX_CLOSURE_INVOLUTIONS: usize = 512;
const MAX_CLOSURE_INVOLUTIONS_CAP: usize = 2_048;
const MAX_ORBITOPAL_SEED_ATTEMPTS: usize = 16;

/// Configuration flags governing symmetry component factorization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FactorOptions {
    /// Detect walk-consistent block `S_k` symmetries for orbitopal fixing.
    pub orbitopal: bool,
    /// Use general `Omega`-lex propagation when orbitopal fixing does not apply.
    pub lex: bool,
    /// Use dynamic orbital fixing on `tie-fixing` components where static lex is inactive.
    pub orbital: bool,
}

impl Default for FactorOptions {
    fn default() -> Self {
        Self {
            orbitopal: true,
            lex: true,
            orbital: true,
        }
    }
}

/// Binary `m x k` matrix equipped with verified adjacent block transpositions `(B_i B_{i+1})`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrbitopalSpec {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) matrix: Vec<Vec<column::Id>>,
    pub(crate) prefix_all_packing: Vec<bool>,
    pub(crate) adjacent_rules: Vec<LexRule>,
}

/// Directed generator permutation ordered along the component's canonical `Omega` walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LexRule {
    pub(crate) pairs: Vec<LexPair>,
}

/// One ordered coordinate comparison `(tau_sign * x[col]) vs (tau_sign * x[image_col])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LexPair {
    pub(crate) col: column::Id,
    pub(crate) image_col: column::Id,
    pub(crate) both_integer: bool,
    pub(crate) tau_sign: i8,
}

/// Sparse moved-column generator mapping for dynamic orbital stabilizer computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrbitalGenerator {
    pub(crate) mapping: Vec<(column::Id, column::Id)>,
}

/// Canonical branching side along which a dynamic orbital component tightens its orbit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OrbitalDirection {
    /// Tighten orbit members on `Upper` branches (`x <= v`).
    Upper,
    /// Tighten orbit members on `Lower` branches (`x >= v`).
    Lower,
}

/// Exclusive symmetry-handling method assigned to a single [`SymmetryComponent`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ComponentMethod {
    /// Walk-consistent block `S_k` orbitopal fixing.
    Orbitopal(OrbitopalSpec),
    /// General `Omega`-lex propagation (covers both `gamma` and `gamma^{-1}`).
    Lex { rules: Vec<LexRule> },
    /// Dynamic orbital fixing along branching decisions (tie-fixing components only).
    Orbital {
        direction: OrbitalDirection,
        generators: Vec<OrbitalGenerator>,
        col_gen_offsets: Vec<u32>,
        col_gen_edges: Vec<(u32, u32)>,
    },
}

/// One connected generator-support symmetry component with its exclusive handling method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SymmetryComponent {
    pub(crate) columns: Vec<column::Id>,
    pub(crate) root_boxes: Vec<(column::Id, graph::ColumnBox)>,
    pub(crate) method: ComponentMethod,
}

/// Complete symmetry decomposition ready for root and search-node propagation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetryModel {
    num_cols: usize,
    tie_action: verify::TieAction,
    support_columns: Vec<column::Id>,
    omega_rank: Vec<u32>,
    tau_sign: Vec<i8>,
    components: Vec<SymmetryComponent>,
    col_slot_map: Vec<Option<(u32, u32)>>,
}

impl SymmetryModel {
    /// Creates an empty [`SymmetryModel`] with no symmetry components.
    #[must_use]
    pub fn empty(num_cols: usize) -> Self {
        Self {
            num_cols,
            tie_action: verify::TieAction::None,
            support_columns: Vec::new(),
            omega_rank: (0..num_cols)
                .filter_map(|i| u32::try_from(i).ok())
                .collect(),
            tau_sign: vec![1_i8; num_cols],
            components: Vec::new(),
            col_slot_map: Vec::new(),
        }
    }

    /// Number of structural columns at detection time.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Aggregate action of verified symmetries on tie-breaking entries.
    #[must_use]
    pub fn tie_action(&self) -> verify::TieAction {
        self.tie_action
    }

    /// Returns `true` if no active symmetry components exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Number of connected symmetry components handled by a propagator.
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.components.len()
    }

    /// Total moved columns spanned by verified symmetry components.
    #[must_use]
    pub fn support_columns(&self) -> &[column::Id] {
        &self.support_columns
    }

    /// Number of orbitopal components assigned.
    #[must_use]
    pub fn orbitopal_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Orbitopal(_)))
            .count()
    }

    /// Number of static `Omega`-lex components assigned.
    #[must_use]
    pub fn lex_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Lex { .. }))
            .count()
    }

    /// Number of dynamic orbital components assigned.
    #[must_use]
    pub fn orbital_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Orbital { .. }))
            .count()
    }

    pub(crate) fn components(&self) -> &[SymmetryComponent] {
        &self.components
    }

    pub(crate) fn locate_column(&self, col: column::Id) -> Option<(usize, usize)> {
        let (comp_u32, local_u32) = self.col_slot_map.get(col.slot()).copied().flatten()?;
        let comp_idx = usize::try_from(comp_u32).ok()?;
        let local_idx = usize::try_from(local_u32).ok()?;

        Some((comp_idx, local_idx))
    }

    /// Returns the component index owning `col`, or `None` if `col` is fixed across all symmetries.
    #[must_use]
    pub fn component_index_of(&self, col: column::Id) -> Option<usize> {
        self.locate_column(col).map(|(comp_idx, _)| comp_idx)
    }

    /// Returns `true` when component `comp_idx` is a packing-prefix orbitopal component whose
    /// staircase can tighten bounds even when none of its columns appear in recent node deltas.
    #[must_use]
    pub fn is_packing_orbitopal_component(&self, comp_idx: usize) -> bool {
        matches!(
            self.components.get(comp_idx).map(|c| &c.method),
            Some(ComponentMethod::Orbitopal(spec))
                if spec.prefix_all_packing.first().copied().unwrap_or(false)
        )
    }

    /// Returns `true` when component `comp_idx` uses dynamic orbital propagation.
    #[must_use]
    pub fn is_orbital_component(&self, comp_idx: usize) -> bool {
        matches!(
            self.components.get(comp_idx).map(|c| &c.method),
            Some(ComponentMethod::Orbital { .. })
        )
    }

    /// Returns the canonical branching side (`Upper` or `Lower`) if `comp_idx` uses dynamic
    /// orbital propagation, or `None` otherwise.
    #[must_use]
    pub fn orbital_branch_side(&self, comp_idx: usize) -> Option<domain::Side> {
        match self.components.get(comp_idx).map(|c| &c.method) {
            Some(ComponentMethod::Orbital { direction, .. }) => Some(match direction {
                OrbitalDirection::Upper => domain::Side::Upper,
                OrbitalDirection::Lower => domain::Side::Lower,
            }),
            _ => None,
        }
    }
}

struct ComponentFactorEnv<'a> {
    problem: &'a problem::MipProblem,
    boxes: &'a [graph::ColumnBox],
    verify_ctx: &'a verify::VerificationContext,
    omega_rank: &'a [u32],
    tau_sign: &'a [i8],
    opts: FactorOptions,
}

pub(crate) fn build_symmetry_model(
    problem: &problem::MipProblem,
    boxes: &[graph::ColumnBox],
    frozen_cols: &[bool],
    generators: &[verify::Generator],
    opts: FactorOptions,
    work_clock: &mut clock::WorkClock,
) -> SymmetryModel {
    let num_cols = problem.columns().len();
    if generators.is_empty() {
        return SymmetryModel::empty(num_cols);
    }

    let overall_tie_action = aggregate_tie_action(generators.iter());
    let verify_ctx = verify::VerificationContext::new(problem, boxes, frozen_cols);
    let (omega_rank, tau_sign) = build_omega_order(problem, &verify_ctx, generators);
    let factor_env = ComponentFactorEnv {
        problem,
        boxes,
        verify_ctx: &verify_ctx,
        omega_rank: &omega_rank,
        tau_sign: &tau_sign,
        opts,
    };

    let (comp_cols_list, comp_gen_indices) = decompose_support_components(num_cols, generators);

    let mut support_columns = Vec::new();
    let mut components = Vec::new();

    for (cols, gen_idxs) in comp_cols_list.into_iter().zip(comp_gen_indices) {
        let comp_gens: Vec<&verify::Generator> = gen_idxs
            .iter()
            .filter_map(|&idx| generators.get(idx))
            .collect();
        let comp_tie = aggregate_tie_action(comp_gens.iter().copied());

        let method = assign_component_method(&factor_env, &cols, &comp_gens, comp_tie, work_clock);
        let Some(method) = method else {
            continue;
        };

        support_columns.extend_from_slice(&cols);
        let root_boxes: Vec<(column::Id, graph::ColumnBox)> = cols
            .iter()
            .map(|&col| {
                let fb = problem
                    .columns()
                    .get(col)
                    .map_or(domain::Bounds::ZERO, column::Column::domain_bounds);
                let cb = boxes
                    .get(col.slot())
                    .copied()
                    .unwrap_or_else(|| graph::ColumnBox::new(fb.lower(), fb.upper()));
                (col, cb)
            })
            .collect();

        components.push(SymmetryComponent {
            columns: cols,
            root_boxes,
            method,
        });
    }

    support_columns.sort_unstable();
    support_columns.dedup();

    let mut col_slot_map = vec![None; num_cols];
    for (comp_idx, comp) in components.iter().enumerate() {
        let Ok(c_u32) = u32::try_from(comp_idx) else {
            continue;
        };
        for (local_idx, &col) in comp.columns.iter().enumerate() {
            let Ok(l_u32) = u32::try_from(local_idx) else {
                continue;
            };
            if let Some(slot) = col_slot_map.get_mut(col.slot()) {
                *slot = Some((c_u32, l_u32));
            }
        }
    }

    SymmetryModel {
        num_cols,
        tie_action: overall_tie_action,
        support_columns,
        omega_rank,
        tau_sign,
        components,
        col_slot_map,
    }
}

fn aggregate_tie_action<'a>(
    gens: impl IntoIterator<Item = &'a verify::Generator>,
) -> verify::TieAction {
    let mut action = verify::TieAction::None;
    for generator in gens {
        match generator.tie_action() {
            verify::TieAction::Permuting => return verify::TieAction::Permuting,
            verify::TieAction::Fixing => action = verify::TieAction::Fixing,
            verify::TieAction::None => {}
        }
    }

    action
}

fn build_omega_order(
    problem: &problem::MipProblem,
    verify_ctx: &verify::VerificationContext,
    generators: &[verify::Generator],
) -> (Vec<u32>, Vec<i8>) {
    let num_cols = problem.columns().len();
    let mut entries: Vec<(u32, column::Id, i64)> = Vec::new();
    for generator in generators {
        if generator.tie_action() == verify::TieAction::Permuting {
            entries.extend(verify_ctx.nonfixed_tie_entries(generator));
        }
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut omega_rank = vec![0_u32; num_cols];
    let mut tau_sign = vec![1_i8; num_cols];
    let mut assigned = vec![false; num_cols];
    let mut next_rank = 0_u32;

    for &(_, col, scale) in &entries {
        let slot = col.slot();
        if let Some(flag) = assigned.get_mut(slot)
            && !*flag
        {
            *flag = true;
            if let Some(r) = omega_rank.get_mut(slot) {
                *r = next_rank;
            }
            next_rank = next_rank.saturating_add(1);
            if let Some(s) = tau_sign.get_mut(slot) {
                *s = if scale > 0 { 1 } else { -1 };
            }
        }
    }

    for (col_id, _) in problem.columns().iter() {
        let slot = col_id.slot();
        if let Some(flag) = assigned.get_mut(slot)
            && !*flag
        {
            *flag = true;
            if let Some(r) = omega_rank.get_mut(slot) {
                *r = next_rank;
            }
            next_rank = next_rank.saturating_add(1);
        }
    }

    (omega_rank, tau_sign)
}

fn decompose_support_components(
    num_cols: usize,
    generators: &[verify::Generator],
) -> (Vec<Vec<column::Id>>, Vec<Vec<usize>>) {
    let mut parent: Vec<usize> = (0..num_cols).collect();
    let mut moved = vec![false; num_cols];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while let Some(&p) = parent.get(x) {
            if p == x {
                break;
            }
            x = p;
        }
        x
    }

    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            return;
        }
        let (keep, drop_root) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if let Some(slot) = parent.get_mut(drop_root) {
            *slot = keep;
        }
    }

    for generator in generators {
        let mut anchor: Option<usize> = None;
        for &(from, to) in generator.mapping() {
            let fs = from.slot();
            let ts = to.slot();
            if let Some(m) = moved.get_mut(fs) {
                *m = true;
            }
            if let Some(m) = moved.get_mut(ts) {
                *m = true;
            }
            if let Some(a) = anchor {
                union(&mut parent, a, fs);
                union(&mut parent, a, ts);
            } else {
                union(&mut parent, fs, ts);
                anchor = Some(fs);
            }
        }
    }

    let mut comp_cols: BTreeMap<usize, Vec<column::Id>> = BTreeMap::new();
    for (slot, &is_moved) in moved.iter().enumerate() {
        if !is_moved {
            continue;
        }
        let root = find(&mut parent, slot);
        if let Ok(col_idx) = u32::try_from(slot) {
            comp_cols
                .entry(root)
                .or_default()
                .push(column::Id::new(col_idx));
        }
    }

    let mut comp_gens: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (gen_idx, generator) in generators.iter().enumerate() {
        if let Some(&(first_col, _)) = generator.mapping().first() {
            let root = find(&mut parent, first_col.slot());
            comp_gens.entry(root).or_default().push(gen_idx);
        }
    }

    let mut cols_out = Vec::new();
    let mut gens_out = Vec::new();
    for (root, cols) in comp_cols {
        if cols.len() >= 2
            && let Some(gidxs) = comp_gens.remove(&root)
        {
            cols_out.push(cols);
            gens_out.push(gidxs);
        }
    }

    (cols_out, gens_out)
}

fn assign_component_method(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
    comp_gens: &[&verify::Generator],
    comp_tie: verify::TieAction,
    work_clock: &mut clock::WorkClock,
) -> Option<ComponentMethod> {
    if env.opts.orbitopal
        && let Some(spec) = detect_orbitopal_spec(env, comp_cols, comp_gens, comp_tie, work_clock)
    {
        return Some(ComponentMethod::Orbitopal(spec));
    }

    if env.opts.lex {
        let rules = build_lex_rules(env.problem, comp_gens, env.omega_rank, env.tau_sign);
        if !rules.is_empty() {
            return Some(ComponentMethod::Lex { rules });
        }
    }

    if env.opts.orbital && comp_tie != verify::TieAction::Permuting {
        return Some(build_orbital_method(env, comp_cols, comp_gens));
    }

    None
}

fn build_orbital_method(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
    comp_gens: &[&verify::Generator],
) -> ComponentMethod {
    let direction = choose_orbital_direction(env, comp_cols);
    let n = comp_cols.len();
    let generators: Vec<OrbitalGenerator> = comp_gens
        .iter()
        .map(|generator| OrbitalGenerator {
            mapping: generator.mapping().to_vec(),
        })
        .collect();

    let mut per_col: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
    for (gen_idx, generator) in comp_gens.iter().enumerate() {
        let Ok(g_u32) = u32::try_from(gen_idx) else {
            continue;
        };
        for &(from, to) in generator.mapping() {
            if let (Ok(fl), Ok(tl)) = (comp_cols.binary_search(&from), comp_cols.binary_search(&to))
                && let (Some(list), Ok(tl_u32)) = (per_col.get_mut(fl), u32::try_from(tl))
            {
                list.push((g_u32, tl_u32));
            }
        }
    }

    let mut col_gen_offsets = Vec::with_capacity(n.saturating_add(1));
    let mut col_gen_edges = Vec::new();
    let mut running = 0_u32;
    col_gen_offsets.push(0);
    for edges in per_col {
        running = running.saturating_add(u32::try_from(edges.len()).unwrap_or(0));
        col_gen_offsets.push(running);
        col_gen_edges.extend(edges);
    }

    ComponentMethod::Orbital {
        direction,
        generators,
        col_gen_offsets,
        col_gen_edges,
    }
}

fn choose_orbital_direction(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
) -> OrbitalDirection {
    let mut neg_obj_cols = 0_usize;
    let mut pos_obj_cols = 0_usize;
    for &col in comp_cols {
        if let Some(&(_, coeff)) = env.verify_ctx.col_objectives(col).first() {
            if coeff < 0 {
                neg_obj_cols = neg_obj_cols.saturating_add(1);
            } else if coeff > 0 {
                pos_obj_cols = pos_obj_cols.saturating_add(1);
            }
        }
    }

    let mut row_ids: Vec<row::Id> = Vec::new();
    for &col in comp_cols {
        row_ids.extend_from_slice(env.verify_ctx.col_rows(col));
    }
    row_ids.sort_unstable();
    row_ids.dedup();

    let mut one_heavy_rows = 0_usize;
    let mut zero_heavy_rows = 0_usize;
    let mut all_at_hi_blocked_rows = 0_usize;

    for row_id in row_ids {
        let Some(view) = env.verify_ctx.model_row_bounds_and_terms(row_id) else {
            continue;
        };
        let Some(bias) =
            classify_row_direction_bias(env, comp_cols, view.lower, view.upper, view.terms)
        else {
            continue;
        };
        one_heavy_rows = one_heavy_rows.saturating_add(usize::from(bias.one_heavy));
        zero_heavy_rows = zero_heavy_rows.saturating_add(usize::from(bias.zero_heavy));
        all_at_hi_blocked_rows =
            all_at_hi_blocked_rows.saturating_add(usize::from(bias.all_at_hi_blocked));
    }

    if one_heavy_rows > zero_heavy_rows
        || (one_heavy_rows == zero_heavy_rows
            && neg_obj_cols > pos_obj_cols
            && all_at_hi_blocked_rows == 0)
    {
        OrbitalDirection::Lower
    } else {
        OrbitalDirection::Upper
    }
}

struct RowDirectionBias {
    one_heavy: bool,
    zero_heavy: bool,
    all_at_hi_blocked: bool,
}

fn classify_row_direction_bias(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
    lo: Option<i64>,
    hi: Option<i64>,
    terms: &[(column::Id, i64)],
) -> Option<RowDirectionBias> {
    let mut comp_count = 0_usize;
    let mut comp_min = 0_i128;
    let mut comp_max = 0_i128;
    let mut all_at_hi = 0_i128;
    let mut other_min = Some(0_i128);
    let mut other_max = Some(0_i128);

    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let col_def = env.problem.columns().get(col)?;
        let c128 = i128::from(coeff);
        if comp_cols.binary_search(&col).is_ok() {
            let cb = env.verify_ctx.col_box(col)?;
            let lo_term = c128.checked_mul(i128::from(cb.lower))?;
            let hi_term = c128.checked_mul(i128::from(cb.upper))?;
            comp_min = comp_min.checked_add(lo_term.min(hi_term))?;
            comp_max = comp_max.checked_add(lo_term.max(hi_term))?;
            all_at_hi = all_at_hi.checked_add(hi_term)?;
            comp_count = comp_count.saturating_add(1);
        } else {
            let eff_lo = col_def
                .lower()
                .finite()
                .map(|l| env.verify_ctx.col_box(col).map_or(l, |cb| l.max(cb.lower)));
            let eff_hi = col_def
                .upper()
                .finite()
                .map(|u| env.verify_ctx.col_box(col).map_or(u, |cb| u.min(cb.upper)));
            let (term_lo, term_hi) = if coeff > 0 {
                (
                    eff_lo.and_then(|v| c128.checked_mul(i128::from(v))),
                    eff_hi.and_then(|v| c128.checked_mul(i128::from(v))),
                )
            } else {
                (
                    eff_hi.and_then(|v| c128.checked_mul(i128::from(v))),
                    eff_lo.and_then(|v| c128.checked_mul(i128::from(v))),
                )
            };
            other_min = other_min.zip(term_lo).and_then(|(a, b)| a.checked_add(b));
            other_max = other_max.zip(term_hi).and_then(|(a, b)| a.checked_add(b));
        }
    }

    if comp_count < 2 {
        return None;
    }

    let mid_twice = comp_min.checked_add(comp_max)?;
    let one_heavy = lo
        .zip(other_max)
        .and_then(|(r_lo, o_max)| i128::from(r_lo).checked_sub(o_max)?.checked_mul(2))
        .is_some_and(|req_twice| req_twice > mid_twice);
    let zero_heavy = hi
        .zip(other_min)
        .and_then(|(r_hi, o_min)| i128::from(r_hi).checked_sub(o_min)?.checked_mul(2))
        .is_some_and(|req_twice| req_twice < mid_twice);
    let all_at_hi_blocked = hi
        .zip(other_min)
        .and_then(|(r_hi, o_min)| i128::from(r_hi).checked_sub(o_min))
        .is_some_and(|req_hi| all_at_hi > req_hi);

    Some(RowDirectionBias {
        one_heavy,
        zero_heavy,
        all_at_hi_blocked,
    })
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SparsePerm {
    pairs: Vec<(u32, u32)>,
}

impl SparsePerm {
    fn from_generator(generator: &verify::Generator, comp_cols: &[column::Id]) -> Option<Self> {
        let mut pairs = Vec::with_capacity(generator.mapping().len());
        for &(from, to) in generator.mapping() {
            let fl = u32::try_from(comp_cols.binary_search(&from).ok()?).ok()?;
            let tl = u32::try_from(comp_cols.binary_search(&to).ok()?).ok()?;
            if fl != tl {
                pairs.push((fl, tl));
            }
        }
        pairs.sort_unstable_by_key(|&(a, _)| a);

        Some(Self { pairs })
    }

    fn is_identity(&self) -> bool {
        self.pairs.is_empty()
    }

    fn len(&self) -> usize {
        self.pairs.len()
    }

    fn image(&self, idx: u32) -> u32 {
        match self.pairs.binary_search_by_key(&idx, |&(a, _)| a) {
            Ok(pos) => self.pairs.get(pos).map_or(idx, |&(_, b)| b),
            Err(_) => idx,
        }
    }

    fn is_involution(&self) -> bool {
        self.pairs.iter().all(|&(a, b)| self.image(b) == a)
    }

    fn inverse(&self) -> Self {
        let mut pairs: Vec<(u32, u32)> = self.pairs.iter().map(|&(a, b)| (b, a)).collect();
        pairs.sort_unstable_by_key(|&(a, _)| a);

        Self { pairs }
    }

    fn conjugate(&self, conj_by: &Self) -> Self {
        let mut pairs: Vec<(u32, u32)> = self
            .pairs
            .iter()
            .map(|&(a, b)| (conj_by.image(a), conj_by.image(b)))
            .collect();
        pairs.sort_unstable_by_key(|&(a, _)| a);

        Self { pairs }
    }

    fn compose(&self, other: &Self) -> Self {
        let mut pairs = Vec::new();
        let mut i = 0_usize;
        let mut j = 0_usize;
        while i < self.pairs.len() || j < other.pairs.len() {
            let next_x = match (self.pairs.get(i), other.pairs.get(j)) {
                (Some(&(a, _)), Some(&(b, _))) => {
                    if a < b {
                        i = i.saturating_add(1);
                        a
                    } else if b < a {
                        j = j.saturating_add(1);
                        b
                    } else {
                        i = i.saturating_add(1);
                        j = j.saturating_add(1);
                        a
                    }
                }
                (Some(&(a, _)), None) => {
                    i = i.saturating_add(1);
                    a
                }
                (None, Some(&(b, _))) => {
                    j = j.saturating_add(1);
                    b
                }
                (None, None) => break,
            };
            let y = self.image(other.image(next_x));
            if y != next_x {
                pairs.push((next_x, y));
            }
        }

        Self { pairs }
    }

    fn shares_support(&self, other: &Self) -> bool {
        let mut i = 0_usize;
        let mut j = 0_usize;
        while let (Some(&(a, _)), Some(&(b, _))) = (self.pairs.get(i), other.pairs.get(j)) {
            if a == b {
                return true;
            }
            if a < b {
                i = i.saturating_add(1);
            } else {
                j = j.saturating_add(1);
            }
        }

        false
    }

    fn support_intersection(&self, other: &Self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 0_usize;
        let mut j = 0_usize;
        while let (Some(&(a, _)), Some(&(b, _))) = (self.pairs.get(i), other.pairs.get(j)) {
            if a == b {
                out.push(a);
                i = i.saturating_add(1);
                j = j.saturating_add(1);
            } else if a < b {
                i = i.saturating_add(1);
            } else {
                j = j.saturating_add(1);
            }
        }

        out
    }
}

struct SubgroupSeeds {
    all_gens: Vec<SparsePerm>,
    involutions: Vec<SparsePerm>,
    extra_conj_ops: Vec<SparsePerm>,
}

impl SubgroupSeeds {
    fn build(base_perms: &[SparsePerm]) -> Self {
        let mut all_set: BTreeSet<SparsePerm> = BTreeSet::new();
        let mut all_gens: Vec<SparsePerm> = Vec::new();
        let mut inv_set: BTreeSet<SparsePerm> = BTreeSet::new();
        let mut involutions: Vec<SparsePerm> = Vec::new();

        for perm in base_perms {
            if perm.is_identity() {
                continue;
            }
            if all_set.insert(perm.clone()) {
                all_gens.push(perm.clone());
            }
            if perm.is_involution() {
                if inv_set.insert(perm.clone()) {
                    involutions.push(perm.clone());
                }
            } else {
                let inv = perm.inverse();
                if all_set.insert(inv.clone()) {
                    all_gens.push(inv);
                }
            }
        }

        // Extract involutions from powers `g^p` of non-involution generators.
        for perm in base_perms {
            if perm.is_identity() || perm.is_involution() {
                continue;
            }
            let mut cur = perm.clone();
            for _ in 2..=MAX_CLOSURE_POWER_ORDER {
                cur = cur.compose(perm);
                if cur.is_identity() {
                    break;
                }
                if cur.is_involution() && inv_set.insert(cur.clone()) {
                    involutions.push(cur.clone());
                }
            }
        }

        // Extract involutions and short cyclic operators from bounded overlapping products `a * b`.
        let mut extra_conj_ops: Vec<SparsePerm> = Vec::new();
        let mut product_steps = 0_usize;
        'outer: for (idx_a, perm_a) in all_gens.iter().enumerate() {
            for (idx_b, perm_b) in all_gens.iter().enumerate() {
                if idx_a == idx_b || !perm_a.shares_support(perm_b) {
                    continue;
                }
                product_steps = product_steps.saturating_add(1);
                if product_steps > MAX_CLOSURE_PRODUCT_STEPS {
                    break 'outer;
                }
                let prod = perm_a.compose(perm_b);
                if prod.is_identity() {
                    continue;
                }
                if prod.is_involution() {
                    if inv_set.insert(prod.clone()) {
                        involutions.push(prod);
                    }
                } else if extra_conj_ops.len() < MAX_CLOSURE_EXTRA_CONJ_OPS
                    && all_set.insert(prod.clone())
                {
                    let inv = prod.inverse();
                    extra_conj_ops.push(prod);
                    if extra_conj_ops.len() < MAX_CLOSURE_EXTRA_CONJ_OPS
                        && all_set.insert(inv.clone())
                    {
                        extra_conj_ops.push(inv);
                    }
                }
            }
        }

        involutions.sort_by_key(SparsePerm::len);
        Self {
            all_gens,
            involutions,
            extra_conj_ops,
        }
    }
}

fn closure_involutions_for_len(
    seeds: &SubgroupSeeds,
    target_len: usize,
    cols: usize,
) -> Vec<SparsePerm> {
    let max_invs = MAX_CLOSURE_INVOLUTIONS
        .max(cols.saturating_mul(2))
        .min(MAX_CLOSURE_INVOLUTIONS_CAP);
    let mut seen: BTreeSet<SparsePerm> = BTreeSet::new();
    let mut ordered: Vec<SparsePerm> = Vec::new();
    let mut queue: VecDeque<SparsePerm> = VecDeque::new();

    for perm in &seeds.involutions {
        if perm.len() == target_len && seen.insert(perm.clone()) {
            ordered.push(perm.clone());
            queue.push_back(perm.clone());
            if ordered.len() >= max_invs {
                return ordered;
            }
        }
    }
    if queue.is_empty() {
        return ordered;
    }

    while let Some(cur) = queue.pop_front() {
        for op in seeds.all_gens.iter().chain(seeds.extra_conj_ops.iter()) {
            if !cur.shares_support(op) {
                continue;
            }
            let conj = cur.conjugate(op);
            if seen.insert(conj.clone()) {
                ordered.push(conj.clone());
                queue.push_back(conj);
                if ordered.len() >= max_invs {
                    return ordered;
                }
            }
        }
    }

    ordered
}

fn detect_orbitopal_spec(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
    comp_gens: &[&verify::Generator],
    comp_tie: verify::TieAction,
    work_clock: &mut clock::WorkClock,
) -> Option<OrbitopalSpec> {
    let all_binary_pos = comp_cols.iter().all(|&col| {
        let Some(c) = env.problem.columns().get(col) else {
            return false;
        };
        if c.integrality() != column::Integrality::Integer {
            return false;
        }
        let cb = env.boxes.get(col.slot()).copied().unwrap_or_else(|| {
            graph::ColumnBox::new(c.domain_bounds().lower(), c.domain_bounds().upper())
        });
        let sign = env.tau_sign.get(col.slot()).copied().unwrap_or(1);

        cb.lower == 0 && cb.upper == 1 && sign == 1
    });
    if !all_binary_pos {
        return None;
    }

    let n = comp_cols.len();
    let base_perms: Vec<SparsePerm> = comp_gens
        .iter()
        .filter_map(|g| SparsePerm::from_generator(g, comp_cols))
        .collect();
    let mut direct_involutions: Vec<SparsePerm> = base_perms
        .iter()
        .filter(|p| p.is_involution())
        .cloned()
        .collect();
    direct_involutions.sort_by_key(SparsePerm::len);

    // Partition candidate block sizes `(rows, cols)` where `rows * cols == n` and `cols >= 2`.
    // Prefer largest `cols` (`k`) dividing `n` first for strongest S_k orbitopal propagation.
    let mut candidate_sizes = Vec::new();
    for cols in (2..=n).rev() {
        if n.is_multiple_of(cols) {
            candidate_sizes.push((n / cols, cols));
        }
    }

    let mut subgroup_seeds: Option<SubgroupSeeds> = None;

    for (rows, cols) in candidate_sizes {
        let Some(target_len) = rows.checked_mul(2) else {
            continue;
        };
        let direct_matching: Vec<SparsePerm> = direct_involutions
            .iter()
            .filter(|p| p.len() == target_len)
            .cloned()
            .collect();
        if !direct_matching.is_empty()
            && let Some(spec) = try_orbitopal_from_involutions(
                env,
                comp_cols,
                &direct_matching,
                rows,
                cols,
                comp_tie,
                work_clock,
            )
        {
            return Some(spec);
        }

        let has_extra_generators = base_perms
            .iter()
            .any(|p| !p.is_involution() || p.len() != target_len);
        if !has_extra_generators {
            continue;
        }

        let seeds = subgroup_seeds.get_or_insert_with(|| SubgroupSeeds::build(&base_perms));
        let closed_matching = closure_involutions_for_len(seeds, target_len, cols);
        if closed_matching.len() > direct_matching.len()
            && let Some(spec) = try_orbitopal_from_involutions(
                env,
                comp_cols,
                &closed_matching,
                rows,
                cols,
                comp_tie,
                work_clock,
            )
        {
            return Some(spec);
        }
    }

    None
}

fn try_orbitopal_from_involutions(
    env: &ComponentFactorEnv<'_>,
    comp_cols: &[column::Id],
    matching: &[SparsePerm],
    rows: usize,
    cols: usize,
    comp_tie: verify::TieAction,
    work_clock: &mut clock::WorkClock,
) -> Option<OrbitopalSpec> {
    if matching.is_empty() {
        return None;
    }

    let local_ranks: Vec<u32> = comp_cols
        .iter()
        .map(|&col| env.omega_rank.get(col.slot()).copied().unwrap_or(u32::MAX))
        .collect();
    let rank_of_local = |local_idx: u32| -> u32 {
        usize::try_from(local_idx)
            .ok()
            .and_then(|s| local_ranks.get(s).copied())
            .unwrap_or(u32::MAX)
    };
    let anchor_local = (0..comp_cols.len())
        .filter_map(|i| u32::try_from(i).ok())
        .min_by_key(|&l| rank_of_local(l))?;

    let mut omega_attempts = 0_usize;
    for seed_perm in matching {
        if seed_perm.image(anchor_local) == anchor_local {
            continue;
        }
        omega_attempts = omega_attempts.saturating_add(1);
        if omega_attempts > MAX_ORBITOPAL_SEED_ATTEMPTS {
            break;
        }
        let Some(blocks) = build_block_matrix_from_involutions(
            comp_cols,
            matching,
            seed_perm,
            rows,
            cols,
            &local_ranks,
        ) else {
            continue;
        };
        if !verify_adjacent_block_transpositions(env.problem, env.verify_ctx, &blocks, work_clock) {
            continue;
        }
        if let Some(ordered) = orient_and_check_walk_consistency(&blocks, env.omega_rank) {
            let prefix_all_packing = compute_packing_rows(env.problem, &ordered);
            let adjacent_rules = build_orbitopal_adjacent_rules(&ordered, cols);
            return Some(OrbitopalSpec {
                rows,
                cols,
                matrix: ordered,
                prefix_all_packing,
                adjacent_rules,
            });
        }
        if comp_tie != verify::TieAction::Permuting {
            let ordered = order_rows_packing_first(env.problem, &blocks, env.omega_rank);
            let prefix_all_packing = compute_packing_rows(env.problem, &ordered);
            let adjacent_rules = build_orbitopal_adjacent_rules(&ordered, cols);
            return Some(OrbitopalSpec {
                rows,
                cols,
                matrix: ordered,
                prefix_all_packing,
                adjacent_rules,
            });
        }
    }

    if comp_tie != verify::TieAction::Permuting
        && cols >= 3
        && let Some(blocks) = build_block_matrix_by_intersection(
            comp_cols,
            matching,
            anchor_local,
            rows,
            cols,
            &local_ranks,
        )
        && verify_adjacent_block_transpositions(env.problem, env.verify_ctx, &blocks, work_clock)
    {
        let ordered = order_rows_packing_first(env.problem, &blocks, env.omega_rank);
        let prefix_all_packing = compute_packing_rows(env.problem, &ordered);
        let adjacent_rules = build_orbitopal_adjacent_rules(&ordered, cols);
        return Some(OrbitopalSpec {
            rows,
            cols,
            matrix: ordered,
            prefix_all_packing,
            adjacent_rules,
        });
    }

    None
}

fn build_block_matrix_from_involutions(
    comp_cols: &[column::Id],
    matching: &[SparsePerm],
    seed_perm: &SparsePerm,
    rows: usize,
    cols: usize,
    local_ranks: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let rank_of = |l: u32| -> u32 {
        usize::try_from(l)
            .ok()
            .and_then(|s| local_ranks.get(s).copied())
            .unwrap_or(u32::MAX)
    };
    let is_increasing = |blk: &[u32]| -> bool {
        blk.windows(2).all(
            |w| matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if rank_of(a) < rank_of(b)),
        )
    };

    let mut pair_rows: Vec<(u32, u32, u32)> = Vec::with_capacity(rows);
    for &(from, to) in &seed_perm.pairs {
        let rf = rank_of(from);
        let rt = rank_of(to);
        if rf < rt {
            pair_rows.push((rf, from, to));
        }
    }
    if pair_rows.len() != rows {
        return None;
    }
    pair_rows.sort_unstable_by_key(|&(rf, _, _)| rf);
    let block0: Vec<u32> = pair_rows.iter().map(|&(_, a, _)| a).collect();
    let block1: Vec<u32> = pair_rows.iter().map(|&(_, _, b)| b).collect();
    if !is_increasing(&block1) {
        return None;
    }

    let local_blocks = expand_blocks_bfs(
        comp_cols.len(),
        matching,
        vec![block0, block1],
        cols,
        Some(local_ranks),
    )?;

    convert_and_sort_blocks(comp_cols, local_blocks, local_ranks)
}

fn build_block_matrix_by_intersection(
    comp_cols: &[column::Id],
    matching: &[SparsePerm],
    anchor_local: u32,
    rows: usize,
    cols: usize,
    local_ranks: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let rank_of = |l: u32| -> u32 {
        usize::try_from(l)
            .ok()
            .and_then(|s| local_ranks.get(s).copied())
            .unwrap_or(u32::MAX)
    };

    let mut attempts = 0_usize;
    for seed_a in matching {
        if seed_a.image(anchor_local) == anchor_local {
            continue;
        }
        for seed_b in matching {
            if seed_a == seed_b {
                continue;
            }
            let mut block0 = seed_a.support_intersection(seed_b);
            if block0.len() != rows {
                continue;
            }
            attempts = attempts.saturating_add(1);
            if attempts > MAX_ORBITOPAL_SEED_ATTEMPTS {
                return None;
            }
            block0.sort_unstable_by_key(|&l| rank_of(l));
            let block1: Vec<u32> = block0.iter().map(|&l| seed_a.image(l)).collect();
            let block2: Vec<u32> = block0.iter().map(|&l| seed_b.image(l)).collect();
            if let Some(local_blocks) = expand_blocks_bfs(
                comp_cols.len(),
                matching,
                vec![block0, block1, block2],
                cols,
                None,
            ) && let Some(cols_blocks) =
                convert_and_sort_blocks(comp_cols, local_blocks, local_ranks)
            {
                return Some(cols_blocks);
            }
        }
    }

    None
}

fn expand_blocks_bfs(
    n: usize,
    matching: &[SparsePerm],
    mut blocks: Vec<Vec<u32>>,
    cols: usize,
    require_increasing_ranks: Option<&[u32]>,
) -> Option<Vec<Vec<u32>>> {
    let mut used = vec![false; n];
    for blk in &blocks {
        for &l in blk {
            let slot = usize::try_from(l).ok()?;
            let flag = used.get_mut(slot)?;
            if *flag {
                return None;
            }
            *flag = true;
        }
    }

    let mut cursor = 0_usize;
    while cursor < blocks.len() && blocks.len() < cols {
        let Some(cur_block) = blocks.get(cursor).cloned() else {
            break;
        };
        for perm in matching {
            let mapped: Vec<u32> = cur_block.iter().map(|&l| perm.image(l)).collect();
            let disjoint = mapped
                .iter()
                .all(|&l| usize::try_from(l).ok().and_then(|s| used.get(s)) == Some(&false));
            if !disjoint || mapped == cur_block {
                continue;
            }
            if let Some(ranks) = require_increasing_ranks {
                let rank_of = |l: u32| -> u32 {
                    usize::try_from(l)
                        .ok()
                        .and_then(|s| ranks.get(s).copied())
                        .unwrap_or(u32::MAX)
                };
                let strictly_inc = mapped.windows(2).all(|w| {
                    matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if rank_of(a) < rank_of(b))
                });
                if !strictly_inc {
                    continue;
                }
            }
            for &l in &mapped {
                if let Ok(slot) = usize::try_from(l)
                    && let Some(flag) = used.get_mut(slot)
                {
                    *flag = true;
                }
            }
            blocks.push(mapped);
            if blocks.len() >= cols {
                break;
            }
        }
        cursor = cursor.saturating_add(1);
    }

    if blocks.len() == cols && used.iter().all(|&u| u) {
        Some(blocks)
    } else {
        None
    }
}

fn convert_and_sort_blocks(
    comp_cols: &[column::Id],
    mut local_blocks: Vec<Vec<u32>>,
    local_ranks: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let rank_of = |l: u32| -> u32 {
        usize::try_from(l)
            .ok()
            .and_then(|s| local_ranks.get(s).copied())
            .unwrap_or(u32::MAX)
    };
    local_blocks.sort_by_key(|b| b.iter().copied().map(rank_of).min().unwrap_or(u32::MAX));
    let mut out = Vec::with_capacity(local_blocks.len());
    for blk in local_blocks {
        let mut col_blk = Vec::with_capacity(blk.len());
        for l in blk {
            let slot = usize::try_from(l).ok()?;
            col_blk.push(*comp_cols.get(slot)?);
        }
        out.push(col_blk);
    }

    Some(out)
}

fn order_rows_packing_first(
    problem: &problem::MipProblem,
    blocks: &[Vec<column::Id>],
    omega_rank: &[u32],
) -> Vec<Vec<column::Id>> {
    let cols = blocks.len();
    let rows = blocks.first().map_or(0, Vec::len);
    let mut matrix = vec![vec![column::Id::new(0); cols]; rows];
    for (c, b) in blocks.iter().enumerate() {
        for (r, &col) in b.iter().enumerate() {
            if let Some(cell) = matrix.get_mut(r).and_then(|row_vec| row_vec.get_mut(c)) {
                *cell = col;
            }
        }
    }
    let packing_sets = collect_packing_column_sets(problem);
    matrix.sort_by_key(|row_cols| {
        let mut target = row_cols.clone();
        target.sort_unstable();
        let is_pack = packing_sets.binary_search(&target).is_ok();
        let first_rank = row_cols
            .first()
            .and_then(|c| omega_rank.get(c.slot()).copied())
            .unwrap_or(u32::MAX);

        (!is_pack, first_rank)
    });

    matrix
}

fn build_orbitopal_adjacent_rules(matrix: &[Vec<column::Id>], cols: usize) -> Vec<LexRule> {
    let mut rules = Vec::with_capacity(cols.saturating_sub(1));
    for c in 0..cols.saturating_sub(1) {
        let mut pairs = Vec::with_capacity(matrix.len());
        for row_cols in matrix {
            if let (Some(&left), Some(&right)) = (row_cols.get(c), row_cols.get(c + 1)) {
                pairs.push(LexPair {
                    col: left,
                    image_col: right,
                    both_integer: true,
                    tau_sign: 1,
                });
            }
        }
        rules.push(LexRule { pairs });
    }

    rules
}

fn verify_adjacent_block_transpositions(
    problem: &problem::MipProblem,
    verify_ctx: &verify::VerificationContext,
    blocks: &[Vec<column::Id>],
    work_clock: &mut clock::WorkClock,
) -> bool {
    let num_cols = problem.columns().len();
    let mut dense: Vec<u32> = (0..num_cols)
        .filter_map(|i| u32::try_from(i).ok())
        .collect();

    for pair in blocks.windows(2) {
        let (Some(left), Some(right)) = (pair.first(), pair.get(1)) else {
            return false;
        };
        if left.len() != right.len() {
            return false;
        }
        for (&a, &b) in left.iter().zip(right.iter()) {
            if let Some(s) = dense.get_mut(a.slot()) {
                *s = b.get();
            }
            if let Some(s) = dense.get_mut(b.slot()) {
                *s = a.get();
            }
        }
        let ok = verify_ctx.verify(problem, &dense, work_clock).is_some();
        for (&a, &b) in left.iter().zip(right.iter()) {
            if let Some(s) = dense.get_mut(a.slot()) {
                *s = a.get();
            }
            if let Some(s) = dense.get_mut(b.slot()) {
                *s = b.get();
            }
        }
        if !ok {
            return false;
        }
    }

    true
}

fn orient_and_check_walk_consistency(
    blocks: &[Vec<column::Id>],
    omega_rank: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let cols = blocks.len();
    let rows = blocks.first()?.len();
    if rows == 0 || cols < 2 {
        return None;
    }

    let rank_of = |c: column::Id| omega_rank.get(c.slot()).copied().unwrap_or(u32::MAX);

    // Every block's internal row order must strictly increase in omega_rank.
    for b in blocks {
        if b.len() != rows {
            return None;
        }
        for w in b.windows(2) {
            if let (Some(&r0), Some(&r1)) = (w.first(), w.get(1))
                && rank_of(r0) >= rank_of(r1)
            {
                return None;
            }
        }
    }

    // Build row-major matrix `matrix[r][c]`.
    let mut matrix = vec![vec![column::Id::new(0); cols]; rows];
    for (c, b) in blocks.iter().enumerate() {
        for (r, &col) in b.iter().enumerate() {
            if let Some(cell) = matrix.get_mut(r).and_then(|row_vec| row_vec.get_mut(c)) {
                *cell = col;
            }
        }
    }

    // Check either column-major walk (`B_0 < B_1 < ... < B_{k-1}` globally) or row-major walk
    // (`M[r][0] < M[r][1] < ...` and every entry of row `r0` precedes every entry of `r1 > r0`).
    let is_col_major = blocks.windows(2).all(|pair| {
        let (Some(b0), Some(b1)) = (pair.first(), pair.get(1)) else {
            return false;
        };
        let max_0 = b0.iter().copied().map(rank_of).max().unwrap_or(u32::MAX);
        let min_1 = b1.iter().copied().map(rank_of).min().unwrap_or(0);

        max_0 < min_1
    });

    let is_row_major = if is_col_major {
        true
    } else {
        let row_ordered = matrix.iter().all(|row_cols| {
            row_cols
                .windows(2)
                .all(|w| matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if rank_of(a) < rank_of(b)))
        });
        let inter_row_ordered = matrix.windows(2).all(|pair| {
            let (Some(r0), Some(r1)) = (pair.first(), pair.get(1)) else {
                return false;
            };
            let max_0 = r0.iter().copied().map(rank_of).max().unwrap_or(u32::MAX);
            let min_1 = r1.iter().copied().map(rank_of).min().unwrap_or(0);

            max_0 < min_1
        });
        row_ordered && inter_row_ordered
    };

    if is_col_major || is_row_major {
        Some(matrix)
    } else {
        None
    }
}

fn collect_packing_column_sets(problem: &problem::MipProblem) -> Vec<Vec<column::Id>> {
    // Index candidate single-sign `<= 1` rows over column sets of size >= 2.
    let mut packing_col_sets: Vec<Vec<column::Id>> = Vec::new();
    for (_, listed) in problem.rows().iter() {
        if !matches!(listed.origin(), row::Origin::Model(_)) {
            continue;
        }
        let terms = listed.terms();
        if terms.len() < 2 {
            continue;
        }
        let (lb, ub) = listed.bounds();
        let all_pos_one = terms.iter().all(|&(_, coeff)| coeff == 1) && ub == Some(1);
        let all_neg_one = terms.iter().all(|&(_, coeff)| coeff == -1) && lb == Some(-1);
        if all_pos_one || all_neg_one {
            let mut cols: Vec<column::Id> = terms.iter().map(|&(c, _)| c).collect();
            cols.sort_unstable();
            packing_col_sets.push(cols);
        }
    }
    packing_col_sets.sort_unstable();

    packing_col_sets
}

fn compute_packing_rows(problem: &problem::MipProblem, matrix: &[Vec<column::Id>]) -> Vec<bool> {
    let rows = matrix.len();
    let mut is_packing = vec![false; rows];
    let packing_col_sets = collect_packing_column_sets(problem);

    for (r_idx, row_cols) in matrix.iter().enumerate() {
        let mut target = row_cols.clone();
        target.sort_unstable();
        if packing_col_sets.binary_search(&target).is_ok()
            && let Some(slot) = is_packing.get_mut(r_idx)
        {
            *slot = true;
        }
    }

    let mut prefix_all_packing = Vec::with_capacity(rows);
    let mut running = true;
    for flag in is_packing {
        running = running && flag;
        prefix_all_packing.push(running);
    }

    prefix_all_packing
}

fn build_lex_rules(
    problem: &problem::MipProblem,
    comp_gens: &[&verify::Generator],
    omega_rank: &[u32],
    tau_sign: &[i8],
) -> Vec<LexRule> {
    let is_int = |col: column::Id| {
        problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == column::Integrality::Integer)
    };
    let make_rule = |pairs_raw: Vec<(column::Id, column::Id)>| -> Option<LexRule> {
        let mut pairs: Vec<LexPair> = pairs_raw
            .into_iter()
            .filter(|&(col, image_col)| col != image_col)
            .map(|(col, image_col)| LexPair {
                col,
                image_col,
                both_integer: is_int(col) && is_int(image_col),
                tau_sign: tau_sign.get(col.slot()).copied().unwrap_or(1),
            })
            .collect();
        pairs.sort_unstable_by_key(|p| omega_rank.get(p.col.slot()).copied().unwrap_or(u32::MAX));
        (!pairs.is_empty()).then_some(LexRule { pairs })
    };

    let mut rules = Vec::new();
    for &generator in comp_gens {
        // `tau(x) >=_lex tau(gamma * x)` compares `x[j]` against `x[gamma^{-1}(j)]`.
        let forward_inv: Vec<(column::Id, column::Id)> = generator
            .mapping()
            .iter()
            .map(|&(from, to)| (to, from))
            .collect();
        if let Some(rule) = make_rule(forward_inv) {
            rules.push(rule);
        }
        if !generator.is_involution() {
            let backward: Vec<(column::Id, column::Id)> = generator.mapping().to_vec();
            if let Some(rule) = make_rule(backward) {
                rules.push(rule);
            }
        }
    }

    rules
}

#[cfg(test)]
impl SymmetryModel {
    pub(crate) fn tau_signs(&self) -> &[i8] {
        &self.tau_sign
    }

    pub(crate) fn omega_ranks(&self) -> &[u32] {
        &self.omega_rank
    }

    pub(crate) fn orbital_directions(&self) -> Vec<OrbitalDirection> {
        self.components
            .iter()
            .filter_map(|comp| match comp.method {
                ComponentMethod::Orbital { direction, .. } => Some(direction),
                ComponentMethod::Orbitopal(_) | ComponentMethod::Lex { .. } => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, problem, row};

    use crate::symmetry::{graph, verify};

    fn make_block_matrix_problem(
        rows: usize,
        cols: usize,
    ) -> (problem::MipProblem, Vec<column::Id>) {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let mut ids = Vec::with_capacity(rows * cols);
        // Interleave column IDs across blocks (row-major) so adjacent block transpositions
        // must work even without contiguous block IDs.
        for _ in 0..rows {
            for _ in 0..cols {
                ids.push(b.column(unit, column::Integrality::Integer).unwrap());
            }
        }
        let mut tag = 0_u32;
        let cell = |r: usize, c: usize| -> column::Id {
            ids.get(r * cols + c).copied().unwrap_or(column::Id::new(0))
        };
        for c in 0..cols {
            let mut col_terms = Vec::with_capacity(rows);
            for r in 0..rows {
                col_terms.push((cell(r, c), 1));
            }
            b.row(
                col_terms,
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag = tag.saturating_add(1);
        }
        for r in 0..rows {
            let mut row_terms = Vec::with_capacity(cols);
            for c in 0..cols {
                row_terms.push((cell(r, c), 1));
            }
            b.row(
                row_terms,
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag = tag.saturating_add(1);
        }
        let prob = b.build();

        (prob, ids)
    }

    fn make_block_cycle(ids: &[column::Id], rows: usize, cols: usize) -> verify::Generator {
        let cell = |r: usize, c: usize| -> column::Id {
            ids.get(r * cols + c).copied().unwrap_or(column::Id::new(0))
        };
        let mut mapping = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let from = cell(r, c);
                let to = cell(r, (c + 1) % cols);
                mapping.push((from, to));
            }
        }
        verify::Generator::from_mapping(mapping, verify::TieAction::None)
    }

    fn make_block_swap(
        ids: &[column::Id],
        rows: usize,
        cols: usize,
        pairs: &[(usize, usize)],
    ) -> verify::Generator {
        let cell = |r: usize, c: usize| -> column::Id {
            ids.get(r * cols + c).copied().unwrap_or(column::Id::new(0))
        };
        let mut mapping = Vec::new();
        for &(a, b) in pairs {
            for r in 0..rows {
                let ca = cell(r, a);
                let cb = cell(r, b);
                mapping.push((ca, cb));
                mapping.push((cb, ca));
            }
        }
        verify::Generator::from_mapping(mapping, verify::TieAction::None)
    }

    fn make_factor_env<'a>(
        problem: &'a problem::MipProblem,
        boxes: &'a [graph::ColumnBox],
        verify_ctx: &'a verify::VerificationContext,
        omega_rank: &'a [u32],
        tau_sign: &'a [i8],
    ) -> super::ComponentFactorEnv<'a> {
        super::ComponentFactorEnv {
            problem,
            boxes,
            verify_ctx,
            omega_rank,
            tau_sign,
            opts: super::FactorOptions::default(),
        }
    }

    #[test]
    fn closure_derives_s3_and_s4_orbitopal_from_cyclic_plus_transposition() {
        // Case 1: S_3 from 3-cycle (B_0 B_1 B_2) and transposition (B_0 B_2).
        let (p3, mut ids3) = make_block_matrix_problem(2, 3);
        ids3.sort_unstable();
        let boxes3: Vec<graph::ColumnBox> = vec![graph::ColumnBox::new(0, 1); ids3.len()];
        let frozen3 = vec![false; ids3.len()];
        let vctx3 = verify::VerificationContext::new(&p3, &boxes3, &frozen3);
        let omega3: Vec<u32> = (0..u32::try_from(ids3.len()).unwrap()).collect();
        let tau3 = vec![1_i8; ids3.len()];
        let env3 = make_factor_env(&p3, &boxes3, &vctx3, &omega3, &tau3);
        let cycle3 = make_block_cycle(&ids3, 2, 3);
        let swap02 = make_block_swap(&ids3, 2, 3, &[(0, 2)]);
        let mut clk3 =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let spec3 = super::detect_orbitopal_spec(
            &env3,
            &ids3,
            &[&cycle3, &swap02],
            verify::TieAction::None,
            &mut clk3,
        )
        .expect("S_3 cyclic + transposition should close into OrbitopalSpec");
        assert_eq!(spec3.rows, 2);
        assert_eq!(spec3.cols, 3);
        assert_eq!(spec3.adjacent_rules.len(), 2);

        // Case 2: S_4 from 4-cycle (B_0 B_1 B_2 B_3) and single non-anchor transposition (B_2 B_3).
        let (p4, mut ids4) = make_block_matrix_problem(2, 4);
        ids4.sort_unstable();
        let boxes4: Vec<graph::ColumnBox> = vec![graph::ColumnBox::new(0, 1); ids4.len()];
        let frozen4 = vec![false; ids4.len()];
        let vctx4 = verify::VerificationContext::new(&p4, &boxes4, &frozen4);
        let omega4: Vec<u32> = (0..u32::try_from(ids4.len()).unwrap()).collect();
        let tau4 = vec![1_i8; ids4.len()];
        let env4 = make_factor_env(&p4, &boxes4, &vctx4, &omega4, &tau4);
        let cycle4 = make_block_cycle(&ids4, 2, 4);
        let swap23 = make_block_swap(&ids4, 2, 4, &[(2, 3)]);
        let mut clk4 =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let spec4 = super::detect_orbitopal_spec(
            &env4,
            &ids4,
            &[&cycle4, &swap23],
            verify::TieAction::None,
            &mut clk4,
        )
        .expect("S_4 cyclic + (B_2 B_3) should close into OrbitopalSpec");
        assert_eq!(spec4.rows, 2);
        assert_eq!(spec4.cols, 4);
        assert_eq!(spec4.adjacent_rules.len(), 3);

        // Case 3: S_4 from 4-cycle + compound double transposition (B_0 B_1)(B_2 B_3) + (B_1 B_2).
        let double_swap = make_block_swap(&ids4, 2, 4, &[(0, 1), (2, 3)]);
        let swap12 = make_block_swap(&ids4, 2, 4, &[(1, 2)]);
        let spec4_compound = super::detect_orbitopal_spec(
            &env4,
            &ids4,
            &[&cycle4, &double_swap, &swap12],
            verify::TieAction::None,
            &mut clk4,
        )
        .expect("S_4 cyclic + compound involution + (B_1 B_2) should close into OrbitopalSpec");
        assert_eq!(spec4_compound.rows, 2);
        assert_eq!(spec4_compound.cols, 4);
        assert_eq!(spec4_compound.adjacent_rules.len(), 3);
    }

    #[test]
    fn d4_subgroup_is_rejected_by_orbitopal_detection() {
        // Construct a C_4 graph packing model (exact block symmetry D_4, strictly smaller than S_4).
        let rows = 2_usize;
        let cols = 4_usize;
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let mut ids = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            for _ in 0..cols {
                ids.push(b.column(unit, column::Integrality::Integer).unwrap());
            }
        }
        let mut tag = 0_u32;
        let cell = |r: usize, c: usize| -> column::Id {
            ids.get(r * cols + c).copied().unwrap_or(column::Id::new(0))
        };
        for c in 0..cols {
            let next_c = (c + 1) % cols;
            b.row(
                vec![(cell(0, c), 1), (cell(0, next_c), 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag = tag.saturating_add(1);
            b.row(
                vec![(cell(1, c), 1), (cell(1, next_c), 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag = tag.saturating_add(1);
            b.row(
                vec![(cell(0, c), 1), (cell(1, c), 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag = tag.saturating_add(1);
        }
        let prob = b.build();
        ids.sort_unstable();
        let boxes: Vec<graph::ColumnBox> = vec![graph::ColumnBox::new(0, 1); ids.len()];
        let frozen = vec![false; ids.len()];
        let vctx = verify::VerificationContext::new(&prob, &boxes, &frozen);
        let omega: Vec<u32> = (0..u32::try_from(ids.len()).unwrap()).collect();
        let tau = vec![1_i8; ids.len()];
        let env = make_factor_env(&prob, &boxes, &vctx, &omega, &tau);

        let cycle = make_block_cycle(&ids, rows, cols);
        let refl = make_block_swap(&ids, rows, cols, &[(0, 2)]);
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let spec = super::detect_orbitopal_spec(
            &env,
            &ids,
            &[&cycle, &refl],
            verify::TieAction::None,
            &mut clk,
        );
        assert!(
            spec.as_ref().is_none_or(|s| s.cols != 4),
            "D_4 reflection + 4-cycle must NOT be falsely promoted to S_4 OrbitopalSpec: {spec:?}"
        );

        // Furthermore, directly test `cols = 4` involution closure on D_4 fails verification.
        let base_perms: Vec<super::SparsePerm> = [&cycle, &refl]
            .iter()
            .filter_map(|g| super::SparsePerm::from_generator(g, &ids))
            .collect();
        let seeds = super::SubgroupSeeds::build(&base_perms);
        let len_4_invs = super::closure_involutions_for_len(&seeds, rows * 2, cols);
        let forced_4 = super::try_orbitopal_from_involutions(
            &env,
            &ids,
            &len_4_invs,
            rows,
            cols,
            verify::TieAction::None,
            &mut clk,
        );
        assert!(
            forced_4.is_none(),
            "D_4 involutions of length 2*rows must be rejected by verify_adjacent_block_transpositions"
        );
    }
}
