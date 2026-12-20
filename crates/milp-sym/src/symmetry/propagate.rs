//! Orbitopal, static `Omega`-lex, and dynamic orbital domain propagation.
//!
//! Enforces verified symmetry-breaking constraints cleanly over domain boxes
//! or search trails using [`milp_model::policy::SymmetryPolicy`], smooth node/depth
//! activation via [`policy::SymmetryGate`], exponential zero-yield cooldown
//! backoff, and strict [`clock::DetClock`] work metering.
//!
//! # References
//!
//! - Francois Margot (2002). Pruning by isomorphism in branch-and-cut.
//!   Mathematical Programming 94:71-90.
//! - Volker Kaibel, Matthias Peinhardt, and Marc E. Pfetsch (2011). Orbitopal fixing.
//!   Discrete Optimization 8(4):595-610.
//! - James Ostrowski, Jeff Linderoth, Fabrizio Rossi, and Stefano Smriglio (2011).
//!   Orbital branching. Mathematical Programming 126:147-178.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem};
use milp_model::kernel;
use milp_model::policy;

use super::{factors, orbitope, orbitope_fix, verify};

/// Domain side tightened by symmetry propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FixingOrigin {
    /// Packing, partitioning, or full `S_k` orbitope matrix rule.
    Orbitopal,
    /// Static `Omega`-lex ordering constraint rule.
    StaticLex,
    /// Dynamic orbital stabilizer rule along the search tree path.
    DynamicOrbital,
}

/// One exact integer domain bound tightening deduced by symmetry breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymmetryFixing {
    /// Target column slot.
    pub column: u32,
    /// Tightened lower bound (or existing lower bound).
    pub new_lower: i64,
    /// Tightened upper bound (or existing upper bound).
    pub new_upper: i64,
    /// Symmetry mechanism responsible for the tightening.
    pub origin: FixingOrigin,
}

/// Search-tree position passed to symmetry box propagation.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoxSearchContext<'a> {
    /// Sequence of branching decisions along the path to the current node.
    pub branch_path: &'a [BranchDecision],
    /// Cumulative search nodes processed so far.
    pub node_count: u64,
    /// Depth of the current node in the search tree.
    pub depth: u32,
}

impl<'a> BoxSearchContext<'a> {
    /// Returns an empty root-node search context (`branch_path = []`, `node_count = 0`, `depth = 0`).
    #[must_use]
    pub const fn root() -> Self {
        Self {
            branch_path: &[],
            node_count: 0,
            depth: 0,
        }
    }

    /// Constructs a search context for node propagation.
    #[must_use]
    pub const fn new(branch_path: &'a [BranchDecision], node_count: u64, depth: u32) -> Self {
        Self {
            branch_path,
            node_count,
            depth,
        }
    }
}

/// Recording of one search tree branching step used by dynamic orbital fixing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BranchDecision {
    /// Column slot fixed at this tree branching step.
    pub column: u32,
    /// Exact value (`0` or `1`) chosen for this branch.
    pub branched_val: i64,
    /// Whether the opposite branch for `column` was already explored (making the
    /// entire stabilizer orbit eligible for symmetry fixing to `branched_val`).
    pub sibling_explored: bool,
}

/// Status of the dynamic orbital propagation phase on a node call.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrbitalStatus {
    /// Dynamic orbital stabilization ran at this node.
    Ran,
    /// Dynamic orbital stabilization waited for [`policy::SymmetryGate`].
    GateClosed,
    /// Dynamic orbital stabilization skipped by exponential backoff cooldown.
    Cooldown,
    /// Dynamic orbital stabilization disabled by policy or absent group.
    Disabled,
}

/// Result status returned by one symmetry propagation call.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PropagationOutcome {
    /// Symmetry policy disabled or no structure available.
    Disabled,
    /// All enabled propagation phases skipped by gate or cooldown.
    SkippedGateOrCooldown,
    /// Completed normally with zero or more exact column bound tightenings.
    Propagated {
        /// Sequence of newly tightened bounds applied in order.
        fixings: Vec<SymmetryFixing>,
        /// Execution status of dynamic orbital fixing on this call.
        orbital_status: OrbitalStatus,
    },
    /// Domain contradiction detected under symmetry breaking (prune node).
    Infeasible,
    /// Active deterministic work budget or cancellation token stopped propagation early.
    Stopped {
        /// Partial fixings already validated prior to interruption.
        fixings: Vec<SymmetryFixing>,
    },
}

/// Mutable cooldown tracker preventing repeated zero-yield orbital traversals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SymmetryBackoff {
    zero_yield_streak: u32,
    cooldown_remaining: u32,
    backoff_shift: u8,
}

impl SymmetryBackoff {
    /// Creates an inactive backoff tracker at round zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            zero_yield_streak: 0,
            cooldown_remaining: 0,
            backoff_shift: 0,
        }
    }

    /// Returns `true` and consumes one skipped call if currently in cooldown.
    pub fn should_skip(&mut self) -> bool {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);
            return true;
        }

        false
    }

    /// Updates cooldown state after observing `yield_count` orbital fixings.
    pub fn observe(&mut self, yield_count: usize, policy: &policy::SymmetryPolicy) {
        if yield_count > 0 {
            self.zero_yield_streak = 0;
            self.cooldown_remaining = 0;
            self.backoff_shift = 0;
            return;
        }
        let trigger = policy.backoff_trigger_rounds.get();
        let base = policy.backoff_base_calls.get();
        if base == 0 {
            return;
        }
        self.zero_yield_streak = self.zero_yield_streak.saturating_add(1);
        if self.zero_yield_streak >= trigger {
            let max_shift = policy.backoff_max_shift.get();
            let shift_u32 = u32::from(self.backoff_shift.min(max_shift));
            self.cooldown_remaining = base.checked_shl(shift_u32).unwrap_or(u32::MAX);
            if self.backoff_shift < max_shift {
                self.backoff_shift = self.backoff_shift.saturating_add(1);
            }
            self.zero_yield_streak = 0;
        }
    }
}

/// Compiled runtime propagator uniting orbitopes, static lex factors, and dynamic orbits.
#[derive(Clone, Debug)]
pub struct SymmetryPropagator {
    /// Verified `S_k` matrix orbitopes.
    pub orbitopes: Vec<orbitope::OrbitopalSpec>,
    /// Compiled `Omega`-lex and dynamic orbital structures.
    pub structure: factors::SymmetryStructure,
    /// Columns appearing in any symmetry structure (for fast node-level skip when untouched).
    active_cols: BTreeSet<problem::column::Id>,
    /// Per-generator mask indicating generators covered by extracted orbitopes.
    orbitope_gen_covered: Vec<bool>,
    /// Canonical pairwise binary lex ordering pairs (`y_{follower} - y_{leader} <= 0`)
    /// extracted from non-orbitope `S_2` / `S_k` components.
    static_lex_pairs: Vec<factors::BinaryLexPair>,
    /// Per-generator mask indicating generators broken by `static_lex_pairs`.
    static_lex_gen_covered: Vec<bool>,
    /// Union of `orbitope_gen_covered` and `static_lex_gen_covered`.
    combined_gen_covered: Vec<bool>,
    /// Exponential zero-yield backoff state for dynamic orbital traversal.
    pub backoff: SymmetryBackoff,
}

impl SymmetryPropagator {
    /// Compiles runtime symmetry propagators from verified generators.
    #[must_use]
    pub fn from_generators(
        problem: &problem::Problem,
        generators: &[verify::Permutation],
        clock: &mut clock::DetClock,
    ) -> Self {
        let orbitopes = orbitope::extract_orbitopes(problem, generators, clock);
        let structure = factors::compile_structure(problem, generators, clock);
        let mut active_cols = BTreeSet::new();
        for spec in &orbitopes {
            for row in &spec.matrix {
                for &slot in row {
                    active_cols.insert(problem::column::Id::new(slot));
                }
            }
        }
        let mut has_uncovered_binary = false;
        let orbitope_gen_covered = if let Some(group) = &structure.orbital_group {
            let mut scan_ops = 0_u64;
            let covered: Vec<bool> = group
                .generators
                .iter()
                .map(|perm| {
                    scan_ops = scan_ops
                        .saturating_add(u64::try_from(perm.support.len()).unwrap_or(u64::MAX));
                    let all_in_orb = !perm.support.is_empty()
                        && perm
                            .support
                            .iter()
                            .all(|&(c, _)| active_cols.contains(&problem::column::Id::new(c)));
                    if !all_in_orb
                        && perm.support.iter().any(|&(c, _)| {
                            group.binary_cols.get(c as usize).copied().unwrap_or(false)
                        })
                    {
                        has_uncovered_binary = true;
                    }
                    all_in_orb
                })
                .collect();
            clock.record(clock::CounterFamily::Detection, scan_ops);
            covered
        } else {
            Vec::new()
        };
        let static_lex = factors::extract_non_orbitope_binary_lex_pairs(
            &structure,
            &orbitope_gen_covered,
            has_uncovered_binary,
            clock,
        );
        let combined_gen_covered: Vec<bool> = orbitope_gen_covered
            .iter()
            .zip(static_lex.covered_gens.iter())
            .map(|(&a, &b)| a || b)
            .collect();
        for lex in &structure.lex_factors {
            for &slot in &lex.omega {
                active_cols.insert(problem::column::Id::new(slot));
            }
        }
        if let Some(group) = &structure.orbital_group {
            for &(col, img) in &group.gen_moved_cols {
                active_cols.insert(problem::column::Id::new(col));
                active_cols.insert(problem::column::Id::new(img));
            }
        }

        Self {
            orbitopes,
            structure,
            active_cols,
            orbitope_gen_covered,
            static_lex_pairs: static_lex.pairs,
            static_lex_gen_covered: static_lex.covered_gens,
            combined_gen_covered,
            backoff: SymmetryBackoff::new(),
        }
    }

    /// Returns static pairwise binary lexicographic ordering pairs (`y_{follower} - y_{leader} <= 0`)
    /// extracted from non-orbitope `S_2` / `S_k` components.
    #[must_use]
    pub fn static_lex_pairs(&self) -> &[factors::BinaryLexPair] {
        &self.static_lex_pairs
    }

    /// Returns `true` if no orbitopes, lex factors, static lex pairs, or orbital groups exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.orbitopes.is_empty()
            && self.structure.lex_factors.is_empty()
            && self.structure.orbital_group.is_none()
            && self.static_lex_pairs.is_empty()
    }

    /// Runs configured symmetry propagation over caller-provided integer box slice `bounds`.
    pub fn propagate_boxes(
        &mut self,
        policy: &policy::SymmetryPolicy,
        bounds: &mut [(i64, i64)],
        search: BoxSearchContext<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> PropagationOutcome {
        if policy.enabled.is_off() || self.is_empty() {
            return PropagationOutcome::Disabled;
        }

        let mut frame = clock.push_frame(policy.detection_budget.as_cap());
        let mut fixings = Vec::new();
        let mut infeasible = false;
        let mut stopped = false;
        let mut ran_static_phase = false;

        if policy.orbitopal.is_on() && !self.orbitopes.is_empty() {
            ran_static_phase = true;
            for spec in &self.orbitopes {
                if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired()
                {
                    stopped = true;
                    break;
                }
                if !tighten_orbitope_boxes(spec, bounds, &mut fixings, frame.clock_mut()) {
                    infeasible = true;
                    break;
                }
            }
        }
        if infeasible {
            return PropagationOutcome::Infeasible;
        }
        if stopped {
            return PropagationOutcome::Stopped { fixings };
        }

        if policy.lex.is_on() && !self.structure.lex_factors.is_empty() {
            ran_static_phase = true;
            for lex in &self.structure.lex_factors {
                if self.static_lex_pairs.iter().any(|p| {
                    lex.omega_rank
                        .get(p.leader.slot())
                        .copied()
                        .unwrap_or(u32::MAX)
                        != u32::MAX
                }) {
                    continue;
                }
                if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired()
                {
                    stopped = true;
                    break;
                }
                if !tighten_lex_boxes(lex, bounds, &mut fixings, frame.clock_mut()) {
                    infeasible = true;
                    break;
                }
            }
        }
        if infeasible {
            return PropagationOutcome::Infeasible;
        }
        if stopped {
            return PropagationOutcome::Stopped { fixings };
        }

        let excluded_gens = match (policy.orbitopal.is_on(), self.static_lex_pairs.is_empty()) {
            (true, true) => Some(self.orbitope_gen_covered.as_slice()),
            (false, true) => None,
            (false, false) => Some(self.static_lex_gen_covered.as_slice()),
            (true, false) => Some(self.combined_gen_covered.as_slice()),
        };
        let has_uncovered_orbital_gens = |group: &factors::OrbitalGroup| -> bool {
            if let Some(excl) = excluded_gens {
                (0..group.generators.len()).any(|gid| !excl.get(gid).copied().unwrap_or(false))
            } else {
                !group.generators.is_empty()
            }
        };

        let orbital_status = if policy.orbital.is_on()
            && let Some(group) = &self.structure.orbital_group
            && has_uncovered_orbital_gens(group)
        {
            let gate_open = match policy.orbital_gate {
                policy::SymmetryGate::Always => true,
                policy::SymmetryGate::AnyOf {
                    min_nodes,
                    min_depth,
                } => {
                    search.node_count >= u64::from(min_nodes.get())
                        || search.depth >= min_depth.get()
                }
                _ => false,
            };
            if !gate_open {
                if !ran_static_phase {
                    return PropagationOutcome::SkippedGateOrCooldown;
                }
                OrbitalStatus::GateClosed
            } else if self.backoff.should_skip() {
                if !ran_static_phase {
                    return PropagationOutcome::SkippedGateOrCooldown;
                }
                OrbitalStatus::Cooldown
            } else {
                let before = fixings.len();
                if !propagate_orbital_group_masked(
                    group,
                    excluded_gens,
                    bounds,
                    search.branch_path,
                    &mut fixings,
                    frame.clock_mut(),
                ) {
                    return PropagationOutcome::Infeasible;
                }
                let yield_count = fixings.len().saturating_sub(before);
                self.backoff.observe(yield_count, policy);
                if frame.clock_mut().is_frame_expired() {
                    return PropagationOutcome::Stopped { fixings };
                }
                OrbitalStatus::Ran
            }
        } else {
            OrbitalStatus::Disabled
        };

        PropagationOutcome::Propagated {
            fixings,
            orbital_status,
        }
    }

    /// Runs configured symmetry propagation directly against a solver [`kernel::trail::Trail`].
    pub fn propagate_trail(
        &mut self,
        policy: &policy::SymmetryPolicy,
        trail: &mut kernel::trail::Trail,
        branch_path: &[BranchDecision],
        node_count: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> PropagationOutcome {
        if policy.enabled.is_off() || self.is_empty() {
            return PropagationOutcome::Disabled;
        }
        if trail.depth() > 0
            && !trail
                .entries()
                .iter()
                .any(|e| self.active_cols.contains(&e.column))
        {
            return PropagationOutcome::SkippedGateOrCooldown;
        }
        let n = trail.num_cols();
        let mut boxes = Vec::with_capacity(n);
        for slot in 0..n {
            if let Some(cid) = u32::try_from(slot).ok().map(problem::column::Id::new)
                && let Some(cb) = trail.box_of(cid)
            {
                let lo = match cb.lower {
                    domain::Endpoint::Finite(v) => v,
                    domain::Endpoint::Free => -domain::Bounds::LIMIT,
                };
                let hi = match cb.upper {
                    domain::Endpoint::Finite(v) => v,
                    domain::Endpoint::Free => domain::Bounds::LIMIT,
                };
                boxes.push((lo, hi));
            } else {
                boxes.push((0, 0));
            }
        }
        let orig = boxes.clone();
        let outcome = self.propagate_boxes(
            policy,
            &mut boxes,
            BoxSearchContext::new(branch_path, node_count, trail.depth()),
            cancel,
            clock,
        );

        let fixings_slice = match &outcome {
            PropagationOutcome::Propagated { fixings, .. }
            | PropagationOutcome::Stopped { fixings } => fixings.as_slice(),
            PropagationOutcome::Infeasible
            | PropagationOutcome::Disabled
            | PropagationOutcome::SkippedGateOrCooldown => return outcome,
        };

        for f in fixings_slice {
            let cid = problem::column::Id::new(f.column);
            let idx = f.column as usize;
            let (Some(&(old_lo, old_hi)), Some(&(new_lo, new_hi))) =
                (orig.get(idx), boxes.get(idx))
            else {
                continue;
            };
            if new_lo > old_lo {
                let res = trail.propagate(
                    kernel::trail::Literal::lower(cid, new_lo),
                    kernel::trail::TrailReason::Decision,
                );
                if matches!(res, Ok(kernel::trail::TightenOutcome::Conflict)) {
                    return PropagationOutcome::Infeasible;
                }
            }
            if new_hi < old_hi {
                let res = trail.propagate(
                    kernel::trail::Literal::upper(cid, new_hi),
                    kernel::trail::TrailReason::Decision,
                );
                if matches!(res, Ok(kernel::trail::TightenOutcome::Conflict)) {
                    return PropagationOutcome::Infeasible;
                }
            }
        }

        outcome
    }
}

/// Applies exact `S_k` orbitopal fixing rules on binary column bounds `bounds`.
///
/// Returns `false` if a symmetry conflict renders the subproblem infeasible.
#[must_use]
pub fn tighten_orbitope_boxes(
    spec: &orbitope::OrbitopalSpec,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut changed = true;
    while changed {
        changed = false;
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(spec.rows.saturating_mul(spec.cols)).unwrap_or(u64::MAX),
        );

        if spec.staircase_rows > 0
            && !orbitope_fix::propagate_packing_staircase(spec, bounds, fixings, &mut changed)
        {
            return false;
        }

        if !orbitope_fix::propagate_adjacent_columns_lex(spec, bounds, fixings, &mut changed) {
            return false;
        }
    }

    true
}

/// Applies static `Omega`-lex ordering constraints from one factor onto `bounds`.
#[must_use]
pub fn tighten_lex_boxes(
    lex: &factors::LexFactor,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut changed = true;
    while changed {
        changed = false;
        for perm in &lex.generators {
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(lex.omega.len()).unwrap_or(u64::MAX),
            );
            for &col in &lex.omega {
                let img = perm.image_of(col);
                if img == col {
                    continue;
                }
                let (Some(&(lo_a, hi_a)), Some(&(lo_b, hi_b))) =
                    (bounds.get(col as usize), bounds.get(img as usize))
                else {
                    break;
                };
                if lo_a > hi_a || lo_b > hi_b {
                    return false;
                }
                if lex.tau_sign >= 0 {
                    if hi_a < lo_b {
                        return false;
                    }
                    if lo_b > lo_a
                        && !fix_bound(
                            col,
                            lo_b,
                            hi_a,
                            FixingOrigin::StaticLex,
                            bounds,
                            fixings,
                            &mut changed,
                        )
                    {
                        return false;
                    }
                    if hi_a < hi_b
                        && !fix_bound(
                            img,
                            lo_b,
                            hi_a,
                            FixingOrigin::StaticLex,
                            bounds,
                            fixings,
                            &mut changed,
                        )
                    {
                        return false;
                    }
                } else {
                    if lo_a > hi_b {
                        return false;
                    }
                    if hi_b < hi_a
                        && !fix_bound(
                            col,
                            lo_a,
                            hi_b,
                            FixingOrigin::StaticLex,
                            bounds,
                            fixings,
                            &mut changed,
                        )
                    {
                        return false;
                    }
                    if lo_a > lo_b
                        && !fix_bound(
                            img,
                            lo_a,
                            hi_b,
                            FixingOrigin::StaticLex,
                            bounds,
                            fixings,
                            &mut changed,
                        )
                    {
                        return false;
                    }
                }
                let (Some(&(na, nha)), Some(&(nb, nhb))) =
                    (bounds.get(col as usize), bounds.get(img as usize))
                else {
                    break;
                };
                if na == nha && nb == nhb && na == nb {
                    continue;
                }
                break;
            }
        }
    }

    true
}

/// Applies dynamic orbital fixing along `branch_path` using the CSR stabilizer index.
#[must_use]
pub fn propagate_orbital_group(
    group: &factors::OrbitalGroup,
    bounds: &mut [(i64, i64)],
    branch_path: &[BranchDecision],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    propagate_orbital_group_masked(group, None, bounds, branch_path, fixings, clock)
}

fn propagate_orbital_group_masked(
    group: &factors::OrbitalGroup,
    excluded_gens: Option<&[bool]>,
    bounds: &mut [(i64, i64)],
    branch_path: &[BranchDecision],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    if branch_path.is_empty() || group.generators.is_empty() {
        return true;
    }

    let num_gens = group.generators.len();
    let mut gen_active = vec![true; num_gens];
    if let Some(excl) = excluded_gens {
        for (gid, active) in gen_active.iter_mut().enumerate() {
            if excl.get(gid).copied().unwrap_or(false) {
                *active = false;
            }
        }
    }

    let branch_cols: BTreeSet<u32> = branch_path.iter().map(|step| step.column).collect();
    let mut init_scan_ops = 0_u64;
    for (gid, active) in gen_active.iter_mut().enumerate() {
        if !*active {
            continue;
        }
        let (Some(&g_start), Some(&g_end)) = (
            group.gen_offsets.get(gid),
            group.gen_offsets.get(gid.saturating_add(1)),
        ) else {
            continue;
        };
        let Some(moved) = group.gen_moved_cols.get(g_start..g_end) else {
            continue;
        };
        init_scan_ops =
            init_scan_ops.saturating_add(u64::try_from(moved.len()).unwrap_or(u64::MAX));
        let bounds_ok = moved.iter().all(|&(src, dst)| {
            branch_cols.contains(&src)
                || branch_cols.contains(&dst)
                || bounds.get(src as usize) == bounds.get(dst as usize)
        });
        if !bounds_ok {
            *active = false;
        }
    }
    if init_scan_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, init_scan_ops);
    }

    let mut stabilized_set: BTreeMap<u32, i64> = BTreeMap::new();
    let mut visited_cols = vec![false; bounds.len()];
    let mut queue = Vec::new();
    let mut newly_stabilized = Vec::new();
    let mut changed = false;

    for step in branch_path {
        newly_stabilized.clear();
        if step.sibling_explored {
            let target_val = step.branched_val;
            if let Some(&(lo, hi)) = bounds.get(step.column as usize) {
                if lo > hi {
                    return false;
                }
                if !fix_bound(
                    step.column,
                    target_val,
                    target_val,
                    FixingOrigin::DynamicOrbital,
                    bounds,
                    fixings,
                    &mut changed,
                ) {
                    return false;
                }
            }

            let mut scratch = OrbitFixScratch {
                gen_active: &gen_active,
                visited_cols: &mut visited_cols,
                queue: &mut queue,
                bounds,
                fixings,
                changed: &mut changed,
            };
            if !stabilize_and_fix_orbit(group, step.column, target_val, &mut scratch, clock) {
                return false;
            }
            for &member in &queue {
                let m_idx = member as usize;
                if !group.binary_cols.get(m_idx).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(&prev) = stabilized_set.get(&member)
                    && prev != target_val
                {
                    return false;
                }
                if stabilized_set.insert(member, target_val).is_none() {
                    newly_stabilized.push(member);
                }
            }
        }

        // Update stabilizer generators for subsequent deeper decisions `t' > t`:
        // generator `g` remains in the setwise stabilizer of stabilized assignments iff
        // for every moved pair `(c, img)`, any stabilized column `c` only maps into a column
        // fixed to the same stabilized value (and non-branch-path columns preserve bounds).
        if let Some(&prev) = stabilized_set.get(&step.column)
            && prev != step.branched_val
        {
            return false;
        }
        if stabilized_set
            .insert(step.column, step.branched_val)
            .is_none()
        {
            newly_stabilized.push(step.column);
        }

        let mask_ctx = StabilizerMaskCtx {
            group,
            stabilized_set: &stabilized_set,
            branch_cols: &branch_cols,
            bounds,
        };
        for &stab_col in &newly_stabilized {
            update_stabilizer_mask(&mask_ctx, stab_col, &mut gen_active, clock);
        }
    }

    true
}

struct OrbitFixScratch<'a> {
    gen_active: &'a [bool],
    visited_cols: &'a mut [bool],
    queue: &'a mut Vec<u32>,
    bounds: &'a mut [(i64, i64)],
    fixings: &'a mut Vec<SymmetryFixing>,
    changed: &'a mut bool,
}

fn stabilize_and_fix_orbit(
    group: &factors::OrbitalGroup,
    seed: u32,
    target_val: i64,
    scratch: &mut OrbitFixScratch<'_>,
    clock: &mut clock::DetClock,
) -> bool {
    let seed_idx = seed as usize;
    if seed_idx >= scratch.visited_cols.len() {
        return true;
    }
    scratch.queue.clear();
    for flag in scratch.visited_cols.iter_mut() {
        *flag = false;
    }
    if let Some(flag) = scratch.visited_cols.get_mut(seed_idx) {
        *flag = true;
    }
    scratch.queue.push(seed);

    let mut head = 0_usize;
    while let Some(&col) = scratch.queue.get(head) {
        head = head.saturating_add(1);
        let c_idx = col as usize;
        let (Some(&start), Some(&end)) = (
            group.col_gen_offsets.get(c_idx),
            group.col_gen_offsets.get(c_idx.saturating_add(1)),
        ) else {
            continue;
        };
        let Some(gen_slice) = group.col_gen_indices.get(start..end) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(gen_slice.len()).unwrap_or(u64::MAX),
        );
        for &gid in gen_slice {
            if !scratch.gen_active.get(gid).copied().unwrap_or(false) {
                continue;
            }
            let Some(perm) = group.generators.get(gid) else {
                continue;
            };
            let img = perm.image_of(col);
            let img_idx = img as usize;
            if img_idx < scratch.visited_cols.len()
                && !scratch.visited_cols.get(img_idx).copied().unwrap_or(true)
            {
                if let Some(flag) = scratch.visited_cols.get_mut(img_idx) {
                    *flag = true;
                }
                scratch.queue.push(img);
            }
        }
    }

    for &member in scratch.queue.iter() {
        let m_idx = member as usize;
        if !group.binary_cols.get(m_idx).copied().unwrap_or(false) {
            continue;
        }
        if !fix_bound(
            member,
            target_val,
            target_val,
            FixingOrigin::DynamicOrbital,
            scratch.bounds,
            scratch.fixings,
            scratch.changed,
        ) {
            return false;
        }
    }

    true
}

struct StabilizerMaskCtx<'a> {
    group: &'a factors::OrbitalGroup,
    stabilized_set: &'a BTreeMap<u32, i64>,
    branch_cols: &'a BTreeSet<u32>,
    bounds: &'a [(i64, i64)],
}

fn update_stabilizer_mask(
    ctx: &StabilizerMaskCtx<'_>,
    col: u32,
    gen_active: &mut [bool],
    clock: &mut clock::DetClock,
) {
    let c_idx = col as usize;
    let (Some(&start), Some(&end)) = (
        ctx.group.col_gen_offsets.get(c_idx),
        ctx.group.col_gen_offsets.get(c_idx.saturating_add(1)),
    ) else {
        return;
    };
    let Some(gen_slice) = ctx.group.col_gen_indices.get(start..end) else {
        return;
    };
    clock.record(
        clock::CounterFamily::Propagation,
        u64::try_from(gen_slice.len()).unwrap_or(u64::MAX),
    );
    for &gid in gen_slice {
        if !gen_active.get(gid).copied().unwrap_or(false) {
            continue;
        }
        let Some(&g_start) = ctx.group.gen_offsets.get(gid) else {
            continue;
        };
        let Some(&g_end) = ctx.group.gen_offsets.get(gid.saturating_add(1)) else {
            continue;
        };
        let Some(moved) = ctx.group.gen_moved_cols.get(g_start..g_end) else {
            continue;
        };
        // Setwise stabilizer check over stabilized set and non-branch-path bounds: every
        // moved pair must map stabilized members to the same stabilized value and preserve
        // bounds on columns outside the branch path.
        let preserves = moved.iter().all(|&(src, dst)| {
            let val_src = ctx.stabilized_set.get(&src);
            let val_dst = ctx.stabilized_set.get(&dst);
            if val_src.is_some() || val_dst.is_some() {
                val_src == val_dst
            } else if !ctx.branch_cols.contains(&src) && !ctx.branch_cols.contains(&dst) {
                ctx.bounds.get(src as usize) == ctx.bounds.get(dst as usize)
            } else {
                true
            }
        });
        if !preserves && let Some(flag) = gen_active.get_mut(gid) {
            *flag = false;
        }
    }
}

pub(super) fn fix_bound(
    col: u32,
    new_lo: i64,
    new_hi: i64,
    origin: FixingOrigin,
    bounds: &mut [(i64, i64)],
    fixings: &mut Vec<SymmetryFixing>,
    changed: &mut bool,
) -> bool {
    let Some(entry) = bounds.get_mut(col as usize) else {
        return true;
    };
    let merged_lo = entry.0.max(new_lo);
    let merged_hi = entry.1.min(new_hi);
    if merged_lo > merged_hi {
        return false;
    }
    if merged_lo > entry.0 || merged_hi < entry.1 {
        *entry = (merged_lo, merged_hi);
        *changed = true;
        fixings.push(SymmetryFixing {
            column: col,
            new_lower: merged_lo,
            new_upper: merged_hi,
            origin,
        });
    }

    true
}
