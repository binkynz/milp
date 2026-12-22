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

mod orbital;
mod static_rules;

use std::collections::BTreeSet;

use milp_core::{clock, domain, invariant, problem};
use milp_model::kernel;
use milp_model::policy;

pub use self::orbital::propagate_orbital_group;
pub use self::static_rules::{tighten_lex_boxes, tighten_orbitope_boxes};
use super::{factors, orbitope, util, verify};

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
    /// Internal invariant failure reported by the solver trail.
    Invariant(invariant::Error),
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
            for &(col, img) in group.gen_moved_cols() {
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

        let mut active_lex_cols = BTreeSet::new();
        if policy.lex.is_on() && !self.structure.lex_factors.is_empty() {
            ran_static_phase = true;
            for lex in &self.structure.lex_factors {
                if util::lex_factor_covered(
                    lex,
                    &self.orbitopes,
                    policy.orbitopal.is_on(),
                    &self.static_lex_pairs,
                ) {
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
                if policy.orbital.is_on() {
                    active_lex_cols.extend(lex.omega.iter().copied());
                    for perm in &lex.generators {
                        for &(col, img) in &perm.support {
                            active_lex_cols.insert(col);
                            active_lex_cols.insert(img);
                        }
                    }
                }
            }
        }
        if infeasible {
            return PropagationOutcome::Infeasible;
        }
        if stopped {
            return PropagationOutcome::Stopped { fixings };
        }

        let base_excluded = match (policy.orbitopal.is_on(), self.static_lex_pairs.is_empty()) {
            (true, true) => Some(self.orbitope_gen_covered.as_slice()),
            (false, true) => None,
            (false, false) => Some(self.static_lex_gen_covered.as_slice()),
            (true, false) => Some(self.combined_gen_covered.as_slice()),
        };
        let lex_excluded_buf = if !active_lex_cols.is_empty()
            && let Some(group) = &self.structure.orbital_group
        {
            let mut mask: Vec<bool> = match base_excluded {
                Some(base) => (0..group.generators.len())
                    .map(|gid| base.get(gid).copied().unwrap_or(false))
                    .collect(),
                None => vec![false; group.generators.len()],
            };
            let mut scan_ops = 0_u64;
            for (gid, perm) in group.generators.iter().enumerate() {
                if mask.get(gid).copied().unwrap_or(true) {
                    continue;
                }
                scan_ops = scan_ops
                    .saturating_add(u64::try_from(perm.support.len()).unwrap_or(u64::MAX).max(1));
                if perm.support.iter().any(|&(col, img)| {
                    active_lex_cols.contains(&col) || active_lex_cols.contains(&img)
                }) && let Some(flag) = mask.get_mut(gid)
                {
                    *flag = true;
                }
            }
            if scan_ops > 0 {
                frame
                    .clock_mut()
                    .record(clock::CounterFamily::Propagation, scan_ops);
            }
            Some(mask)
        } else {
            None
        };
        let excluded_gens = lex_excluded_buf.as_deref().or(base_excluded);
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
                // Fail-closed for any future `#[non_exhaustive]` `SymmetryGate` variant.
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
                if clock::CancelToken::any_cancelled(cancel) || frame.clock_mut().is_frame_expired()
                {
                    return PropagationOutcome::Stopped { fixings };
                }
                let before = fixings.len();
                if !orbital::propagate_orbital_group_masked(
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
            | PropagationOutcome::SkippedGateOrCooldown
            | PropagationOutcome::Invariant(_) => return outcome,
        };

        let mark = trail.mark();
        for f in fixings_slice {
            let cid = problem::column::Id::new(f.column);
            let idx = f.column as usize;
            let (Some(&(old_lo, old_hi)), Some(&(new_lo, new_hi))) =
                (orig.get(idx), boxes.get(idx))
            else {
                continue;
            };
            if new_lo > old_lo
                && let Some(early) = apply_trail_bound(
                    trail,
                    kernel::trail::Literal::lower(cid, new_lo),
                    &"milp_sym::propagate::propagate_trail::lower",
                )
            {
                if matches!(early, PropagationOutcome::Invariant(_)) {
                    trail.rollback_to(mark);
                }
                return early;
            }
            if new_hi < old_hi
                && let Some(early) = apply_trail_bound(
                    trail,
                    kernel::trail::Literal::upper(cid, new_hi),
                    &"milp_sym::propagate::propagate_trail::upper",
                )
            {
                if matches!(early, PropagationOutcome::Invariant(_)) {
                    trail.rollback_to(mark);
                }
                return early;
            }
        }

        outcome
    }
}

fn apply_trail_bound(
    trail: &mut kernel::trail::Trail,
    literal: kernel::trail::Literal,
    site: &'static &'static str,
) -> Option<PropagationOutcome> {
    match trail.propagate(literal, kernel::trail::TrailReason::Symmetry) {
        Ok(kernel::trail::TightenOutcome::Conflict) => Some(PropagationOutcome::Infeasible),
        Ok(kernel::trail::TightenOutcome::Unchanged | kernel::trail::TightenOutcome::Tightened) => {
            None
        }
        Err(_) => Some(PropagationOutcome::Invariant(invariant::Error::new(site))),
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::{kernel, policy};

    use crate::{factors, graph, verify};

    #[test]
    fn backoff_cooldown_and_fix_bound_tighten_consistently() {
        let pol = policy::SymmetryPolicy::default();
        let trigger = pol.backoff_trigger_rounds.get();
        let mut bo = super::SymmetryBackoff::new();
        assert!(!bo.should_skip());
        for _ in 0..trigger {
            bo.observe(0, &pol);
        }
        assert!(bo.should_skip() || pol.backoff_base_calls.get() == 0);
        bo.observe(1, &pol);
        assert!(!bo.should_skip());

        let mut bounds = vec![(0_i64, 1_i64)];
        let mut fixings: Vec<super::SymmetryFixing> = Vec::new();
        let mut changed = false;
        assert!(super::fix_bound(
            0,
            1,
            1,
            super::FixingOrigin::StaticLex,
            &mut bounds,
            &mut fixings,
            &mut changed,
        ));
        assert!(changed);
        assert_eq!(bounds.first(), Some(&(1, 1)));
        assert_eq!(fixings.len(), 1);
        assert!(!super::fix_bound(
            0,
            0,
            0,
            super::FixingOrigin::StaticLex,
            &mut bounds,
            &mut fixings,
            &mut changed,
        ));
        let root = super::BoxSearchContext::root();
        assert_eq!(root.depth, 0);
        assert_eq!(root.node_count, 0);
    }

    fn cyclic_four_bin_problem() -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..4)
            .map(|_| {
                b.add_column(problem::column::Column::binary().expect("bin"))
                    .expect("col")
            })
            .collect();
        for i in 0..4_usize {
            let next = (i + 1) % 4;
            let (Some(&ci), Some(&cn)) = (x.get(i), x.get(next)) else {
                continue;
            };
            b.add_linear_domain(
                vec![(ci, 1), (cn, 2)],
                domain::Range::between(0, 3).expect("range"),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap_or(0),
                )),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            x.iter().map(|&c| (c, 1)),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        b.build().expect("prob")
    }

    #[test]
    fn apply_trail_bound_propagates_invariant_error_instead_of_dropping() {
        let prob = cyclic_four_bin_problem();
        let km = kernel::model::Model::from_problem(&prob).expect("km");
        let mut trail = kernel::trail::Trail::from_model(&km);
        let invalid = kernel::trail::Literal::lower(problem::column::Id::new(99), 1);
        let site = &"milp_sym::propagate::propagate_trail::lower";
        match super::apply_trail_bound(&mut trail, invalid, site) {
            Some(super::PropagationOutcome::Invariant(err)) => {
                assert_eq!(err.at(), *site);
            }
            other => panic!("expected Invariant outcome, got {other:?}"),
        }
    }

    #[test]
    fn propagate_trail_stamps_symmetry_reason_not_decision() {
        let prob = cyclic_four_bin_problem();
        let km = kernel::model::Model::from_problem(&prob).expect("km");
        let x0 = problem::column::Id::new(0);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let rot = verify::Permutation::from_dense(&[1, 2, 3, 0]);
        let verifier = verify::AutomorphismVerifier::from_problem(
            &prob,
            graph::DetectionContext::default(),
            &mut clk,
        )
        .expect("verifier");
        assert!(verifier.verify(&rot, &mut clk));
        let mut prop = super::SymmetryPropagator::from_generators(&prob, &[rot], &mut clk);

        let mut trail = kernel::trail::Trail::from_model(&km);
        let branch_val = match prop.structure.lex_factors.first().map(|lex| lex.tau_sign) {
            Some(factors::OrbitalDirection::Lower) => 1_i64,
            _ => 0_i64,
        };
        let lit = if branch_val == 0 {
            kernel::trail::Literal::upper(x0, 0)
        } else {
            kernel::trail::Literal::lower(x0, 1)
        };
        assert!(matches!(
            trail.push_decision(lit),
            Ok(kernel::trail::TightenOutcome::Tightened)
        ));
        let before_len = trail.len();

        let mut pol = policy::SymmetryPolicy::default();
        pol.enabled = policy::Switch::On;
        pol.lex = policy::Switch::On;
        pol.orbital = policy::Switch::Off;
        let branch = [super::BranchDecision {
            column: 0,
            branched_val: branch_val,
            sibling_explored: false,
        }];
        let out = prop.propagate_trail(&pol, &mut trail, &branch, 1, None, &mut clk);
        assert!(matches!(out, super::PropagationOutcome::Propagated { .. }));

        let added = trail.entries().get(before_len..).unwrap_or(&[]);
        assert!(
            !added.is_empty(),
            "expected symmetry propagation entry on trail"
        );
        for entry in added {
            assert_eq!(entry.reason, kernel::trail::TrailReason::Symmetry);
            assert_ne!(entry.reason, kernel::trail::TrailReason::Decision);
        }
    }
}
