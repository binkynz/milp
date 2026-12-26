//! Runtime execution of symmetry propagation over domain boxes and solver trails.

use milp_core::{clock, domain, invariant, problem};
use milp_model::{kernel, policy};

use crate::{factors, util};

impl super::SymmetryPropagator {
    /// Runs configured symmetry propagation over caller-provided integer box slice `bounds`.
    pub fn propagate_boxes(
        &mut self,
        policy: &policy::SymmetryPolicy,
        bounds: &mut [(i64, i64)],
        search: super::BoxSearchContext<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> super::PropagationOutcome {
        if policy.enabled.is_off() || self.is_empty() {
            return super::PropagationOutcome::Disabled;
        }

        let mut frame = clock.push_frame(policy.detection_budget.as_cap());
        let mut fixings = Vec::new();
        let mut ran_static_phase = false;

        if policy.orbitopal.is_on() && !self.orbitopes.is_empty() {
            ran_static_phase = true;
            if let Some(early) =
                self.run_orbitopal_phase(bounds, &mut fixings, cancel, frame.clock_mut())
            {
                return early;
            }
        }

        for col in self.scratch.active_lex_dirty.drain(..) {
            if let Some(flag) = self.scratch.active_lex_mask.get_mut(col as usize) {
                *flag = false;
            }
        }
        if policy.lex == policy::LexMode::Full && !self.structure.lex_factors.is_empty() {
            ran_static_phase = true;
            if let Some(early) =
                self.run_lex_phase(policy, bounds, &mut fixings, cancel, frame.clock_mut())
            {
                return early;
            }
        }

        let orbital_status = match self.run_orbital_phase(
            bounds,
            &mut fixings,
            OrbitalPhaseInput {
                policy,
                search,
                ran_static_phase,
                cancel,
            },
            frame.clock_mut(),
        ) {
            Ok(status) => status,
            Err(early) => return early,
        };

        super::PropagationOutcome::Propagated {
            fixings,
            orbital_status,
        }
    }

    fn run_orbitopal_phase(
        &self,
        bounds: &mut [(i64, i64)],
        fixings: &mut Vec<super::SymmetryFixing>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<super::PropagationOutcome> {
        for spec in &self.orbitopes {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Some(super::PropagationOutcome::Stopped {
                    fixings: std::mem::take(fixings),
                });
            }
            if !super::tighten_orbitope_boxes(spec, bounds, fixings, clock) {
                return Some(super::PropagationOutcome::Infeasible);
            }
        }
        None
    }

    fn run_lex_phase(
        &mut self,
        policy: &policy::SymmetryPolicy,
        bounds: &mut [(i64, i64)],
        fixings: &mut Vec<super::SymmetryFixing>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Option<super::PropagationOutcome> {
        for lex in &self.structure.lex_factors {
            if util::lex_factor_covered(
                lex,
                &self.orbitopes,
                policy.orbitopal.is_on(),
                self.enforced_lex_pairs(policy),
            ) {
                continue;
            }
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Some(super::PropagationOutcome::Stopped {
                    fixings: std::mem::take(fixings),
                });
            }
            if !super::tighten_lex_boxes(lex, bounds, fixings, clock) {
                return Some(super::PropagationOutcome::Infeasible);
            }
            if policy.orbital.is_on() {
                let mask = &mut self.scratch.active_lex_mask;
                let dirty = &mut self.scratch.active_lex_dirty;
                for &col in &lex.omega {
                    mark_lex_col(mask, dirty, col);
                }
                for perm in &lex.generators {
                    for &(col, img) in &perm.support {
                        mark_lex_col(mask, dirty, col);
                        mark_lex_col(mask, dirty, img);
                    }
                }
            }
        }
        None
    }

    fn run_orbital_phase(
        &mut self,
        bounds: &mut [(i64, i64)],
        fixings: &mut Vec<super::SymmetryFixing>,
        input: OrbitalPhaseInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::OrbitalStatus, super::PropagationOutcome> {
        let OrbitalPhaseInput {
            policy,
            search,
            ran_static_phase,
            cancel,
        } = input;
        let no_lex_pairs = self.enforced_lex_pairs(policy).is_empty();
        let base_excluded = match (policy.orbitopal.is_on(), no_lex_pairs) {
            (true, true) => Some(self.orbitope_gen_covered.as_slice()),
            (false, true) => None,
            (false, false) => Some(self.static_lex_gen_covered.as_slice()),
            (true, false) => Some(self.combined_gen_covered.as_slice()),
        };
        let has_lex_excl =
            !self.scratch.active_lex_dirty.is_empty() && self.structure.orbital_group.is_some();
        if has_lex_excl && let Some(group) = &self.structure.orbital_group {
            build_lex_excluded_mask(
                group,
                base_excluded,
                &self.scratch.active_lex_mask,
                &mut self.scratch.lex_excluded_buf,
                clock,
            );
        }
        let excluded_gens = if has_lex_excl {
            Some(self.scratch.lex_excluded_buf.as_slice())
        } else {
            base_excluded
        };

        if !policy.orbital.is_on() {
            return Ok(super::OrbitalStatus::Disabled);
        }
        let Some(group) = &self.structure.orbital_group else {
            return Ok(super::OrbitalStatus::Disabled);
        };
        if !has_uncovered_orbital_gens(group, excluded_gens) {
            return Ok(super::OrbitalStatus::Disabled);
        }

        if !orbital_gate_open(policy, group, search) {
            if !ran_static_phase {
                return Err(super::PropagationOutcome::SkippedGateOrCooldown);
            }
            return Ok(super::OrbitalStatus::GateClosed);
        }
        if self.backoff.should_skip() {
            if !ran_static_phase {
                return Err(super::PropagationOutcome::SkippedGateOrCooldown);
            }
            return Ok(super::OrbitalStatus::Cooldown);
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Err(super::PropagationOutcome::Stopped {
                fixings: std::mem::take(fixings),
            });
        }
        let before = fixings.len();
        if !super::orbital::propagate_orbital_group_masked_with_scratch(
            group,
            excluded_gens,
            bounds,
            search.branch_path,
            fixings,
            &mut self.scratch.orbital,
            clock,
        ) {
            return Err(super::PropagationOutcome::Infeasible);
        }
        let yield_count = fixings.len().saturating_sub(before);
        self.backoff.observe(yield_count, policy);
        if clock.is_frame_expired() {
            return Err(super::PropagationOutcome::Stopped {
                fixings: std::mem::take(fixings),
            });
        }
        Ok(super::OrbitalStatus::Ran)
    }

    /// Runs configured symmetry propagation directly against a solver [`kernel::trail::Trail`].
    pub fn propagate_trail(
        &mut self,
        policy: &policy::SymmetryPolicy,
        trail: &mut kernel::trail::Trail,
        branch_path: &[super::BranchDecision],
        node_count: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> super::PropagationOutcome {
        if policy.enabled.is_off() || self.is_empty() {
            return super::PropagationOutcome::Disabled;
        }
        let static_phase = (policy.orbitopal.is_on() && !self.orbitopes.is_empty())
            || (policy.lex == policy::LexMode::Full && !self.structure.lex_factors.is_empty());
        if !static_phase
            && !self
                .structure
                .orbital_group
                .as_ref()
                .is_some_and(|group| has_explored_sibling(group, branch_path))
        {
            return super::PropagationOutcome::SkippedGateOrCooldown;
        }
        if trail.depth() > 0
            && !trail.entries().iter().any(|e| {
                self.active_cols
                    .get(e.column.slot())
                    .copied()
                    .unwrap_or(false)
            })
        {
            return super::PropagationOutcome::SkippedGateOrCooldown;
        }

        let n = trail.num_cols();
        let mut boxes = std::mem::take(&mut self.scratch.trail_boxes);
        let mut orig = std::mem::take(&mut self.scratch.trail_orig);
        boxes.clear();
        boxes.reserve(n);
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
        orig.clear();
        orig.extend_from_slice(&boxes);

        let outcome = self.propagate_boxes(
            policy,
            &mut boxes,
            super::BoxSearchContext::new(branch_path, node_count, trail.depth()),
            cancel,
            clock,
        );
        let result = apply_trail_fixings(trail, &orig, &boxes, outcome);
        self.scratch.trail_boxes = boxes;
        self.scratch.trail_orig = orig;

        result
    }
}

struct OrbitalPhaseInput<'a> {
    policy: &'a policy::SymmetryPolicy,
    search: super::BoxSearchContext<'a>,
    ran_static_phase: bool,
    cancel: Option<&'a clock::CancelToken>,
}

fn mark_lex_col(mask: &mut Vec<bool>, dirty: &mut Vec<u32>, col: u32) {
    let idx = col as usize;
    if idx >= mask.len() {
        mask.resize(idx.saturating_add(1), false);
    }
    if let Some(flag) = mask.get_mut(idx)
        && !*flag
    {
        *flag = true;
        dirty.push(col);
    }
}

fn build_lex_excluded_mask(
    group: &factors::OrbitalGroup,
    base_excluded: Option<&[bool]>,
    active_lex_mask: &[bool],
    out: &mut Vec<bool>,
    clock: &mut clock::DetClock,
) {
    let num_gens = group.generators.len();
    out.clear();
    match base_excluded {
        Some(base) => {
            if base.len() >= num_gens {
                out.extend_from_slice(base.get(..num_gens).unwrap_or(&[]));
            } else {
                out.extend_from_slice(base);
                out.resize(num_gens, false);
            }
        }
        None => out.resize(num_gens, false),
    }

    let mut scan_ops = 0_u64;
    for (perm, flag) in group.generators.iter().zip(out.iter_mut()) {
        if *flag {
            continue;
        }
        scan_ops =
            scan_ops.saturating_add(u64::try_from(perm.support.len()).unwrap_or(u64::MAX).max(1));
        if perm.support.iter().any(|&(col, img)| {
            active_lex_mask.get(col as usize).copied().unwrap_or(false)
                || active_lex_mask.get(img as usize).copied().unwrap_or(false)
        }) {
            *flag = true;
        }
    }
    if scan_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, scan_ops);
    }
}

/// Whether some binary decision on `branch_path` has a closed sibling. Orbital fixing copies only
/// such decisions across their orbits, so any other path yields nothing.
fn has_explored_sibling(
    group: &factors::OrbitalGroup,
    branch_path: &[super::BranchDecision],
) -> bool {
    branch_path.iter().any(|step| {
        step.sibling_explored
            && group
                .binary_cols
                .get(step.column.slot())
                .copied()
                .unwrap_or(false)
    })
}

fn orbital_gate_open(
    policy: &policy::SymmetryPolicy,
    group: &factors::OrbitalGroup,
    search: super::BoxSearchContext<'_>,
) -> bool {
    let threshold_met = match policy.orbital_gate {
        policy::SymmetryGate::Always => true,
        policy::SymmetryGate::AnyOf {
            min_nodes,
            min_depth,
        } => search.node_count >= u64::from(min_nodes.get()) || search.depth >= min_depth.get(),
        // Fail-closed for any future `#[non_exhaustive]` `SymmetryGate` variant.
        _ => false,
    };
    threshold_met && has_explored_sibling(group, search.branch_path)
}

fn has_uncovered_orbital_gens(
    group: &factors::OrbitalGroup,
    excluded_gens: Option<&[bool]>,
) -> bool {
    let num_gens = group.generators.len();
    if let Some(excl) = excluded_gens {
        if excl.len() < num_gens {
            return true;
        }
        excl.iter().take(num_gens).any(|&is_excl| !is_excl)
    } else {
        num_gens > 0
    }
}

fn apply_trail_fixings(
    trail: &mut kernel::trail::Trail,
    orig: &[(i64, i64)],
    boxes: &[(i64, i64)],
    outcome: super::PropagationOutcome,
) -> super::PropagationOutcome {
    let fixings_slice = match &outcome {
        super::PropagationOutcome::Propagated { fixings, .. }
        | super::PropagationOutcome::Stopped { fixings } => fixings.as_slice(),
        super::PropagationOutcome::Infeasible
        | super::PropagationOutcome::Disabled
        | super::PropagationOutcome::SkippedGateOrCooldown
        | super::PropagationOutcome::Invariant(_) => return outcome,
    };

    let mark = trail.mark();
    for f in fixings_slice {
        let cid = f.column;
        let idx = cid.slot();
        let (Some(&(old_lo, old_hi)), Some(&(new_lo, new_hi))) = (orig.get(idx), boxes.get(idx))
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
            if matches!(early, super::PropagationOutcome::Invariant(_)) {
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
            if matches!(early, super::PropagationOutcome::Invariant(_)) {
                trail.rollback_to(mark);
            }
            return early;
        }
    }

    outcome
}

fn apply_trail_bound(
    trail: &mut kernel::trail::Trail,
    literal: kernel::trail::Literal,
    site: &'static &'static str,
) -> Option<super::PropagationOutcome> {
    match trail.propagate(literal, kernel::trail::TrailReason::Symmetry) {
        Ok(kernel::trail::TightenOutcome::Conflict) => Some(super::PropagationOutcome::Infeasible),
        Ok(kernel::trail::TightenOutcome::Unchanged | kernel::trail::TightenOutcome::Tightened) => {
            None
        }
        Err(_) => Some(super::PropagationOutcome::Invariant(invariant::Error::new(
            site,
        ))),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::{kernel, policy};

    use crate::verify;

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
            Some(super::super::PropagationOutcome::Invariant(err)) => {
                assert_eq!(err.at(), *site);
            }
            other => panic!("expected Invariant outcome, got {other:?}"),
        }
    }

    #[test]
    fn active_lex_dirty_drains_after_early_infeasible_and_trail_buffers_reuse() {
        let mut b = problem::builder::Builder::new();
        for _ in 0..6 {
            b.add_binary().expect("bin");
        }
        let prob = b.build().expect("prob");
        // Two disjoint Z_3 cyclic shifts: neither orbitope extraction nor static_lex_pairs
        // absorbs cyclic Z_3 (no transpositions), so both stay in lex_factors and orbital_group.
        let gens = vec![
            verify::Permutation {
                support: vec![(0, 1), (1, 2), (2, 0)],
            },
            verify::Permutation {
                support: vec![(3, 4), (4, 5), (5, 3)],
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut prop = super::super::SymmetryPropagator::from_generators(&prob, &gens, &mut clk);
        assert!(prop.orbitopes.is_empty());
        assert!(prop.static_lex_pairs().is_empty());

        let mut pol = policy::SymmetryPolicy::default();
        pol.enabled = policy::Switch::On;
        pol.orbitopal = policy::Switch::Off;
        pol.lex = policy::LexMode::Full;
        pol.orbital = policy::Switch::On;
        pol.orbital_gate = policy::SymmetryGate::Always;

        // First call marks lex columns for {0, 1, 2} dirty and hits Infeasible on {3, 4, 5}.
        let mut bounds_infeas = vec![(0_i64, 1_i64), (0, 1), (0, 1), (0, 0), (1, 1), (0, 1)];
        let out_infeas = prop.propagate_boxes(
            &pol,
            &mut bounds_infeas,
            super::super::BoxSearchContext::root(),
            None,
            &mut clk,
        );
        assert!(matches!(
            out_infeas,
            super::super::PropagationOutcome::Infeasible
        ));
        assert!(!prop.scratch.active_lex_dirty.is_empty());

        // Second call disables lex and enables orbital only: dirty lex mask must be drained so
        // dynamic orbital fixing on {0, 1, 2} still runs and fixes cols 1 and 2 to 0.
        pol.lex = policy::LexMode::Off;
        let mut bounds_orb = vec![(0_i64, 0_i64), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)];
        let branch = [super::super::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        }];
        let out_orb = prop.propagate_boxes(
            &pol,
            &mut bounds_orb,
            super::super::BoxSearchContext::new(&branch, 1, 1),
            None,
            &mut clk,
        );
        assert!(matches!(
            out_orb,
            super::super::PropagationOutcome::Propagated {
                orbital_status: super::super::OrbitalStatus::Ran,
                ..
            }
        ));
        assert_eq!(bounds_orb.get(1), Some(&(0, 0)));
        assert_eq!(bounds_orb.get(2), Some(&(0, 0)));
        assert!(prop.scratch.active_lex_dirty.is_empty());

        // Consecutive propagate_trail calls reuse trail_boxes/trail_orig cleanly.
        let km = kernel::model::Model::from_problem(&prob).expect("km");
        let mut trail1 = kernel::trail::Trail::from_model(&km);
        assert!(matches!(
            trail1.push_decision(kernel::trail::Literal::upper(
                problem::column::Id::new(0),
                0
            )),
            Ok(kernel::trail::TightenOutcome::Tightened)
        ));
        let out_t1 = prop.propagate_trail(&pol, &mut trail1, &branch, 1, None, &mut clk);
        assert!(matches!(
            out_t1,
            super::super::PropagationOutcome::Propagated { .. }
        ));
        let saved_box_cap = prop.scratch.trail_boxes.capacity();
        assert!(saved_box_cap >= 6);

        let mut trail2 = kernel::trail::Trail::from_model(&km);
        assert!(matches!(
            trail2.push_decision(kernel::trail::Literal::upper(
                problem::column::Id::new(0),
                0
            )),
            Ok(kernel::trail::TightenOutcome::Tightened)
        ));
        let out_t2 = prop.propagate_trail(&pol, &mut trail2, &branch, 2, None, &mut clk);
        assert!(matches!(
            out_t2,
            super::super::PropagationOutcome::Propagated { .. }
        ));
        assert_eq!(prop.scratch.trail_boxes.capacity(), saved_box_cap);
        assert_eq!(
            trail1.box_of(problem::column::Id::new(1)),
            trail2.box_of(problem::column::Id::new(1))
        );
        assert_eq!(
            trail1.box_of(problem::column::Id::new(2)),
            trail2.box_of(problem::column::Id::new(2))
        );
    }
}
