//! Symmetry detection and symmetry-breaking propagation.
//!
//! Computes exact bipartite colored graph automorphisms over
//! [`milp_core::problem::Problem`] (supporting linear constraints, native
//! indicators, native cardinalities, objective tiers, and tie coordinates),
//! verifies every candidate generator without approximation tolerances, and
//! compiles orbitopal, static `Omega`-lex, and dynamic orbital domain
//! propagators driven by [`crate::policy::SymmetryPolicy`].
//!
//! # References
//!
//! - Brendan D. McKay and Adolfo Piperno (2014). Practical graph isomorphism, II.
//!   Journal of Symbolic Computation 60:94-112.
//! - Volker Kaibel, Matthias Peinhardt, and Marc E. Pfetsch (2011). Orbitopal fixing.
//!   Discrete Optimization 8(4):595-610.
//! - Marc E. Pfetsch and Thomas Rehn (2019). A computational comparison of
//!   symmetry handling methods for mixed integer programs. Mathematical
//!   Programming Computation 11:37-93.

pub mod factors;
pub mod graph;
pub mod orbitope;
pub(crate) mod orbitope_fix;
pub mod propagate;
pub mod refine;
pub mod search;
pub mod verify;

use milp_core::{clock, problem, space};

use crate::policy;

/// Summary configuration binding symmetry breaking to [`policy::SymmetryPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SymmetryContext {
    /// Active symmetry-breaking policy.
    pub policy: policy::SymmetryPolicy,
}

/// Complete symmetry analysis result produced from one problem and policy.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SymmetryDetection {
    /// Verified non-trivial group generators.
    pub generators: Vec<verify::Permutation>,
    /// Extracted orbitope, `Omega`-lex, and dynamic orbital propagators.
    pub propagator: propagate::SymmetryPropagator,
    /// Number of backtracking search nodes visited during detection.
    pub nodes_visited: usize,
    /// Number of candidate permutations verified against exact constraints.
    pub candidates_checked: usize,
    /// Deterministic termination reason of the automorphism search.
    pub stop_reason: search::SearchStopReason,
}

/// Symmetry subsystem failure.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SymmetryError {
    /// Exact colored graph construction failed due to model overflow.
    #[error("symmetry graph build failed: {0}")]
    Graph(#[from] graph::GraphError),
}

impl SymmetryContext {
    /// Creates a [`SymmetryContext`] wrapping `policy`.
    #[must_use]
    pub const fn new(policy: policy::SymmetryPolicy) -> Self {
        Self { policy }
    }

    /// Detects exact column automorphisms and compiles symmetry propagators for `problem`.
    pub fn detect(
        &self,
        problem: &problem::Problem,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        tie_action: graph::TieAction,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<SymmetryDetection, SymmetryError> {
        detect_symmetries(
            problem,
            self.policy,
            graph::DetectionContext {
                hold_lowering,
                tie_action,
            },
            cancel,
            clock,
        )
    }
}

/// Detects exact column symmetries of `problem` under `policy` and `ctx`,
/// compilation metered deterministically on `clock`.
pub fn detect_symmetries(
    problem: &problem::Problem,
    policy: policy::SymmetryPolicy,
    ctx: graph::DetectionContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<SymmetryDetection, SymmetryError> {
    if policy.enabled.is_off() || problem.columns().len() < 2 {
        return Ok(SymmetryDetection {
            generators: Vec::new(),
            propagator: propagate::SymmetryPropagator::from_generators(problem, &[], clock),
            nodes_visited: 0,
            candidates_checked: 0,
            stop_reason: search::SearchStopReason::TrivialNoSymmetry,
        });
    }

    let sym_graph = graph::SymGraph::from_problem(problem, ctx, clock)?;
    let verifier = verify::AutomorphismVerifier::from_problem(problem, ctx);
    let limits = search::SearchLimits {
        max_nodes: policy.detection_nodes.as_usize(),
        max_generators: policy.max_generators.as_usize(),
        budget: policy.detection_budget.as_cap(),
    };
    let search_res = search::discover_generators(&sym_graph, &verifier, limits, cancel, clock);
    let propagator =
        propagate::SymmetryPropagator::from_generators(problem, &search_res.generators, clock);

    Ok(SymmetryDetection {
        generators: search_res.generators,
        propagator,
        nodes_visited: search_res.nodes_visited,
        candidates_checked: search_res.candidates_checked,
        stop_reason: search_res.stop_reason,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, exec, problem};
    use milp_exact::number;

    use super::{factors, graph, orbitope, propagate, verify};
    use crate::{
        policy,
        search::{self, SolveDriver as _},
    };

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn detects_symmetric_matrix_and_fixes_orbitope_staircase() {
        let mut b = problem::builder::Builder::new();
        let x00 = b.add_binary().unwrap();
        let x01 = b.add_binary().unwrap();
        let x02 = b.add_binary().unwrap();
        let x10 = b.add_binary().unwrap();
        let x11 = b.add_binary().unwrap();
        let x12 = b.add_binary().unwrap();

        b.add_linear_domain(
            vec![(x00, 1), (x01, 1), (x02, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x10, 1), (x11, 1), (x12, 1)],
            domain::Range::AtMost(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .unwrap();
        // Couple columns `(x0j, x1j)` for j = 0..3 so only simultaneous column swaps are symmetric.
        for (tag, (a, c)) in [(x00, x10), (x01, x11), (x02, x12)].into_iter().enumerate() {
            b.add_linear_domain(
                vec![(a, 1), (c, 1)],
                domain::Range::AtMost(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(2 + tag).unwrap(),
                )),
            )
            .unwrap();
        }
        b.objective(vec![
            (x00, 1),
            (x01, 1),
            (x02, 1),
            (x10, 2),
            (x11, 2),
            (x12, 2),
        ])
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut det = super::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();

        assert!(!det.generators.is_empty());
        assert_eq!(det.propagator.orbitopes.len(), 1);
        let orb = det.propagator.orbitopes.first().unwrap();
        assert_eq!(orb.rows, 2);
        assert_eq!(orb.cols, 3);
        assert_eq!(orb.kind, orbitope::OrbitopeKind::Packing);

        let mut boxes = vec![(0_i64, 1_i64); 6];
        let out = det.propagator.propagate_boxes(
            &policy::SymmetryPolicy::default(),
            &mut boxes,
            propagate::BoxSearchContext::root(),
            None,
            &mut clk,
        );
        assert!(matches!(
            out,
            propagate::PropagationOutcome::Propagated { .. }
        ));
        // Upper triangle of row 0 cols 1..3 must be forced to 0 under packing orbitope staircase!
        assert_eq!(boxes.get(x01.slot()).copied(), Some((0, 0)));
        assert_eq!(boxes.get(x02.slot()).copied(), Some((0, 0)));
    }

    fn build_parallel_arc_problem(k: usize) -> (problem::Problem, Vec<problem::column::Id>) {
        let mut b = problem::builder::Builder::new();
        let mut ys = Vec::with_capacity(k);
        let mut xs = Vec::with_capacity(k);
        for _ in 0..k {
            ys.push(b.add_binary().unwrap());
        }
        for _ in 0..k {
            xs.push(b.add_continuous(0, 10).unwrap());
        }
        for (idx, (&y, &x)) in ys.iter().zip(xs.iter()).enumerate() {
            b.add_linear_domain(
                vec![(x, 1), (y, -10)],
                domain::Range::AtMost(0),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(idx).unwrap(),
                )),
            )
            .unwrap();
        }
        let demand_terms: Vec<(problem::column::Id, i64)> =
            xs.iter().map(|&x| (x, 1_i64)).collect();
        b.add_linear_domain(
            demand_terms,
            domain::Range::AtLeast(15),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(k).unwrap(),
            )),
        )
        .unwrap();
        let mut obj_terms = Vec::with_capacity(k * 2);
        for &y in &ys {
            obj_terms.push((y, 3_i64));
        }
        for &x in &xs {
            obj_terms.push((x, 1_i64));
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        (b.build().unwrap(), ys)
    }

    struct NullObserver;
    impl search::SearchObserver for NullObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    #[test]
    fn extracts_static_pairwise_binary_lex_cuts_for_parallel_arc_components_across_sk() {
        for k in [2_usize, 3, 4] {
            let (prob, ys) = build_parallel_arc_problem(k);
            let mut clk = test_clock();
            let mut det = super::detect_symmetries(
                &prob,
                policy::SymmetryPolicy::default(),
                graph::DetectionContext::default(),
                None,
                &mut clk,
            )
            .unwrap();

            assert!(
                det.propagator.orbitopes.is_empty(),
                "k={k}: continuous shadow variables exclude standard binary orbitopes"
            );
            let expected_pairs: Vec<factors::BinaryLexPair> = ys
                .windows(2)
                .filter_map(|w| match w {
                    [leader, follower] => Some(factors::BinaryLexPair {
                        leader: *leader,
                        follower: *follower,
                    }),
                    _ => None,
                })
                .collect();
            assert_eq!(
                det.propagator.static_lex_pairs(),
                expected_pairs.as_slice(),
                "k={k}: expected canonical pairwise chain along omega"
            );

            // Dynamic orbital fixing must skip generators already broken by static lex pairs so
            // sibling_explored=true on y[0]=1 never falsely forces y[1]=1.
            let y0 = *ys.first().unwrap();
            let y1 = *ys.get(1).unwrap();
            let mut boxes = vec![(0_i64, 1_i64); k];
            boxes.extend(std::iter::repeat_n((0_i64, 10_i64), k));
            if let Some(slot) = boxes.get_mut(y0.slot()) {
                *slot = (1, 1);
            }
            let path = [propagate::BranchDecision {
                column: u32::try_from(y0.slot()).unwrap(),
                branched_val: 1,
                sibling_explored: true,
            }];
            let out = det.propagator.propagate_boxes(
                &policy::SymmetryPolicy::default(),
                &mut boxes,
                propagate::BoxSearchContext::new(&path, 1, 1),
                None,
                &mut clk,
            );
            assert!(
                !matches!(out, propagate::PropagationOutcome::Propagated { ref fixings, .. } if !fixings.is_empty()),
                "k={k}: dynamic orbital must not double-break static-lex-covered generators"
            );
            assert_eq!(boxes.get(y1.slot()).copied(), Some((0, 1)));

            for trigger in [
                policy::SymmetryTrigger::FirstBranch,
                policy::SymmetryTrigger::Root,
            ] {
                let mut mip = policy::MipPolicy::default();
                mip.presolve.enabled = policy::Switch::Off;
                mip.cuts.enabled = policy::Switch::Off;
                mip.heur.enabled = policy::Switch::Off;
                mip.symmetry.trigger = trigger;
                let mut drv = search::KernelSearchDriver::new();
                let res = drv
                    .solve(
                        search::SearchRequest::new(&prob, &mip, exec::Execution::Inline),
                        &mut NullObserver,
                    )
                    .unwrap();
                assert_eq!(res.status, search::SolveStatus::Optimal);
                let obj = res.levels.first().and_then(|l| l.best_incumbent.clone());
                assert_eq!(
                    obj,
                    Some(number::Rational::from(21_i128)),
                    "k={k}, trigger={trigger:?}: optimal objective 2*3 + 15 = 21 must hold"
                );
            }
        }
    }

    #[test]
    fn skips_static_lex_cuts_for_non_symmetric_cyclic_and_wreath_groups() {
        // 4 binary variables + 4 continuous shadows under Z_4 cyclic shift (no transpositions)
        // and S_2 wr S_2 (non-transitive transposition graph across blocks).
        let mut b = problem::builder::Builder::new();
        let ys: Vec<_> = (0..4).map(|_| b.add_binary().unwrap()).collect();
        let xs: Vec<_> = (0..4).map(|_| b.add_continuous(0, 10).unwrap()).collect();
        for (i, (&y, &x)) in ys.iter().zip(xs.iter()).enumerate() {
            b.add_linear_domain(
                vec![(x, 1), (y, -10)],
                domain::Range::AtMost(0),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(i).unwrap(),
                )),
            )
            .unwrap();
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            ys.iter().map(|&y| (y, 1_i64)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let cyclic = verify::Permutation {
            support: vec![
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
            ],
        };
        let mut clk = test_clock();
        let prop_cyclic =
            propagate::SymmetryPropagator::from_generators(&prob, &[cyclic], &mut clk);
        assert!(
            prop_cyclic.static_lex_pairs().is_empty(),
            "cyclic Z_4 without transpositions must not emit S_k pairwise lex chain"
        );

        let swap_01 = verify::Permutation {
            support: vec![(0, 1), (1, 0), (4, 5), (5, 4)],
        };
        let swap_blocks = verify::Permutation {
            support: vec![
                (0, 2),
                (1, 3),
                (2, 0),
                (3, 1),
                (4, 6),
                (5, 7),
                (6, 4),
                (7, 5),
            ],
        };
        let prop_wreath = propagate::SymmetryPropagator::from_generators(
            &prob,
            &[swap_01, swap_blocks],
            &mut clk,
        );
        assert!(
            prop_wreath.static_lex_pairs().is_empty(),
            "wreath S_2 wr S_2 must not emit S_4 pairwise lex chain"
        );

        // Multi-row binary matrix coupled with continuous shadow must defer to dynamic orbital
        // fixing across rows rather than emitting a single-row chain and disabling orbital fixing.
        let multi_row_swap = verify::Permutation {
            support: vec![(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)],
        };
        let prop_multi =
            propagate::SymmetryPropagator::from_generators(&prob, &[multi_row_swap], &mut clk);
        assert!(
            prop_multi.static_lex_pairs().is_empty(),
            "multi-row binary component must retain dynamic orbital fixing"
        );
    }

    #[test]
    fn composes_with_orbitopes_and_skips_symmetry_cuts_under_vipr() {
        // Component 1: 2x3 pure binary packing orbitope (cols 0..6).
        // Component 2: S_3 parallel-arc binary+continuous component (binary 6..9, cont 9..12).
        let mut b = problem::builder::Builder::new();
        let x00 = b.add_binary().unwrap();
        let x01 = b.add_binary().unwrap();
        let x02 = b.add_binary().unwrap();
        let x10 = b.add_binary().unwrap();
        let x11 = b.add_binary().unwrap();
        let x12 = b.add_binary().unwrap();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let y2 = b.add_binary().unwrap();
        let f0 = b.add_continuous(0, 10).unwrap();
        let f1 = b.add_continuous(0, 10).unwrap();
        let f2 = b.add_continuous(0, 10).unwrap();

        b.add_linear_domain(
            vec![(x00, 1), (x01, 1), (x02, 1)],
            domain::Range::Equal(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        b.add_linear_domain(
            vec![(x10, 1), (x11, 1), (x12, 1)],
            domain::Range::Equal(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .unwrap();
        for (tag, (a, c)) in [(x00, x10), (x01, x11), (x02, x12)].into_iter().enumerate() {
            b.add_linear_domain(
                vec![(a, 1), (c, 1)],
                domain::Range::AtMost(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(2 + tag).unwrap(),
                )),
            )
            .unwrap();
        }
        for (idx, (&y, &f)) in [y0, y1, y2].iter().zip([f0, f1, f2].iter()).enumerate() {
            b.add_linear_domain(
                vec![(f, 1), (y, -10)],
                domain::Range::AtMost(0),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(10 + idx).unwrap(),
                )),
            )
            .unwrap();
        }
        b.add_linear_domain(
            vec![(f0, 1), (f1, 1), (f2, 1)],
            domain::Range::AtLeast(15),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(20)),
        )
        .unwrap();
        b.add_level(
            problem::objective::Sense::Minimize,
            vec![
                (x00, 1),
                (x01, 1),
                (x02, 1),
                (x10, 2),
                (x11, 2),
                (x12, 2),
                (y0, 3),
                (y1, 3),
                (y2, 3),
                (f0, 1),
                (f1, 1),
                (f2, 1),
            ],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let det = super::detect_symmetries(
            &prob,
            policy::SymmetryPolicy::default(),
            graph::DetectionContext::default(),
            None,
            &mut clk,
        )
        .unwrap();
        assert_eq!(det.propagator.orbitopes.len(), 1);
        assert_eq!(
            det.propagator.static_lex_pairs(),
            &[
                factors::BinaryLexPair {
                    leader: y0,
                    follower: y1,
                },
                factors::BinaryLexPair {
                    leader: y1,
                    follower: y2,
                },
            ]
        );

        let mut mip_std = policy::MipPolicy::default();
        mip_std.presolve.enabled = policy::Switch::Off;
        mip_std.cuts.enabled = policy::Switch::Off;
        mip_std.heur.enabled = policy::Switch::Off;

        let mut mip_vipr = mip_std;
        mip_vipr.cert.mode = policy::CertifiedMode::Vipr;
        mip_vipr.kernel.conflict_clauses = policy::Switch::Off;

        let mut drv = search::KernelSearchDriver::new();
        let res_std = drv
            .solve(
                search::SearchRequest::new(&prob, &mip_std, exec::Execution::Inline),
                &mut NullObserver,
            )
            .unwrap();
        let res_vipr = drv
            .solve(
                search::SearchRequest::new(&prob, &mip_vipr, exec::Execution::Inline),
                &mut NullObserver,
            )
            .unwrap();

        assert_eq!(res_std.status, search::SolveStatus::Optimal);
        assert_eq!(res_vipr.status, search::SolveStatus::Optimal);
        // Optimal = (1 + 2) from orbitope + (6 + 15) from parallel-arc = 24.
        let std_obj = res_std
            .levels
            .first()
            .and_then(|l| l.best_incumbent.clone());
        let vipr_obj = res_vipr
            .levels
            .first()
            .and_then(|l| l.best_incumbent.clone());
        assert_eq!(std_obj, Some(number::Rational::from(24_i128)));
        assert_eq!(vipr_obj, Some(number::Rational::from(24_i128)));
        #[cfg(feature = "vipr")]
        {
            assert_eq!(
                res_vipr.witnesses.vipr_status,
                crate::cert::ViprStatus::Certified
            );
            assert!(res_vipr.witnesses.vipr_proof.is_some());
        }
    }
}
