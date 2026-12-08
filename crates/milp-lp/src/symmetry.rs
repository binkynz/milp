//! Exact symmetry detection, component decomposition, and root/node propagation over MILPs.
//!
//! Constructs an exact colored bipartite graph `(V_col U V_row U V_tie, E)` without floating-point
//! tolerances, performs McKay smaller-half 1-WL equitable partition refinement, runs deterministic
//! leftmost-trace DFS generator search with pointwise-stabilizer-safe union-find orbit pruning,
//! verifies every candidate automorphism against bounds, lex objectives, indicators, equivariant
//! holds/lazy sets, and `TieOrder`, decomposes moved columns into disjoint connected components,
//! and assigns at most one symmetry-handling method (`Orbitopal`, `Lex`, or `Orbital`) per
//! component.
//!
//! # References
//!
//! - Marc E. Pfetsch, Thomas Rehn (2019). A computational comparison of symmetry handling methods
//!   for mixed integer programs. Mathematical Programming Computation 11(1):37-93.
//! - Brendan D. McKay, Adolfo Piperno (2014). Practical graph isomorphism, II. Journal of
//!   Symbolic Computation 60:94-112.
//! - Tommi Junttila, Petteri Kaski (2007). Engineering an efficient canonical labeling tool for
//!   large and sparse graphs. In ALENEX 2007, SIAM, pp. 135-149.
//! - Markus Anders, Pascal Schweitzer (2021). Parallel computation of combinatorial symmetries.
//!   In ESA 2021, LIPIcs 204, Schloss Dagstuhl, pp. 6:1-6:18.
//! - Volker Kaibel, Marc E. Pfetsch (2008). Packing and partitioning orbitopes. Mathematical
//!   Programming 114(1):1-36.
//! - Volker Kaibel, Matthias Peinhardt, Marc E. Pfetsch (2011). Orbitopal fixing. Discrete
//!   Optimization 8(4):595-610.
//! - Christopher Hojny, Marc E. Pfetsch (2019). Polytopes associated with symmetry handling.
//!   Mathematical Programming 175(1):197-240.
//! - François Margot (2002). Pruning by isomorphism in branch-and-cut. Mathematical
//!   Programming 94(1):71-90.
//! - James Ostrowski, Jeff Linderoth, Fabrizio Rossi, Stefano Smriglio (2011). Orbital branching.
//!   Mathematical Programming 126(1):147-178.
//! - Jasper van Doornmalen, Christopher Hojny (2025). A unified framework for symmetry handling.
//!   Mathematical Programming Computation 17:1-58.

pub mod factors;
pub mod graph;
pub mod propagate;
pub mod refine;
pub mod search;
pub mod verify;

use milp_core::clock;
use milp_core::model::problem;
use milp_core::space::hold;

pub use factors::{FactorOptions, SymmetryModel};
pub use graph::ColumnBox;
pub use propagate::{
    ComponentStepStatus, DEFAULT_PROPAGATION_WORK_CAP, PropagateReason, PropagationContext,
    SymmetryOutcome, Tightening, propagate_symmetry, propagate_symmetry_with_statuses,
    propagate_symmetry_with_work,
};
pub use verify::TieAction;

/// Deterministic options controlling [`detect_symmetries`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymmetryOptions {
    /// Deterministic raw work cap metered on [`clock::CounterFamily::Detection`].
    pub work_limit: u64,
    /// Deterministic DFS node cap for generator search.
    pub node_limit: u64,
    /// Maximum number of generating automorphisms collected per problem.
    pub max_generators: usize,
    /// Per-component factorization method toggles.
    pub factors: FactorOptions,
}

impl Default for SymmetryOptions {
    fn default() -> Self {
        Self {
            work_limit: 1_000_000,
            node_limit: 4_096,
            max_generators: 128,
            factors: FactorOptions::default(),
        }
    }
}

/// Summary and decomposed symmetry model produced by [`detect_symmetries`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetryDetectionOutcome {
    /// Decomposed component model (`is_empty()` on asymmetric models).
    pub model: SymmetryModel,
    /// Number of verified generating automorphisms found.
    pub generators_found: usize,
    /// DFS search nodes visited during generator search.
    pub nodes_visited: u64,
    /// Total raw work delta recorded on [`clock::CounterFamily::Detection`].
    pub work_spent: u64,
    /// Whether detection hit a configured node or work cap before exhausting DFS.
    pub cap_reached: bool,
}

/// Runs exact symmetry detection and component factorization on `problem` at `boxes`, metering
/// effort deterministically onto `work_clock` under [`clock::CounterFamily::Detection`].
#[must_use]
pub fn detect_symmetries(
    problem: &problem::MipProblem,
    boxes: &[ColumnBox],
    lowering: &impl hold::HoldLowering,
    options: SymmetryOptions,
    work_clock: &mut clock::WorkClock,
) -> SymmetryDetectionOutcome {
    let start_raw = work_clock.spent_raw();
    let num_cols = problem.columns().len();
    if num_cols < 2 || options.work_limit == 0 || options.node_limit == 0 {
        return SymmetryDetectionOutcome {
            model: SymmetryModel::empty(num_cols),
            generators_found: 0,
            nodes_visited: 0,
            work_spent: 0,
            cap_reached: false,
        };
    }

    let symmetry_graph = graph::SymmetryGraph::build(problem, boxes, lowering, work_clock);
    if symmetry_graph.all_cols_discrete() {
        return SymmetryDetectionOutcome {
            model: SymmetryModel::empty(num_cols),
            generators_found: 0,
            nodes_visited: 0,
            work_spent: work_clock.spent_raw().saturating_sub(start_raw),
            cap_reached: false,
        };
    }

    let elapsed = work_clock.spent_raw().saturating_sub(start_raw);
    let remaining_work = options.work_limit.saturating_sub(elapsed);
    let search_out = search::run_search(
        problem,
        boxes,
        &symmetry_graph,
        work_clock,
        remaining_work,
        options.node_limit,
        options.max_generators,
    );

    let generators_found = search_out.generators.len();
    let model = factors::build_symmetry_model(
        problem,
        boxes,
        symmetry_graph.frozen_cols(),
        &search_out.generators,
        options.factors,
        work_clock,
    );

    SymmetryDetectionOutcome {
        model,
        generators_found,
        nodes_visited: search_out.nodes_visited,
        work_spent: work_clock.spent_raw().saturating_sub(start_raw),
        cap_reached: search_out.cap_reached,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, level, problem, row, tie};
    use milp_core::space::hold;

    use crate::symmetry;

    struct TestHolds {
        equivariant: bool,
        frozen_cols: Vec<column::Id>,
    }

    impl hold::HoldLowering for TestHolds {
        fn hold(
            &self,
            _level: level::Id,
            _value: i128,
        ) -> Result<hold::Effect, milp_core::invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(
            &self,
            _level: level::Id,
            _value: i128,
        ) -> Result<hold::Effect, milp_core::invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (self.frozen_cols.clone(), Vec::new())
        }

        fn is_equivariant(&self) -> bool {
            self.equivariant
        }
    }

    fn default_boxes(p: &problem::MipProblem) -> Vec<symmetry::ColumnBox> {
        p.columns()
            .iter()
            .map(|(_, c)| {
                symmetry::ColumnBox::new(c.domain_bounds().lower(), c.domain_bounds().upper())
            })
            .collect()
    }

    fn default_bounds(p: &problem::MipProblem) -> Vec<domain::Bounds> {
        p.columns().iter().map(|(_, c)| c.domain_bounds()).collect()
    }

    fn add_linear_objective(b: &mut builder::Builder, terms: Vec<(column::Id, i64)>) {
        let obj = b.objective(terms).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    }

    #[test]
    fn asymmetric_model_exits_fast_with_empty_model() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        add_linear_objective(&mut b, vec![(x0, 3), (x1, 5)]);
        b.row(
            vec![(x0, 1), (x1, 2)],
            domain::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let p = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk,
        );
        assert!(out.model.is_empty());
        assert_eq!(out.generators_found, 0);
        assert_eq!(out.nodes_visited, 0);
        assert!(out.work_spent > 0);
    }

    #[test]
    fn detects_orbitopal_s3_packing_matrix_and_fixes_upper_triangle() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let mut m = [[column::Id::new(0); 3]; 2];
        let mut obj_terms = Vec::new();
        for r in &mut m {
            for cell in r {
                *cell = b.column(unit, column::Integrality::Integer).unwrap();
                obj_terms.push((*cell, 1));
            }
        }
        add_linear_objective(&mut b, obj_terms);
        for (idx, r) in m.iter().enumerate() {
            b.row(
                vec![(r[0], 1), (r[1], 1), (r[2], 1)],
                domain::Range::AtMost(1),
                row::Origin::Model(row::Tag::new(u32::try_from(idx).unwrap())),
            )
            .unwrap();
        }
        for (c, (&top, &bot)) in m[0].iter().zip(m[1].iter()).enumerate() {
            b.row(
                vec![(top, 1), (bot, 1)],
                domain::Range::AtMost(2),
                row::Origin::Model(row::Tag::new(u32::try_from(c + 10).unwrap())),
            )
            .unwrap();
        }
        let p = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk,
        );
        assert_eq!(out.model.component_count(), 1);
        assert_eq!(out.model.orbitopal_count(), 1);

        let mut bounds = default_bounds(&p);
        let ctx = symmetry::PropagationContext::new(0, &[], &[], &[]);
        let res = symmetry::propagate_symmetry(&out.model, &mut bounds, &ctx);
        assert!(matches!(res, symmetry::SymmetryOutcome::Narrowed(_)));
        assert_eq!(
            bounds.get(m[0][1].slot()).copied(),
            Some(domain::Bounds::ZERO)
        );
        assert_eq!(
            bounds.get(m[0][2].slot()).copied(),
            Some(domain::Bounds::ZERO)
        );
        assert_eq!(bounds.get(m[0][0].slot()).copied(), Some(unit));
    }

    #[test]
    fn signed_tie_permuting_uses_tie_order_sign_and_refuses_tie_breaking() {
        // Bijective equal-scale tie-permuting: T_0 = -2 x0, T_1 = -2 x1 -> Permuting, tau = -x.
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, -2))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(1), x1, -2))
            .unwrap();
        let p = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk,
        );
        assert_eq!(out.model.tie_action(), symmetry::TieAction::Permuting);
        assert_eq!(out.model.lex_count(), 1);
        assert_eq!(out.model.orbital_count(), 0);

        let mut bounds = default_bounds(&p);
        if let Some(slot) = bounds.get_mut(x1.slot()) {
            *slot = domain::Bounds::ZERO;
        }
        let deltas = [(x1, domain::Side::Upper, 0)];
        let ctx = symmetry::PropagationContext::new(1, &deltas, &[], &[]);
        let res = symmetry::propagate_symmetry(&out.model, &mut bounds, &ctx);
        assert!(matches!(res, symmetry::SymmetryOutcome::Narrowed(_)));
        assert_eq!(bounds.get(x0.slot()).copied(), Some(domain::Bounds::ZERO));

        // Equal-weight grouped tie coordinates keep only the tie-fixing swaps `(a0 <-> a2)` and
        // `(a1 <-> a3)`, rejecting the tie-breaking swap `(a0 <-> a1)(a2 <-> a3)`.
        let mut b2 = builder::Builder::new();
        let a0 = b2.column(unit, column::Integrality::Integer).unwrap();
        let a1 = b2.column(unit, column::Integrality::Integer).unwrap();
        let a2 = b2.column(unit, column::Integrality::Integer).unwrap();
        let a3 = b2.column(unit, column::Integrality::Integer).unwrap();
        b2.row(
            vec![(a0, 1), (a1, 1), (a2, 1), (a3, 1)],
            domain::Range::Equal(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(0), a0, 1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(0), a2, 1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(1), a1, 1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(1), a3, 1))
            .unwrap();
        let p2 = b2.build();
        let mut clk2 =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out2 = symmetry::detect_symmetries(
            &p2,
            &default_boxes(&p2),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk2,
        );
        assert_eq!(out2.model.tie_action(), symmetry::TieAction::Fixing);

        // Distinct weights within each non-fixed tie coordinate (`T_0 = c0 + 2*c2`,
        // `T_1 = c1 + 2*c3`) eliminate internal swaps, leaving only the tie-breaking permutation,
        // which is refused completely.
        let mut b3 = builder::Builder::new();
        let c0 = b3.column(unit, column::Integrality::Integer).unwrap();
        let c1 = b3.column(unit, column::Integrality::Integer).unwrap();
        let c2 = b3.column(unit, column::Integrality::Integer).unwrap();
        let c3 = b3.column(unit, column::Integrality::Integer).unwrap();
        b3.row(
            vec![(c0, 1), (c1, 1), (c2, 1), (c3, 1)],
            domain::Range::Equal(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b3.tie(tie::Entry::new(tie::Coordinate::new(0), c0, 1))
            .unwrap();
        b3.tie(tie::Entry::new(tie::Coordinate::new(0), c2, 2))
            .unwrap();
        b3.tie(tie::Entry::new(tie::Coordinate::new(1), c1, 1))
            .unwrap();
        b3.tie(tie::Entry::new(tie::Coordinate::new(1), c3, 2))
            .unwrap();
        let p3 = b3.build();
        let mut clk3 =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out3 = symmetry::detect_symmetries(
            &p3,
            &default_boxes(&p3),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk3,
        );
        assert!(out3.model.is_empty());
    }

    #[test]
    fn tie_fixing_allows_orbital_fixing_when_lex_is_inactive() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        let x2 = b.column(unit, column::Integrality::Integer).unwrap();
        b.row(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 1))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x2, 1))
            .unwrap();
        let p = b.build();

        let opts = symmetry::SymmetryOptions {
            factors: symmetry::FactorOptions {
                orbitopal: false,
                lex: false,
                orbital: true,
            },
            ..symmetry::SymmetryOptions::default()
        };
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            opts,
            &mut clk,
        );
        assert_eq!(out.model.tie_action(), symmetry::TieAction::Fixing);
        assert_eq!(out.model.orbital_count(), 1);

        let mut bounds = default_bounds(&p);
        if let Some(slot) = bounds.get_mut(x0.slot()) {
            *slot = domain::Bounds::ZERO;
        }
        let deltas = [(x0, domain::Side::Upper, 0)];
        let ctx = symmetry::PropagationContext::new(1, &deltas, &[], &[]);
        match symmetry::propagate_symmetry(&out.model, &mut bounds, &ctx) {
            symmetry::SymmetryOutcome::Narrowed(tightenings) => {
                assert!(
                    tightenings
                        .iter()
                        .all(|t| t.reason == symmetry::PropagateReason::Symmetry)
                );
                assert_eq!(bounds.get(x1.slot()).copied(), Some(domain::Bounds::ZERO));
                assert_eq!(bounds.get(x2.slot()).copied(), Some(domain::Bounds::ZERO));
            }
            other => panic!("expected narrowed orbital bounds, got {other:?}"),
        }
    }

    #[test]
    fn non_equivariant_holds_freeze_support_columns() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        let x2 = b.column(unit, column::Integrality::Integer).unwrap();
        add_linear_objective(&mut b, vec![(x0, 1), (x1, 1), (x2, 1)]);
        b.row(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let p = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: false,
                frozen_cols: vec![x0],
            },
            symmetry::SymmetryOptions::default(),
            &mut clk,
        );
        assert_eq!(out.model.support_columns(), &[x1, x2]);
    }

    #[test]
    fn invariant_tie_coordinate_does_not_invert_tau_sign_or_prune_tie_optimum() {
        // x0 + x1 = 1 with TieOrder:
        //   coord 0: +x0 + x1 (invariant under x0 <-> x1)
        //   coord 1: -x0
        //   coord 2: -x1
        // Unique tie-optimum maximizing T(x) = (x0 + x1, -x0, -x1) is (x0, x1) = (0, 1).
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 1))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(1), x0, -1))
            .unwrap();
        b.tie(tie::Entry::new(tie::Coordinate::new(2), x1, -1))
            .unwrap();
        let p = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk,
        );
        assert_eq!(out.model.tie_action(), symmetry::TieAction::Permuting);
        assert_eq!(out.model.lex_count(), 1);
        assert_eq!(out.model.orbitopal_count(), 0);
        assert_eq!(out.model.tau_signs(), &[-1_i8, -1_i8]);
        assert_eq!(out.model.omega_ranks(), &[0_u32, 1_u32]);

        let one = domain::Bounds::new(1, 1).unwrap();

        // Branching to (x0, x1) = (0, 1) must NEVER be pruned.
        let mut keep_bounds = vec![domain::Bounds::ZERO, one];
        let keep_deltas = [(x0, domain::Side::Upper, 0)];
        let keep_ctx = symmetry::PropagationContext::new(1, &keep_deltas, &[], &[]);
        assert_eq!(
            symmetry::propagate_symmetry(&out.model, &mut keep_bounds, &keep_ctx),
            symmetry::SymmetryOutcome::Unchanged
        );

        // The inferior symmetric branch (x0, x1) = (1, 0) IS pruned.
        let mut prune_bounds = vec![one, domain::Bounds::ZERO];
        let prune_deltas = [(x0, domain::Side::Lower, 1)];
        let prune_ctx = symmetry::PropagationContext::new(1, &prune_deltas, &[], &[]);
        assert_eq!(
            symmetry::propagate_symmetry(&out.model, &mut prune_bounds, &prune_ctx),
            symmetry::SymmetryOutcome::Pruned
        );

        // Also check when non-fixed tie coordinates swap column order relative to column IDs:
        // coord 0: x0 + x1 (invariant), coord 1: -x1, coord 2: -x0 -> omega_rank[x1] < omega_rank[x0].
        let mut b2 = builder::Builder::new();
        let y0 = b2.column(unit, column::Integrality::Integer).unwrap();
        let y1 = b2.column(unit, column::Integrality::Integer).unwrap();
        b2.row(
            vec![(y0, 1), (y1, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(0), y0, 1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(0), y1, 1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(1), y1, -1))
            .unwrap();
        b2.tie(tie::Entry::new(tie::Coordinate::new(2), y0, -1))
            .unwrap();
        let p2 = b2.build();
        let mut clk2 =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out2 = symmetry::detect_symmetries(
            &p2,
            &default_boxes(&p2),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            symmetry::SymmetryOptions::default(),
            &mut clk2,
        );
        assert_eq!(out2.model.tau_signs(), &[-1_i8, -1_i8]);
        assert_eq!(out2.model.omega_ranks(), &[1_u32, 0_u32]);
        // Tie-optimum maximizing (-y1, -y0) is (y0, y1) = (1, 0), so (1, 0) is kept and (0, 1) pruned.
        let mut keep_y = vec![one, domain::Bounds::ZERO];
        let keep_y_deltas = [(y1, domain::Side::Upper, 0)];
        let keep_y_ctx = symmetry::PropagationContext::new(1, &keep_y_deltas, &[], &[]);
        assert_eq!(
            symmetry::propagate_symmetry(&out2.model, &mut keep_y, &keep_y_ctx),
            symmetry::SymmetryOutcome::Unchanged
        );
        let mut prune_y = vec![domain::Bounds::ZERO, one];
        let prune_y_deltas = [(y1, domain::Side::Lower, 1)];
        let prune_y_ctx = symmetry::PropagationContext::new(1, &prune_y_deltas, &[], &[]);
        assert_eq!(
            symmetry::propagate_symmetry(&out2.model, &mut prune_y, &prune_y_ctx),
            symmetry::SymmetryOutcome::Pruned
        );
    }

    #[test]
    fn orbital_direction_chooses_lower_on_covering_and_preserves_canonical_side_only() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        let x2 = b.column(unit, column::Integrality::Integer).unwrap();
        // Covering constraint `x0 + x1 + x2 >= 2` is strongly 1-heavy => Lower canonical side.
        b.row(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        add_linear_objective(&mut b, vec![(x0, 1), (x1, 1), (x2, 1)]);
        let p = b.build();

        let opts = symmetry::SymmetryOptions {
            factors: symmetry::FactorOptions {
                orbitopal: false,
                lex: false,
                orbital: true,
            },
            ..symmetry::SymmetryOptions::default()
        };
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            opts,
            &mut clk,
        );
        assert_eq!(out.model.orbital_count(), 1);
        assert_eq!(
            out.model.orbital_directions(),
            vec![symmetry::factors::OrbitalDirection::Lower]
        );

        let one = domain::Bounds::new(1, 1).unwrap();
        // On canonical Lower branch `x0 >= 1`, symmetric orbit members {x1, x2} tighten to >= 1.
        let mut lower_bounds = default_bounds(&p);
        if let Some(slot) = lower_bounds.get_mut(x0.slot()) {
            *slot = one;
        }
        let lower_deltas = [(x0, domain::Side::Lower, 1)];
        let lower_ctx = symmetry::PropagationContext::new(1, &lower_deltas, &[], &[]);
        match symmetry::propagate_symmetry(&out.model, &mut lower_bounds, &lower_ctx) {
            symmetry::SymmetryOutcome::Narrowed(tightenings) => {
                assert!(tightenings.iter().all(|t| {
                    t.side == domain::Side::Lower
                        && t.value == 1
                        && t.reason == symmetry::PropagateReason::Symmetry
                }));
                assert_eq!(lower_bounds.get(x1.slot()).copied(), Some(one));
                assert_eq!(lower_bounds.get(x2.slot()).copied(), Some(one));
            }
            other => panic!("expected Lower orbital tightenings, got {other:?}"),
        }

        // On non-canonical sibling branch `x0 <= 0`, orbital fixing MUST NOT tighten Upper bounds,
        // preserving symmetric optima such as (0, 1, 1) and (1, 0, 1).
        let mut upper_sibling = default_bounds(&p);
        if let Some(slot) = upper_sibling.get_mut(x0.slot()) {
            *slot = domain::Bounds::ZERO;
        }
        let upper_deltas = [(x0, domain::Side::Upper, 0)];
        let upper_ctx = symmetry::PropagationContext::new(1, &upper_deltas, &[], &[]);
        assert_eq!(
            symmetry::propagate_symmetry(&out.model, &mut upper_sibling, &upper_ctx),
            symmetry::SymmetryOutcome::Unchanged
        );

        // Descending from `x0 <= 0` into `x1 >= 1` stabilizes `x0` and tightens remaining orbit `{x2}` >= 1.
        if let Some(slot) = upper_sibling.get_mut(x1.slot()) {
            *slot = one;
        }
        let child_deltas = [(x0, domain::Side::Upper, 0), (x1, domain::Side::Lower, 1)];
        let child_ctx = symmetry::PropagationContext::new(2, &child_deltas, &[], &[]);
        match symmetry::propagate_symmetry(&out.model, &mut upper_sibling, &child_ctx) {
            symmetry::SymmetryOutcome::Narrowed(tightenings) => {
                assert_eq!(tightenings.len(), 1);
                assert_eq!(tightenings.first().map(|t| t.column), Some(x2));
                assert_eq!(
                    tightenings.first().map(|t| t.side),
                    Some(domain::Side::Lower)
                );
                assert_eq!(upper_sibling.get(x2.slot()).copied(), Some(one));
            }
            other => panic!("expected child x2 >= 1 tightening, got {other:?}"),
        }
    }

    #[test]
    fn dirty_components_and_work_cap_bound_propagation() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        add_linear_objective(&mut b, vec![(x0, 1), (x1, 1)]);
        let p = b.build();

        let opts = symmetry::SymmetryOptions {
            factors: symmetry::FactorOptions {
                orbitopal: false,
                lex: true,
                orbital: false,
            },
            ..symmetry::SymmetryOptions::default()
        };
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            opts,
            &mut clk,
        );
        assert_eq!(out.model.lex_count(), 1);

        let mut clean_bounds = vec![domain::Bounds::ZERO, domain::Bounds::new(1, 1).unwrap()];
        let deltas = [(x0, domain::Side::Upper, 0)];
        let clean_flags = vec![false];
        let skipped_ctx = symmetry::PropagationContext::new(1, &deltas, &[], &[])
            .with_dirty_components(Some(&clean_flags));
        let (skip_outcome, skip_ops) =
            symmetry::propagate_symmetry_with_work(&out.model, &mut clean_bounds, &skipped_ctx);
        assert_eq!(skip_outcome, symmetry::SymmetryOutcome::Unchanged);
        assert!(skip_ops <= 1);

        let zero_cap_ctx = symmetry::PropagationContext::new(1, &deltas, &[], &[]).with_work_cap(0);
        let (capped_outcome, capped_ops) =
            symmetry::propagate_symmetry_with_work(&out.model, &mut clean_bounds, &zero_cap_ctx);
        assert_eq!(capped_outcome, symmetry::SymmetryOutcome::Unchanged);
        assert_eq!(capped_ops, 0);
    }

    #[test]
    fn propagate_symmetry_with_statuses_tracks_productive_zero_yield_and_skipped() {
        let mut b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = b.column(unit, column::Integrality::Integer).unwrap();
        let x1 = b.column(unit, column::Integrality::Integer).unwrap();
        b.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        add_linear_objective(&mut b, vec![(x0, 1), (x1, 1)]);
        let p = b.build();

        let opts = symmetry::SymmetryOptions {
            factors: symmetry::FactorOptions {
                orbitopal: false,
                lex: false,
                orbital: true,
            },
            ..symmetry::SymmetryOptions::default()
        };
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = symmetry::detect_symmetries(
            &p,
            &default_boxes(&p),
            &TestHolds {
                equivariant: true,
                frozen_cols: Vec::new(),
            },
            opts,
            &mut clk,
        );
        assert_eq!(out.model.orbital_count(), 1);
        assert!(out.model.is_orbital_component(0));
        assert_eq!(out.model.orbital_branch_side(0), Some(domain::Side::Upper));

        let mut statuses = Vec::new();

        // Clean dirty flag skips the component cleanly.
        let mut skip_bounds = default_bounds(&p);
        let skip_deltas = [(x0, domain::Side::Upper, 0)];
        let clean = vec![false];
        let skip_ctx = symmetry::PropagationContext::new(1, &skip_deltas, &[], &[])
            .with_dirty_components(Some(&clean));
        let (res_skip, _) = symmetry::propagate_symmetry_with_statuses(
            &out.model,
            &mut skip_bounds,
            &skip_ctx,
            &mut statuses,
        );
        assert_eq!(res_skip, symmetry::SymmetryOutcome::Unchanged);
        assert_eq!(statuses, vec![symmetry::ComponentStepStatus::Skipped]);

        // Non-canonical branch yields ZeroYield.
        let one = domain::Bounds::new(1, 1).unwrap();
        let mut zy_bounds = vec![one, unit];
        let zy_deltas = [(x0, domain::Side::Lower, 1)];
        let zy_ctx = symmetry::PropagationContext::new(1, &zy_deltas, &[], &[]);
        let (res_zy, _) = symmetry::propagate_symmetry_with_statuses(
            &out.model,
            &mut zy_bounds,
            &zy_ctx,
            &mut statuses,
        );
        assert_eq!(res_zy, symmetry::SymmetryOutcome::Unchanged);
        assert_eq!(statuses, vec![symmetry::ComponentStepStatus::ZeroYield]);

        // Canonical branch tightens x1 <= 0 -> Productive.
        let mut prod_bounds = vec![domain::Bounds::ZERO, unit];
        let prod_deltas = [(x0, domain::Side::Upper, 0)];
        let prod_ctx = symmetry::PropagationContext::new(1, &prod_deltas, &[], &[]);
        let (res_prod, _) = symmetry::propagate_symmetry_with_statuses(
            &out.model,
            &mut prod_bounds,
            &prod_ctx,
            &mut statuses,
        );
        assert!(matches!(res_prod, symmetry::SymmetryOutcome::Narrowed(_)));
        assert_eq!(statuses, vec![symmetry::ComponentStepStatus::Productive]);
    }
}
