//! Diversified LP-guided rounding dive primal heuristic and exact integral-point submission.
//!
//! # References
//!
//! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
//! - Timo Berthold (2008). Primal Heuristics for Mixed Integer Programs. In J. Kalcsics, S. Nickel (eds.), Operations Research Proceedings 2007, Springer, Berlin, pp. 627-632.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

pub mod strategy {
    //! Diversified LP-guided diving strategies, precomputed column lock summaries, and deterministic
    //! per-tree strategy selection ledger.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Timo Berthold (2008). Primal Heuristics for Mixed Integer Programs. In J. Kalcsics, S. Nickel (eds.), Operations Research Proceedings 2007, Springer, Berlin, pp. 627-632.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

    use std::cmp::Ordering;

    use milp_core::control::work;
    use milp_core::lp::vertex;
    use milp_core::model::{column, level, problem};
    use milp_core::space::point;

    use crate::branch::{self, pseudocost};

    // Total-order key for finite floats matching `f64::total_cmp` with `-0.0` normalized to `+0.0`.
    fn fkey(value: f64) -> u64 {
        let normalized = if value == 0.0 { 0.0 } else { value };
        let bits = normalized.to_bits();
        let mask = if bits >> 63 != 0 {
            u64::MAX
        } else {
            1_u64 << 63
        };
        bits ^ mask
    }

    /// LP-guided diving variable-selection and rounding-direction strategy.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Strategy {
        /// Picks the fractional column closest to an integer, rounding toward the closer side.
        Fractional,
        /// Prefers columns with fewest locks in the chosen rounding direction, then smallest objective
        /// worsening, fractionality, and column id.
        Coefficient,
        /// Picks the fractional column minimizing `min_frac / (degree + 1)`, rounding toward the
        /// closer side.
        VectorLength,
        /// Extrapolates along the ray `x_node - x_root` from the root LP optimum, falling back to
        /// [`Strategy::Fractional`] at the root or when no ray moves.
        Linesearch,
        /// Rounds toward the held incumbent (or lower pseudocost side when unheld), falling back to
        /// [`Strategy::Fractional`].
        Guided,
    }

    impl Strategy {
        /// All five diving strategies in canonical rotation order.
        pub const ALL: [Strategy; 5] = [
            Strategy::Fractional,
            Strategy::Coefficient,
            Strategy::VectorLength,
            Strategy::Linesearch,
            Strategy::Guided,
        ];

        /// Canonical dense index in `0..5`.
        pub const fn index(self) -> usize {
            match self {
                Strategy::Fractional => 0,
                Strategy::Coefficient => 1,
                Strategy::VectorLength => 2,
                Strategy::Linesearch => 3,
                Strategy::Guided => 4,
            }
        }

        /// Short lowercase identifier for tracing spans.
        pub const fn name(self) -> &'static str {
            match self {
                Strategy::Fractional => "fractional",
                Strategy::Coefficient => "coefficient",
                Strategy::VectorLength => "vector_length",
                Strategy::Linesearch => "linesearch",
                Strategy::Guided => "guided",
            }
        }

        /// Selects the next `(candidate, direction)` pair from `candidates` using `self` and
        /// read-only `guidance`; returns `None` when `candidates` is empty or none has a finite score.
        pub fn pick(
            self,
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            guidance: &DiveGuidance<'_>,
        ) -> Option<(branch::Candidate, branch::Direction)> {
            self.pick_batch(candidates, vertex, guidance, 1)
                .into_iter()
                .next()
        }

        /// Selects up to `limit` highest-confidence `(candidate, direction)` pairs from
        /// `candidates` in deterministic priority order.
        pub fn pick_batch(
            self,
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            guidance: &DiveGuidance<'_>,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            if limit == 0 || candidates.is_empty() {
                return Vec::new();
            }
            let primary = match self {
                Strategy::Fractional => {
                    return Strategy::pick_fractional(candidates, vertex, limit);
                }
                Strategy::Coefficient => {
                    Strategy::pick_coefficient(candidates, vertex, guidance.summary, limit)
                }
                Strategy::VectorLength => {
                    Strategy::pick_vector_length(candidates, vertex, guidance.summary, limit)
                }
                Strategy::Linesearch => {
                    Strategy::pick_linesearch(candidates, vertex, guidance, limit)
                }
                Strategy::Guided => Strategy::pick_guided(candidates, vertex, guidance, limit),
            };
            if !primary.is_empty() {
                return primary;
            }

            Strategy::pick_fractional(candidates, vertex, limit)
        }

        fn pick_top<K: Ord>(
            mut iter: impl Iterator<Item = (branch::Candidate, branch::Direction, K)>,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            if limit <= 1 {
                let Some(mut best) = iter.next() else {
                    return Vec::new();
                };
                for item in iter {
                    if item.2 < best.2 || (item.2 == best.2 && item.0.column() < best.0.column()) {
                        best = item;
                    }
                }
                return vec![(best.0, best.1)];
            }
            let mut scored: Vec<(branch::Candidate, branch::Direction, K)> = iter.collect();
            scored.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.column().cmp(&b.0.column())));
            scored.truncate(limit);

            scored.into_iter().map(|(c, d, _)| (c, d)).collect()
        }

        fn closer(
            cand: branch::Candidate,
            v: &vertex::Vertex,
        ) -> Option<(branch::Direction, f64, f64, f64)> {
            if !v.value(cand.column()).is_finite() {
                return None;
            }
            let down = cand.distance(v, branch::Direction::Down);
            let up = cand.distance(v, branch::Direction::Up);
            if !(down.is_finite() && up.is_finite()) {
                return None;
            }
            if down <= up {
                Some((branch::Direction::Down, down, down, up))
            } else {
                Some((branch::Direction::Up, up, down, up))
            }
        }

        fn pick_fractional(
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            Strategy::pick_top(
                candidates.iter().copied().filter_map(|c| {
                    let (dir, frac, _, _) = Strategy::closer(c, vertex)?;
                    Some((c, dir, fkey(frac)))
                }),
                limit,
            )
        }

        fn pick_coefficient(
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            summary: &ColumnSummary,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            let (dn, up) = (branch::Direction::Down, branch::Direction::Up);
            Strategy::pick_top(
                candidates.iter().copied().filter_map(|c| {
                    let (closer_dir, _, d_dist, u_dist) = Strategy::closer(c, vertex)?;
                    let info = summary.column(c.column().problem());
                    let (dir, locks, frac) = match info.down_locks.cmp(&info.up_locks) {
                        Ordering::Less => (dn, info.down_locks, d_dist),
                        Ordering::Greater => (up, info.up_locks, u_dist),
                        Ordering::Equal => match info.cost.cmp(&0) {
                            Ordering::Greater => (dn, info.down_locks, d_dist),
                            Ordering::Less => (up, info.up_locks, u_dist),
                            Ordering::Equal => {
                                let f = if closer_dir == dn { d_dist } else { u_dist };
                                (closer_dir, info.down_locks, f)
                            }
                        },
                    };
                    let worse = if dir == dn {
                        -(info.cost as f64) * d_dist
                    } else {
                        (info.cost as f64) * u_dist
                    } + 0.0;
                    worse
                        .is_finite()
                        .then_some((c, dir, (locks, fkey(worse), fkey(frac))))
                }),
                limit,
            )
        }

        fn pick_vector_length(
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            summary: &ColumnSummary,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            Strategy::pick_top(
                candidates.iter().copied().filter_map(|c| {
                    let (dir, min_frac, _, _) = Strategy::closer(c, vertex)?;
                    let deg = f64::from(summary.column(c.column().problem()).degree);
                    let score = min_frac / (deg + 1.0);
                    score
                        .is_finite()
                        .then_some((c, dir, (fkey(score), fkey(min_frac))))
                }),
                limit,
            )
        }

        fn pick_linesearch(
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            guidance: &DiveGuidance<'_>,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            const RAY_EPS: f64 = 1e-6;
            let (dn, up) = (branch::Direction::Down, branch::Direction::Up);
            Strategy::pick_top(
                candidates.iter().copied().filter_map(|c| {
                    let value = vertex.value(c.column());
                    if !value.is_finite() {
                        return None;
                    }
                    let reference = guidance
                        .root_point
                        .and_then(|root| root.value(c.column().problem()))
                        .or_else(|| guidance.start_vertex.map(|start| start.value(c.column())))?;
                    if !reference.is_finite() {
                        return None;
                    }
                    let diff = value - reference;
                    if !diff.is_finite() || diff.abs() <= RAY_EPS {
                        return None;
                    }
                    let (dir, step) = if diff > 0.0 {
                        (up, c.distance(vertex, up) / diff)
                    } else {
                        (dn, c.distance(vertex, dn) / (-diff))
                    };
                    step.is_finite().then_some((c, dir, fkey(step)))
                }),
                limit,
            )
        }

        fn pick_guided(
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            guidance: &DiveGuidance<'_>,
            limit: usize,
        ) -> Vec<(branch::Candidate, branch::Direction)> {
            let (dn, up) = (branch::Direction::Down, branch::Direction::Up);
            if let Some(inc) = guidance.incumbent {
                let chosen = Strategy::pick_top(
                    candidates.iter().copied().filter_map(|c| {
                        let value = vertex.value(c.column());
                        if !value.is_finite() {
                            return None;
                        }
                        let target = inc.value(c.column().problem())?;
                        let dir = if target <= c.below() { dn } else { up };
                        let gap = (value - target as f64).abs();
                        let dist = c.distance(vertex, dir);
                        (gap.is_finite() && dist.is_finite()).then_some((
                            c,
                            dir,
                            (fkey(gap), fkey(dist)),
                        ))
                    }),
                    limit,
                );
                if !chosen.is_empty() {
                    return chosen;
                }
            }
            let Some(pc) = guidance.pseudocosts else {
                return Vec::new();
            };
            Strategy::pick_top(
                candidates.iter().copied().filter_map(|c| {
                    let (_, _, d_dist, u_dist) = Strategy::closer(c, vertex)?;
                    let ed = pc.estimate(c.column(), dn, d_dist);
                    let eu = pc.estimate(c.column(), up, u_dist);
                    let (dir, cost, frac) = match (ed.is_finite(), eu.is_finite()) {
                        (true, true) => {
                            if ed <= eu {
                                (dn, ed, d_dist)
                            } else {
                                (up, eu, u_dist)
                            }
                        }
                        (true, false) => (dn, ed, d_dist),
                        (false, true) => (up, eu, u_dist),
                        (false, false) => return None,
                    };
                    Some((c, dir, (fkey(cost), fkey(frac))))
                }),
                limit,
            )
        }
    }

    /// Borrowed read-only guidance inputs supplied to [`Strategy::pick`] during a dive.
    #[derive(Clone, Copy, Debug)]
    pub struct DiveGuidance<'a> {
        /// Precomputed column lock counts, row degrees, and active-level objective costs.
        pub summary: &'a ColumnSummary,
        /// Optional settled root LP relaxation point in problem column order.
        pub root_point: Option<&'a point::Relaxed>,
        /// Optional starting vertex of the current dive (used as ray reference at the root).
        pub start_vertex: Option<&'a vertex::Vertex>,
        /// Optional held incumbent mapped into working problem column coordinates.
        pub incumbent: Option<&'a point::Point>,
        /// Optional cross-level pseudocost table.
        pub pseudocosts: Option<&'a pseudocost::Pseudocosts>,
    }

    /// Per-column lock counts, row degree, and active-level objective coefficient.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ColumnInfo {
        /// Number of row sides violated by increasing this column.
        pub up_locks: u32,
        /// Number of row sides violated by decreasing this column.
        pub down_locks: u32,
        /// Number of problem rows in which this column has a non-zero coefficient.
        pub degree: u32,
        /// Minimized objective coefficient at the active lexicographic level (`0` if absent).
        pub cost: i64,
    }

    /// Precomputed per-column lock, degree, and objective summary for one level's problem.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct ColumnSummary {
        columns: Vec<ColumnInfo>,
        nonzeros: u64,
    }

    impl ColumnSummary {
        /// Computes exact lock counts, column degrees, total nonzeros, and active-level objective
        /// costs from `problem` at `level`.
        pub fn from_problem(problem: &problem::MipProblem, level: level::Id) -> ColumnSummary {
            let mut columns = vec![ColumnInfo::default(); problem.columns().len()];
            let mut nonzeros = 0_u64;
            for (_, row) in problem.rows().iter() {
                let (lower, upper) = row.bounds();
                let (has_lo, has_hi) = (lower.is_some(), upper.is_some());
                for &(col, coeff) in row.terms() {
                    if coeff == 0 {
                        continue;
                    }
                    nonzeros = nonzeros.saturating_add(1);
                    if let Some(info) = columns.get_mut(col.slot()) {
                        info.degree = info.degree.saturating_add(1);
                        let (add_up, add_dn) = if coeff > 0 {
                            (has_hi, has_lo)
                        } else {
                            (has_lo, has_hi)
                        };
                        info.up_locks = info.up_locks.saturating_add(u32::from(add_up));
                        info.down_locks = info.down_locks.saturating_add(u32::from(add_dn));
                    }
                }
            }
            if let Some(listed) = problem.objectives().level(level)
                && let Some(objective) = problem.objectives().objective(listed.objective())
            {
                for &(col, coeff) in objective.terms() {
                    if let Some(info) = columns.get_mut(col.slot()) {
                        info.cost = coeff;
                    }
                }
            }
            ColumnSummary { columns, nonzeros }
        }

        /// Returns the lock, degree, and cost record for problem column `id`.
        pub fn column(&self, id: column::Id) -> ColumnInfo {
            self.columns.get(id.slot()).copied().unwrap_or_default()
        }

        /// Total non-zero matrix entries counted across all problem rows.
        pub fn nonzeros(&self) -> u64 {
            self.nonzeros
        }
    }

    /// Deterministic per-strategy effort and incumbent-discovery counters.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct StrategyStats {
        /// Number of completed dive calls using this strategy.
        pub calls: u64,
        /// Number of dive calls that improved the incumbent.
        pub found: u64,
        /// Cumulative deterministic work spent by this strategy.
        pub spent: work::Units,
    }

    /// Deterministic multi-strategy diving ledger and bandit selector stored per search tree.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct DiveLedger {
        stats: [StrategyStats; 5],
        total_calls: u64,
        total_spent: work::Units,
    }

    impl DiveLedger {
        const SCALE: u128 = 1_000_000;
        const EXPLORE_NUM: u128 = 250_000_000_000;
        const GUIDED_INCUMBENT_BONUS: u128 = 150_000;
        const EFFICIENCY_BONUS: u128 = 50_000;

        /// Returns accumulated statistics for `strategy`.
        pub fn stats(&self, strategy: Strategy) -> StrategyStats {
            self.stats
                .get(strategy.index())
                .copied()
                .unwrap_or_default()
        }

        /// Total number of recorded dive calls across all strategies.
        pub fn total_calls(&self) -> u64 {
            self.total_calls
        }

        /// Records the outcome of one completed dive under `strategy`.
        pub fn record(&mut self, strategy: Strategy, improved: bool, spent: work::Units) {
            if let Some(entry) = self.stats.get_mut(strategy.index()) {
                entry.calls = entry.calls.saturating_add(1);
                entry.found = entry.found.saturating_add(u64::from(improved));
                entry.spent = entry.spent.add(spent);
            }
            self.total_calls = self.total_calls.saturating_add(1);
            self.total_spent = self.total_spent.add(spent);
        }

        /// Deterministically selects the next diving [`Strategy`] from search progress and recorded
        /// per-strategy statistics.
        pub fn select(
            &self,
            nodes_processed: u64,
            has_incumbent: bool,
            has_root_point: bool,
        ) -> Strategy {
            let eligible =
                |s: Strategy| s != Strategy::Linesearch || (has_root_point && nodes_processed > 0);
            for s in Strategy::ALL {
                if eligible(s) && self.stats(s).calls == 0 {
                    return s;
                }
            }
            let total_calls = self.total_calls.max(1);
            let log2_p1 = u128::from(64_u32.saturating_sub(total_calls.leading_zeros()).max(1));
            let avg_work = u128::from(self.total_spent.get()) / u128::from(total_calls);
            let mut best = (Strategy::Fractional, None::<(u128, u64, usize)>);
            for s in Strategy::ALL {
                if !eligible(s) {
                    continue;
                }
                let entry = self.stats(s);
                let calls = u128::from(entry.calls.max(1));
                let rate = u128::from(entry.found).saturating_mul(DiveLedger::SCALE) / calls;
                let explore = (log2_p1.saturating_mul(DiveLedger::EXPLORE_NUM) / calls).isqrt();
                let mean = u128::from(entry.spent.get()) / calls;
                let eff = if avg_work > 0 && mean <= avg_work {
                    DiveLedger::EFFICIENCY_BONUS.saturating_mul(avg_work.saturating_sub(mean))
                        / avg_work
                } else {
                    0
                };
                let bonus = if has_incumbent && s == Strategy::Guided {
                    DiveLedger::GUIDED_INCUMBENT_BONUS
                } else {
                    0
                };
                let score = rate
                    .saturating_add(explore)
                    .saturating_add(eff)
                    .saturating_add(bonus);
                let key = (
                    score,
                    u64::MAX.saturating_sub(entry.calls),
                    usize::MAX - s.index(),
                );
                if best.1.is_none_or(|cur| key > cur) {
                    best = (s, Some(key));
                }
            }
            best.0
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::work;
        use milp_core::lp::{column as lp_column, vertex};
        use milp_core::model::{builder, column as core_column, level, problem, row as core_row};
        use milp_core::space::point;
        use milp_core::testing::columns;
        use milp_simplex::{column as engine_column, row as engine_row};

        use crate::branch::{self, pseudocost};
        use crate::tree::diving::strategy;

        fn lp_col(slot: u32) -> Option<lp_column::Id> {
            let cols = columns::Columns::new(engine_column::Bounds::new(0, 1).ok()?);
            Some(lp_column::Id::new(cols.at(slot)?))
        }

        fn build_lock_problem() -> Option<problem::MipProblem> {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).ok()?;
            let c0 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let c1 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let c2 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let c3 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let tag = core_row::Origin::Model(core_row::Tag::new(0));
            // Row 0: c0 - c1 <= 0  => c0 +1 up, c1 +1 down
            b.row(vec![(c0, 1), (c1, -1)], engine_row::Range::AtMost(0), tag)
                .ok()?;
            // Row 1: c1 + c2 >= 1  => c1 +1 down, c2 +1 down
            b.row(vec![(c1, 1), (c2, 1)], engine_row::Range::AtLeast(1), tag)
                .ok()?;
            // Row 2: c2 - c3 = 0   => c2 +1 up & +1 down, c3 +1 up & +1 down
            b.row(vec![(c2, 1), (c3, -1)], engine_row::Range::Equal(0), tag)
                .ok()?;
            // Row 3: 0 <= c0 + c2 <= 2 => c0 +1 up & +1 down, c2 +1 up & +1 down
            let between = engine_row::Range::between(0, 2).ok()?;
            b.row(vec![(c0, 1), (c2, 1)], between, tag).ok()?;
            let obj = b
                .objective(vec![(c0, 5), (c1, 2), (c2, -3), (c3, 1)])
                .ok()?;
            b.level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
            Some(b.build())
        }

        #[test]
        fn column_summary_counts_exact_locks_degrees_and_costs() {
            let built = build_lock_problem();
            assert!(built.is_some());
            if let Some(problem) = built {
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));
                assert_eq!(summary.nonzeros(), 8);

                let i0 = summary.column(core_column::Id::new(0));
                assert_eq!(
                    (i0.up_locks, i0.down_locks, i0.degree, i0.cost),
                    (2, 1, 2, 5)
                );

                let i1 = summary.column(core_column::Id::new(1));
                assert_eq!(
                    (i1.up_locks, i1.down_locks, i1.degree, i1.cost),
                    (0, 2, 2, 2)
                );

                let i2 = summary.column(core_column::Id::new(2));
                assert_eq!(
                    (i2.up_locks, i2.down_locks, i2.degree, i2.cost),
                    (2, 3, 3, -3)
                );

                let i3 = summary.column(core_column::Id::new(3));
                assert_eq!(
                    (i3.up_locks, i3.down_locks, i3.degree, i3.cost),
                    (1, 1, 1, 1)
                );
            }
        }

        #[test]
        fn fractional_coefficient_and_vector_length_strategies_score_and_direct_deterministically()
        {
            let built = (|| -> Option<()> {
                let problem = build_lock_problem()?;
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));
                let c0 = branch::Candidate::new(lp_col(0)?, 0);
                let c1 = branch::Candidate::new(lp_col(1)?, 0);
                let c2 = branch::Candidate::new(lp_col(2)?, 0);
                let c3 = branch::Candidate::new(lp_col(3)?, 0);
                let candidates = [c0, c1, c2, c3];
                // c0=0.45 (min_frac 0.45 Down), c1=0.60 (min_frac 0.40 Up, 0 up-locks!),
                // c2=0.70 (min_frac 0.30 Up, deg=3 => 0.30/4 = 0.075), c3=0.20 (min_frac 0.20 Down, deg=1 => 0.20/2 = 0.10).
                let v = vertex::Vertex::new(vec![0.45, 0.60, 0.70, 0.20]);
                let guidance = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: None,
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: None,
                };

                // Fractional picks c3 (0.20 Down).
                assert_eq!(
                    strategy::Strategy::Fractional.pick(&candidates, &v, &guidance),
                    Some((c3, branch::Direction::Down))
                );
                // Coefficient picks c1 (0 up-locks -> Up).
                assert_eq!(
                    strategy::Strategy::Coefficient.pick(&candidates, &v, &guidance),
                    Some((c1, branch::Direction::Up))
                );
                // VectorLength picks c2 (0.30 / (3 + 1) = 0.075 < 0.20 / (1 + 1) = 0.10 -> Up).
                assert_eq!(
                    strategy::Strategy::VectorLength.pick(&candidates, &v, &guidance),
                    Some((c2, branch::Direction::Up))
                );
                Some(())
            })();
            assert!(built.is_some());
        }

        #[test]
        fn linesearch_and_guided_strategies_use_ray_incumbent_pseudocosts_and_fallback() {
            let built = (|| -> Option<()> {
                let problem = build_lock_problem()?;
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));
                let c0 = branch::Candidate::new(lp_col(0)?, 0);
                let c1 = branch::Candidate::new(lp_col(1)?, 0);
                let candidates = [c0, c1];
                let v = vertex::Vertex::new(vec![0.40, 0.65]);
                let root_same = point::Relaxed::new(vec![0.40, 0.65]);
                let root_moved = point::Relaxed::new(vec![0.10, 0.60]);

                // Linesearch with no movement falls back to Fractional (c1=0.65 -> 0.35 Up).
                let stationary = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: Some(&root_same),
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: None,
                };
                assert_eq!(
                    strategy::Strategy::Linesearch.pick(&candidates, &v, &stationary),
                    Some((c1, branch::Direction::Up))
                );

                // Linesearch with movement: c0 diff=+0.30, dist_up=0.60 => ratio 2.0;
                // c1 diff=+0.05, dist_up=0.35 => ratio 7.0 -> picks c0 Up.
                let moving = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: Some(&root_moved),
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: None,
                };
                assert_eq!(
                    strategy::Strategy::Linesearch.pick(&candidates, &v, &moving),
                    Some((c0, branch::Direction::Up))
                );

                // Guided with incumbent [0, 0]: c0 gap=0.40 Down vs c1 gap=0.65 Down -> picks c0 Down.
                let inc = point::Point::new(vec![0, 0, 0, 0]);
                let with_inc = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: None,
                    start_vertex: None,
                    incumbent: Some(&inc),
                    pseudocosts: None,
                };
                assert_eq!(
                    strategy::Strategy::Guided.pick(&candidates, &v, &with_inc),
                    Some((c0, branch::Direction::Down))
                );

                // Guided without incumbent uses pseudocosts: make c0 Down super cheap (0.1/unit)
                // and c1 expensive (10.0/unit).
                let mut pc = pseudocost::Pseudocosts::default();
                pc.observe(c0.column(), branch::Direction::Down, 1.0, 0.1);
                pc.observe(c0.column(), branch::Direction::Up, 1.0, 5.0);
                pc.observe(c1.column(), branch::Direction::Down, 1.0, 10.0);
                pc.observe(c1.column(), branch::Direction::Up, 1.0, 10.0);
                let with_pc = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: None,
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: Some(&pc),
                };
                assert_eq!(
                    strategy::Strategy::Guided.pick(&candidates, &v, &with_pc),
                    Some((c0, branch::Direction::Down))
                );
                Some(())
            })();
            assert!(built.is_some());
        }

        #[test]
        fn dive_ledger_rotates_defers_linesearch_at_root_and_exploits_deterministically() {
            let mut ledger = strategy::DiveLedger::default();

            // At root (nodes_processed == 0, no root point), Linesearch is deferred.
            assert_eq!(
                ledger.select(0, false, false),
                strategy::Strategy::Fractional
            );
            ledger.record(strategy::Strategy::Fractional, false, work::Units::new(100));
            assert_eq!(
                ledger.select(0, false, false),
                strategy::Strategy::Coefficient
            );
            ledger.record(
                strategy::Strategy::Coefficient,
                false,
                work::Units::new(100),
            );
            assert_eq!(
                ledger.select(0, false, false),
                strategy::Strategy::VectorLength
            );
            ledger.record(
                strategy::Strategy::VectorLength,
                false,
                work::Units::new(100),
            );
            assert_eq!(ledger.select(0, false, false), strategy::Strategy::Guided);
            ledger.record(strategy::Strategy::Guided, false, work::Units::new(100));

            // Once past root with a root point, Linesearch gets its rotation turn immediately.
            assert_eq!(
                ledger.select(5, false, true),
                strategy::Strategy::Linesearch
            );
            ledger.record(strategy::Strategy::Linesearch, true, work::Units::new(100));
            assert_eq!(ledger.total_calls(), 5);
            assert_eq!(ledger.stats(strategy::Strategy::Linesearch).found, 1);

            // After rotation, Linesearch (100% success) is preferred deterministically.
            assert_eq!(
                ledger.select(8, false, true),
                strategy::Strategy::Linesearch
            );

            // Identical replay produces identical sequence.
            let mut clone = ledger.clone();
            let seq_a: Vec<strategy::Strategy> = (0..10)
                .map(|step| {
                    let s = ledger.select(10 + step, true, true);
                    ledger.record(s, s == strategy::Strategy::Guided, work::Units::new(150));
                    s
                })
                .collect();
            let seq_b: Vec<strategy::Strategy> = (0..10)
                .map(|step| {
                    let s = clone.select(10 + step, true, true);
                    clone.record(s, s == strategy::Strategy::Guided, work::Units::new(150));
                    s
                })
                .collect();
            assert_eq!(seq_a, seq_b);
            assert!(seq_a.contains(&strategy::Strategy::Guided));
        }

        #[test]
        fn coefficient_normalizes_signed_zero_for_equal_lock_zero_cost_ties() {
            let built = (|| -> Option<()> {
                let mut b = builder::Builder::new();
                let bin = engine_column::Bounds::new(0, 1).ok()?;
                let c0 = b.column(bin, core_column::Integrality::Integer).ok()?;
                let c1 = b.column(bin, core_column::Integrality::Integer).ok()?;
                let tag = core_row::Origin::Model(core_row::Tag::new(0));
                // Equal rows give both columns identical lock counts (1 up, 1 down) and zero cost.
                b.row(vec![(c0, 1), (c1, 1)], engine_row::Range::Equal(1), tag)
                    .ok()?;
                let obj = b.objective(vec![]).ok()?;
                b.level(level::Level::new(
                    obj,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .ok()?;
                let problem = b.build();
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));
                let cand0 = branch::Candidate::new(lp_col(0)?, 0);
                let cand1 = branch::Candidate::new(lp_col(1)?, 0);
                let candidates = [cand0, cand1];
                let guidance = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: None,
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: None,
                };

                // cand0 rounds Down (frac 0.40), cand1 rounds Up (frac 0.30): cand1 must win on frac,
                // not lose to -0.0 from -(0.0) * d_dist.
                let v_frac = vertex::Vertex::new(vec![0.40, 0.70]);
                assert_eq!(
                    strategy::Strategy::Coefficient.pick(&candidates, &v_frac, &guidance),
                    Some((cand1, branch::Direction::Up))
                );

                // Equal frac (0.25 each): cand0 rounds Up, cand1 rounds Down -> canonical column id
                // tie-break must pick cand0, not cand1 via -0.0.
                let v_tie = vertex::Vertex::new(vec![0.75, 0.25]);
                assert_eq!(
                    strategy::Strategy::Coefficient.pick(&candidates, &v_tie, &guidance),
                    Some((cand0, branch::Direction::Up))
                );
                Some(())
            })();
            assert!(built.is_some());
        }

        #[test]
        fn all_strategies_ignore_non_finite_candidates_and_select_finite_ones() {
            let built = (|| -> Option<()> {
                let mut b = builder::Builder::new();
                let bin = engine_column::Bounds::new(0, 1).ok()?;
                let c0 = b.column(bin, core_column::Integrality::Integer).ok()?;
                let c1 = b.column(bin, core_column::Integrality::Integer).ok()?;
                let c2 = b.column(bin, core_column::Integrality::Integer).ok()?;
                let tag = core_row::Origin::Model(core_row::Tag::new(0));
                b.row(
                    vec![(c0, 1), (c1, 1), (c2, 1)],
                    engine_row::Range::Equal(1),
                    tag,
                )
                .ok()?;
                let obj = b.objective(vec![]).ok()?;
                b.level(level::Level::new(
                    obj,
                    0,
                    None,
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .ok()?;
                let problem = b.build();
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));

                let cand0 = branch::Candidate::new(lp_col(0)?, 0);
                let cand1 = branch::Candidate::new(lp_col(1)?, 0);
                let cand2 = branch::Candidate::new(lp_col(2)?, 0);
                let candidates = [cand0, cand1, cand2];

                // cand0 is NaN, cand1 is +inf, only cand2 is finite (0.35 -> Down).
                let v = vertex::Vertex::new(vec![f64::NAN, f64::INFINITY, 0.35]);
                let root = point::Relaxed::new(vec![0.10, 0.10, 0.50]);
                let inc = point::Point::new(vec![0, 0, 0]);
                let mut pc = pseudocost::Pseudocosts::default();
                pc.observe(cand2.column(), branch::Direction::Down, 1.0, 1.0);
                let guidance_inc = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: Some(&root),
                    start_vertex: None,
                    incumbent: Some(&inc),
                    pseudocosts: Some(&pc),
                };
                let guidance_pc = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: Some(&root),
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: Some(&pc),
                };

                for strat in strategy::Strategy::ALL {
                    assert_eq!(
                        strat.pick(&candidates, &v, &guidance_inc),
                        Some((cand2, branch::Direction::Down))
                    );
                    assert_eq!(
                        strat.pick(&candidates, &v, &guidance_pc),
                        Some((cand2, branch::Direction::Down))
                    );
                }

                // When every candidate has a non-finite vertex value, every strategy returns None.
                let v_bad = vertex::Vertex::new(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
                for strat in strategy::Strategy::ALL {
                    assert_eq!(strat.pick(&candidates, &v_bad, &guidance_inc), None);
                }
                Some(())
            })();
            assert!(built.is_some());
        }

        #[test]
        fn pick_batch_selects_top_k_with_deterministic_ties_and_skips_non_finite() {
            let built = (|| -> Option<()> {
                let problem = build_lock_problem()?;
                let summary = strategy::ColumnSummary::from_problem(&problem, level::Id::new(0));
                let c0 = branch::Candidate::new(lp_col(0)?, 0);
                let c1 = branch::Candidate::new(lp_col(1)?, 0);
                let c2 = branch::Candidate::new(lp_col(2)?, 0);
                let c3 = branch::Candidate::new(lp_col(3)?, 0);
                let candidates = [c0, c1, c2, c3];
                let v = vertex::Vertex::new(vec![0.40, 0.85, 0.75, f64::NAN]);
                let guidance = strategy::DiveGuidance {
                    summary: &summary,
                    root_point: None,
                    start_vertex: None,
                    incumbent: None,
                    pseudocosts: None,
                };
                // Distances: c1 Up = 0.15, c2 Up = 0.25, c0 Down = 0.40, c3 skipped (NaN).
                let batch =
                    strategy::Strategy::Fractional.pick_batch(&candidates, &v, &guidance, 2);
                assert_eq!(
                    batch,
                    vec![(c1, branch::Direction::Up), (c2, branch::Direction::Up),]
                );
                assert!(
                    strategy::Strategy::Fractional
                        .pick_batch(&candidates, &v, &guidance, 0)
                        .is_empty()
                );
                Some(())
            })();
            assert!(built.is_some());
        }
    }
}

pub(crate) mod lp_jump {
    //! LP-seeded feasibility jump for no-incumbent feasibility and incumbent-seeded objective-cutoff
    //! feasibility jump for primal improvement and exact-dual optimality closing.
    //!
    //! # References
    //!
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use std::sync::Arc;

    use milp_core::control::{tally, work};
    use milp_core::lp::vertex;
    use milp_core::model::{column, level, problem};
    use milp_core::space::{self, lazy, point, shared};

    use crate::heur::{self, draw, first, jump};
    use crate::node::bound;
    use crate::tree::{lowered, propagate};

    const JUMP_SAMPLE: u32 = 25;
    const WEIGHT_CAP: u64 = 1 << 20;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum VariableMix {
        PureInteger,
        Mixed,
    }

    impl VariableMix {
        fn of(problem: &problem::MipProblem) -> VariableMix {
            match problem
                .columns()
                .iter()
                .any(|(_, c)| c.integrality() == column::Integrality::Continuous)
            {
                true => VariableMix::Mixed,
                false => VariableMix::PureInteger,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum JumpOutcome {
        Unimproved,
        Improved,
    }

    struct JumpShot {
        spent: work::Units,
        read: u64,
        outcome: JumpOutcome,
    }

    impl<'d, 'c, S, A> super::Dive<'d, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // LP-seeded feasibility jump when no incumbent is held, trying nearest-integer rounding first
        // and, at root/opening, a support-biased (0.25-threshold) rounding fallback for covering models.
        pub(super) fn run_lp_jump_feasible(
            &mut self,
            vertex: &vertex::Vertex,
            node_index: u64,
        ) -> work::Units {
            self.run_lp_jump_feasible_capped(vertex, node_index, None)
        }

        pub(super) fn run_lp_jump_feasible_capped(
            &mut self,
            vertex: &vertex::Vertex,
            node_index: u64,
            budget_cap: Option<work::Units>,
        ) -> work::Units {
            let problem = self.lp.formulation().problem();
            let ncols = problem.columns().len();
            if ncols == 0 {
                return work::Units::new(0);
            }
            let nonzeros = problem_nonzeros(problem);
            if nonzeros == 0 {
                return work::Units::new(0);
            }
            let mix = VariableMix::of(problem);
            let costs = Arc::new(problem_costs(problem, self.shared.level().id()));
            let (bounds, lp_values) = self.read_rapid_state(vertex);
            let problem = self.lp.formulation().problem();
            let pure_rows = (mix == VariableMix::Mixed)
                .then(|| first::rows::Rows::with_bounds_pure_integer(problem, &bounds))
                .flatten();
            let mut total_work = work::Units::new(0);
            let max_entries = budget_cap.map(|cap| {
                let per = self.context.weights().polish(1_000).get().max(1);
                cap.get().saturating_mul(1_000) / per
            });
            // On mixed-integer problems, first try jumping over pure-integer rows only so continuous
            // equalities cannot block integer feasibility, then submit for exact continuous completion.
            if let Some(pure_rows) = pure_rows {
                let pure_nnz = pure_rows.nonzeros().max(1);
                let pure_cap = pure_nnz.saturating_mul(24).clamp(128_000, 1_000_000);
                let pure_cap = max_entries.map_or(pure_cap, |cap| pure_cap.min(cap));
                if pure_cap == 0 {
                    return total_work;
                }
                let initial = threshold_seed(&bounds, &lp_values, 0.5);
                let limits = jump::Limits {
                    sample: JUMP_SAMPLE,
                    idle: (pure_cap / 4).max(32_000),
                    total: pure_cap,
                    weight_cap: WEIGHT_CAP,
                };
                let seed_words = [
                    0x4c50_4a55_4d50_0003_u64,
                    u64::from(self.shared.level().id().get()),
                    node_index,
                ];
                let mut walker = jump::Jump::seeded(
                    Arc::new(pure_rows),
                    heur::Id::new(14),
                    (limits, draw::Draw::seeded(&seed_words)),
                    (self.context.grain().units(), self.context.weights()),
                    &initial,
                )
                .with_costs(Arc::clone(&costs));
                let (point, broken, read) = walker.run_to_end();
                let polish_work = self.context.weights().polish(read);
                if read > 0 {
                    self.shared.count(tally::Tally::polished(read));
                }
                total_work = total_work.add(polish_work);
                if let Some(found) = point
                    && broken == 0
                {
                    let (_, _, sub_work) = self.submit(found, lazy::Source::Heuristic);
                    total_work = total_work.add(sub_work);
                    if self.shared.incumbent().is_some() {
                        return total_work;
                    }
                }
            }

            let rows = Arc::new(first::rows::Rows::with_bounds(
                self.lp.formulation().problem(),
                &bounds,
                &[],
            ));
            let row_count = rows.len();
            let base_total = nonzeros.saturating_mul(24).clamp(256_000, 2_000_000);
            let total = match node_index {
                0 => base_total,
                _ => (base_total / 2).max(128_000),
            };
            let total = max_entries.map_or(total, |cap| {
                let spent_entries = max_entries.map_or(0, |_| {
                    let per = self.context.weights().polish(1_000).get().max(1);
                    total_work.get().saturating_mul(1_000) / per
                });
                total.min(cap.saturating_sub(spent_entries))
            });
            if total == 0 {
                return total_work;
            }

            let extended = self.context.settings().diving.extended_no_inc == propagate::Switch::On;
            let seed_limit = match extended {
                true => 16_384_usize,
                false => 12_000_usize,
            };
            let seeds: &[f64] = match (node_index, ncols <= seed_limit, extended) {
                (0, true, true) => &[0.5, 0.25, 0.75],
                (0, true, false) => &[0.5, 0.25],
                _ => &[0.5],
            };
            for (attempt, &threshold) in seeds.iter().enumerate() {
                let initial = threshold_seed(&bounds, &lp_values, threshold);
                let cap = match attempt {
                    0 => total,
                    _ => (total / 2).max(128_000),
                };
                let limits = jump::Limits {
                    sample: JUMP_SAMPLE,
                    idle: (cap / 4).max(32_000),
                    total: cap,
                    weight_cap: WEIGHT_CAP,
                };
                let seed_words = [
                    0x4c50_4a55_4d50_0001_u64,
                    u64::from(self.shared.level().id().get()),
                    node_index.wrapping_mul(31).wrapping_add(attempt as u64),
                ];
                let mut walker = jump::Jump::seeded(
                    Arc::clone(&rows),
                    heur::Id::new(14),
                    (limits, draw::Draw::seeded(&seed_words)),
                    (self.context.grain().units(), self.context.weights()),
                    &initial,
                )
                .with_costs(Arc::clone(&costs));
                let (point, broken, read) = walker.run_to_end();
                let polish_work = self.context.weights().polish(read);
                if read > 0 {
                    self.shared.count(tally::Tally::polished(read));
                }
                total_work = total_work.add(polish_work);
                let submit_ok = broken == 0
                    || (mix == VariableMix::Mixed
                        && attempt == 0
                        && broken <= (row_count / 2).max(4));
                if let Some(found) = point
                    && submit_ok
                {
                    let (_, _, sub_work) = self.submit(found, lazy::Source::Heuristic);
                    total_work = total_work.add(sub_work);
                    if self.shared.incumbent().is_some() {
                        return total_work;
                    }
                }
            }

            total_work
        }

        // Incumbent-seeded and LP-seeded objective-cutoff feasibility jump (Luteberget & Sartor 2023):
        // adds a single exact objective cutoff row `c^T x <= target` and marches down toward the dual
        // bound using weighted breakout jumps.
        pub(super) fn run_lp_jump_polish(
            &mut self,
            vertex: &vertex::Vertex,
            node_bound: bound::Bound,
            node_index: u64,
        ) -> work::Units {
            let problem = self.lp.formulation().problem();
            let ncols = problem.columns().len();
            if ncols == 0 {
                return work::Units::new(0);
            }
            let nonzeros = problem_nonzeros(problem);
            if nonzeros == 0 {
                return work::Units::new(0);
            }
            let mix = VariableMix::of(problem);
            if mix == VariableMix::PureInteger && ncols < 500 {
                return work::Units::new(0);
            }
            let scaled_polish =
                self.context.settings().diving.scaled_polish == propagate::Switch::On;
            if mix == VariableMix::Mixed && !scaled_polish && node_index > 0 {
                return work::Units::new(0);
            }
            let level_id = self.shared.level().id();
            let Some(listed_level) = problem.objectives().level(level_id) else {
                return work::Units::new(0);
            };
            let Some(obj) = problem.objectives().objective(listed_level.objective()) else {
                return work::Units::new(0);
            };
            let obj_terms: Vec<(column::Id, i64)> = obj.terms().to_vec();
            if obj_terms.is_empty() {
                return work::Units::new(0);
            }
            let obj_offset = listed_level.offset();
            let Some((mut cur_linear, mut inc_seed)) =
                self.current_incumbent_linear(&obj_terms, obj_offset, mix)
            else {
                return work::Units::new(0);
            };
            let (bounds, lp_values) = self.read_rapid_state(vertex);
            let lp_seed = threshold_seed(&bounds, &lp_values, 0.5);
            if mix == VariableMix::Mixed {
                merge_continuous(problem, &lp_seed, &mut inc_seed);
            }
            let bnd_linear = node_bound
                .known()
                .and_then(|val| match mix {
                    VariableMix::Mixed => Some(val.floor().saturating_sub(obj_offset)),
                    VariableMix::PureInteger => {
                        val.integral().map(|b| b.saturating_sub(obj_offset))
                    }
                })
                .or_else(|| {
                    let raw: f64 = obj_terms
                        .iter()
                        .map(|(col, c)| {
                            let v = lp_values.get(col.slot()).copied().unwrap_or(0.0);
                            (*c as f64) * v
                        })
                        .sum();
                    (raw.is_finite() && raw.abs() < 9.0e15).then_some(i128::from(raw.ceil() as i64))
                });
            if bnd_linear.is_some_and(|b| cur_linear <= b) {
                return work::Units::new(0);
            }
            let close_enough = |b: i128| {
                let gap = cur_linear.saturating_sub(b);
                if gap <= 20 {
                    return true;
                }
                if !scaled_polish {
                    return false;
                }
                let scale = cur_linear.saturating_abs().max(b.saturating_abs()).max(1);
                gap.saturating_mul(20) <= scale
            };
            if mix == VariableMix::Mixed && !bnd_linear.is_some_and(close_enough) {
                return work::Units::new(0);
            }
            // At mid-tree nodes (`node_index > 0`), only run polish jump when the integer gap is very
            // small (`<= 20`, or `<= 5%` when scaled_polish is on) to focus on near-proven subproblems.
            if node_index > 0 && !bnd_linear.is_some_and(close_enough) {
                return work::Units::new(0);
            }

            let init_est = nonzeros.saturating_mul(4).saturating_add(ncols as u64);
            let mut budget_entries = nonzeros.saturating_mul(20).clamp(256_000, 1_500_000);
            if node_index > 0 {
                budget_entries = (budget_entries / 2).max(128_000);
            }
            let mut total_work = work::Units::new(0);
            let mut pass_idx = node_index.wrapping_mul(17);

            // Pass 1 (at root): LP-seeded direct shot targeting the proven lower bound.
            if node_index == 0
                && let Some(bnd) = bnd_linear
                && bnd < cur_linear
            {
                let cap = (budget_entries / 2)
                    .max(init_est.saturating_add(128_000))
                    .min(budget_entries);
                let shot = self.jump_with_target(
                    &bounds,
                    &lp_seed,
                    (&obj_terms, bnd),
                    (cap, pass_idx, mix),
                );
                total_work = total_work.add(shot.spent);
                budget_entries = budget_entries.saturating_sub(shot.read);
                pass_idx = pass_idx.saturating_add(1);
                if !self.shared.open() {
                    return total_work;
                }
                if shot.outcome == JumpOutcome::Improved
                    && let Some((new_lin, mut new_vec)) =
                        self.current_incumbent_linear(&obj_terms, obj_offset, mix)
                {
                    if mix == VariableMix::Mixed {
                        merge_continuous(self.lp.formulation().problem(), &lp_seed, &mut new_vec);
                    }
                    cur_linear = new_lin;
                    inc_seed = new_vec;
                } else if scaled_polish
                    && shot.outcome == JumpOutcome::Unimproved
                    && self.shared.open()
                    && budget_entries >= init_est.saturating_add(64_000)
                {
                    let mid_target =
                        cur_linear.saturating_sub((cur_linear.saturating_sub(bnd) / 2).max(1));
                    if mid_target > bnd {
                        let mid_cap = (budget_entries / 2)
                            .max(init_est.saturating_add(128_000))
                            .min(budget_entries);
                        let mid_shot = self.jump_with_target(
                            &bounds,
                            &lp_seed,
                            (&obj_terms, mid_target),
                            (mid_cap, pass_idx, mix),
                        );
                        total_work = total_work.add(mid_shot.spent);
                        budget_entries = budget_entries.saturating_sub(mid_shot.read);
                        pass_idx = pass_idx.saturating_add(1);
                        if mid_shot.outcome == JumpOutcome::Improved
                            && let Some((new_lin, mut new_vec)) =
                                self.current_incumbent_linear(&obj_terms, obj_offset, mix)
                        {
                            if mix == VariableMix::Mixed {
                                merge_continuous(
                                    self.lp.formulation().problem(),
                                    &lp_seed,
                                    &mut new_vec,
                                );
                            }
                            cur_linear = new_lin;
                            inc_seed = new_vec;
                        }
                    }
                }
            }

            // Iterative incumbent-seeded improving shots: start from the FEASIBLE incumbent so ONLY
            // the single objective-cutoff row `c^T x <= cur_linear - step` is initially violated!
            for _ in 0..6 {
                if budget_entries < init_est.saturating_add(64_000) || !self.shared.open() {
                    break;
                }
                if bnd_linear.is_some_and(|b| cur_linear <= b) {
                    break;
                }
                // Choose a realistic improvement step (1 for small integer gaps, or ~5% of gap for
                // scaled objectives so Jump makes meaningful objective progress per pass).
                let gap = bnd_linear.map_or(1, |b| cur_linear.saturating_sub(b).max(1));
                let step = (gap / 20).max(1);
                let target = cur_linear.saturating_sub(step);
                let cap = (budget_entries / 2)
                    .max(init_est.saturating_add(128_000))
                    .min(budget_entries);
                let shot = self.jump_with_target(
                    &bounds,
                    &inc_seed,
                    (&obj_terms, target),
                    (cap, pass_idx, mix),
                );
                total_work = total_work.add(shot.spent);
                budget_entries = budget_entries.saturating_sub(shot.read);
                pass_idx = pass_idx.saturating_add(1);
                if shot.outcome == JumpOutcome::Unimproved {
                    // If an aggressive step failed on a scaled objective, retry once with step = 1.
                    if step > 1 && budget_entries >= init_est.saturating_add(64_000) {
                        let cap2 = budget_entries;
                        let retry = self.jump_with_target(
                            &bounds,
                            &inc_seed,
                            (&obj_terms, cur_linear.saturating_sub(1)),
                            (cap2, pass_idx, mix),
                        );
                        total_work = total_work.add(retry.spent);
                        budget_entries = budget_entries.saturating_sub(retry.read);
                        pass_idx = pass_idx.saturating_add(1);
                        if retry.outcome == JumpOutcome::Improved
                            && let Some((new_lin, mut new_vec)) =
                                self.current_incumbent_linear(&obj_terms, obj_offset, mix)
                            && new_lin < cur_linear
                        {
                            if mix == VariableMix::Mixed {
                                merge_continuous(
                                    self.lp.formulation().problem(),
                                    &lp_seed,
                                    &mut new_vec,
                                );
                            }
                            cur_linear = new_lin;
                            inc_seed = new_vec;
                            continue;
                        }
                    }
                    break;
                }
                if let Some((new_lin, mut new_vec)) =
                    self.current_incumbent_linear(&obj_terms, obj_offset, mix)
                    && new_lin < cur_linear
                {
                    if mix == VariableMix::Mixed {
                        merge_continuous(self.lp.formulation().problem(), &lp_seed, &mut new_vec);
                    }
                    cur_linear = new_lin;
                    inc_seed = new_vec;
                } else {
                    break;
                }
            }

            total_work
        }

        fn current_incumbent_linear(
            &self,
            obj_terms: &[(column::Id, i64)],
            obj_offset: i128,
            mix: VariableMix,
        ) -> Option<(i128, Vec<i64>)> {
            let inc = self.shared.incumbent()?;
            let inward = space::Space::exact_inward(self.context.domain(), inc.point().clone())?;
            let lin = match mix {
                VariableMix::Mixed => inc
                    .rank()
                    .value()
                    .and_then(|v| v.ceil().checked_sub(obj_offset))
                    .or_else(|| linear_objective(obj_terms, &inward))?,
                VariableMix::PureInteger => linear_objective(obj_terms, &inward)?,
            };
            Some((lin, inward.values().to_vec()))
        }

        fn jump_with_target(
            &mut self,
            bounds: &[(i64, i64)],
            initial: &[i64],
            (obj_terms, target_rhs): (&[(column::Id, i64)], i128),
            (cap, pass_idx, mix): (u64, u64, VariableMix),
        ) -> JumpShot {
            let problem = self.lp.formulation().problem();
            let limit_row = first::Limit::new(obj_terms.to_vec(), target_rhs);
            let rows = Arc::new(first::rows::Rows::with_bounds(
                problem,
                bounds,
                &[limit_row],
            ));
            let limits = jump::Limits {
                sample: JUMP_SAMPLE,
                idle: (cap / 3).max(32_000),
                total: cap,
                weight_cap: WEIGHT_CAP,
            };
            let seed_words = [
                0x4c50_4a55_4d50_0002_u64,
                u64::from(self.shared.level().id().get()),
                pass_idx,
            ];
            let mut walker = jump::Jump::seeded(
                rows,
                heur::Id::new(15),
                (limits, draw::Draw::seeded(&seed_words)),
                (self.context.grain().units(), self.context.weights()),
                initial,
            );
            let (point, broken, read) = walker.run_to_end();
            let polish_work = self.context.weights().polish(read);
            if read > 0 {
                self.shared.count(tally::Tally::polished(read));
            }
            if let Some(found) = point
                && (broken == 0 || (mix == VariableMix::Mixed && broken <= 8))
            {
                let (offered, _, sub_work) = self.submit(found, lazy::Source::Heuristic);
                return JumpShot {
                    spent: polish_work.add(sub_work),
                    read,
                    outcome: match offered == shared::Offered::Improved {
                        true => JumpOutcome::Improved,
                        false => JumpOutcome::Unimproved,
                    },
                };
            }

            JumpShot {
                spent: polish_work,
                read,
                outcome: JumpOutcome::Unimproved,
            }
        }
    }

    fn problem_costs(problem: &problem::MipProblem, level_id: level::Id) -> Vec<i64> {
        let mut costs = vec![0_i64; problem.columns().len()];
        let terms = problem
            .objectives()
            .level(level_id)
            .and_then(|listed| problem.objectives().objective(listed.objective()))
            .map_or(&[][..], |objective| objective.terms());
        for (col, value) in terms {
            if let Some(slot) = costs.get_mut(col.slot()) {
                *slot = *value;
            }
        }

        costs
    }

    fn problem_nonzeros(problem: &problem::MipProblem) -> u64 {
        problem
            .rows()
            .iter()
            .map(|(_, r)| r.terms().len() as u64)
            .fold(0, u64::saturating_add)
    }

    fn linear_objective(obj_terms: &[(column::Id, i64)], point: &point::Point) -> Option<i128> {
        obj_terms.iter().try_fold(0_i128, |sum, (col, coeff)| {
            let val = point.value(*col)?;
            sum.checked_add(i128::from(*coeff).checked_mul(i128::from(val))?)
        })
    }

    fn merge_continuous(problem: &problem::MipProblem, lp_seed: &[i64], seed: &mut [i64]) {
        for ((_, col), (&lp_val, out)) in problem
            .columns()
            .iter()
            .zip(lp_seed.iter().zip(seed.iter_mut()))
        {
            if col.integrality() == column::Integrality::Continuous {
                *out = lp_val;
            }
        }
    }

    fn threshold_seed(bounds: &[(i64, i64)], lp_values: &[f64], threshold: f64) -> Vec<i64> {
        bounds
            .iter()
            .zip(lp_values.iter())
            .map(|(&(lo, hi), &val)| {
                if !val.is_finite() || val.abs() >= 9.0e15 {
                    0_i64.clamp(lo, hi.max(lo))
                } else {
                    let fl = val.floor();
                    let frac = val - fl;
                    let chosen = match frac >= threshold {
                        true => val.ceil() as i64,
                        false => fl as i64,
                    };
                    chosen.clamp(lo, hi.max(lo))
                }
            })
            .collect()
    }
}
pub(crate) mod restore {
    //! Rounding dive descent loop, LP-free propagation tail completion, and engine restore/containment on dive faults, kept together so a faulted dive renews the engine cleanly without touching proof paths.

    use milp_core::control::{self, job, tally, work};
    use milp_core::invariant;
    #[cfg(feature = "testing")]
    use milp_core::lp::fault;
    use milp_core::lp::{self, change, domain, pivots, propagation, trail, vertex};
    use milp_core::space::{self, lazy, point, record, shared};
    use milp_simplex::{basis, bound, hot, outcome, solve};

    use crate::branch;
    use crate::tree::diving::{strategy, tail};
    use crate::tree::{lowered, root};

    // Strategy and read-only structural context passed into a dive descent.
    pub(super) struct DivePlan<'a> {
        pub(super) strategy: strategy::Strategy,
        pub(super) summary: &'a strategy::ColumnSummary,
        pub(super) root_point: Option<&'a point::Relaxed>,
    }

    // Where a dive began: the node LP's mark and hold there, and the basis it renews from where the
    // build sets an engine error aside.
    pub(crate) struct Restore {
        start: lp::Mark,
        hold: hot::Hold,
        kept: Option<basis::Snapshot>,
    }

    impl Restore {
        // Read before the dive moves the engine.
        pub(crate) fn new(lp: &mut lp::NodeLp) -> Restore {
            let start = lp.mark();
            let (_, engine) = lp.parts();
            let kept = super::Containment::ruled().kept(engine);

            Restore {
                start,
                hold: engine.hold(),
                kept,
            }
        }

        // The node LP back where the dive began, with how the dive's integral point was taken and
        // whether an engine error was set aside. An engine error in the descent, or in undoing to the
        // start and recovering the hold, is set aside where a basis was kept: the node LP is renewed
        // from it, and the descent's point stands only if it was taken before the error. Any other
        // error is the result, the descent's own first: a search error in the descent ends the solve
        // even where undoing it then met an engine error.
        pub(crate) fn finish(
            self,
            lp: &mut lp::NodeLp,
            descended: Result<Option<shared::Offered>, invariant::Error>,
        ) -> (Result<Option<shared::Offered>, invariant::Error>, bool) {
            let restored = match self.faulted(descended.as_ref().err()) {
                true => Ok(()),
                false => self.restore(lp),
            };

            self.settle(lp, descended, restored)
        }

        fn branch_pair(
            candidate: branch::Candidate,
            primary: branch::Direction,
        ) -> (change::Change, change::Change) {
            let up = change::Change::new(
                candidate.column(),
                bound::Side::Lower,
                candidate.below().saturating_add(1),
            );
            let down =
                change::Change::new(candidate.column(), bound::Side::Upper, candidate.below());
            match primary {
                branch::Direction::Up => (up, down),
                branch::Direction::Down => (down, up),
            }
        }

        // Undoing to the start and recovering the hold there.
        fn restore(&self, lp: &mut lp::NodeLp) -> Result<(), invariant::Error> {
            let at = &"search::heuristic::run";
            lp.undo(self.start)
                .map_err(|error| invariant::Error::engine(at, &error))
                .and_then(|()| {
                    lp.recover(&self.hold)
                        .map_err(|error| invariant::Error::engine(at, &error))
                })
        }

        // Whether an error is the engine's own, set aside where a basis was kept.
        fn faulted(&self, error: Option<&invariant::Error>) -> bool {
            self.kept.is_some()
                && error.is_some_and(|error| error.origin() == invariant::Origin::Engine)
        }

        // The dive's result once the node LP was restored, or failed to be: a search error in the
        // descent is never set aside, whatever restoring then met.
        fn settle(
            self,
            lp: &mut lp::NodeLp,
            descended: Result<Option<shared::Offered>, invariant::Error>,
            restored: Result<(), invariant::Error>,
        ) -> (Result<Option<shared::Offered>, invariant::Error>, bool) {
            let contained = match &descended {
                Ok(_) => self.faulted(restored.as_ref().err()),
                Err(error) => self.faulted(Some(error)),
            };

            match (contained, self.kept.as_ref()) {
                (true, Some(kept)) => (
                    lp.renew(self.start, kept)
                        .map(|()| descended.ok().flatten()),
                    true,
                ),
                _ => (descended.and_then(|taken| restored.map(|()| taken)), false),
            }
        }
    }

    impl<'d, 'c, S, A> super::Dive<'d, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // The work the dive took, its pivots and its propagation. A dive reports no verdict: the
        // points it reaches are not the node's. Each step that leaves no point is counted at the
        // depth of the node it dived from. Where the build contains it, an engine error in the dive
        // or in bringing the engine back is set aside: the dive ends with no point, counted as
        // contained, and the node LP is renewed at the dive's start from the basis read there, never
        // undone or resumed on the engine that broke. Every other error ends the solve.
        pub(super) fn run(
            &mut self,
            vertex: &vertex::Vertex,
            depth: u32,
            chosen: strategy::Strategy,
            summary: &strategy::ColumnSummary,
            root_point: Option<&point::Relaxed>,
        ) -> (Result<(), invariant::Error>, super::RunOutcome, work::Units) {
            #[cfg(feature = "testing")]
            if fault::Fault::skips() {
                return (Ok(()), super::RunOutcome::Skipped, work::Units::new(0));
            }
            let span = tracing::debug_span!(
                "heuristic",
                point = control::Point::Heuristic.name(),
                heuristic = "dive",
                strategy = chosen.name(),
                work = tracing::field::Empty,
                outcome = tracing::field::Empty,
            );
            let _entered = span.enter();
            let before = self.lp.counters();
            let restore = Restore::new(self.lp);
            let since = self.shared.job().map(job::Job::mark);
            let plan = DivePlan {
                strategy: chosen,
                summary,
                root_point,
            };

            let descended = self.descend(vertex.clone(), before, depth, since, plan);

            let weights = self.context.weights();
            let spent = self.lp.charge(weights, before);
            let work = spent
                .work()
                .add(weights.propagation(self.progress.touched))
                .add(self.progress.lazy);
            if let (Some(job), Some(since)) = (self.shared.job(), since) {
                job.accrue_since(since, work::Units::new(0));
            }
            self.shared
                .count(tally::Tally::propagation(self.progress.touched));
            let (result, contained) = restore.finish(self.lp, descended);
            let mut completed = None;
            let result = result.map(|offered| {
                completed = offered;
                span.record(
                    "outcome",
                    tracing::field::debug(offered.unwrap_or(shared::Offered::Kept)),
                );
                self.shared.record().event(record::Event::Dived {
                    pivots: spent.pivots(),
                    work,
                    offered,
                    contained,
                });
            });
            span.record("work", work.get());

            (result, super::RunOutcome::Completed(completed), work)
        }

        // The descent from the node's vertex: how its integral point was taken, or none when it reached
        // no integral point.
        fn descend(
            &mut self,
            vertex: vertex::Vertex,
            before: lp::Reading,
            depth: u32,
            since: Option<work::Units>,
            plan: DivePlan<'_>,
        ) -> Result<Option<shared::Offered>, invariant::Error> {
            let at = || invariant::Error::new(&"search::heuristic::descend");
            let start_vertex = vertex.clone();
            let incumbent = self.shared.incumbent().and_then(|inc| {
                space::Space::exact_inward(self.context.domain(), inc.point().clone())
            });
            let mut vertex = vertex;
            let mut backtracks: u32 = 0;
            let mut batch_cap: usize = 32;
            let max_backtracks = match self.no_incumbent_boost() {
                true => super::MAX_BACKTRACKS.saturating_mul(2),
                false => super::MAX_BACKTRACKS,
            };

            loop {
                // A dive's point is not the node's: rows the families state at it are dropped, and
                // they state them again where the search reaches that point.
                if vertex.integral(self.lp.formulation().map()) {
                    let rounded = vertex.rounded();
                    if !tail::held_rows_satisfied(self.lp.formulation(), &vertex, &rounded) {
                        return Ok(None);
                    }
                    let (offered, _, lazy) =
                        self.submit(point::Point::new(rounded), lazy::Source::Heuristic);
                    self.progress.lazy = self.progress.lazy.add(lazy);
                    return Ok(Some(offered));
                }
                let steering = self.lp.trail().steering();
                let (formulation, engine) = self.lp.parts();
                let domain =
                    domain::Domain::read(engine, formulation.map(), steering).ok_or_else(at)?;
                let candidates =
                    branch::Branching::new(formulation).fractional_integers(&vertex, &domain);
                let batch_size = if self.shared.incumbent().is_none()
                    && candidates.len() > 16
                    && batch_cap > 1
                {
                    (candidates.len() / 8).clamp(1, batch_cap)
                } else {
                    1
                };
                let min_pivots = if batch_size > 1 { 256 } else { 0 };
                let Some(pivots) = self.left_with(before, min_pivots) else {
                    return Ok(self.try_tail_complete(&vertex, before, since, plan.summary));
                };
                let guidance = strategy::DiveGuidance {
                    summary: plan.summary,
                    root_point: plan.root_point,
                    start_vertex: Some(&start_vertex),
                    incumbent: incumbent.as_ref(),
                    pseudocosts: self.guidance.pseudocosts,
                };
                let mark = self.lp.mark();
                let saved_fixpoint = self.guidance.fixpoint;

                let descent = if batch_size > 1 {
                    let batch =
                        plan.strategy
                            .pick_batch(&candidates, &vertex, &guidance, batch_size);
                    if batch.is_empty() {
                        return Ok(None);
                    }
                    let changes: Vec<change::Change> = batch
                        .into_iter()
                        .map(|(candidate, primary_dir)| {
                            Restore::branch_pair(candidate, primary_dir).0
                        })
                        .collect();
                    match self.step(&changes, pivots, depth)? {
                        super::Descent::Dead if backtracks < max_backtracks => {
                            backtracks = backtracks.saturating_add(1);
                            self.lp.undo(mark).map_err(|error| {
                                invariant::Error::engine(&"search::heuristic::descend", &error)
                            })?;
                            self.guidance.fixpoint = saved_fixpoint;
                            batch_cap = (batch_cap / 2).max(1);
                            continue;
                        }
                        other => other,
                    }
                } else {
                    let Some((candidate, primary_dir)) =
                        plan.strategy.pick(&candidates, &vertex, &guidance)
                    else {
                        return Ok(None);
                    };
                    let (first, second) = Restore::branch_pair(candidate, primary_dir);
                    match self.step(&[first], pivots, depth)? {
                        super::Descent::Dead if backtracks < max_backtracks => {
                            backtracks = backtracks.saturating_add(1);
                            self.lp.undo(mark).map_err(|error| {
                                invariant::Error::engine(&"search::heuristic::descend", &error)
                            })?;
                            self.guidance.fixpoint = saved_fixpoint;
                            match self.left_with(before, 0) {
                                Some(alt_pivots) => self.step(&[second], alt_pivots, depth)?,
                                None => {
                                    return Ok(self.try_tail_complete(
                                        &vertex,
                                        before,
                                        since,
                                        plan.summary,
                                    ));
                                }
                            }
                        }
                        descent => descent,
                    }
                };

                match descent {
                    super::Descent::Point(next) => vertex = next,
                    super::Descent::Dead => return Ok(None),
                    super::Descent::Stopped => {
                        return Ok(self.try_tail_complete(&vertex, before, since, plan.summary));
                    }
                }
                if self.job_stopped(before, since) {
                    return Ok(None);
                }
            }
        }

        fn job_stopped(&self, before: lp::Reading, since: Option<work::Units>) -> bool {
            let weights = self.context.weights();
            let spent = self
                .lp
                .spent(weights, before)
                .work()
                .add(weights.propagation(self.progress.touched))
                .add(self.progress.lazy);

            job::Job::after(self.shared.job(), since, spent, control::Point::Heuristic).is_some()
        }

        // LP-free exact activity propagation and rounding tail completion when a dive runs out of LP
        // pivots or work budget while fractional integer columns remain.
        fn try_tail_complete(
            &mut self,
            vertex: &vertex::Vertex,
            before: lp::Reading,
            since: Option<work::Units>,
            summary: &strategy::ColumnSummary,
        ) -> Option<shared::Offered> {
            if self.job_stopped(before, since) {
                return None;
            }
            let (point, touched) = tail::complete(self.lp, vertex, summary.nonzeros());
            self.progress.touched = self.progress.touched.saturating_add(touched);
            let point = point?;

            let (offered, _, lazy) = self.submit(point, lazy::Source::Heuristic);
            self.progress.lazy = self.progress.lazy.add(lazy);
            Some(offered)
        }

        // One rounding step (single or batch fixings), counted when it leaves no point.
        fn step(
            &mut self,
            changes: &[change::Change],
            pivots: solve::Pivots,
            depth: u32,
        ) -> Result<super::Descent, invariant::Error> {
            // A dive's bounds sit one depth below its node, which the dive leaves as it found it.
            let descent = self.round(changes, pivots, depth.saturating_add(1))?;
            if descent == super::Descent::Dead {
                self.shared
                    .record()
                    .event(record::Event::Pruned(record::Prune {
                        site: record::Site::DiveDead,
                        depth,
                    }));
            }

            Ok(descent)
        }

        // One rounding: the bounds, propagation over them, and the LP under the cutoff.
        fn round(
            &mut self,
            changes: &[change::Change],
            pivots: solve::Pivots,
            depth: u32,
        ) -> Result<super::Descent, invariant::Error> {
            let at = || invariant::Error::new(&"search::heuristic::step");
            if self.lp.tighten(changes, trail::Reason::Branch, depth)? == lp::Arrival::Empty {
                return Ok(super::Descent::Dead);
            }

            let level = self.shared.level().id();
            let seed = self
                .guidance
                .fixpoint
                .and_then(|stamp| stamp.changed_columns(self.lp));
            let steering = self.lp.trail().steering();
            let (formulation, engine) = self.lp.parts();
            let domain =
                domain::Domain::read(engine, formulation.map(), steering.clone()).ok_or_else(at)?;
            let propagator = propagation::Propagator::new(
                formulation,
                level,
                self.context.weights(),
                self.context.grain(),
            );
            let (changes, log, completion) =
                match propagator.run_sided_changed(engine, &domain, &steering, seed.as_deref()) {
                    propagation::Propagated::Empty { touched, .. } => {
                        self.progress.touched = self.progress.touched.saturating_add(touched);
                        return Ok(super::Descent::Dead);
                    }
                    propagation::Propagated::Tightened {
                        changes,
                        log,
                        touched,
                        completion,
                        ..
                    } => {
                        self.progress.touched = self.progress.touched.saturating_add(touched);
                        (changes, log, completion)
                    }
                };
            if self.lp.propagate(&changes, &log, depth)? == lp::Arrival::Empty {
                return Ok(super::Descent::Dead);
            }
            self.guidance.fixpoint = (completion == propagation::Completion::Complete)
                .then(|| root::Fixpoint::at(self.lp));

            let before = self.lp.counters();
            let (_, engine) = self.lp.parts();
            let solved = engine
                .solve(solve::Request {
                    budget: solve::Budget { pivots },
                    cutoff: self.cutoff,
                    // A stopped dive reads no bound.
                    bound: solve::Bound::Asked,
                })
                .map_err(|error| invariant::Error::engine(&"search::heuristic::step", &error));
            #[cfg(feature = "testing")]
            let solved = fault::Fault::dived(solved);
            let solved = solved?;
            let descent = match solved {
                outcome::Outcome::Infeasible(_) | outcome::Outcome::Cutoff(_) => {
                    Ok(super::Descent::Dead)
                }
                outcome::Outcome::Unsolved(_) => Ok(super::Descent::Stopped),
                // The engine checks the cutoff only along the way, so an optimum can finish beyond it.
                outcome::Outcome::Optimal(view) => {
                    let safe = match self.cutoff {
                        Some(_) => view.safe().map_err(|error| {
                            invariant::Error::engine(&"search::heuristic::step", &error)
                        }),
                        None => Ok(None),
                    };
                    safe.map(|safe| match (safe, self.cutoff) {
                        (Some(safe), Some(cutoff)) if safe.exceeds(cutoff) => super::Descent::Dead,
                        _ => super::Descent::Point(vertex::Vertex::new(
                            view.values().map(|(_, value)| value).collect(),
                        )),
                    })
                }
            };

            // A dive's LP stopped by its pivots ends the dive, so its pivots are the dive's own under a
            // limit too and it learns no limit's price: the dive's checks stop it.
            self.chunk.learn(
                &self.lp.spent(self.context.weights(), before),
                &job::Pace::idle(),
            );
            descent
        }

        pub(super) fn no_incumbent_boost(&self) -> bool {
            let settings = &self.context.settings().diving;
            self.shared.incumbent().is_none()
                && settings.rapid == crate::tree::propagate::Switch::On
        }

        // The pivots the next LP may take: the per-solve cap, within the work the dive has left at
        // the last LP's work per pivot; none once the dive has spent its deterministic budget.
        fn left_with(&self, before: lp::Reading, min_pivots: u32) -> Option<solve::Pivots> {
            let settings = self.context.settings();
            let weights = self.context.weights();
            let (budget_mult, pivot_mult): (u64, u32) = match self.no_incumbent_boost() {
                true => {
                    let problem = self.lp.formulation().problem();
                    if problem.rows().len() >= 1_500 {
                        (12, 8)
                    } else {
                        (6, 3)
                    }
                }
                false => (1, 1),
            };
            let budget = work::Units::new(settings.diving.budget.get().saturating_mul(budget_mult))
                .min(work::Units::new(
                    settings
                        .diving
                        .grains
                        .times(self.context.grain().units())
                        .get()
                        .saturating_mul(budget_mult),
                ));
            let budget = match (min_pivots > 0, self.shared.incumbent().is_none()) {
                (true, true) => budget.max(work::Units::new(65_536)),
                _ => budget,
            };
            let budget = self
                .guidance
                .budget_cap
                .map_or(budget, |cap| budget.min(cap));
            let used = self
                .lp
                .spent(weights, before)
                .work()
                .add(weights.propagation(self.progress.touched));
            let left = budget.less(used);
            let cap = pivots::Pivots::new(
                settings
                    .diving
                    .pivots
                    .get()
                    .saturating_mul(pivot_mult)
                    .max(min_pivots),
            );

            match left.get() {
                0 => None,
                _ => Some(self.chunk.within(left, cap, u64::MAX)),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::invariant;
        use milp_core::lp::{self, formulation};
        use milp_core::testing::mixed;
        use milp_simplex::{basis, outcome, solve};

        use crate::tree::diving::restore;

        // An engine error as the engine reports its own broken invariant.
        struct Broken;

        impl std::fmt::Display for Broken {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a broken engine invariant")
            }
        }

        impl invariant::Cause for Broken {
            fn origin(&self) -> invariant::Origin {
                invariant::Origin::Engine
            }
        }

        // A small mixed program's node LP at its optimum, with a dive's start read there and a basis
        // kept to renew from, as a build that sets engine errors aside reads it.
        fn started(seed: u64) -> Option<(lp::NodeLp, restore::Restore)> {
            let problem = Arc::new(mixed::Mixed::draw(seed).problem()?);
            let mut lp = lp::NodeLp::new(formulation::Formulation::new(problem).ok()?);
            let (_, engine) = lp.parts();
            let solved = engine
                .solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(u32::MAX),
                    },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                })
                .ok()?;
            if !matches!(solved, outcome::Outcome::Optimal(_)) {
                return None;
            }
            let start = lp.mark();
            let (_, engine) = lp.parts();
            let kept = Some(engine.basis(basis::Weights::Keep));
            let hold = engine.hold();

            Some((lp, restore::Restore { start, hold, kept }))
        }

        // A search error in the descent ends the dive with that error, even where restoring the node LP
        // then met an engine error a kept basis could have set aside.
        #[test]
        fn a_search_error_in_the_descent_is_never_set_aside() {
            let mut seen = 0;
            for seed in 0..8 {
                let Some((mut lp, restore)) = started(seed) else {
                    continue;
                };
                seen += 1;
                let (result, contained) = restore.settle(
                    &mut lp,
                    Err(invariant::Error::new(&"test::descent")),
                    Err(invariant::Error::engine(&"test::restore", &Broken)),
                );

                assert!(!contained);
                assert_eq!(result.map_err(|error| error.at()), Err("test::descent"));
            }
            assert!(seen > 0);
        }

        // An engine error in restoring after a clean descent is set aside: the node LP is renewed from
        // the kept basis and passes its own consistency check.
        #[test]
        fn an_engine_error_in_restoring_after_a_clean_descent_is_set_aside() {
            let mut seen = 0;
            for seed in 0..8 {
                let Some((mut lp, restore)) = started(seed) else {
                    continue;
                };
                seen += 1;
                let (result, contained) = restore.settle(
                    &mut lp,
                    Ok(None),
                    Err(invariant::Error::engine(&"test::restore", &Broken)),
                );

                assert!(contained);
                assert_eq!(result, Ok(None));
                assert!(lp.consistent());
            }
            assert!(seen > 0);
        }

        // A hold overwritten during the dive is the search's own misuse, which the engine refuses: it
        // ends the dive and is never set aside.
        #[test]
        fn a_stale_hold_is_never_set_aside() {
            let mut seen = 0;
            for seed in 0..8 {
                let Some((mut lp, restore)) = started(seed) else {
                    continue;
                };
                seen += 1;
                let (_, engine) = lp.parts();
                let _ = engine.hold();
                let (result, contained) = restore.finish(&mut lp, Ok(None));

                assert!(!contained);
                assert_eq!(
                    result.map_err(|error| error.origin()),
                    Err(invariant::Origin::Search)
                );
            }
            assert!(seen > 0);
        }
    }
}
pub(crate) mod tail {
    //! LP-free exact activity-propagation tail completion for budget-exhausted dives.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming Computation 1(2-3):201-222.

    use milp_core::lp::propagation::activity;
    use milp_core::lp::{self, boxes, formulation, vertex};
    use milp_core::model::column as core_column;
    use milp_core::model::problem;
    use milp_core::space::point;
    use milp_simplex::row as engine_row;

    const ENTRY_CAP: u64 = 262_144;
    const MAX_FLIPS: u32 = 16;

    // Verifies that every problem row held out of the LP engine is satisfied at `vertex` / `rounded`
    // (exact `i128` for pure-integer held rows, `1e-6` tolerance for mixed held rows).
    pub(crate) fn held_rows_satisfied(
        formulation: &formulation::Formulation,
        vertex: &vertex::Vertex,
        rounded: &[i64],
    ) -> bool {
        if formulation.held().is_empty() {
            return true;
        }
        let problem = formulation.problem();
        formulation.held().iter().all(|held| {
            let all_integer = held.terms().iter().all(|(col, _)| {
                problem
                    .columns()
                    .get(col.problem())
                    .is_some_and(|listed| listed.integrality() == core_column::Integrality::Integer)
            });
            if all_integer {
                let activity = held.terms().iter().try_fold(0_i128, |sum, (col, coeff)| {
                    let val = rounded.get(col.slot()).copied()?;
                    sum.checked_add(i128::from(*coeff).checked_mul(i128::from(val))?)
                });
                activity.is_some_and(|act| match held.range() {
                    engine_row::Range::AtMost(upper) => act <= i128::from(upper),
                    engine_row::Range::AtLeast(lower) => act >= i128::from(lower),
                    engine_row::Range::Between(between) => {
                        i128::from(between.lower()) <= act && act <= i128::from(between.upper())
                    }
                    engine_row::Range::Equal(target) => act == i128::from(target),
                })
            } else {
                const TOL: f64 = 1e-6;
                let act: f64 = held
                    .terms()
                    .iter()
                    .map(|(col, coeff)| (*coeff as f64) * vertex.value(*col))
                    .sum();
                match held.range() {
                    engine_row::Range::AtMost(upper) => act <= (upper as f64) + TOL,
                    engine_row::Range::AtLeast(lower) => act >= (lower as f64) - TOL,
                    engine_row::Range::Between(between) => {
                        act >= (between.lower() as f64) - TOL
                            && act <= (between.upper() as f64) + TOL
                    }
                    engine_row::Range::Equal(target) => (act - (target as f64)).abs() <= TOL,
                }
            }
        })
    }

    // Attempts to round and exactly propagate all remaining unsettled integer columns of `lp` from
    // `vertex` without solving additional LPs. Returns `(candidate_point, entries_touched)`.
    pub(crate) fn complete(
        lp: &lp::NodeLp,
        vertex: &vertex::Vertex,
        _nonzeros: u64,
    ) -> (Option<point::Point>, u64) {
        let Some(boxes) = boxes::Boxes::read(lp, &[]) else {
            return (None, 0);
        };
        let problem = lp.formulation().problem();
        let map = lp.formulation().map();
        let mut activities = activity::Activities::within(problem, &boxes);
        let limit = activities.touched().saturating_add(ENTRY_CAP);
        if activities.propagate(limit) != activity::Verdict::Holds {
            return (None, activities.touched());
        }

        let mut order: Vec<(bool, f64, core_column::Id, f64)> = problem
            .columns()
            .iter()
            .filter(|(_, listed)| listed.integrality() == core_column::Integrality::Integer)
            .filter_map(|(prob_col, _)| {
                let (lower, upper) = activities.range(prob_col)?;
                if lower == upper {
                    return None;
                }
                let binary = lower >= 0 && upper <= 1;
                let val = map
                    .column(prob_col)
                    .map_or(0.0, |lp_col| vertex.value(lp_col));
                Some((!binary, (val - val.round()).abs(), prob_col, val))
            })
            .collect();
        order.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.total_cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });

        let mut flips = 0_u32;
        let mut held = true;
        for (_, _, prob_col, val) in order {
            let Some((lower, upper)) = activities.range(prob_col) else {
                held = false;
                break;
            };
            if lower == upper {
                continue;
            }
            let (primary, opposite_opt) = sides(val, (lower, upper));
            let mark = activities.mark();
            match activities.fix(prob_col, primary, limit) {
                activity::Verdict::Holds => continue,
                activity::Verdict::Spent => {
                    activities.undo(mark);
                    held = false;
                    break;
                }
                activity::Verdict::Empty => activities.undo(mark),
            }
            if let Some(opposite) = opposite_opt
                && flips < MAX_FLIPS
            {
                flips = flips.saturating_add(1);
                let alt_mark = activities.mark();
                match activities.fix(prob_col, opposite, limit) {
                    activity::Verdict::Holds => continue,
                    activity::Verdict::Empty | activity::Verdict::Spent => {
                        activities.undo(alt_mark);
                        held = false;
                        break;
                    }
                }
            }
            held = false;
            break;
        }
        let touched = activities.touched();
        if !held {
            return (None, touched);
        }

        let values: Option<Vec<i64>> = problem
            .columns()
            .iter()
            .map(|(prob_col, listed)| {
                let (lower, upper) = activities.range(prob_col)?;
                let chosen = match listed.integrality() {
                    core_column::Integrality::Integer => {
                        if lower != upper {
                            return None;
                        }
                        lower
                    }
                    core_column::Integrality::Continuous => {
                        let val = map
                            .column(prob_col)
                            .map_or(0.0, |lp_col| vertex.value(lp_col));
                        nearest(val, (lower, upper))
                    }
                };
                i64::try_from(chosen).ok()
            })
            .collect();
        let Some(values) = values else {
            return (None, touched);
        };
        if !pure_integer_feasible(problem, &boxes, &values) {
            return (None, touched);
        }

        (Some(point::Point::new(values)), touched)
    }

    fn nearest(value: f64, (lower, upper): (i128, i128)) -> i128 {
        let whole = value.round();
        let rounded = match whole.is_finite() && whole.abs() < 9.0e15 {
            true => i128::from(whole as i64),
            false => lower,
        };

        rounded.clamp(lower, upper.max(lower))
    }

    fn sides(value: f64, (lower, upper): (i128, i128)) -> (i128, Option<i128>) {
        let primary = nearest(value, (lower, upper));
        let clamped_upper = upper.max(lower);
        if !value.is_finite() || value.abs() >= 9.0e15 {
            let alt = match primary < clamped_upper {
                true => primary.saturating_add(1),
                false => primary.saturating_sub(1),
            }
            .clamp(lower, clamped_upper);
            return (primary, (alt != primary).then_some(alt));
        }
        let fl = i128::from(value.floor() as i64).clamp(lower, clamped_upper);
        let cl = i128::from(value.ceil() as i64).clamp(lower, clamped_upper);
        let opposite = if fl != cl {
            if primary == fl { cl } else { fl }
        } else if primary < clamped_upper && value >= primary as f64 {
            primary.saturating_add(1)
        } else if primary > lower {
            primary.saturating_sub(1)
        } else {
            primary.saturating_add(1)
        }
        .clamp(lower, clamped_upper);

        (primary, (opposite != primary).then_some(opposite))
    }

    fn pure_integer_feasible(
        problem: &problem::MipProblem,
        boxes: &boxes::Boxes,
        values: &[i64],
    ) -> bool {
        for (col_id, listed) in problem.columns().iter() {
            if listed.integrality() != core_column::Integrality::Integer {
                continue;
            }
            let Some(&val) = values.get(col_id.slot()) else {
                return false;
            };
            if let core_column::Side::Finite(lower) = listed.lower()
                && val < lower
            {
                return false;
            }
            if let core_column::Side::Finite(upper) = listed.upper()
                && val > upper
            {
                return false;
            }
            if let Some((lower, upper)) = boxes.problem_column_sides(col_id) {
                if let core_column::Side::Finite(lo) = lower
                    && val < lo
                {
                    return false;
                }
                if let core_column::Side::Finite(hi) = upper
                    && val > hi
                {
                    return false;
                }
            }
        }
        for (row_id, row) in problem.rows().iter() {
            let all_integer = row.terms().iter().all(|(col, _)| {
                problem
                    .columns()
                    .get(*col)
                    .is_some_and(|listed| listed.integrality() == core_column::Integrality::Integer)
            });
            if !all_integer {
                continue;
            }
            let activity = row.terms().iter().try_fold(0_i128, |sum, (col, coeff)| {
                let val = values.get(col.slot()).copied()?;
                sum.checked_add(i128::from(*coeff).checked_mul(i128::from(val))?)
            });
            let Some(act) = activity else {
                return false;
            };
            let range_ok = match row.range() {
                engine_row::Range::AtMost(upper) => act <= i128::from(upper),
                engine_row::Range::AtLeast(lower) => act >= i128::from(lower),
                engine_row::Range::Between(between) => {
                    i128::from(between.lower()) <= act && act <= i128::from(between.upper())
                }
                engine_row::Range::Equal(target) => act == i128::from(target),
            };
            if !range_ok {
                return false;
            }
            if let Some(interval) = boxes.problem_row(row_id) {
                let steering = boxes.problem_row_steering(row_id);
                if !steering.lower && act < i128::from(interval.lower()) {
                    return false;
                }
                if !steering.upper && act > i128::from(interval.upper()) {
                    return false;
                }
            }
        }

        true
    }
}

use milp_core::certificate::proof;
use milp_core::control::{job, tally, work};
use milp_core::invariant;
#[cfg(feature = "testing")]
use milp_core::lp::fault;
use milp_core::lp::{self, chunk, domain, vertex};
use milp_core::model::{row, value};
use milp_core::space::{self, lazy, point, record, shared};
use milp_simplex::{basis, engine};

use crate::branch::pseudocost;
use crate::effort;
use crate::heur::{candidate, evaluator, shift_propagate};
use crate::node;
use crate::tree::{self, context, lowered, propagate, root, settings, settle};

/// Maximum number of dead-end opposite-side backtracks allowed inside a single [`Dive`].
pub const MAX_BACKTRACKS: u32 = 3;

/// Diversified LP-guided rounding dive heuristic run from a level root or node LP optimum.
///
/// Repeatedly selects a fractional integer column and primary rounding direction according to
/// the active [`strategy::Strategy`], propagates, and re-solves with bounded pivots (allowing up
/// to [`MAX_BACKTRACKS`] opposite-side backtracks on dead ends) until an integral point is
/// reached, the dive finishes via LP-free propagation tail completion, the subproblem closes, or
/// the dive budget is spent. The parent LP state is restored (or renewed on contained engine
/// faults) on return.
pub struct Dive<'d, 'c, S, A> {
    lp: &'d mut lp::NodeLp,
    shared: &'d mut S,
    cutoff: Option<i64>,
    context: context::Context<'c, A>,
    chunk: chunk::Chunk,
    guidance: Guidance<'d>,
    progress: Progress,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Guidance<'d> {
    pub(crate) strategy: Option<strategy::Strategy>,
    pub(crate) pseudocosts: Option<&'d pseudocost::Pseudocosts>,
    pub(crate) fixpoint: Option<root::Fixpoint>,
    pub(crate) budget_cap: Option<work::Units>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Progress {
    pub(crate) touched: u64,
    pub(crate) lazy: work::Units,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunOutcome {
    #[cfg(feature = "testing")]
    Skipped,
    Completed(Option<shared::Offered>),
}

impl<'d, 'c, S, A> Dive<'d, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    /// Creates a rounding dive runner over `lp`, `shared`, optional `cutoff`, and `context`.
    pub fn new(
        lp: &'d mut lp::NodeLp,
        shared: &'d mut S,
        cutoff: Option<i64>,
        context: context::Context<'c, A>,
    ) -> Dive<'d, 'c, S, A> {
        let chunk = chunk::Chunk::new(lp, context.weights());

        Dive {
            lp,
            shared,
            cutoff,
            context,
            chunk,
            guidance: Guidance::default(),
            progress: Progress::default(),
        }
    }

    /// Attaches cross-level `pseudocosts` used by [`strategy::Strategy::Guided`] when no incumbent
    /// is held.
    pub fn with_pseudocosts(
        mut self,
        pseudocosts: Option<&'d pseudocost::Pseudocosts>,
    ) -> Dive<'d, 'c, S, A> {
        self.guidance.pseudocosts = pseudocosts;
        self
    }

    /// Overrides the chunk sizer used inside [`Dive`] LP solves.
    pub(crate) fn with_chunk(mut self, chunk: chunk::Chunk) -> Dive<'d, 'c, S, A> {
        self.chunk = chunk;
        self
    }

    /// Overrides the automatic [`strategy::DiveLedger`] selection with an explicit `strategy`.
    pub fn with_strategy(mut self, strategy: strategy::Strategy) -> Dive<'d, 'c, S, A> {
        self.guidance.strategy = Some(strategy);
        self
    }

    /// Submits an integral node optimum or runs a diversified rounding dive from a fractional
    /// first optimum when scheduled and the gap exceeds one objective grid step.
    ///
    /// Returns any lazy rows emitted when a lazy family rejects the node's own integral optimum
    /// paired with total deterministic work spent.
    pub fn attempt(
        self,
        node: &node::Node,
        vertex: &vertex::Vertex,
        tree: &mut tree::Tree,
        grid: Option<i128>,
        pass: settle::Pass,
    ) -> (
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        work::Units,
    ) {
        let (rows, _, work) = self.attempt_certified(node, vertex, tree, grid, pass);
        (rows, work)
    }

    pub(crate) fn attempt_certified(
        mut self,
        node: &node::Node,
        vertex: &vertex::Vertex,
        tree: &mut tree::Tree,
        grid: Option<i128>,
        pass: settle::Pass,
    ) -> (
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        settle::Certification,
        work::Units,
    ) {
        if vertex.integral(self.lp.formulation().map()) {
            let (_, rows, cert, work) =
                self.submit_certified(point::Point::new(vertex.rounded()), lazy::Source::Node);
            return (rows, cert, work);
        }
        let is_root = node.place() == node::Place::Root;
        let adaptive = matches!(tree.effort().mode(), effort::EffortMode::Adaptive(_));
        let mut rapid_work = work::Units::new(0);
        let rapid_due = match adaptive {
            true => {
                is_root
                    || tree
                        .effort()
                        .heuristic_due(effort::HeuristicKind::RapidDive)
            }
            false => matches!(tree.nodes_processed(), 0 | 4 | 16 | 48 | 128 | 320 | 768),
        };
        if self.context.settings().diving.rapid == propagate::Switch::On
            && self.shared.incumbent().is_none()
            && pass == settle::Pass::First
            && rapid_due
        {
            let this_work = self.run_rapid(vertex);
            rapid_work = rapid_work.add(this_work);
            let outcome = match self.shared.incumbent().is_some() {
                true => effort::HeurOutcome::FoundIncumbent,
                false => effort::HeurOutcome::NoProgress,
            };
            tree.effort_mut().record_heuristic_work(
                effort::HeuristicKind::RapidDive,
                outcome,
                this_work,
            );
            if self.shared.incumbent().is_some() {
                return (Ok(Vec::new()), settle::Certification::Proved, rapid_work);
            }
        }
        if self.context.settings().diving.lp_jump == propagate::Switch::On
            && pass == settle::Pass::First
        {
            let extended = self.context.settings().diving.extended_no_inc == propagate::Switch::On;
            let lp_jump_due = match adaptive {
                true => is_root || tree.effort().heuristic_due(effort::HeuristicKind::LpJump),
                false => match extended {
                    true => is_root || matches!(tree.nodes_processed(), 4 | 16 | 48 | 128 | 320),
                    false => {
                        is_root
                            || matches!(tree.nodes_processed(), 4 | 16 | 48 | 128 | 320 | 768)
                            || (tree.nodes_processed() >= 1_024
                                && tree.nodes_processed().is_multiple_of(512))
                    }
                },
            };
            if self.shared.incumbent().is_none() && lp_jump_due {
                let jump_idx = match is_root {
                    true => 0,
                    false => tree.nodes_processed(),
                };
                let jump_work = self.run_lp_jump_feasible(vertex, jump_idx);
                rapid_work = rapid_work.add(jump_work);
                let outcome = match self.shared.incumbent().is_some() {
                    true => effort::HeurOutcome::FoundIncumbent,
                    false => effort::HeurOutcome::NoProgress,
                };
                tree.effort_mut().record_heuristic_work(
                    effort::HeuristicKind::LpJump,
                    outcome,
                    jump_work,
                );
                if self.shared.incumbent().is_some() {
                    return (Ok(Vec::new()), settle::Certification::Proved, rapid_work);
                }
            } else if self.shared.incumbent().is_some()
                && match adaptive {
                    true => lp_jump_due,
                    false => is_root || tree.nodes_processed() == 48,
                }
                && tree.has_gap(node.bound(), self.shared.value())
            {
                let jump_idx = match is_root {
                    true => 0,
                    false => tree.nodes_processed(),
                };
                let before_val = self.shared.value();
                let jump_work = self.run_lp_jump_polish(vertex, node.bound(), jump_idx);
                rapid_work = rapid_work.add(jump_work);
                let outcome = match self.shared.value() != before_val {
                    true => effort::HeurOutcome::FoundIncumbent,
                    false => effort::HeurOutcome::NoProgress,
                };
                tree.effort_mut().record_heuristic_work(
                    effort::HeuristicKind::LpJump,
                    outcome,
                    jump_work,
                );
                if !self.shared.open() {
                    return (Ok(Vec::new()), settle::Certification::Proved, rapid_work);
                }
            }
        }
        let nodes = self.shared.counters().nodes();
        let no_inc_boost = self.no_incumbent_boost();
        let due = match adaptive {
            true => is_root || tree.effort().heuristic_due(effort::HeuristicKind::Dive),
            false => match no_inc_boost {
                true => {
                    node.place() == node::Place::Root
                        || (nodes > 0
                            && (nodes.is_multiple_of(24)
                                || (nodes < 64 && nodes.is_multiple_of(16))))
                }
                false => self.context.settings().dive_due(node.place(), nodes),
            },
        };
        let wide = match self.context.settings().frontier.polish_gap {
            propagate::Switch::On => tree.has_gap(node.bound(), self.shared.value()),
            propagate::Switch::Off => tree.wide(
                node.bound(),
                self.shared.value().and_then(value::Value::integral),
                grid,
            ),
        };
        if !due
            || !wide
            || pass != settle::Pass::First
            || self.context.settings().diving.budget.get() == 0
        {
            return (Ok(Vec::new()), settle::Certification::Proved, rapid_work);
        }

        let has_incumbent = self.shared.incumbent().is_some();
        let has_root_point = tree.root().point().is_some();
        let chosen = self.guidance.strategy.unwrap_or_else(|| {
            tree.dive_ledger()
                .select(tree.nodes_processed(), has_incumbent, has_root_point)
        });
        let summary = tree.dive_summary(self.lp.formulation().problem());
        let (ran, outcome, work) =
            self.run(vertex, node.depth(), chosen, &summary, tree.root().point());
        match outcome {
            RunOutcome::Completed(offered) => {
                let improved = offered == Some(shared::Offered::Improved);
                tree.dive_ledger_mut().record(chosen, improved, work);
                let heur_outcome = match improved {
                    true => effort::HeurOutcome::FoundIncumbent,
                    false => effort::HeurOutcome::NoProgress,
                };
                tree.effort_mut().record_heuristic_work(
                    effort::HeuristicKind::Dive,
                    heur_outcome,
                    work,
                );
            }
            #[cfg(feature = "testing")]
            RunOutcome::Skipped => {}
        }
        (
            ran.map(|()| Vec::new()),
            settle::Certification::Proved,
            work.add(rapid_work),
        )
    }

    /// Submits the level's first root optimum if integral, or runs an opening rounding dive when
    /// no incumbent is held within one grid step of `bound`.
    pub fn opening(
        mut self,
        vertex: &vertex::Vertex,
        bound: Option<i128>,
        grid: Option<i128>,
    ) -> (Result<(), invariant::Error>, work::Units) {
        if vertex.integral(self.lp.formulation().map()) {
            // The root's node solves this optimum again and states the rows there.
            let (_, rows, work) =
                self.submit(point::Point::new(vertex.rounded()), lazy::Source::Node);
            return (rows.map(|_| ()), work);
        }
        let wide = match (
            self.shared.value().and_then(value::Value::integral),
            bound,
            grid,
        ) {
            (Some(value), Some(bound), Some(grid)) => value > bound.saturating_add(grid),
            _ => true,
        };
        if !wide || self.context.settings().diving.budget.get() == 0 {
            return (Ok(()), work::Units::new(0));
        }

        let chosen = self
            .guidance
            .strategy
            .unwrap_or(strategy::Strategy::Coefficient);
        let summary = strategy::ColumnSummary::from_problem(
            self.lp.formulation().problem(),
            self.shared.level().id(),
        );
        let (ran, _, work) = self.run(vertex, 0, chosen, &summary, None);
        if ran.is_ok()
            && self.context.settings().diving.rapid == propagate::Switch::On
            && self.shared.incumbent().is_none()
        {
            let rapid_work = self.run_rapid(vertex);
            return (ran, work.add(rapid_work));
        }

        (ran, work)
    }

    pub(crate) fn run_sprint_first_point(
        &mut self,
        vertex: &vertex::Vertex,
        cycle: u32,
        budget_cap: work::Units,
    ) -> work::Units {
        let mut total = self.run_rapid_capped(vertex, Some(budget_cap));
        if self.shared.incumbent().is_some() || total >= budget_cap {
            return total;
        }
        let remaining = budget_cap.less(total);
        let nonzeros: u64 = self
            .lp
            .formulation()
            .problem()
            .rows()
            .iter()
            .map(|(_, r)| u64::try_from(r.terms().len()).unwrap_or(u64::MAX))
            .fold(0, u64::saturating_add);
        if cycle == 0 && remaining.get() > 0 {
            let (point, touched) = tail::complete(self.lp, vertex, nonzeros);
            let tail_work = self.context.weights().polish(touched);
            if touched > 0 {
                self.shared.count(tally::Tally::polished(touched));
            }
            total = total.add(tail_work);
            if let Some(found) = point {
                let (_, _, sub_work) = self.submit(found, lazy::Source::Heuristic);
                total = total.add(sub_work);
            }
        }

        total
    }

    pub(crate) fn run_sprint_dive(
        mut self,
        vertex: &vertex::Vertex,
        cycle: u32,
        budget_cap: work::Units,
    ) -> (Result<(), invariant::Error>, work::Units) {
        if self.context.settings().diving.budget.get() == 0 {
            return (Ok(()), work::Units::new(0));
        }
        self.guidance.budget_cap = Some(budget_cap);
        let strategy = match cycle % 4 {
            0 => strategy::Strategy::Coefficient,
            1 => strategy::Strategy::Fractional,
            2 => strategy::Strategy::VectorLength,
            _ => strategy::Strategy::Guided,
        };
        let summary = strategy::ColumnSummary::from_problem(
            self.lp.formulation().problem(),
            self.shared.level().id(),
        );
        let (ran, _, work) = self.run(vertex, 0, strategy, &summary, None);

        (ran, work)
    }

    pub(crate) fn run_sprint_jump(
        mut self,
        vertex: &vertex::Vertex,
        cycle: u32,
        budget_cap: work::Units,
    ) -> work::Units {
        self.run_lp_jump_feasible_capped(vertex, u64::from(cycle), Some(budget_cap))
    }

    fn run_rapid(&mut self, vertex: &vertex::Vertex) -> work::Units {
        self.run_rapid_capped(vertex, None)
    }

    fn run_rapid_capped(
        &mut self,
        vertex: &vertex::Vertex,
        budget_cap: Option<work::Units>,
    ) -> work::Units {
        let diving = &self.context.settings().diving;
        let extended = diving.rapid_starts == settings::RapidStarts::Extended
            || diving.extended_no_inc == propagate::Switch::On;
        let starts = match extended {
            true => shift_propagate::StartSet::Extended,
            false => shift_propagate::StartSet::Standard,
        };
        let problem = self.lp.formulation().problem();
        let nonzeros: u64 = problem
            .rows()
            .iter()
            .map(|(_, r)| r.terms().len() as u64)
            .fold(0, u64::saturating_add);
        let (bounds, lp_values) = self.read_rapid_state(vertex);
        let mut limit = nonzeros.saturating_mul(8).clamp(128_000, 2_000_000);
        if let Some(cap) = budget_cap {
            let per = self.context.weights().polish(1_000).get().max(1);
            let max_entries = cap.get().saturating_mul(1_000) / per;
            if max_entries == 0 {
                return work::Units::new(0);
            }
            limit = limit.min(max_entries);
        }
        let outcome = shift_propagate::ShiftPropagate::new(problem, self.shared.level().id())
            .run_with_set(&bounds, &lp_values, limit, starts);
        let polish_work = self.context.weights().polish(outcome.touched);
        if outcome.touched > 0 {
            self.shared.count(tally::Tally::polished(outcome.touched));
        }
        if let Some(found) = outcome.point {
            let (_, _, sub_work) = self.submit(found, lazy::Source::Heuristic);
            return polish_work.add(sub_work);
        }

        polish_work
    }

    pub(super) fn read_rapid_state(&self, vertex: &vertex::Vertex) -> (Vec<(i64, i64)>, Vec<f64>) {
        let problem = self.lp.formulation().problem();
        let map = self.lp.formulation().map();
        let engine = self.lp.engine();
        let ncols = problem.columns().len();
        let mut bounds = Vec::with_capacity(ncols);
        let mut lp_values = Vec::with_capacity(ncols);
        for (prob_col, listed) in problem.columns().iter() {
            let (lo, hi, val) = match map.column(prob_col) {
                Some(lp_col) => {
                    let b = engine
                        .bounds(milp_simplex::bound::Target::Column(lp_col.column()))
                        .map_or_else(
                            || (listed.bounds().lower(), listed.bounds().upper()),
                            |b| (b.lower(), b.upper()),
                        );
                    (b.0, b.1, vertex.value(lp_col))
                }
                None => (listed.bounds().lower(), listed.bounds().upper(), 0.0),
            };
            bounds.push((lo, hi));
            lp_values.push(val);
        }
        (bounds, lp_values)
    }

    /// Submits the unique integer assignment determined by a fully integer-fixed node `domain`.
    pub fn exhausted(
        self,
        vertex: &vertex::Vertex,
        domain: &domain::Domain,
    ) -> (
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        work::Units,
    ) {
        let (rows, _, work) = self.exhausted_certified(vertex, domain);
        (rows, work)
    }

    pub(crate) fn exhausted_certified(
        mut self,
        vertex: &vertex::Vertex,
        domain: &domain::Domain,
    ) -> (
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        settle::Certification,
        work::Units,
    ) {
        let assignment = domain.assignment(self.lp.formulation().map(), vertex);

        let (_, rows, cert, work) =
            self.submit_certified(point::Point::new(assignment), lazy::Source::Node);
        (rows, cert, work)
    }

    pub(crate) fn with_fixpoint(mut self, fixpoint: Option<root::Fixpoint>) -> Dive<'d, 'c, S, A> {
        self.guidance.fixpoint = fixpoint;
        self
    }

    // An integral point, through the evaluator on the problem with no rank to beat, since the
    // shared state ranks what it is offered. Its acceptance charges no state, as the domain's
    // verdict never did on this route, so no schedule reads it; the job's clock is charged it
    // directly at the settings' weight, where a job was lent. Its evaluation counts are forwarded in
    // full (for example, completion counts kept apart and exact bound corrections). What the
    // caller's check reported reading of a node's own point is counted and priced into the
    // returned work, once, here and on no other route. A rejected point
    // counts as kept. On a problem with lazy families their work is counted and returned in full,
    // for the action's work to charge to the job, and a family's rejection is recorded with its
    // rows, which come back for the caller to keep or drop; the completed point is what is
    // offered. A family that rejects a node's own point and states no row the node LP can read
    // is an invariant error: the node could neither cut the point off nor close on it.
    fn submit(
        &mut self,
        point: point::Point,
        source: lazy::Source,
    ) -> (
        shared::Offered,
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        work::Units,
    ) {
        let (offered, rows, _, work) = self.submit_certified(point, source);
        (offered, rows, work)
    }

    fn submit_certified(
        &mut self,
        point: point::Point,
        source: lazy::Source,
    ) -> (
        shared::Offered,
        Result<Vec<(lazy::Id, row::Row)>, invariant::Error>,
        settle::Certification,
        work::Units,
    ) {
        let mut meter = work::Meter::default();
        let checked = evaluator::Evaluator.evaluate_checked(
            candidate::Candidate::Integral(point),
            source,
            self.lp.formulation().problem(),
            (&space::Identity, self.context.domain()),
            None,
            (&mut meter, &mut job::Pace::idle()),
        );
        let counted = meter.tally();
        if counted != tally::Tally::default() {
            self.shared.count(counted);
        }
        if let Some(job) = self.shared.job() {
            let weight = u64::from(self.context.settings().level.submit_per_64);
            job.outside(meter.spent().portion(weight, 64));
        }
        let accepted = match source {
            lazy::Source::Node => {
                let reported = meter.reported();
                if reported > 0 {
                    self.shared.count(tally::Tally::acceptance(reported));
                }
                self.context.weights().accepted(reported)
            }
            lazy::Source::Heuristic | lazy::Source::Start | lazy::Source::Caller => {
                work::Units::new(0)
            }
        };
        let (evaluated, rows, judged, families) = checked.into_parts();
        let work = match self.lp.formulation().problem().families().is_empty() {
            true => work::Units::new(0),
            false => self.families(&rows, source, &families),
        }
        .add(accepted);

        let rows_empty = rows.is_empty();
        let cert = match &evaluated {
            Ok(solution)
                if source == lazy::Source::Node
                    && rows_empty
                    && solution.proof().optimality() == proof::Optimality::Unproved =>
            {
                settle::Certification::Unproved
            }
            Err(candidate::Rejection::Refused(refusal))
                if source == lazy::Source::Node && rows_empty && !refusal.judged() =>
            {
                settle::Certification::Unproved
            }
            _ => settle::Certification::Proved,
        };
        let offered = match evaluated {
            Ok(solution) => match solution.outward(self.context.domain()) {
                Some(solution) => self.shared.offer(solution),
                None => shared::Offered::Kept,
            },
            Err(
                candidate::Rejection::NotBetter
                | candidate::Rejection::Infeasible
                | candidate::Rejection::Refused(_),
            ) => shared::Offered::Kept,
        };
        let unstated = source == lazy::Source::Node
            && judged == candidate::Judged::Rejected
            && rows.is_empty();
        let rows = match unstated {
            true => Err(invariant::Error::new(&"search::heuristic::submit")),
            false => Ok(rows),
        };
        (offered, rows, cert, work)
    }

    // The lazy families' share of a submitted point: their work, counted, and each rejecting
    // family recorded with its rows.
    fn families(
        &mut self,
        rows: &[(lazy::Id, row::Row)],
        source: lazy::Source,
        families: &work::Meter,
    ) -> work::Units {
        self.shared.count(families.tally());
        let mut rejecting: Vec<(lazy::Id, u64)> = Vec::new();
        for (family, _) in rows {
            match rejecting.last_mut() {
                Some((last, count)) if last == family => *count = count.saturating_add(1),
                _ => rejecting.push((*family, 1)),
            }
        }
        for (family, count) in rejecting {
            self.shared.record().event(record::Event::Lazy {
                source,
                family,
                rows: count,
            });
        }

        families.spent()
    }
}

/// Result of one rounding step inside a [`Dive`].
#[derive(Clone, Debug, PartialEq)]
pub enum Descent {
    /// LP re-solved to a new feasible vertex.
    Point(vertex::Vertex),
    /// Fixing proved infeasible or exceeded the active cutoff.
    Dead,
    /// LP hit its pivot limit before reaching an optimum.
    Stopped,
}

// Whether a heuristic that drives the node LP sets an engine error aside, renewing the engine
// from a snapshot taken before it began, or ends the solve on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Containment {
    Contained,
    Ended,
}

impl Containment {
    pub(crate) fn ruled() -> Containment {
        #[cfg(feature = "testing")]
        if fault::Fault::containment() == fault::Containment::Forced {
            return Containment::Contained;
        }

        match cfg!(debug_assertions) {
            true => Containment::Ended,
            false => Containment::Contained,
        }
    }

    // The basis to renew the engine from, read where the heuristic begins, before it moves the
    // engine; none where nothing is set aside, so such a build pays nothing for it.
    pub(crate) fn kept(self, engine: &engine::Engine) -> Option<basis::Snapshot> {
        match self {
            Containment::Contained => Some(engine.basis(basis::Weights::Keep)),
            Containment::Ended => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::certificate::proof;
    use milp_core::control::{net, tally, work};
    use milp_core::cut::{families, gomory, local, settings as cut_settings};
    use milp_core::invariant;
    use milp_core::lp::{self, chunk, domain, formulation, vertex};
    use milp_core::model::{
        builder, column as core_column, level, problem, row as core_row, value,
    };
    use milp_core::space::{
        self, acceptor, change as core_change, hold, node as core_node, point, record,
        shared as core_shared, solution,
    };
    use milp_core::testing::shared as test_shared;
    use milp_simplex::{column as engine_column, outcome, row as engine_row, solve};

    use crate::node::bound;
    use crate::tree::diving::{strategy, tail};
    use crate::tree::{self, constants, diving as heuristic, settings, settle};

    #[derive(Clone, Debug)]
    struct PureOracle {
        problem: Arc<problem::MipProblem>,
    }

    impl PureOracle {
        fn new(problem: Arc<problem::MipProblem>) -> PureOracle {
            PureOracle { problem }
        }

        fn level_value(&self, point: &point::Point) -> i128 {
            let Some(lvl) = self.problem.objectives().level(level::Id::new(0)) else {
                return 0;
            };
            let Some(obj) = self.problem.objectives().objective(lvl.objective()) else {
                return lvl.offset();
            };
            let sum: i128 = obj
                .terms()
                .iter()
                .map(|(col, coeff)| {
                    let x = point.values().get(col.slot()).copied().unwrap_or(0);
                    i128::from(*coeff) * i128::from(x)
                })
                .sum();
            sum + lvl.offset()
        }

        fn ranked(&self, point: &point::Point) -> solution::Rank {
            solution::Rank::new(vec![self.level_value(point)], Vec::new())
        }
    }

    impl acceptor::Acceptor for PureOracle {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            Ok(proof::Accepted::new(point.clone(), self.ranked(point)))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            self.ranked(witness)
        }
    }

    impl hold::HoldLowering for PureOracle {
        fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<core_column::Id>, Vec<core_row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl milp_core::cut::base::BaseSource for PureOracle {}
    impl space::Space for PureOracle {}

    #[derive(Clone, Debug)]
    struct TestDomain {
        oracle: PureOracle,
        counters: record::Counters,
        dives: u64,
        dive_dead: u64,
    }

    impl TestDomain {
        fn new(oracle: PureOracle) -> TestDomain {
            TestDomain {
                oracle,
                counters: record::Counters::default(),
                dives: 0,
                dive_dead: 0,
            }
        }
    }

    impl record::Recorder for TestDomain {
        fn count(&mut self, _tally: tally::Tally) {}
        fn time(&mut self, _span: record::Span) {}
        fn event(&mut self, event: record::Event) {
            match event {
                record::Event::Dived { .. } => self.dives = self.dives.saturating_add(1),
                record::Event::Pruned(record::Prune {
                    site: record::Site::DiveDead,
                    ..
                }) => self.dive_dead = self.dive_dead.saturating_add(1),
                _ => {}
            }
        }
    }

    impl test_shared::Domain for TestDomain {
        type Witness = point::Point;
        type Rank = solution::Rank;
        type Method = ();

        fn rank(&self, witness: &point::Point, _lvl: level::Id) -> Option<solution::Rank> {
            Some(self.oracle.ranked(witness))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn counters(&self) -> &record::Counters {
            &self.counters
        }

        fn switched(&mut self, _level: level::View) {}
        fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}
        fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}
        fn fixed(&mut self, _level: level::Id, _change: core_change::Change) {}
    }

    // Two disjoint weighted 3-cycles (a0, a1, a2) and (b0, b1, b2):
    // Each cycle has x0 + x1 >= 1, x1 + x2 >= 1, x0 + x2 >= 1 with costs (1, 5, 5).
    // LP optimum puts every column at 0.5 (objective 11.0).
    // Fixing x0 = 0 forces x1 = x2 = 1 (cost 10 per cycle); fixing x0 = 1 gives cost 6 per cycle.
    fn two_weighted_cycles() -> Option<Arc<problem::MipProblem>> {
        let mut b = builder::Builder::new();
        let bin = engine_column::Bounds::new(0, 1).ok()?;
        let tag = core_row::Origin::Model(core_row::Tag::new(0));
        let mut obj_terms = Vec::new();
        for _ in 0..2 {
            let c0 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let c1 = b.column(bin, core_column::Integrality::Integer).ok()?;
            let c2 = b.column(bin, core_column::Integrality::Integer).ok()?;
            b.row(vec![(c0, 1), (c1, 1)], engine_row::Range::AtLeast(1), tag)
                .ok()?;
            b.row(vec![(c1, 1), (c2, 1)], engine_row::Range::AtLeast(1), tag)
                .ok()?;
            b.row(vec![(c0, 1), (c2, 1)], engine_row::Range::AtLeast(1), tag)
                .ok()?;
            obj_terms.push((c0, 1));
            obj_terms.push((c1, 5));
            obj_terms.push((c2, 5));
        }
        let obj = b.objective(obj_terms).ok()?;
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .ok()?;
        Some(Arc::new(b.build()))
    }

    fn solve_root(lp: &mut lp::NodeLp) -> Option<vertex::Vertex> {
        let (_, engine) = lp.parts();
        match engine
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(u32::MAX),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .ok()?
        {
            outcome::Outcome::Optimal(view) => Some(vertex::Vertex::new(
                view.values().map(|(_, val)| val).collect(),
            )),
            _ => None,
        }
    }

    fn make_constants(cfg: settings::Settings) -> constants::Constants {
        let unit = work::Units::new(8_192);
        constants::Constants::new(
            families::Families::of(families::Mode::Off),
            gomory::settings::Settings::default(),
            cut_settings::Settings::default(),
            cfg,
            work::Weights::default(),
            work::Grain::new(unit, unit),
            net::SafetyNet::Off,
        )
    }

    #[test]
    fn multi_backtrack_dive_recovers_after_two_dead_ends_and_restores_lp() {
        let ran = (|| -> Option<()> {
            let problem = two_weighted_cycles()?;
            let oracle = PureOracle::new(Arc::clone(&problem));
            let mut node_lp = lp::NodeLp::new(formulation::Formulation::new(problem).ok()?);
            let vertex = solve_root(&mut node_lp)?;
            let before_domain = domain::Domain::read(
                node_lp.engine(),
                node_lp.formulation().map(),
                node_lp.trail().steering(),
            )?;
            let mut tree = tree::Tree::new(tree::Init {
                level: level::Id::new(0),
                position: level::Position::Last,
                root: node_lp.mark(),
                bound: bound::Bound::At(value::Value::from(11)),
                chunk: chunk::Chunk::new(&node_lp, work::Weights::default()),
                epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
                separators: None,
                local: local::Local::default(),
            });
            let node = tree.take(None)?.into_node();
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            );
            let consts = make_constants(settings::Settings::default());

            // Cutoff 13 forces BOTH a0=0 (cost 15.5) and b0=0 (cost 16) to die, requiring 2 backtracks
            // inside a single Fractional dive to reach the optimum of 12.
            let (rows, _) =
                heuristic::Dive::new(&mut node_lp, &mut shared, Some(13), consts.context(&oracle))
                    .with_strategy(strategy::Strategy::Fractional)
                    .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First);
            assert!(rows.is_ok());
            assert_eq!(
                core_shared::Shared::value(&shared),
                Some(value::Value::from(12))
            );
            assert_eq!(shared.domain().dives, 1);
            assert!(shared.domain().dive_dead >= 2);
            assert_eq!(
                tree.dive_ledger()
                    .stats(strategy::Strategy::Fractional)
                    .calls,
                1
            );
            assert_eq!(
                tree.dive_ledger()
                    .stats(strategy::Strategy::Fractional)
                    .found,
                1
            );
            assert!(node_lp.consistent());
            assert_eq!(
                domain::Domain::read(
                    node_lp.engine(),
                    node_lp.formulation().map(),
                    node_lp.trail().steering(),
                ),
                Some(before_domain)
            );
            Some(())
        })();
        assert!(ran.is_some());
    }

    #[test]
    fn propagation_tail_completion_finishes_budget_exhausted_dive() {
        let ran = (|| -> Option<()> {
            let problem = two_weighted_cycles()?;
            let oracle = PureOracle::new(Arc::clone(&problem));
            let mut node_lp = lp::NodeLp::new(formulation::Formulation::new(problem).ok()?);
            let vertex = solve_root(&mut node_lp)?;
            let mut tree = tree::Tree::new(tree::Init {
                level: level::Id::new(0),
                position: level::Position::Last,
                root: node_lp.mark(),
                bound: bound::Bound::At(value::Value::from(11)),
                chunk: chunk::Chunk::new(&node_lp, work::Weights::default()),
                epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
                separators: None,
                local: local::Local::default(),
            });
            let node = tree.take(None)?.into_node();
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            );
            // Budget of 1 work unit runs out immediately after the first LP step while the second
            // cycle is still fractional; LP-free tail completion rounds and submits a feasible point.
            let mut cfg = settings::Settings::default();
            cfg.diving.budget = work::Units::new(1);
            let consts = make_constants(cfg);

            let (rows, _) =
                heuristic::Dive::new(&mut node_lp, &mut shared, None, consts.context(&oracle))
                    .with_strategy(strategy::Strategy::Fractional)
                    .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First);
            assert!(rows.is_ok());
            assert!(core_shared::Shared::value(&shared).is_some());
            assert!(node_lp.consistent());

            // Direct tail::complete call also produces a verified integral point with non-zero work.
            let (pt, touched) = tail::complete(&node_lp, &vertex, 12);
            assert!(pt.is_some());
            assert!(touched > 0);
            Some(())
        })();
        assert!(ran.is_some());
    }

    #[test]
    fn all_five_strategies_succeed_and_record_in_dive_ledger() {
        let ran = (|| -> Option<()> {
            let problem = two_weighted_cycles()?;
            let oracle = PureOracle::new(Arc::clone(&problem));
            let mut node_lp = lp::NodeLp::new(formulation::Formulation::new(problem).ok()?);
            let vertex = solve_root(&mut node_lp)?;
            let consts = make_constants(settings::Settings::default());

            let mut tree = tree::Tree::new(tree::Init {
                level: level::Id::new(0),
                position: level::Position::Last,
                root: node_lp.mark(),
                bound: bound::Bound::At(value::Value::from(11)),
                chunk: chunk::Chunk::new(&node_lp, work::Weights::default()),
                epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
                separators: None,
                local: local::Local::default(),
            });
            let node = tree.take(None)?.into_node();

            for strat in strategy::Strategy::ALL {
                let mut shared = test_shared::State::new(
                    TestDomain::new(oracle.clone()),
                    level::View::new(level::Id::new(0), level::Position::Last),
                    (),
                );
                let (rows, _) =
                    heuristic::Dive::new(&mut node_lp, &mut shared, None, consts.context(&oracle))
                        .with_strategy(strat)
                        .attempt(&node, &vertex, &mut tree, Some(1), settle::Pass::First);
                assert!(rows.is_ok());
                assert!(core_shared::Shared::value(&shared).is_some());
                assert!(node_lp.consistent());
                assert_eq!(tree.dive_ledger().stats(strat).calls, 1);
                assert_eq!(tree.dive_ledger().stats(strat).found, 1);
            }
            assert_eq!(tree.dive_ledger().total_calls(), 5);
            Some(())
        })();
        assert!(ran.is_some());
    }
}
