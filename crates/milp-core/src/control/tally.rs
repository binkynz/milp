//! Unweighted per-kind raw work counts, sub-tallies, setup debt, and trace formatting.

mod apart {
    //! Count apart, as raw counts no weight prices yet, the work a flat or zero price stands for, each kind on its own and none among another kind's count, so a fit of the weights to time sees each loop once.

    use crate::control::{tally, work};

    impl tally::Apart {
        /// Records engine factorisation, update, elimination, and replacement entry counts.
        pub fn engine(factored: u64, updated: u64, eliminated: u64, replaced: u64) -> tally::Apart {
            tally::Apart {
                factored,
                eliminated,
                replaced,
                updated,
                ..tally::Apart::default()
            }
        }

        /// Records pivots, touched entries, and engine sub-counts for an exact completion LP.
        pub fn completing(pivots: u64, touched: u64, engine: tally::Apart) -> tally::Apart {
            tally::Apart {
                completing_pivots: pivots,
                completing_touched: touched,
                completing_factored: engine.factored,
                completing_eliminated: engine.eliminated,
                completing_replaced: engine.replaced,
                completing_updated: engine.updated,
                ..tally::Apart::default()
            }
        }

        /// Records pivots, touched entries, and engine sub-counts for a feasibility-pump LP.
        pub fn pumping(pivots: u64, touched: u64, engine: tally::Apart) -> tally::Apart {
            tally::Apart {
                pumping_pivots: pivots,
                pumping_touched: touched,
                pumping_factored: engine.factored,
                pumping_eliminated: engine.eliminated,
                pumping_replaced: engine.replaced,
                pumping_updated: engine.updated,
                ..tally::Apart::default()
            }
        }

        /// Records cut-loop structure preparation entries.
        pub fn structure(structured: u64) -> tally::Apart {
            tally::Apart {
                structured,
                ..tally::Apart::default()
            }
        }

        /// Records clique-separator adjacency walk entries.
        pub fn walk(walked: u64) -> tally::Apart {
            tally::Apart {
                walked,
                ..tally::Apart::default()
            }
        }

        /// Records exact cut-derivation sum terms.
        pub fn derivation(derived: u64) -> tally::Apart {
            tally::Apart {
                derived,
                ..tally::Apart::default()
            }
        }

        /// Records completion preparation entries, counted only when `source` is [`work::Source::Ran`].
        pub fn completion(source: work::Source, prepared: u64) -> tally::Apart {
            match source {
                work::Source::Ran => tally::Apart {
                    prepared,
                    ..tally::Apart::default()
                },
                work::Source::Kept | work::Source::Unread => tally::Apart::default(),
            }
        }

        /// Records node-LP trail undo entries.
        pub fn undo(undone: u64) -> tally::Apart {
            tally::Apart {
                undone,
                ..tally::Apart::default()
            }
        }

        /// Records child node path copy entries.
        pub fn copy(copied: u64) -> tally::Apart {
            tally::Apart {
                copied,
                ..tally::Apart::default()
            }
        }

        /// Records open-node queue keying entries.
        pub fn queue(keyed: u64) -> tally::Apart {
            tally::Apart {
                keyed,
                ..tally::Apart::default()
            }
        }

        /// Records normal-form and excess-combination terms built during row classification.
        pub fn classification(formed: u64) -> tally::Apart {
            tally::Apart {
                formed,
                ..tally::Apart::default()
            }
        }

        /// Records column-stage screening hash and sort entries.
        pub fn screen(hashed: u64) -> tally::Apart {
            tally::Apart {
                hashed,
                ..tally::Apart::default()
            }
        }

        /// Records decomposition elimination-tree build entries.
        pub fn decomposition(decomposed: u64) -> tally::Apart {
            tally::Apart {
                decomposed,
                ..tally::Apart::default()
            }
        }

        /// Factorisation entries on the primary engine.
        pub fn factored(&self) -> u64 {
            self.factored
        }

        /// Elimination entries on the primary engine.
        pub fn eliminated(&self) -> u64 {
            self.eliminated
        }

        /// Basis-factor replacement entries on the primary engine.
        pub fn replaced(&self) -> u64 {
            self.replaced
        }

        /// Basis update entries on the primary engine.
        pub fn updated(&self) -> u64 {
            self.updated
        }

        /// Simplex pivots run by exact completion engines.
        pub fn completing_pivots(&self) -> u64 {
            self.completing_pivots
        }

        /// Entries touched by exact completion engines.
        pub fn completing_touched(&self) -> u64 {
            self.completing_touched
        }

        /// Extracts the exact completion engine's factorisation/update sub-counts.
        pub fn completing_engine(&self) -> tally::Apart {
            tally::Apart::engine(
                self.completing_factored,
                self.completing_updated,
                self.completing_eliminated,
                self.completing_replaced,
            )
        }

        /// Simplex pivots run by feasibility-pump engines.
        pub fn pumping_pivots(&self) -> u64 {
            self.pumping_pivots
        }

        /// Entries touched by feasibility-pump engines.
        pub fn pumping_touched(&self) -> u64 {
            self.pumping_touched
        }

        /// Extracts the feasibility-pump engine's factorisation/update sub-counts.
        pub fn pumping_engine(&self) -> tally::Apart {
            tally::Apart::engine(
                self.pumping_factored,
                self.pumping_updated,
                self.pumping_eliminated,
                self.pumping_replaced,
            )
        }

        /// Cut-loop structure preparation entries.
        pub fn structured(&self) -> u64 {
            self.structured
        }

        /// Clique-separator walk entries.
        pub fn walked(&self) -> u64 {
            self.walked
        }

        /// Exact cut-derivation entries.
        pub fn derived(&self) -> u64 {
            self.derived
        }

        /// Fresh completion preparation entries.
        pub fn prepared(&self) -> u64 {
            self.prepared
        }

        /// Trail undo entries.
        pub fn undone(&self) -> u64 {
            self.undone
        }

        /// Child path copy entries.
        pub fn copied(&self) -> u64 {
            self.copied
        }

        /// Open-node queue keying entries.
        pub fn keyed(&self) -> u64 {
            self.keyed
        }

        /// Classification normal-form terms.
        pub fn formed(&self) -> u64 {
            self.formed
        }

        /// Column-screen hash/sort entries.
        pub fn hashed(&self) -> u64 {
            self.hashed
        }

        /// Decomposition tree-build entries.
        pub fn decomposed(&self) -> u64 {
            self.decomposed
        }

        /// Saturatingly adds two apart-count summaries field by field.
        #[expect(
            clippy::should_implement_trait,
            reason = "named as the tally's own sum is"
        )]
        pub fn add(self, other: tally::Apart) -> tally::Apart {
            tally::Apart {
                factored: self.factored.saturating_add(other.factored),
                eliminated: self.eliminated.saturating_add(other.eliminated),
                replaced: self.replaced.saturating_add(other.replaced),
                updated: self.updated.saturating_add(other.updated),
                completing_pivots: self
                    .completing_pivots
                    .saturating_add(other.completing_pivots),
                completing_touched: self
                    .completing_touched
                    .saturating_add(other.completing_touched),
                completing_factored: self
                    .completing_factored
                    .saturating_add(other.completing_factored),
                completing_eliminated: self
                    .completing_eliminated
                    .saturating_add(other.completing_eliminated),
                completing_replaced: self
                    .completing_replaced
                    .saturating_add(other.completing_replaced),
                completing_updated: self
                    .completing_updated
                    .saturating_add(other.completing_updated),
                pumping_pivots: self.pumping_pivots.saturating_add(other.pumping_pivots),
                pumping_touched: self.pumping_touched.saturating_add(other.pumping_touched),
                pumping_factored: self.pumping_factored.saturating_add(other.pumping_factored),
                pumping_eliminated: self
                    .pumping_eliminated
                    .saturating_add(other.pumping_eliminated),
                pumping_replaced: self.pumping_replaced.saturating_add(other.pumping_replaced),
                pumping_updated: self.pumping_updated.saturating_add(other.pumping_updated),
                structured: self.structured.saturating_add(other.structured),
                walked: self.walked.saturating_add(other.walked),
                derived: self.derived.saturating_add(other.derived),
                prepared: self.prepared.saturating_add(other.prepared),
                undone: self.undone.saturating_add(other.undone),
                copied: self.copied.saturating_add(other.copied),
                keyed: self.keyed.saturating_add(other.keyed),
                formed: self.formed.saturating_add(other.formed),
                hashed: self.hashed.saturating_add(other.hashed),
                decomposed: self.decomposed.saturating_add(other.decomposed),
            }
        }
    }
}
mod corrected {
    //! Count an exact bound's correction of its free columns by kind of operation and by width apart from every other kind, omitting zero shift counts in Debug formatting so earlier tally output stays stable.

    use std::fmt;

    use crate::control::tally;

    impl tally::Corrected {
        /// Saturatingly adds two correction count summaries.
        #[expect(
            clippy::should_implement_trait,
            reason = "named as the tally's own sum is"
        )]
        pub fn add(self, other: tally::Corrected) -> tally::Corrected {
            tally::Corrected {
                kernel: self.kernel.saturating_add(other.kernel),
                fraction: self.fraction.saturating_add(other.fraction),
                integer: self.integer.saturating_add(other.integer),
                wide_kernel: self.wide_kernel.saturating_add(other.wide_kernel),
                wide_fraction: self.wide_fraction.saturating_add(other.wide_fraction),
                wide_integer: self.wide_integer.saturating_add(other.wide_integer),
                verified: self.verified.saturating_add(other.verified),
                projected: self.projected.saturating_add(other.projected),
                shifted: self.shifted.saturating_add(other.shifted),
            }
        }

        /// Saturatingly subtracts `other` from `self` field by field.
        pub fn less(self, other: tally::Corrected) -> tally::Corrected {
            tally::Corrected {
                kernel: self.kernel.saturating_sub(other.kernel),
                fraction: self.fraction.saturating_sub(other.fraction),
                integer: self.integer.saturating_sub(other.integer),
                wide_kernel: self.wide_kernel.saturating_sub(other.wide_kernel),
                wide_fraction: self.wide_fraction.saturating_sub(other.wide_fraction),
                wide_integer: self.wide_integer.saturating_sub(other.wide_integer),
                verified: self.verified.saturating_sub(other.verified),
                projected: self.projected.saturating_sub(other.projected),
                shifted: self.shifted.saturating_sub(other.shifted),
            }
        }
    }

    // Destructured, so a field the counts gain later must be placed here too. The order and layout
    // are the derived form's; the shift's three stand after the wide integer's when shown.
    impl fmt::Debug for tally::Corrected {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let tally::Corrected {
                kernel,
                fraction,
                integer,
                wide_kernel,
                wide_fraction,
                wide_integer,
                verified,
                projected,
                shifted,
            } = self;

            let mut shown = formatter.debug_struct("Corrected");
            shown
                .field("kernel", kernel)
                .field("fraction", fraction)
                .field("integer", integer)
                .field("wide_kernel", wide_kernel)
                .field("wide_fraction", wide_fraction)
                .field("wide_integer", wide_integer);
            if [verified, projected, shifted]
                .iter()
                .any(|&&count| count != 0)
            {
                shown
                    .field("verified", verified)
                    .field("projected", projected)
                    .field("shifted", shifted);
            }
            shown.finish()
        }
    }
}
mod kind {
    use crate::control::{tally, work};

    impl tally::Tally {
        /// Counts engine pivots, refactorisations, rows refactorised, and touched entries.
        pub fn engine(pivots: u64, refactors: u64, refactored: u64, touched: u64) -> tally::Tally {
            tally::Tally {
                pivots,
                refactors,
                refactored,
                touched,
                ..tally::Tally::default()
            }
        }

        /// Counts search nodes visited.
        pub fn visited(nodes: u64) -> tally::Tally {
            tally::Tally {
                nodes,
                ..tally::Tally::default()
            }
        }

        /// Counts lines or nonzeros scanned.
        pub fn scan(scanned: u64) -> tally::Tally {
            tally::Tally {
                scanned,
                ..tally::Tally::default()
            }
        }

        /// Counts nonzeros removed before setup, priced as scanned without scanning them.
        pub fn removal(removed: u64) -> tally::Tally {
            tally::Tally {
                removed,
                ..tally::Tally::default()
            }
        }

        /// Counts bound-propagation entries read.
        pub fn propagation(propagated: u64) -> tally::Tally {
            tally::Tally {
                propagated,
                ..tally::Tally::default()
            }
        }

        /// Counts node-LP trail entries recorded.
        pub fn trail(trailed: u64) -> tally::Tally {
            tally::Tally {
                trailed,
                ..tally::Tally::default()
            }
        }

        /// Counts conflict-analysis and learned-row propagation nonzeros.
        pub fn conflict(analysed: u64, conflicted: u64) -> tally::Tally {
            tally::Tally {
                analysed,
                conflicted,
                ..tally::Tally::default()
            }
        }

        /// Counts objective-cutoff propagation nonzeros.
        pub fn objective(objective: u64) -> tally::Tally {
            tally::Tally {
                objective,
                ..tally::Tally::default()
            }
        }

        /// Counts clique/implication store build/sweep entries and deduced bounds.
        pub fn store(stored: u64, given: u64) -> tally::Tally {
            tally::Tally {
                stored,
                given,
                ..tally::Tally::default()
            }
        }

        /// Counts tree queue re-keying and bound-index steps.
        pub fn queue(queued: u64) -> tally::Tally {
            tally::Tally {
                queued,
                ..tally::Tally::default()
            }
        }

        /// Counts reduced-cost fixing entries walked at a node.
        pub fn fixing(fixed: u64) -> tally::Tally {
            tally::Tally {
                fixed,
                ..tally::Tally::default()
            }
        }

        /// Counts entries read while narrowing a node domain by changes.
        pub fn narrowing(narrowed: u64) -> tally::Tally {
            tally::Tally {
                narrowed,
                ..tally::Tally::default()
            }
        }

        /// Counts basis and optimum entries kept at node decision.
        pub fn keeping(kept: u64) -> tally::Tally {
            tally::Tally {
                kept,
                ..tally::Tally::default()
            }
        }

        /// Counts caller-reported acceptance entries at a node.
        pub fn acceptance(accepted: u64) -> tally::Tally {
            tally::Tally {
                accepted,
                ..tally::Tally::default()
            }
        }

        /// Counts cut-separation entries read.
        pub fn separation(separated: u64) -> tally::Tally {
            tally::Tally {
                separated,
                ..tally::Tally::default()
            }
        }

        /// Counts entries read while forming or reducing a problem.
        pub fn read(read: u64) -> tally::Tally {
            tally::Tally {
                read,
                ..tally::Tally::default()
            }
        }

        /// Counts terms read to screen level applicability.
        pub fn screen(screened: u64) -> tally::Tally {
            tally::Tally {
                screened,
                ..tally::Tally::default()
            }
        }

        /// Wraps a [`tally::Priced`] sub-tally.
        pub fn priced(priced: tally::Priced) -> tally::Tally {
            tally::Tally {
                priced,
                ..tally::Tally::default()
            }
        }

        /// Wraps an [`tally::Apart`] sub-tally.
        pub fn apart(apart: tally::Apart) -> tally::Tally {
            tally::Tally {
                apart,
                ..tally::Tally::default()
            }
        }

        /// Wraps a [`tally::Corrected`] sub-tally.
        pub fn corrected(corrected: tally::Corrected) -> tally::Tally {
            tally::Tally {
                corrected,
                ..tally::Tally::default()
            }
        }

        /// Wraps a [`tally::Lazy`] sub-tally.
        pub fn lazy(lazy: tally::Lazy) -> tally::Tally {
            tally::Tally {
                lazy,
                ..tally::Tally::default()
            }
        }

        /// Counts entries read by post-member polish passes.
        pub fn polished(polished: u64) -> tally::Tally {
            tally::Tally {
                polished,
                ..tally::Tally::default()
            }
        }

        /// Counts repair heuristic entries read.
        pub fn repair(repaired: u64) -> tally::Tally {
            tally::Tally {
                repaired,
                ..tally::Tally::default()
            }
        }

        /// Records setup work units charged without a cap.
        pub fn charged(units: work::Units) -> tally::Tally {
            tally::Tally {
                setup: units,
                ..tally::Tally::default()
            }
        }

        /// Records work units spent past a step's share improving an existing incumbent.
        pub fn improved(units: work::Units) -> tally::Tally {
            tally::Tally {
                improvement: units,
                ..tally::Tally::default()
            }
        }

        /// Records work units charged past every share outside incumbent improvement.
        pub fn passed(units: work::Units) -> tally::Tally {
            tally::Tally {
                past: units,
                ..tally::Tally::default()
            }
        }

        /// Records the size of one uninterruptible action.
        pub fn action(units: work::Units) -> tally::Tally {
            tally::Tally {
                atomic: units,
                ..tally::Tally::default()
            }
        }

        /// Records the overshoot of a slice past its nominal length.
        pub fn overran(units: work::Units) -> tally::Tally {
            tally::Tally {
                overrun: units,
                ..tally::Tally::default()
            }
        }

        /// Records the size of one grain-sized opening action.
        pub fn opened(units: work::Units) -> tally::Tally {
            tally::Tally {
                opening: units,
                ..tally::Tally::default()
            }
        }

        /// Records the size of one grain-sized node-settling piece.
        pub fn settled(units: work::Units) -> tally::Tally {
            tally::Tally {
                settling: units,
                ..tally::Tally::default()
            }
        }

        /// Primary engine pivots.
        pub fn pivots(&self) -> u64 {
            self.pivots
        }

        /// Primary engine refactorisation count.
        pub fn refactors(&self) -> u64 {
            self.refactors
        }

        /// Primary engine refactorised rows.
        pub fn refactored(&self) -> u64 {
            self.refactored
        }

        /// Primary engine touched entries.
        pub fn touched(&self) -> u64 {
            self.touched
        }

        /// Search nodes visited.
        pub fn nodes(&self) -> u64 {
            self.nodes
        }

        /// Lines or nonzeros scanned.
        pub fn scanned(&self) -> u64 {
            self.scanned
        }

        /// Pre-removed nonzeros accounted during setup.
        pub fn removed(&self) -> u64 {
            self.removed
        }

        /// Bound-propagation entries read.
        pub fn propagated(&self) -> u64 {
            self.propagated
        }

        /// Node-LP trail entries recorded.
        pub fn trailed(&self) -> u64 {
            self.trailed
        }

        /// Conflict-analysis entries read.
        pub fn analysed(&self) -> u64 {
            self.analysed
        }

        /// Learned-row propagation entries read.
        pub fn conflicted(&self) -> u64 {
            self.conflicted
        }

        /// Objective-cutoff propagation entries read.
        pub fn objective_read(&self) -> u64 {
            self.objective
        }

        /// Clique/implication store entries read.
        pub fn stored(&self) -> u64 {
            self.stored
        }

        /// Tree queue steps counted.
        pub fn queued(&self) -> u64 {
            self.queued
        }

        /// Bounds deduced from the clique/implication store.
        pub fn given(&self) -> u64 {
            self.given
        }

        /// Reduced-cost fixing entries walked.
        pub fn fixed(&self) -> u64 {
            self.fixed
        }

        /// Domain-narrowing entries read.
        pub fn narrowed(&self) -> u64 {
            self.narrowed
        }

        /// Basis and optimum entries kept at node decision.
        pub fn kept(&self) -> u64 {
            self.kept
        }

        /// Caller-reported acceptance entries.
        pub fn accepted(&self) -> u64 {
            self.accepted
        }

        /// Cut-separation entries read.
        pub fn separated(&self) -> u64 {
            self.separated
        }

        /// Repair heuristic entries read.
        pub fn repaired(&self) -> u64 {
            self.repaired
        }

        /// Problem-formation read entries.
        pub fn entries(&self) -> u64 {
            self.read
        }

        /// Applicability-screening entries read.
        pub fn screened(&self) -> u64 {
            self.screened
        }

        /// Post-member polish entries read.
        pub fn polished_entries(&self) -> u64 {
            self.polished
        }

        /// Dedicated-weight sub-tally.
        pub fn priced_apart(&self) -> tally::Priced {
            self.priced
        }

        /// Flat/zero-weight sub-tally.
        pub fn counted_apart(&self) -> tally::Apart {
            self.apart
        }

        /// Exact dual-bound correction sub-tally.
        pub fn correction(&self) -> tally::Corrected {
            self.corrected
        }

        /// Lazy constraint family sub-tally.
        pub fn lazy_counts(&self) -> tally::Lazy {
            self.lazy
        }

        /// Uncapped setup work units charged.
        pub fn setup(&self) -> work::Units {
            self.setup
        }

        /// Post-share incumbent-improvement work units charged.
        pub fn improvement(&self) -> work::Units {
            self.improvement
        }

        /// Past-share work units charged outside improvement.
        pub fn past(&self) -> work::Units {
            self.past
        }

        /// Largest single uninterruptible action observed.
        pub fn atomic(&self) -> work::Units {
            self.atomic
        }

        /// Largest slice overshoot observed.
        pub fn overrun(&self) -> work::Units {
            self.overrun
        }

        /// Largest grain-sized opening piece observed.
        pub fn opening(&self) -> work::Units {
            self.opening
        }

        /// Largest grain-sized node-settling piece observed.
        pub fn settling(&self) -> work::Units {
            self.settling
        }
    }
}
mod priced {
    //! Count apart each kind of work a weight of its own prices beside the count it rides on, so a model of the charge from the counts sees every kind and a fit of the weights can take each one.

    use std::fmt;

    use crate::control::{tally, work};

    impl tally::Priced {
        /// Counts one completion request by its [`work::Source`].
        pub fn completion(source: work::Source) -> tally::Priced {
            match source {
                work::Source::Ran => tally::Priced {
                    completions: 1,
                    ..tally::Priced::default()
                },
                work::Source::Kept => tally::Priced {
                    reuses: 1,
                    ..tally::Priced::default()
                },
                work::Source::Unread => tally::Priced::default(),
            }
        }

        /// Counts column-stage screening entries.
        pub fn screen(screened: u64) -> tally::Priced {
            tally::Priced {
                screened,
                ..tally::Priced::default()
            }
        }

        /// Counts cut-loop classification entries walked.
        pub fn classification(classified: u64) -> tally::Priced {
            tally::Priced {
                classified,
                ..tally::Priced::default()
            }
        }

        /// Counts engine working-objective and exact-bound pass entries.
        pub fn engine(objective: u64, bound: u64) -> tally::Priced {
            tally::Priced {
                objective,
                bound,
                ..tally::Priced::default()
            }
        }

        /// Counts node-visit propagation, conflict, and objective entries.
        pub fn visit(visited: u64) -> tally::Priced {
            tally::Priced {
                visited,
                ..tally::Priced::default()
            }
        }

        /// Fresh completion runs.
        pub fn completions(&self) -> u64 {
            self.completions
        }

        /// Kept completion reuses.
        pub fn reuses(&self) -> u64 {
            self.reuses
        }

        /// Column-stage screening entries.
        pub fn screened(&self) -> u64 {
            self.screened
        }

        /// Cut-loop classification entries.
        pub fn classified(&self) -> u64 {
            self.classified
        }

        /// Engine working-objective pass entries.
        pub fn objective(&self) -> u64 {
            self.objective
        }

        /// Engine exact-bound pass entries.
        pub fn bound(&self) -> u64 {
            self.bound
        }

        /// Node-visit propagation entries.
        pub fn visited(&self) -> u64 {
            self.visited
        }

        /// Returns a copy with `visited` zeroed for legacy replay formatting.
        pub fn unvisited(self) -> tally::Priced {
            tally::Priced { visited: 0, ..self }
        }

        /// Saturatingly adds two priced-apart summaries.
        #[expect(
            clippy::should_implement_trait,
            reason = "named as the tally's own sum is"
        )]
        pub fn add(self, other: tally::Priced) -> tally::Priced {
            tally::Priced {
                completions: self.completions.saturating_add(other.completions),
                reuses: self.reuses.saturating_add(other.reuses),
                screened: self.screened.saturating_add(other.screened),
                classified: self.classified.saturating_add(other.classified),
                objective: self.objective.saturating_add(other.objective),
                bound: self.bound.saturating_add(other.bound),
                visited: self.visited.saturating_add(other.visited),
            }
        }
    }

    // Destructured, so a field the counts gain later must be placed here too. The order and layout
    // are the derived form's; the visit's entries stand last when shown.
    impl fmt::Debug for tally::Priced {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let tally::Priced {
                completions,
                reuses,
                screened,
                classified,
                objective,
                bound,
                visited,
            } = self;

            let mut shown = formatter.debug_struct("Priced");
            shown
                .field("completions", completions)
                .field("reuses", reuses)
                .field("screened", screened)
                .field("classified", classified)
                .field("objective", objective)
                .field("bound", bound);
            if *visited != 0 {
                shown.field("visited", visited);
            }
            shown.finish()
        }
    }
}
mod recorded {
    //! Show a tally in a record's text as it was before the counts kept apart, so a record written by an earlier build still compares equal and those counts stay a measurement.

    use std::fmt;

    use crate::control::tally;

    impl<'t> tally::Recorded<'t> {
        /// Wraps `tally` for stable legacy `Debug` formatting.
        pub fn of(tally: &'t tally::Tally) -> tally::Recorded<'t> {
            tally::Recorded { tally }
        }
    }

    // Destructured, so a field the tally gains later must be placed here too.
    impl fmt::Debug for tally::Recorded<'_> {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let tally::Tally {
                pivots,
                refactors,
                refactored,
                touched,
                nodes,
                scanned,
                removed,
                propagated,
                separated,
                repaired,
                read,
                screened,
                polished,
                trailed,
                analysed,
                conflicted,
                objective,
                stored,
                given,
                queued,
                fixed: _,
                narrowed: _,
                kept: _,
                accepted: _,
                priced,
                apart: _,
                corrected: _,
                lazy: _,
                setup,
                improvement,
                past,
                atomic,
                overrun,
                opening,
                settling,
            } = self.tally;

            formatter
                .debug_struct("Tally")
                .field("pivots", pivots)
                .field("refactors", refactors)
                .field("refactored", refactored)
                .field("touched", touched)
                .field("nodes", nodes)
                .field("scanned", scanned)
                .field("removed", removed)
                .field("propagated", propagated)
                .field("separated", separated)
                .field("repaired", repaired)
                .field("read", read)
                .field("screened", screened)
                .field("polished", polished)
                .field("trailed", trailed)
                .field("analysed", analysed)
                .field("conflicted", conflicted)
                .field("objective", objective)
                .field("stored", stored)
                .field("given", given)
                .field("queued", queued)
                .field("priced", &priced.unvisited())
                .field("setup", setup)
                .field("improvement", improvement)
                .field("past", past)
                .field("atomic", atomic)
                .field("overrun", overrun)
                .field("opening", opening)
                .field("settling", settling)
                .finish()
        }
    }

    // Destructured, so a field the tally gains later must be placed here too. The order and layout
    // are the derived form's; `lazy` stands between the corrections and the setup when it is shown,
    // and a node's four bookkeeping counts after the queue's steps.
    impl fmt::Debug for tally::Tally {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            let tally::Tally {
                pivots,
                refactors,
                refactored,
                touched,
                nodes,
                scanned,
                removed,
                propagated,
                separated,
                repaired,
                read,
                screened,
                polished,
                trailed,
                analysed,
                conflicted,
                objective,
                stored,
                given,
                queued,
                fixed,
                narrowed,
                kept,
                accepted,
                priced,
                apart,
                corrected,
                lazy,
                setup,
                improvement,
                past,
                atomic,
                overrun,
                opening,
                settling,
            } = self;

            let mut shown = formatter.debug_struct("Tally");
            shown
                .field("pivots", pivots)
                .field("refactors", refactors)
                .field("refactored", refactored)
                .field("touched", touched)
                .field("nodes", nodes)
                .field("scanned", scanned)
                .field("removed", removed)
                .field("propagated", propagated)
                .field("separated", separated)
                .field("repaired", repaired)
                .field("read", read)
                .field("screened", screened)
                .field("polished", polished)
                .field("trailed", trailed)
                .field("analysed", analysed)
                .field("conflicted", conflicted)
                .field("objective", objective)
                .field("stored", stored)
                .field("given", given)
                .field("queued", queued);
            if [fixed, narrowed, kept, accepted]
                .iter()
                .any(|&&count| count != 0)
            {
                shown
                    .field("fixed", fixed)
                    .field("narrowed", narrowed)
                    .field("kept", kept)
                    .field("accepted", accepted);
            }
            shown
                .field("priced", priced)
                .field("apart", apart)
                .field("corrected", corrected);
            if *lazy != tally::Lazy::default() {
                shown.field("lazy", lazy);
            }
            shown
                .field("setup", setup)
                .field("improvement", improvement)
                .field("past", past)
                .field("atomic", atomic)
                .field("overrun", overrun)
                .field("opening", opening)
                .field("settling", settling)
                .finish()
        }
    }
}

use crate::control::work;

/// Unweighted raw work counts per kind over a solve, plus unit-denominated setup/overrun
/// categories and largest-piece diagnostics.
///
/// Counts stay unweighted so weights can be refitted without changing recorded counts. Sub-tallies
/// ([`Priced`], [`Apart`], [`Corrected`], [`Lazy`]) hold kinds priced separately or kept out of
/// legacy replay text.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Tally {
    pivots: u64,
    refactors: u64,
    refactored: u64,
    touched: u64,
    nodes: u64,
    scanned: u64,
    removed: u64,
    propagated: u64,
    separated: u64,
    repaired: u64,
    read: u64,
    screened: u64,
    polished: u64,
    trailed: u64,
    analysed: u64,
    conflicted: u64,
    objective: u64,
    stored: u64,
    given: u64,
    queued: u64,
    fixed: u64,
    narrowed: u64,
    kept: u64,
    accepted: u64,
    priced: Priced,
    apart: Apart,
    corrected: Corrected,
    lazy: Lazy,
    setup: work::Units,
    improvement: work::Units,
    past: work::Units,
    atomic: work::Units,
    overrun: work::Units,
    opening: work::Units,
    settling: work::Units,
}

impl Tally {
    /// Returns only the raw counts, zeroing all unit-denominated fields and largest-piece peaks.
    pub fn counts(self) -> Tally {
        Tally {
            setup: work::Units::new(0),
            improvement: work::Units::new(0),
            past: work::Units::new(0),
            atomic: work::Units::new(0),
            overrun: work::Units::new(0),
            opening: work::Units::new(0),
            settling: work::Units::new(0),
            ..self
        }
    }

    /// Combines two tallies: raw counts and unit sums add saturatingly; peak-action fields take
    /// the maximum.
    #[expect(
        clippy::should_implement_trait,
        reason = "the largest actions take the maximum, which is no sum"
    )]
    pub fn add(self, other: Tally) -> Tally {
        Tally {
            pivots: self.pivots.saturating_add(other.pivots),
            refactors: self.refactors.saturating_add(other.refactors),
            refactored: self.refactored.saturating_add(other.refactored),
            touched: self.touched.saturating_add(other.touched),
            nodes: self.nodes.saturating_add(other.nodes),
            scanned: self.scanned.saturating_add(other.scanned),
            removed: self.removed.saturating_add(other.removed),
            propagated: self.propagated.saturating_add(other.propagated),
            separated: self.separated.saturating_add(other.separated),
            repaired: self.repaired.saturating_add(other.repaired),
            read: self.read.saturating_add(other.read),
            screened: self.screened.saturating_add(other.screened),
            polished: self.polished.saturating_add(other.polished),
            trailed: self.trailed.saturating_add(other.trailed),
            analysed: self.analysed.saturating_add(other.analysed),
            conflicted: self.conflicted.saturating_add(other.conflicted),
            objective: self.objective.saturating_add(other.objective),
            stored: self.stored.saturating_add(other.stored),
            given: self.given.saturating_add(other.given),
            queued: self.queued.saturating_add(other.queued),
            fixed: self.fixed.saturating_add(other.fixed),
            narrowed: self.narrowed.saturating_add(other.narrowed),
            kept: self.kept.saturating_add(other.kept),
            accepted: self.accepted.saturating_add(other.accepted),
            priced: self.priced.add(other.priced),
            apart: self.apart.add(other.apart),
            corrected: self.corrected.add(other.corrected),
            lazy: self.lazy.add(other.lazy),
            setup: self.setup.add(other.setup),
            improvement: self.improvement.add(other.improvement),
            past: self.past.add(other.past),
            atomic: self.atomic.max(other.atomic),
            overrun: self.overrun.max(other.overrun),
            opening: self.opening.max(other.opening),
            settling: self.settling.max(other.settling),
        }
    }
}

/// Setup work owed and paid in grain-sized instalments so each unit is charged once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Debt {
    counts: Tally,
    charged: work::Units,
    owed: work::Units,
}

impl Debt {
    /// Adds a setup piece whose `piece.setup()` is owed as setup and `beyond` is owed without
    /// setup-category charging.
    pub fn owe(self, piece: Tally, beyond: work::Units) -> Debt {
        Debt {
            counts: self.counts.add(Tally {
                setup: work::Units::new(0),
                ..piece
            }),
            charged: self.charged.add(piece.setup),
            owed: self.owed.add(piece.setup).add(beyond),
        }
    }

    /// Pays one instalment of at most `most` units (at least 1 while owed), returning the
    /// remaining debt, the instalment's tally, and the units paid.
    pub fn pay(self, most: work::Units) -> (Debt, Tally, work::Units) {
        let paid = self.owed.min(most.max(work::Units::new(1)));
        let charged = self.charged.min(paid);

        (
            Debt {
                counts: Tally::default(),
                charged: self.charged.less(charged),
                owed: self.owed.less(paid),
            },
            self.counts.add(Tally::charged(charged)),
            paid,
        )
    }

    /// Returns whether any work units or unrecorded counts remain owed.
    pub fn owing(&self) -> bool {
        self.owed.get() > 0 || self.counts != Tally::default()
    }
}

/// Counts of lazy constraint family checks and reported entries, kept apart from core counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lazy {
    /// Number of lazy family checks or completions invoked.
    pub checks: u64,
    /// Total entries reported read or written by lazy families.
    pub entries: u64,
}

impl Lazy {
    /// Saturatingly adds two lazy-family count summaries.
    #[expect(
        clippy::should_implement_trait,
        reason = "named as the tally's own sum is"
    )]
    pub fn add(self, other: Lazy) -> Lazy {
        Lazy {
            checks: self.checks.saturating_add(other.checks),
            entries: self.entries.saturating_add(other.entries),
        }
    }
}

/// Raw counts of loops priced flat or at zero, kept apart from primary tally kinds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Apart {
    factored: u64,
    eliminated: u64,
    replaced: u64,
    updated: u64,
    completing_pivots: u64,
    completing_touched: u64,
    completing_factored: u64,
    completing_eliminated: u64,
    completing_replaced: u64,
    completing_updated: u64,
    pumping_pivots: u64,
    pumping_touched: u64,
    pumping_factored: u64,
    pumping_eliminated: u64,
    pumping_replaced: u64,
    pumping_updated: u64,
    structured: u64,
    walked: u64,
    derived: u64,
    prepared: u64,
    undone: u64,
    copied: u64,
    keyed: u64,
    formed: u64,
    hashed: u64,
    decomposed: u64,
}

/// Raw counts of exact dual-bound multiplier corrections (384-bit and wide) and root shifts.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Corrected {
    /// 384-bit kernel elimination steps.
    pub kernel: u64,
    /// 384-bit exact fraction operations.
    pub fraction: u64,
    /// 384-bit exact integer operations.
    pub integer: u64,
    /// Wide multi-precision kernel elimination steps.
    pub wide_kernel: u64,
    /// Wide multi-precision exact fraction operations.
    pub wide_fraction: u64,
    /// Wide multi-precision exact integer operations.
    pub wide_integer: u64,
    /// Root shift interior-point exact verification operations.
    pub verified: u64,
    /// Root shift free-column projection operations.
    pub projected: u64,
    /// Root shift multiplication operations.
    pub shifted: u64,
}

/// Raw counts of work kinds priced at dedicated weights beside the primary count they ride on.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Priced {
    completions: u64,
    reuses: u64,
    screened: u64,
    classified: u64,
    objective: u64,
    bound: u64,
    visited: u64,
}

/// Formatter wrapper rendering a [`Tally`] in stable legacy trace format for replay comparison.
pub struct Recorded<'t> {
    tally: &'t Tally,
}

#[cfg(test)]
mod tests {
    use crate::control::{tally, work};

    #[test]
    fn the_counts_kept_apart_add_by_kind_and_touch_no_other_kind() {
        let first = tally::Apart::engine(40, 7, 0, 0)
            .add(tally::Apart::structure(9))
            .add(tally::Apart::walk(3))
            .add(tally::Apart::derivation(6));
        let second =
            tally::Apart::engine(2, 1, 0, 0).add(tally::Apart::completion(work::Source::Ran, 5));
        let counted = tally::Tally::apart(first).add(tally::Tally::apart(second));
        let kept = counted.counted_apart();

        assert_eq!(
            (
                kept.factored(),
                kept.updated(),
                kept.structured(),
                kept.walked(),
                kept.derived(),
                kept.prepared()
            ),
            (42, 8, 9, 3, 6, 5)
        );
        assert_eq!(counted.counts(), counted);
        assert_eq!(
            tally::Tally {
                apart: tally::Apart::default(),
                ..counted
            },
            tally::Tally::default()
        );
        assert_eq!(
            tally::Tally::engine(1, 1, 1, 1)
                .add(tally::Tally::priced(tally::Priced::engine(1, 1)))
                .counted_apart(),
            tally::Apart::default()
        );
    }

    #[test]
    fn a_completion_s_building_counts_only_where_it_ran() {
        for (source, prepared) in [
            (work::Source::Ran, 11),
            (work::Source::Kept, 0),
            (work::Source::Unread, 0),
        ] {
            assert_eq!(
                tally::Apart::completion(source, 11).prepared(),
                prepared,
                "{source:?}"
            );
        }
    }

    #[test]
    fn the_inner_counts_add_by_kind_and_keep_the_completion_s_engine_apart() {
        let engine = tally::Apart::engine(5, 6, 7, 8);
        let completing = tally::Apart::completing(3, 4, tally::Apart::engine(9, 10, 11, 12));
        let kept = engine
            .add(completing)
            .add(tally::Apart::undo(13))
            .add(tally::Apart::copy(14))
            .add(tally::Apart::queue(15))
            .add(tally::Apart::classification(16))
            .add(tally::Apart::screen(17))
            .add(tally::Apart::undo(1));

        assert_eq!(
            (
                kept.factored(),
                kept.updated(),
                kept.eliminated(),
                kept.replaced()
            ),
            (5, 6, 7, 8)
        );
        assert_eq!(
            (kept.completing_pivots(), kept.completing_touched()),
            (3, 4)
        );
        assert_eq!(
            kept.completing_engine(),
            tally::Apart::engine(9, 10, 11, 12)
        );
        assert_eq!(
            (
                kept.undone(),
                kept.copied(),
                kept.keyed(),
                kept.formed(),
                kept.hashed()
            ),
            (14, 14, 15, 16, 17)
        );
        assert_eq!(engine.completing_engine(), tally::Apart::default());
        assert_eq!(
            (
                completing.factored(),
                completing.updated(),
                completing.eliminated(),
                completing.replaced()
            ),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn the_pump_s_engine_and_the_trees_builds_add_apart_from_every_engine() {
        let completing = tally::Apart::completing(3, 4, tally::Apart::engine(9, 10, 11, 12));
        let pumping = tally::Apart::pumping(5, 6, tally::Apart::engine(13, 14, 15, 16));
        let kept = tally::Apart::engine(1, 2, 3, 4)
            .add(completing)
            .add(pumping)
            .add(pumping)
            .add(tally::Apart::decomposition(17))
            .add(tally::Apart::decomposition(1));

        assert_eq!((kept.pumping_pivots(), kept.pumping_touched()), (10, 12));
        assert_eq!(kept.pumping_engine(), tally::Apart::engine(26, 28, 30, 32));
        assert_eq!(kept.decomposed(), 18);
        assert_eq!(
            kept.completing_engine(),
            tally::Apart::engine(9, 10, 11, 12)
        );
        assert_eq!(
            (
                kept.factored(),
                kept.updated(),
                kept.eliminated(),
                kept.replaced(),
                (kept.completing_pivots(), kept.completing_touched())
            ),
            (1, 2, 3, 4, (3, 4))
        );
        assert_eq!(pumping.completing_engine(), tally::Apart::default());
        assert_eq!(pumping.decomposed(), 0);
        assert_eq!(
            tally::Apart::decomposition(7).pumping_engine(),
            tally::Apart::default()
        );
        let counted = tally::Tally::apart(tally::Apart::decomposition(7));
        assert_eq!(
            tally::Tally {
                apart: tally::Apart::default(),
                ..counted
            },
            tally::Tally::default()
        );
    }

    #[test]
    fn a_tallys_counts_keep_the_raw_counts_and_drop_the_units() {
        let raw = tally::Tally::engine(5, 1, 40, 300)
            .add(tally::Tally::visited(3))
            .add(tally::Tally::scan(400))
            .add(tally::Tally::read(9));
        let units = tally::Tally::charged(work::Units::new(30))
            .add(tally::Tally::improved(work::Units::new(12)))
            .add(tally::Tally::passed(work::Units::new(5)))
            .add(tally::Tally::action(work::Units::new(7)))
            .add(tally::Tally::overran(work::Units::new(6)))
            .add(tally::Tally::opened(work::Units::new(11)))
            .add(tally::Tally::settled(work::Units::new(4)));

        assert_eq!(raw.add(units).counts(), raw);
        assert_eq!(units.counts(), tally::Tally::default());
    }

    #[test]
    fn a_node_s_bookkeeping_counts_add_on_their_own() {
        let counted = tally::Tally::fixing(3)
            .add(tally::Tally::narrowing(5))
            .add(tally::Tally::keeping(7))
            .add(tally::Tally::acceptance(11))
            .add(tally::Tally::fixing(13))
            .add(tally::Tally::propagation(17))
            .add(tally::Tally::priced(tally::Priced::visit(17)));

        assert_eq!(
            (
                counted.fixed(),
                counted.narrowed(),
                counted.kept(),
                counted.accepted()
            ),
            (16, 5, 7, 11)
        );
        assert_eq!(counted.propagated(), 17);
        assert_eq!(counted.priced_apart().visited(), 17);
        assert_eq!(counted.counts(), counted);
    }

    #[test]
    fn a_debt_is_paid_a_grain_at_a_time_and_sums_to_what_was_owed() {
        let first = tally::Tally::charged(work::Units::new(30))
            .add(tally::Tally::scan(400))
            .add(tally::Tally::read(9));
        let second = tally::Tally::charged(work::Units::new(12))
            .add(tally::Tally::scan(5))
            .add(tally::Tally::opened(work::Units::new(11)));
        let mut owed = tally::Debt::default()
            .owe(first, work::Units::new(0))
            .owe(second, work::Units::new(11));
        let (mut paid, mut recorded, mut instalments) =
            (work::Units::new(0), tally::Tally::default(), Vec::new());
        while owed.owing() {
            let (left, instalment, units) = owed.pay(work::Units::new(7));
            assert!(units.get() <= 7 && units.get() > 0, "{units:?}");
            assert!(instalment.setup() <= units);
            instalments.push(instalment);
            paid = paid.add(units);
            recorded = recorded.add(instalment);
            owed = left;
        }

        assert_eq!(paid, work::Units::new(53));
        assert_eq!(recorded, first.add(second));
        assert_eq!(instalments.len(), 8);
        assert!(
            instalments
                .iter()
                .skip(1)
                .all(|instalment| instalment.scanned() == 0 && instalment.entries() == 0)
        );
        assert_eq!(
            tally::Debt::default().pay(work::Units::new(7)).1,
            tally::Tally::default()
        );
        assert!(!tally::Debt::default().owing());
    }

    #[test]
    fn counts_owed_with_no_charge_are_recorded_by_one_instalment_of_nothing() {
        let owed = tally::Debt::default().owe(tally::Tally::scan(3), work::Units::new(0));
        assert!(owed.owing());
        let (left, instalment, units) = owed.pay(work::Units::new(7));

        assert!(!left.owing());
        assert_eq!(units, work::Units::new(0));
        assert_eq!(instalment, tally::Tally::scan(3));
    }

    #[test]
    fn a_record_s_text_is_the_tally_s_without_the_counts_kept_apart() {
        let counted = tally::Tally::engine(3, 2, 9, 40)
            .add(tally::Tally::priced(tally::Priced::engine(5, 6)))
            .add(tally::Tally::polished(7));
        let kept = tally::Apart::engine(13, 17, 23, 29).add(tally::Apart::walk(19));
        let shown = format!("{counted:?}");
        let correction = tally::Corrected {
            kernel: 31,
            wide_fraction: 37,
            ..tally::Corrected::default()
        };
        let apart = format!(", apart: {:?}", tally::Apart::default());
        let corrections = format!(", corrected: {:?}", tally::Corrected::default());

        assert!(shown.contains(&apart));
        assert!(shown.contains(&corrections));
        assert!(!shown.contains("lazy"));
        assert_eq!(
            format!("{:?}", tally::Recorded::of(&counted)),
            shown.replacen(&apart, "", 1).replacen(&corrections, "", 1)
        );
        assert_eq!(
            format!(
                "{:?}",
                tally::Recorded::of(
                    &counted
                        .add(tally::Tally::apart(kept))
                        .add(tally::Tally::corrected(correction))
                        .add(tally::Tally::lazy(tally::Lazy {
                            checks: 41,
                            entries: 43,
                        }))
                )
            ),
            format!("{:?}", tally::Recorded::of(&counted))
        );
    }

    #[test]
    fn a_record_s_text_leaves_out_a_node_s_bookkeeping() {
        let counted = tally::Tally::engine(3, 2, 9, 40).add(tally::Tally::propagation(7));
        let bookkept = counted
            .add(tally::Tally::fixing(2))
            .add(tally::Tally::narrowing(3))
            .add(tally::Tally::keeping(5))
            .add(tally::Tally::acceptance(11))
            .add(tally::Tally::priced(tally::Priced::visit(7)));

        assert_eq!(
            format!("{:?}", tally::Recorded::of(&bookkept)),
            format!("{:?}", tally::Recorded::of(&counted))
        );
        assert!(!format!("{:?}", tally::Recorded::of(&bookkept)).contains("visited"));
    }

    #[test]
    fn a_tally_s_text_shows_the_lazy_counts_only_once_one_counted() {
        let counted = tally::Tally::engine(3, 2, 9, 40).add(tally::Tally::polished(7));
        let corrections = format!(", corrected: {:?}, setup: ", tally::Corrected::default());
        let families = tally::Lazy {
            checks: 41,
            entries: 43,
        };
        let shown = format!(
            ", corrected: {:?}, lazy: {families:?}, setup: ",
            tally::Corrected::default()
        );

        assert!(format!("{counted:?}").contains(&corrections));
        assert!(!format!("{counted:?}").contains("lazy"));
        assert!(format!("{:?}", counted.add(tally::Tally::lazy(families))).contains(&shown));
        assert!(format!("{counted:#?}").starts_with("Tally {\n    pivots: 3,"));
    }

    #[test]
    fn a_tally_s_text_shows_a_node_s_bookkeeping_only_once_one_counted() {
        let counted = tally::Tally::engine(3, 2, 9, 40).add(tally::Tally::propagation(7));
        let plain = format!("{counted:?}");
        let kept = counted.add(tally::Tally::keeping(5));
        let visited = counted.add(tally::Tally::priced(tally::Priced::visit(7)));

        assert!(!plain.contains("fixed"));
        assert!(!plain.contains("visited"));
        assert!(
            format!("{kept:?}")
                .contains("queued: 0, fixed: 0, narrowed: 0, kept: 5, accepted: 0, priced: ")
        );
        assert!(format!("{visited:?}").contains("bound: 0, visited: 7 }"));
        assert_eq!(
            format!("{:?}", tally::Priced::default()),
            format!("{:?}", tally::Priced::visit(9).unvisited())
        );
    }
}
