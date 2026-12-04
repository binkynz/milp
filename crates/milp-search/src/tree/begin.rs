//! Lexicographic level transition, held-row installation, and structural store setup.
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use std::sync::Arc;

use milp_core::control::tally;
use milp_core::cut::settings as cut_settings;
use milp_core::lp::structure::store;
use milp_core::lp::{boxes, objective};
use milp_core::model::row;
use milp_core::space::{method, node, record, shared, validity};
use milp_core::{cut, invariant};

use crate::conflict;
use crate::tree::opening::asking;
use crate::tree::{closing, hold_probe, holdout, lowered, opening, settings, shadow};

impl<F, A> super::Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    // Moves the engine to the level: back past the last level's nodes and its own bounds, the
    // pool's records out of the level's scope dropped, every new limit held, the engine rebuilt
    // without the dropped rows when one is still there or the settings ask for it at every hold,
    // then the level's opening from there, under the constants the settings give the level.
    // Returns what a rebuild cost to build, nothing without one, and the entries the lowering
    // read to give the new holds' effects and the cap's.
    pub(super) fn begin(
        &mut self,
        shared: &mut impl shared::Shared<Witness = A::Witness>,
    ) -> Result<(tally::Tally, u64), invariant::Error> {
        let at = || invariant::Error::new(&"search::begin");
        let level = shared.level().id();
        self.spec.constants = self.spec.given.at(level, &self.begun);
        let constants = self.spec.constants;
        let Some(ready) = self.stage.get() else {
            return Ok((tally::Tally::default(), 0));
        };
        let (lp, pool, store, domain) = ready.parts();
        let settings = constants.context(domain).cuts().settings();

        if let super::Begun::Level { held, closing, .. } = &mut self.begun {
            lp.undo(*held)
                .map_err(|error| invariant::Error::engine(&"search::begin", &error))?;
            // What the level that ended learned since its last node is committed now, less the
            // rows that read that level's cutoff, which hold at no level from here on. Each row
            // taken reaches the proof writer under the level that derived it.
            if let Some(closing) = closing.as_deref_mut() {
                let ended = closing.analyzer().map(|analyzer| analyzer.level());
                let stated = closing.commit(lp, pool, shared.held(), Some(level));
                if let (Some(sink), Some(ended)) = (shared.record().sink(), ended) {
                    for (at, stated) in stated {
                        let at = cut::RowRef::Conflict(at);
                        match stated {
                            Some(stated) => sink.derived(ended, at, stated),
                            None => sink.unstated(ended, at, None),
                        }
                    }
                }
            }
        }
        // The engine was built with the first level's raise rule; a level the settings give
        // another waits by its own, and so does every engine that replaces this one.
        if constants.settings().level.first != settings::First::Every {
            lp.set_raise(constants.settings().lp.raise);
        }
        // Nothing reads the engine between the drop and the rebuild: no solve, no proof and no
        // propagation sees a dropped row in force at the new level.
        let dropped = pool.drop_level(level);
        if settings.hold.reset_ages == cut_settings::ResetAges::On {
            pool.reset_ages(settings.purge.start);
        }
        // What the lowering read to give each new hold's effect, and below the cap's.
        let applied_before = self.carry.applied;
        let mut lowered = 0_u64;
        for hold in shared.held().iter().skip(applied_before) {
            // A box and a row take an integer side, so a limit off the integers is held at the
            // least integer above it: a relaxation, since every point offered is still checked
            // against the exact limit.
            let limit = hold.limit().ceil();
            let effect = domain.hold(hold.level(), limit)?;
            lowered = lowered.saturating_add(effect.read());
            lp.hold(hold.level(), limit, &effect)?;
        }
        self.carry.applied = shared.held().len();
        let new_holds = self.carry.applied > applied_before;
        let boxes = boxes::Boxes::read(lp, &[]).ok_or_else(at)?;
        // The boxes read once every limit applied are what the engine holds below the mark: the
        // problem's boxes, the held limits and their effects. Put onto the rebuilt engine they
        // install every hold again, and none of a problem row held out since is loaded back.
        // Every row of the level that ended which holds below one of its nodes goes too: its
        // tree, and with it the local store, is gone.
        let stale = dropped
            .iter()
            .any(|record| lp.row(cut::RowRef::Pool(*record)).is_some())
            || lp.records().any(|(record, _)| record.local().is_some());
        // A row held out at the engine's build that a node of the level that ended loaded may
        // leave again: it stays a problem row, and the scan and guards load it back where a
        // point of this level breaks it. With `Flat` the root decides instead, by its LP's
        // progress.
        let again: Vec<row::Id> = match constants.context(domain).settings().lp.holdout.again {
            holdout::Again::Off | holdout::Again::Flat => Vec::new(),
            holdout::Again::Level => lp.formulation().loaded_born(),
        };
        lp.at(node::Lineage::default());
        let (mut boxes, mut rebuilt) = match (stale || !again.is_empty(), settings.hold.rebuild) {
            (false, cut_settings::Rebuild::Needed) => (boxes, tally::Tally::default()),
            (true, _) | (_, cut_settings::Rebuild::Always) => {
                lp.rebuild(level, &again, &boxes, constants.weights())?
            }
        };
        debug_assert!(
            lp.formulation()
                .rows()
                .iter()
                .all(|row| row.holds_at(level)
                    && row.validity().region() == validity::Region::Global),
            "every row in the engine holds at the level that begins, everywhere in its tree"
        );
        if new_holds
            && constants.context(domain).settings().propagation.hold == settings::HoldPropagate::On
            && shared.record().sink().is_none()
        {
            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp,
                shared,
                domain,
                applied_before,
                level,
                weights: constants.weights(),
                grain: constants.grain(),
            })?;
            if outcome.effect == hold_probe::Effect::Applied {
                boxes = boxes::Boxes::read(lp, &[]).ok_or_else(at)?;
            }
            if outcome.touched > 0 {
                rebuilt = rebuilt.add(tally::Tally::propagation(outcome.touched)).add(
                    tally::Tally::charged(constants.weights().propagation(outcome.touched)),
                );
            }
            debug_assert!(
                lp.consistent(),
                "the trail holds the engine's boxes after held-row propagation and probing"
            );
        }
        // The store goes with the level that ended, as the pool's records of that level went:
        // every record is read anew from the rows over the boxes this level begins with, now or,
        // under `Tree`/`After`, once its tree opens and reaches its node threshold.
        let propagating = constants.context(domain).settings().propagation.store;
        let (built, pending_store) = match (propagating.on(), propagating.build.tree_threshold()) {
            (true, None) => (
                store::Pass::new(lp.formulation().problem(), &boxes).run(),
                None,
            ),
            (true, Some(min_nodes)) => (
                store::Store::default(),
                Some(super::PendingStore {
                    base: Box::new(boxes.clone()),
                    root: None,
                    min_nodes,
                }),
            ),
            (false, _) => (store::Store::default(), None),
        };
        *store = built;
        let stored = store.read();
        let rebuilt = rebuilt
            .add(tally::Tally::store(stored, 0))
            .add(tally::Tally::charged(
                constants.weights().propagation(stored),
            ));
        let held = lp.mark();
        let objective = lp
            .formulation()
            .objective(shared.level().id())
            .ok_or_else(at)?
            .clone();
        // The pool's records since the last level began are the ones it selected; their rows are
        // the cut rows it appended, wherever a switch or a load has moved them.
        let cuts = pool.next();
        let earlier = asking::Earlier::new(self.carry.cuts, cuts);
        self.carry.cuts = cuts;
        pool.begin(shared.level().id(), &boxes);
        // The shadow reads the boxes the level begins with, before the cap narrows them.
        let shadow = match constants.context(domain).settings().propagation.shadowing {
            settings::Shadowing::Off => None,
            settings::Shadowing::On => Some(shadow::Shadow::new(
                Arc::new(boxes.clone()),
                shared.at_cutoff(),
                shared.level().position(),
            )),
        };
        let learning = constants.context(domain).settings().propagation.conflict;
        let analyzer = match learning.proofs {
            conflict::Switch::Off => None,
            conflict::Switch::On => {
                // A cutoff row is learned only where the gate admits the cutoff's readers: a proof
                // writer can split on no other level's grid.
                let admitted = constants
                    .context(domain)
                    .settings()
                    .propagation
                    .cutoff
                    .admits(lp.formulation(), level);
                let certified = match admitted {
                    true => objective.certified(),
                    false => objective::Certified::No,
                };
                let stating = match shared.record().sink() {
                    Some(_) => conflict::Stating::Stated,
                    None => conflict::Stating::Unstated,
                };
                Some(conflict::Analyzer::new(
                    learning,
                    level,
                    shared.at_cutoff(),
                    certified,
                    stating,
                ))
            }
        };
        let closing = closing::Closing::new(shadow, analyzer);

        let (opening, capped) = opening::Opening::new(
            lp,
            shared,
            objective,
            boxes,
            constants.context(domain),
            self.carry.vub_rows,
            earlier,
        )?;
        self.begun = super::Begun::Level {
            held,
            opening: Box::new(opening),
            closing,
            pending_store,
        };
        shared.record().event(record::Event::Opened);

        Ok((rebuilt, lowered.saturating_add(capped)))
    }
}
