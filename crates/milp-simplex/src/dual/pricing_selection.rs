//! CHUZR by scan or heap under one deterministic order and choose between them by measured work with exponential backoff, so the method chosen never changes the row picked.

pub(super) mod regime {
    //! CHUZR linear-scan vs. candidate-heap crossover controller.
    //!
    //! Uses [`crate::crossover::Crossover`] over exact comparison and heap work units without
    //! changing the row picked.

    use crate::crossover;
    use crate::engine::settings;

    const CHUZR_SPEC: crossover::Spec = crossover::Spec {
        probe_steps: 8,
        hold_steps: 128,
        max_hold_steps: 16_384,
        ewma_shift: 2,
        margin_num: 80,
        margin_den: 100,
    };

    /// CHUZR selection arm selected by [`crossover::Crossover`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) enum ChuzrArm {
        LinearScan,
        CandidateHeap,
    }

    impl crossover::Arm for ChuzrArm {
        const ALL: &'static [Self] = &[ChuzrArm::LinearScan, ChuzrArm::CandidateHeap];

        fn slot(self) -> usize {
            match self {
                ChuzrArm::LinearScan => 0,
                ChuzrArm::CandidateHeap => 1,
            }
        }
    }

    /// Whether switching away from the heap requires rekeying on next heap use.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Transition {
        Kept,
        LeftHeap,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Regime {
        chuzr: settings::Chuzr,
        crossover: crossover::Crossover<ChuzrArm>,
    }

    /// Snapshot of the CHUZR linear-scan vs. candidate-heap crossover controller.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Snapshot {
        crossover: crossover::Crossover<ChuzrArm>,
    }

    impl Regime {
        pub(super) fn new(chuzr: settings::Chuzr) -> Regime {
            let initial = match chuzr {
                settings::Chuzr::Ranked => ChuzrArm::CandidateHeap,
                settings::Chuzr::Gauged => ChuzrArm::LinearScan,
            };
            Regime {
                chuzr,
                crossover: crossover::Crossover::new(CHUZR_SPEC, initial),
            }
        }

        pub(super) fn is_ranked(&self) -> bool {
            match self.chuzr {
                settings::Chuzr::Ranked => true,
                settings::Chuzr::Gauged => self.crossover.active() == ChuzrArm::CandidateHeap,
            }
        }

        pub(super) fn snapshot(&self) -> Snapshot {
            Snapshot {
                crossover: self.crossover,
            }
        }

        pub(super) fn restore(&mut self, snapshot: &Snapshot) {
            if self.chuzr != settings::Chuzr::Gauged {
                return;
            }
            self.crossover = snapshot.crossover;
        }

        pub(super) fn observe(&mut self, executed: ChuzrArm, listed: u64, work: u64) -> Transition {
            if self.chuzr == settings::Chuzr::Ranked {
                return Transition::Kept;
            }
            let was_heap = self.crossover.active() == ChuzrArm::CandidateHeap;
            let next = self
                .crossover
                .observe_arm(executed, crossover::Observation { work, steps: 1 });
            if next == ChuzrArm::CandidateHeap && !was_heap && listed <= 1024 {
                self.crossover.defer_probe();
                return Transition::Kept;
            }
            if was_heap && next == ChuzrArm::LinearScan {
                Transition::LeftHeap
            } else {
                Transition::Kept
            }
        }
    }
}

use std::cmp::Ordering;

use crate::counter;
use crate::dual::pivot;
use crate::dual::{
    pricing_candidate as candidate, pricing_ranking as ranking, pricing_weight as weight,
};
use crate::engine::settings;
use crate::index::Key as _;
use crate::sparse::scattered;
use crate::state::{domain, partition, primal};
use crate::{index, invariant, state};

#[derive(Clone, Debug, PartialEq)]
struct Shortlist {
    entries: Vec<index::Position>,
    in_entries: index::Vec<index::Position, bool>,
    dirty: Vec<index::Position>,
    in_dirty: index::Vec<index::Position, bool>,
    floor: Option<f64>,
}

impl Shortlist {
    const LIMIT: usize = 64;
    const MAX_ENTRIES: usize = 256;
    const MIN_MAX_DIRTY: usize = 1024;
    const MIN_LISTED: u64 = 256;

    fn new(_rows: u32) -> Shortlist {
        Shortlist {
            entries: Vec::new(),
            in_entries: index::Vec::new(),
            dirty: Vec::new(),
            in_dirty: index::Vec::new(),
            floor: None,
        }
    }

    fn ensure_allocated(&mut self, rows: u32) {
        if self.in_entries.count() < rows {
            self.in_entries.fill(rows, false);
        }
        if self.in_dirty.count() < rows {
            self.in_dirty.fill(rows, false);
        }
    }

    fn clone_from(&mut self, source: &Shortlist) {
        self.entries.clone_from(&source.entries);
        self.in_entries.clone_from(&source.in_entries);
        self.dirty.clone_from(&source.dirty);
        self.in_dirty.clone_from(&source.in_dirty);
        self.floor = source.floor;
    }

    fn append(&mut self) {
        if self.in_entries.count() > 0 {
            self.in_entries.push(false);
        }
        if self.in_dirty.count() > 0 {
            self.in_dirty.push(false);
        }
        self.clear();
    }

    fn clear(&mut self) {
        for pos in self.entries.drain(..) {
            if let Some(flag) = self.in_entries.get_mut(pos) {
                *flag = false;
            }
        }
        for pos in self.dirty.drain(..) {
            if let Some(flag) = self.in_dirty.get_mut(pos) {
                *flag = false;
            }
        }
        self.floor = None;
    }

    fn is_active(&self, listed: u64) -> bool {
        let max_dirty =
            Shortlist::MIN_MAX_DIRTY.max(usize::try_from(listed / 2).unwrap_or(usize::MAX));
        self.floor.is_some()
            && self.entries.len() <= Shortlist::MAX_ENTRIES
            && self.dirty.len() <= max_dirty
    }

    #[inline]
    fn mark(&mut self, position: index::Position) {
        if self.floor.is_none() {
            return;
        }
        if let Some(flag) = self.in_dirty.get_mut(position)
            && !*flag
        {
            *flag = true;
            self.dirty.push(position);
        }
    }

    fn touch(&mut self, moved: &[&scattered::Scattered<index::Position>]) {
        if self.floor.is_none() {
            return;
        }
        for &vector in moved {
            for &position in vector.keys_slice() {
                self.mark(position);
            }
        }
    }
}

// CHUZR's choice among the rows that may be primal infeasible, the work it has done since the
// count was last taken and what it measured about itself. The regime says whether the rows are
// ranked in a heap; the tolerance of the last choice tells when every row is to be keyed again.
#[derive(Debug, PartialEq)]
pub(crate) struct Selection {
    candidates: candidate::Candidates,
    shortlist: Shortlist,
    examined: u64,
    tally: Tally,
    regime: regime::Regime,
    allowance: Option<domain::Allowance>,
}

impl Selection {
    pub(crate) fn new(rows: u32, chuzr: settings::Chuzr) -> Selection {
        Selection {
            candidates: candidate::Candidates::new(rows),
            shortlist: Shortlist::new(rows),
            examined: 0,
            tally: Tally::default(),
            regime: regime::Regime::new(chuzr),
            allowance: None,
        }
    }

    pub(crate) fn examined_total(&self) -> u64 {
        self.examined
    }

    pub(crate) fn regime_snapshot(&self) -> regime::Snapshot {
        self.regime.snapshot()
    }

    pub(crate) fn restore_regime(&mut self, snapshot: &regime::Snapshot) {
        let was_ranked = self.regime.is_ranked();
        self.regime.restore(snapshot);
        if was_ranked != self.regime.is_ranked() {
            self.rekey();
        }
    }

    pub(crate) fn append(&mut self) {
        self.candidates.append();
        self.shortlist.append();
    }

    // x_B moved outside a pivot.
    pub(crate) fn invalidate(&mut self) {
        self.candidates.invalidate();
        self.shortlist.clear();
    }

    // Every weight was written.
    pub(crate) fn rekey(&mut self) {
        self.candidates.rekey();
        self.shortlist.clear();
    }

    // The weight of `position` was written.
    pub(crate) fn mark(&mut self, position: index::Position) -> Result<(), invariant::Error> {
        self.shortlist.mark(position);
        self.candidates.mark(position)
    }

    // After a pivot, x_B moved where α_q and the flips' column have entries.
    pub(crate) fn touch(
        &mut self,
        moved: &[&scattered::Scattered<index::Position>],
    ) -> Result<(), invariant::Error> {
        self.shortlist.touch(moved);
        let _ = self.candidates.touch(moved)?;
        Ok(())
    }

    // Between solves x_B moved where the moved columns' solve has entries, which `touch` lists;
    // a basic whose box changed may be infeasible without having moved.
    pub(crate) fn touch_moved(&mut self, state: &state::State) -> Result<(), invariant::Error> {
        if state.moved().tracking() != primal::Tracking::Tracked {
            return Ok(());
        }

        for var in state.moved().basics() {
            if let partition::Status::Basic(position) = state.partition().status(var)? {
                self.shortlist.mark(position);
                let _ = self.candidates.touch_position(position)?;
            }
        }
        Ok(())
    }

    pub(crate) fn take_examined(&mut self) -> u64 {
        std::mem::take(&mut self.examined)
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
        self.tally.drain_into(diagnostics);
    }

    pub(crate) fn clear_shortlist(&mut self) {
        self.shortlist.clear();
    }

    // The listed row with the largest δ²/w, ties to the smaller basic variable. A
    // non-finite violation makes the choice depend on the order rows are looked at, so the list
    // then defers to a scan in position order. The heap gives the same row while every listed
    // score is a number, and the list in its order decides otherwise.
    pub(crate) fn choose(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        if self.allowance != Some(allowance) {
            self.allowance = Some(allowance);
            self.candidates.rekey();
            self.shortlist.clear();
        }
        if self.candidates.prepare() {
            self.shortlist.clear();
        }
        let listed = self.candidates.listed();
        self.tally.listed(listed);

        let before = self.examined;
        let ranked = self.regime.is_ranked();
        let chosen = if ranked {
            self.shortlist.clear();
            self.ranked(state, weights, allowance, &excluded)?
        } else {
            self.listed(state, weights, allowance, &excluded)?
        };
        let work = self.examined.saturating_sub(before);
        let executed = if ranked && !self.candidates.is_unordered() {
            regime::ChuzrArm::CandidateHeap
        } else {
            regime::ChuzrArm::LinearScan
        };
        if self.regime.observe(executed, listed, work) == regime::Transition::LeftHeap {
            self.candidates.rekey();
        }

        #[cfg(debug_assertions)]
        if (self.candidates.rows() <= 2048 || self.tally.listed.total().is_multiple_of(64))
            && chosen
                != self
                    .best_choice(state, weights, allowance, &excluded)?
                    .map(Choice::leaving)
        {
            return Err(invariant::Error {
                at: "pricing::choose list",
            });
        }
        Ok(chosen)
    }

    fn listed_from_shortlist(
        &mut self,
        rows: &Rows<'_>,
        excluded: &impl Fn(index::Position) -> bool,
    ) -> Result<Option<Choice>, invariant::Error> {
        let Some(floor) = self.shortlist.floor else {
            return Ok(None);
        };
        let mut entries = std::mem::take(&mut self.shortlist.entries);
        let mut dirty = std::mem::take(&mut self.shortlist.dirty);
        let mut best: Option<Choice> = None;
        let mut kept = Vec::with_capacity(entries.len().min(Shortlist::MAX_ENTRIES));
        let mut checked = 0_u64;
        let mut failed = false;

        for &pos in &entries {
            if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                *flag = false;
            }
        }
        for &pos in &dirty {
            if let Some(flag) = self.shortlist.in_dirty.get_mut(pos) {
                *flag = false;
            }
        }

        for &position in &entries {
            checked = checked.saturating_add(1);
            let (var, infeasibility) = rows.row_infeasibility(position)?;
            if infeasibility.is_nan() {
                failed = true;
                break;
            }
            if infeasibility == 0.0 {
                continue;
            }
            let weight = rows.weight(position)?;
            let score = Choice::score(infeasibility, weight);
            if score > floor {
                if let Some(flag) = self.shortlist.in_entries.get_mut(position)
                    && !*flag
                {
                    *flag = true;
                    kept.push(position);
                }
                if !excluded(position) {
                    best = Choice::better(best, position, var, (infeasibility, weight));
                }
            }
        }

        if !failed {
            for &position in &dirty {
                checked = checked.saturating_add(1);
                let (var, infeasibility) = rows.row_infeasibility(position)?;
                if infeasibility.is_nan() {
                    failed = true;
                    break;
                }
                if infeasibility == 0.0 {
                    continue;
                }
                let weight = rows.weight(position)?;
                let score = Choice::score(infeasibility, weight);
                if score > floor {
                    let mut fresh = true;
                    if let Some(flag) = self.shortlist.in_entries.get_mut(position) {
                        fresh = !*flag;
                        if fresh {
                            *flag = true;
                            kept.push(position);
                        }
                    }
                    if fresh && !excluded(position) {
                        best = Choice::better(best, position, var, (infeasibility, weight));
                    }
                }
            }
        }

        entries.clear();
        dirty.clear();
        self.examined = self.examined.saturating_add(checked);

        if failed || kept.len() > Shortlist::MAX_ENTRIES {
            for pos in kept {
                if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            self.shortlist.floor = None;
            return Ok(None);
        }

        self.shortlist.entries = kept;
        match best {
            Some(top) if top.score > floor => Ok(Some(top)),
            _ => {
                self.shortlist.clear();
                Ok(None)
            }
        }
    }

    // Every listed row looked at in list order, the feasible ones dropped.
    fn listed(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        let rows = Rows::new(state, weights, allowance, "pricing::listed");
        let examined = self.candidates.listed();
        if self.shortlist.is_active(examined)
            && let Some(top) = self.listed_from_shortlist(&rows, &excluded)?
        {
            self.tally.chose(top.tie());
            return Ok(Some(top.leaving()));
        }

        self.shortlist.clear();
        let mut best: Option<Choice> = None;
        let mut best_threshold = 0.0_f64;
        let mut ordered = Order::Free;
        let collect_shortlist = examined >= Shortlist::MIN_LISTED;
        let mut top_k: Vec<(f64, index::Position)> = if collect_shortlist {
            Vec::with_capacity(Shortlist::LIMIT + 1)
        } else {
            Vec::new()
        };
        let mut kth_floor = 0.0_f64;
        let mut dropped_floor = 0.0_f64;

        self.candidates.retain(|position| {
            let (var, infeasibility) = rows.row_infeasibility(position)?;
            if infeasibility == 0.0 {
                return Ok(false);
            }
            if excluded(position) {
                return Ok(true);
            }
            if infeasibility.is_nan() {
                ordered = Order::Positions;
            }
            let weight = rows.weight(position)?;
            let sq = infeasibility * infeasibility;

            if collect_shortlist {
                let skip_bound = if top_k.len() == Shortlist::LIMIT
                    && kth_floor.is_finite()
                    && kth_floor >= 1.0e-290
                {
                    0.5 * kth_floor
                } else {
                    0.0
                };
                if skip_bound > 0.0 && sq < skip_bound * weight {
                    dropped_floor = dropped_floor.max(0.55 * kth_floor);
                } else {
                    let score = Choice::score(infeasibility, weight);
                    if score.is_finite() {
                        if top_k.len() < Shortlist::LIMIT {
                            let at = top_k.partition_point(|&(s, _)| {
                                s.total_cmp(&score) == Ordering::Greater
                            });
                            top_k.insert(at, (score, position));
                            if top_k.len() == Shortlist::LIMIT {
                                kth_floor = top_k.last().map_or(0.0, |&(s, _)| s);
                            }
                        } else if score > kth_floor {
                            let evicted = top_k.pop().map_or(0.0, |v| v.0);
                            dropped_floor = dropped_floor.max(evicted);
                            let at = top_k.partition_point(|&(s, _)| {
                                s.total_cmp(&score) == Ordering::Greater
                            });
                            top_k.insert(at, (score, position));
                            kth_floor = top_k.last().map_or(0.0, |&(s, _)| s);
                        } else {
                            dropped_floor = dropped_floor.max(score);
                        }
                    } else {
                        dropped_floor = f64::INFINITY;
                    }
                    best = Choice::better(best, position, var, (infeasibility, weight));
                    if let Some(top) = best {
                        best_threshold = if top.score.is_finite() && top.score >= 1.0e-290 {
                            top.score * (1.0 - 1e-12)
                        } else {
                            0.0
                        };
                    }
                }
                return Ok(true);
            }

            // Guard the threshold check against subnormal scores or products where `1 - 1e-12`
            // or `best_threshold * weight` can round back onto or above a tying candidate.
            let bound = best_threshold * weight;
            let below = best.is_some() && bound >= f64::MIN_POSITIVE && sq < bound;
            if !below {
                best = Choice::better(best, position, var, (infeasibility, weight));
                if let Some(top) = best {
                    best_threshold = if top.score.is_finite() && top.score >= 1.0e-290 {
                        top.score * (1.0 - 1e-12)
                    } else {
                        0.0
                    };
                }
            }
            Ok(true)
        })?;
        self.examined = self.examined.saturating_add(examined);

        Ok(match ordered {
            Order::Free => {
                if collect_shortlist && dropped_floor.is_finite() && !top_k.is_empty() {
                    self.shortlist.ensure_allocated(self.candidates.rows());
                    for (score, pos) in top_k {
                        if score > dropped_floor
                            && let Some(flag) = self.shortlist.in_entries.get_mut(pos)
                            && !*flag
                        {
                            *flag = true;
                            self.shortlist.entries.push(pos);
                        }
                    }
                    if !self.shortlist.entries.is_empty() {
                        self.shortlist.floor = Some(dropped_floor);
                    }
                }
                self.tally
                    .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
                best.map(Choice::leaving)
            }
            Order::Positions => {
                self.shortlist.clear();
                self.scan(state, weights, allowance, &excluded)?
            }
        })
    }

    // The rows whose δ or weight changed keyed again, then the heap's top.
    fn ranked(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        let rows = Rows::new(state, weights, allowance, "pricing::ranked");
        let (work, _built) = self.candidates.rank(|position| {
            let (var, infeasibility) = rows.row_infeasibility(position)?;
            if infeasibility == 0.0 {
                return Ok(None);
            }
            let weight = rows.weight(position)?;
            let score = Choice::score(infeasibility, weight);
            let leaving = pivot::Leaving {
                position,
                var,
                infeasibility,
            };
            Ok(Some(ranking::Entry::new(leaving, score)))
        })?;
        self.examined = self.examined.saturating_add(work);
        if self.candidates.is_unordered() {
            self.candidates.rekey();
            return self.listed(state, weights, allowance, excluded);
        }

        let (top, chosen) = self.candidates.top(excluded);
        self.examined = self.examined.saturating_add(chosen);
        self.tally
            .chose(top.map_or(pivot::Tie::Alone, |(_, tie)| tie));
        Ok(top.map(|(entry, _)| entry.leaving()))
    }

    fn scan(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, invariant::Error> {
        self.examined = self.examined.saturating_add(u64::from(weights.count()));

        let best = self.best_choice(state, weights, allowance, excluded)?;
        self.tally
            .chose(best.map_or(pivot::Tie::Alone, |best| best.tie()));
        Ok(best.map(Choice::leaving))
    }

    fn best_choice(
        &self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(index::Position) -> bool,
    ) -> Result<Option<Choice>, invariant::Error> {
        let mut best: Option<Choice> = None;
        let rows = Rows::new(state, weights, allowance, "pricing::best_choice");

        for ((position, var), &weight) in state.partition().positions().zip(weights.values()) {
            if excluded(position) {
                continue;
            }

            let infeasibility = rows.var_infeasibility(var)?;
            if infeasibility != 0.0 {
                best = Choice::better(best, position, var, (infeasibility, weight));
            }
        }
        Ok(best)
    }
}

#[derive(Clone, Copy)]
struct Rows<'a> {
    basics: &'a [index::Var],
    primal: &'a [f64],
    scaled: &'a [domain::Scaled],
    strict: &'a [f64],
    weights: &'a [f64],
    allowance: domain::Allowance,
    missing: invariant::Error,
}

impl<'a> Rows<'a> {
    fn new(
        state: &'a state::State,
        weights: &'a weight::Weights,
        allowance: domain::Allowance,
        at: &'static str,
    ) -> Rows<'a> {
        Rows {
            basics: state.partition().basic_slice(),
            primal: state.primal().values(),
            scaled: state.domain().scaled_slice(),
            strict: state.domain().strict_slice(),
            weights: weights.values(),
            allowance,
            missing: invariant::Error { at },
        }
    }

    #[inline]
    fn row_infeasibility(
        &self,
        position: index::Position,
    ) -> Result<(index::Var, f64), invariant::Error> {
        let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
        let infeasibility = self.var_infeasibility(var)?;
        Ok((var, infeasibility))
    }

    #[inline]
    fn var_infeasibility(&self, var: index::Var) -> Result<f64, invariant::Error> {
        let slot = var.slot();
        let value = *self.primal.get(slot).ok_or(self.missing)?;
        let bounds = *self.scaled.get(slot).ok_or(self.missing)?;
        let tolerance = match self.allowance {
            domain::Allowance::Loose(tolerance) => tolerance,
            domain::Allowance::Strict(tolerance) => {
                tolerance * *self.strict.get(slot).ok_or(self.missing)?
            }
        };
        Ok(domain::Domain::violation_with(bounds, value, tolerance))
    }

    #[inline]
    fn weight(&self, position: index::Position) -> Result<f64, invariant::Error> {
        self.weights
            .get(position.slot())
            .copied()
            .ok_or(self.missing)
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Selection {
    fn clone(&self) -> Selection {
        Selection {
            candidates: self.candidates.clone(),
            shortlist: self.shortlist.clone(),
            examined: self.examined,
            tally: self.tally,
            regime: self.regime,
            allowance: self.allowance,
        }
    }

    fn clone_from(&mut self, source: &Selection) {
        self.candidates.clone_from(&source.candidates);
        self.shortlist.clone_from(&source.shortlist);
        self.examined = source.examined;
        self.tally = source.tally;
        self.regime = source.regime;
        self.allowance = source.allowance;
    }
}

// The best leaving row so far, its steepest-edge score δ²/w, and whether another row met that
// score, so that the second key decided between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Choice {
    score: f64,
    leaving: pivot::Leaving,
    tie: pivot::Tie,
}

impl Choice {
    // The larger score, ties to the smaller basic variable.
    pub(crate) fn better(
        current: Option<Choice>,
        position: index::Position,
        var: index::Var,
        (infeasibility, weight): (f64, f64),
    ) -> Option<Choice> {
        let score = Choice::score(infeasibility, weight);
        let replaces = match &current {
            None => true,
            Some(top) => score > top.score || (score == top.score && var < top.leaving.var),
        };
        let tie = match &current {
            Some(top) if score == top.score => pivot::Tie::Tied,
            _ => pivot::Tie::Alone,
        };
        if !replaces {
            return current.map(|top| Choice {
                tie: top.tie.or(tie),
                ..top
            });
        }

        Some(Choice {
            score,
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie,
        })
    }

    // The steepest-edge score δ²/w a row is chosen by.
    pub(crate) fn score(infeasibility: f64, weight: f64) -> f64 {
        infeasibility * infeasibility / weight
    }

    pub(crate) fn tie(&self) -> pivot::Tie {
        self.tie
    }

    pub(crate) fn leaving(self) -> pivot::Leaving {
        self.leaving
    }
}

// How CHUZR's choice was ordered: whatever order rows are looked at in, or only a scan in
// position order gives it, as when a violation is not a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Free,
    Positions,
}

// What CHUZR measured about itself since it was last taken: the ties it broke and the list
// lengths it scanned. Only the counted scans add to it, never a debug check's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    ties: u64,
    listed: counter::Histogram,
}

impl Tally {
    // The infeasibility list's length at one CHUZR.
    fn listed(&mut self, listed: u64) {
        self.listed.record(listed as f64);
    }

    // How one CHUZR decision was made: counted once per decision, by whichever scan made it.
    fn chose(&mut self, tie: pivot::Tie) {
        self.ties = self.ties.saturating_add(tie.count());
    }

    fn drain_into(&mut self, diagnostics: &mut counter::Diagnostics) {
        let tally = std::mem::take(self);
        diagnostics.chuzr_ties = diagnostics.chuzr_ties.saturating_add(tally.ties);
        diagnostics.infeasible.absorb(&tally.listed);
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::{pivot, pricing_selection as selection};
    use crate::index;
    use crate::index::Key as _;

    fn chosen(candidates: &[(u32, f64)]) -> selection::Choice {
        candidates
            .iter()
            .fold(None, |best, &(slot, infeasibility)| {
                selection::Choice::better(
                    best,
                    index::Position::from_slot(slot),
                    index::Var::from_slot(slot),
                    (infeasibility, 1.0),
                )
            })
            .unwrap()
    }

    // The tie says whether the second key decided: an equal score met the winner, whichever of
    // the two won; a strictly larger score that took over afterwards clears it.
    #[test]
    fn a_choice_knows_whether_the_second_key_decided_it() {
        assert_eq!(chosen(&[(3, 1.0), (1, 2.0)]).tie(), pivot::Tie::Alone);
        assert_eq!(chosen(&[(3, 2.0), (1, 2.0)]).tie(), pivot::Tie::Tied);
        assert_eq!(chosen(&[(1, 2.0), (3, 2.0)]).tie(), pivot::Tie::Tied);
        assert_eq!(
            chosen(&[(1, 2.0), (3, 2.0), (4, 3.0)]).tie(),
            pivot::Tie::Alone
        );
        assert_eq!(
            chosen(&[(1, 2.0), (3, 2.0), (4, 1.0)]).tie(),
            pivot::Tie::Tied
        );
        assert_eq!(
            chosen(&[(3, 2.0), (1, 2.0)]).leaving().var,
            index::Var::from_slot(1)
        );
    }

    #[test]
    fn subnormal_score_never_skips_tying_smaller_var() {
        let weight = crate::tolerance::WEIGHT_CEILING;
        // Choose tiny infeasibility (~2^-18) so score = sq / weight < 2^-1034 (subnormal f64).
        let infeas = f64::from_bits(0x3ED0_0000_0000_0001);
        let sq = infeas * infeas;
        let top = selection::Choice::better(
            None,
            index::Position::from_slot(1),
            index::Var::from_slot(10),
            (infeas, weight),
        )
        .unwrap();
        let top_score = selection::Choice::score(infeas, weight);
        // Use exact subnormal bit pattern 2^-1034 (runtime `2.0_f64.powi(-1034)` overflows
        // denominator 2^1034 to inf -> 0.0 in unoptimized debug builds).
        let bound_subnormal = f64::from_bits(1_u64 << (52 - 12));
        assert!(top_score < bound_subnormal);
        assert_eq!(top_score * (1.0 - 1e-12), top_score);

        // A smaller canonical var with identical (infeas, weight) must never be skipped by
        // the listed threshold filter.
        let best_threshold = if top_score.is_finite() && top_score >= 1.0e-290 {
            top_score * (1.0 - 1e-12)
        } else {
            0.0
        };
        let bound = best_threshold * weight;
        let below = bound >= f64::MIN_POSITIVE && sq < bound;
        assert!(!below);
        let next = selection::Choice::better(
            Some(top),
            index::Position::from_slot(0),
            index::Var::from_slot(2),
            (infeas, weight),
        )
        .unwrap();
        assert_eq!(next.leaving().var, index::Var::from_slot(2));
    }
    #[test]
    fn chuzr_crossover_defers_small_lists_and_switches_on_measured_work() {
        let mut gauged = selection::regime::Regime::new(crate::engine::settings::Chuzr::Gauged);
        assert!(!gauged.is_ranked());

        // Small `listed <= 1024` defers probing `CandidateHeap` even past hold expiry.
        for _ in 0..140 {
            assert_eq!(
                gauged.observe(selection::regime::ChuzrArm::LinearScan, 512, 512),
                selection::regime::Transition::Kept
            );
            assert!(!gauged.is_ranked());
        }

        // Large `listed > 1024` with expensive scan lets `Probe(CandidateHeap)` run and win.
        for _ in 0..270 {
            let arm = if gauged.is_ranked() {
                selection::regime::ChuzrArm::CandidateHeap
            } else {
                selection::regime::ChuzrArm::LinearScan
            };
            let work = if gauged.is_ranked() { 100 } else { 4_000 };
            let _ = gauged.observe(arm, 4_000, work);
        }
        assert!(gauged.is_ranked());

        // When scan work beats heap work cleanly on later probes, transitioning back signals
        // `Transition::LeftHeap`.
        let mut left_heap = false;
        for _ in 0..300 {
            let arm = if gauged.is_ranked() {
                selection::regime::ChuzrArm::CandidateHeap
            } else {
                selection::regime::ChuzrArm::LinearScan
            };
            let work = if gauged.is_ranked() { 5_000 } else { 50 };
            if gauged.observe(arm, 4_000, work) == selection::regime::Transition::LeftHeap {
                left_heap = true;
                break;
            }
        }
        assert!(left_heap);

        // `Chuzr::Ranked` stays unconditionally ranked.
        let mut ranked = selection::regime::Regime::new(crate::engine::settings::Chuzr::Ranked);
        assert!(ranked.is_ranked());
        assert_eq!(
            ranked.observe(selection::regime::ChuzrArm::CandidateHeap, 10, 10_000),
            selection::regime::Transition::Kept
        );
        assert!(ranked.is_ranked());
    }
}
