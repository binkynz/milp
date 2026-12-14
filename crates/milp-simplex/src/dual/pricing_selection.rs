//! CHUZR by scan or heap under one deterministic order and choose between them by measured work with exponential backoff, so the method chosen never changes the row picked.
//!
//! CHUZR linear-scan vs. candidate-heap crossover controller.
//!
//! Uses [`crate::session::basis::crossover::Crossover`] over exact comparison and heap work units without
//! changing the row picked.

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::devex_weight as weight;
use crate::dual::iteration::pivot;
use crate::dual::pricing_candidates as candidate;
use crate::dual::pricing_ranking as ranking;
use crate::index::{self, Key as _};
use crate::policy;
use crate::session::{self, basis::crossover};
use crate::slot;
use crate::sparse::scattered;
use crate::state::{
    self, {domain, partition, primal},
};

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
    chuzr: policy::Chuzr,
    crossover: crossover::Crossover<ChuzrArm>,
}

/// Snapshot of the CHUZR linear-scan vs. candidate-heap crossover controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    crossover: crossover::Crossover<ChuzrArm>,
}

impl Regime {
    pub(super) fn new(chuzr: policy::Chuzr) -> Regime {
        let initial = match chuzr {
            policy::Chuzr::Ranked => ChuzrArm::CandidateHeap,
            policy::Chuzr::Gauged => ChuzrArm::LinearScan,
        };
        Regime {
            chuzr,
            crossover: crossover::Crossover::new(CHUZR_SPEC, initial),
        }
    }

    pub(super) fn is_ranked(&self) -> bool {
        match self.chuzr {
            policy::Chuzr::Ranked => true,
            policy::Chuzr::Gauged => self.crossover.active() == ChuzrArm::CandidateHeap,
        }
    }

    pub(super) fn snapshot(&self) -> Snapshot {
        Snapshot {
            crossover: self.crossover,
        }
    }

    pub(super) fn restore(&mut self, snapshot: &Snapshot) {
        if self.chuzr != policy::Chuzr::Gauged {
            return;
        }
        self.crossover = snapshot.crossover;
    }

    pub(super) fn observe(
        &mut self,
        executed: ChuzrArm,
        listed: u64,
        step_work: u64,
        built: u64,
    ) -> Transition {
        if self.chuzr == policy::Chuzr::Ranked {
            return Transition::Kept;
        }
        let was_heap = self.crossover.active() == ChuzrArm::CandidateHeap;
        let steps_in_window = u64::from(CHUZR_SPEC.hold_steps.max(1));
        let work = step_work.saturating_add(built.div_ceil(steps_in_window));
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

#[derive(Clone, Copy, Debug, PartialEq)]
struct ShortlistFloor {
    score: f64,
    // Smallest basic variable dropped at `score`; `None` requires strict `score > floor.score`.
    var: Option<slot::Var>,
}

impl ShortlistFloor {
    #[inline]
    fn zero() -> ShortlistFloor {
        ShortlistFloor {
            score: 0.0,
            var: None,
        }
    }

    #[inline]
    fn admits(self, score: f64, var: slot::Var) -> bool {
        score > self.score || (score == self.score && self.var.is_some_and(|dv| var < dv))
    }

    #[inline]
    fn raise(&mut self, score: f64, var: Option<slot::Var>) {
        if score > self.score {
            self.score = score;
            self.var = var;
        } else if score == self.score {
            self.var = match (self.var, var) {
                (None, _) | (_, None) => None,
                (Some(a), Some(b)) => Some(a.min(b)),
            };
        }
    }
}

#[derive(Clone, Debug)]
struct Shortlist {
    entries: Vec<slot::Position>,
    in_entries: index::Vec<slot::Position, bool>,
    dirty: Vec<slot::Position>,
    in_dirty: index::Vec<slot::Position, bool>,
    kept: Vec<slot::Position>,
    work_entries: Vec<slot::Position>,
    work_dirty: Vec<slot::Position>,
    top_k: Vec<(f64, slot::Var, slot::Position)>,
    floor: Option<ShortlistFloor>,
}

impl PartialEq for Shortlist {
    fn eq(&self, other: &Shortlist) -> bool {
        self.entries == other.entries
            && self.in_entries == other.in_entries
            && self.dirty == other.dirty
            && self.in_dirty == other.in_dirty
            && self.floor == other.floor
    }
}

impl Shortlist {
    const LIMIT: usize = 64;
    const MAX_ENTRIES: usize = 256;
    const MIN_MAX_DIRTY: usize = 1024;
    const MIN_LISTED: u64 = 256;
    const SCORE_MIN: f64 = 1.0e-290;
    const SKIP_FACTOR: f64 = 0.5;
    const EVICT_SAFETY: f64 = 0.55;
    const TIE_REL_EPS: f64 = 1.0e-12;

    // The entries a copy of the shortlist writes: its lists and per-row membership flags.
    fn footprint(&self) -> u64 {
        counter::copied([
            self.entries.len(),
            self.in_entries.len(),
            self.dirty.len(),
            self.in_dirty.len(),
            self.kept.len(),
        ])
    }

    fn new(_rows: u32) -> Shortlist {
        Shortlist {
            entries: Vec::new(),
            in_entries: index::Vec::new(),
            dirty: Vec::new(),
            in_dirty: index::Vec::new(),
            kept: Vec::new(),
            work_entries: Vec::new(),
            work_dirty: Vec::new(),
            top_k: Vec::new(),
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
        self.kept.clear();
        self.work_entries.clear();
        self.work_dirty.clear();
        self.top_k.clear();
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
    fn mark(&mut self, position: slot::Position) {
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

    fn touch(&mut self, moved: &[&scattered::Scattered<slot::Position>]) {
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
    regime: Regime,
    allowance: Option<domain::Allowance>,
}

impl Selection {
    // The entries a copy of the selection writes: its candidates and its shortlist.
    pub(crate) fn footprint(&self) -> u64 {
        self.candidates
            .footprint()
            .saturating_add(self.shortlist.footprint())
    }

    pub(crate) fn new(rows: u32, chuzr: policy::Chuzr) -> Selection {
        Selection {
            candidates: candidate::Candidates::new(rows),
            shortlist: Shortlist::new(rows),
            examined: 0,
            tally: Tally::default(),
            regime: Regime::new(chuzr),
            allowance: None,
        }
    }

    pub(crate) fn examined_total(&self) -> u64 {
        self.examined
    }

    pub(crate) fn regime_snapshot(&self) -> Snapshot {
        self.regime.snapshot()
    }

    pub(crate) fn restore_regime(&mut self, snapshot: &Snapshot) {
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
    pub(crate) fn mark(&mut self, position: slot::Position) -> Result<(), session::InvariantError> {
        self.shortlist.mark(position);
        self.candidates.mark(position)
    }

    // After a pivot, x_B moved where α_q and the flips' column have entries.
    pub(crate) fn touch(
        &mut self,
        moved: &[&scattered::Scattered<slot::Position>],
    ) -> Result<(), session::InvariantError> {
        self.shortlist.touch(moved);
        let _ = self.candidates.touch(moved)?;
        Ok(())
    }

    // Between solves x_B moved where the moved columns' solve has entries, which `touch` lists;
    // a basic whose box changed may be infeasible without having moved.
    pub(crate) fn touch_moved(
        &mut self,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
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

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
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
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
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
        let (chosen, built) = if ranked {
            self.shortlist.clear();
            self.ranked(state, weights, allowance, &excluded)?
        } else {
            (self.listed(state, weights, allowance, &excluded)?, 0)
        };
        let work = self.examined.saturating_sub(before);
        let step_work = work.saturating_sub(built);
        let executed = if ranked && !self.candidates.is_unordered() {
            ChuzrArm::CandidateHeap
        } else {
            ChuzrArm::LinearScan
        };
        if self.regime.observe(executed, listed, step_work, built) == Transition::LeftHeap {
            self.candidates.rekey();
        }

        #[cfg(debug_assertions)]
        if (self.candidates.rows() <= 2048 || self.tally.listed.total().is_multiple_of(64))
            && chosen
                != self
                    .best_choice(state, weights, allowance, &excluded)?
                    .map(Choice::leaving)
        {
            return Err(session::InvariantError {
                at: "pricing::choose list",
            });
        }
        Ok(chosen)
    }

    fn listed_from_shortlist(
        &mut self,
        rows: &Rows<'_>,
        excluded: &impl Fn(slot::Position) -> bool,
    ) -> Result<Option<Choice>, session::InvariantError> {
        let Some(floor) = self.shortlist.floor else {
            return Ok(None);
        };
        let mut entries = std::mem::take(&mut self.shortlist.work_entries);
        entries.clear();
        std::mem::swap(&mut entries, &mut self.shortlist.entries);
        let mut dirty = std::mem::take(&mut self.shortlist.work_dirty);
        dirty.clear();
        std::mem::swap(&mut dirty, &mut self.shortlist.dirty);
        let mut kept = std::mem::take(&mut self.shortlist.kept);
        kept.clear();
        let mut best: Option<Choice> = None;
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
            if floor.admits(score, var) {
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
                if floor.admits(score, var) {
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
        self.shortlist.work_entries = entries;
        self.shortlist.work_dirty = dirty;
        self.examined = self.examined.saturating_add(checked);

        if failed || kept.len() > Shortlist::MAX_ENTRIES {
            for &pos in &kept {
                if let Some(flag) = self.shortlist.in_entries.get_mut(pos) {
                    *flag = false;
                }
            }
            kept.clear();
            self.shortlist.kept = kept;
            self.shortlist.floor = None;
            return Ok(None);
        }

        self.shortlist.kept = std::mem::replace(&mut self.shortlist.entries, kept);
        match best {
            Some(top) if floor.admits(top.score, top.leaving.var) => Ok(Some(top)),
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
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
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
        let mut cross_best: Option<CrossBest> = None;
        let mut ordered = Order::Free;
        let collect_shortlist = examined >= Shortlist::MIN_LISTED;
        let mut saw_excluded = false;
        let mut top_k = std::mem::take(&mut self.shortlist.top_k);
        top_k.clear();
        let mut kth_floor = (0.0_f64, slot::Var::from_slot(u32::MAX));
        let mut dropped_floor = ShortlistFloor::zero();

        let retain_res = self.candidates.retain(|position| {
            let (var, infeasibility) = rows.row_infeasibility(position)?;
            if infeasibility == 0.0 {
                return Ok(false);
            }
            if excluded(position) {
                saw_excluded = true;
                return Ok(true);
            }
            if infeasibility.is_nan() {
                ordered = Order::Positions;
            }
            let weight = rows.weight(position)?;
            let sq = infeasibility * infeasibility;

            if collect_shortlist {
                let skip_bound = if top_k.len() == Shortlist::LIMIT
                    && kth_floor.0.is_finite()
                    && kth_floor.0 >= Shortlist::SCORE_MIN
                {
                    Shortlist::SKIP_FACTOR * kth_floor.0
                } else {
                    0.0
                };
                if skip_bound > 0.0 && sq < skip_bound * weight {
                    dropped_floor.raise(Shortlist::EVICT_SAFETY * kth_floor.0, None);
                } else {
                    let score = Choice::score(infeasibility, weight);
                    if score.is_finite() {
                        let beats = |&(s, v, _): &(f64, slot::Var, slot::Position)| -> bool {
                            s > score || (s == score && v < var)
                        };
                        if top_k.len() < Shortlist::LIMIT {
                            let at = top_k.partition_point(beats);
                            top_k.insert(at, (score, var, position));
                            if top_k.len() == Shortlist::LIMIT
                                && let Some(&(s, v, _)) = top_k.last()
                            {
                                kth_floor = (s, v);
                            }
                        } else if score > kth_floor.0 || (score == kth_floor.0 && var < kth_floor.1)
                        {
                            if let Some((ev_score, ev_var, _)) = top_k.pop() {
                                dropped_floor.raise(ev_score, Some(ev_var));
                            }
                            let at = top_k.partition_point(beats);
                            top_k.insert(at, (score, var, position));
                            if let Some(&(s, v, _)) = top_k.last() {
                                kth_floor = (s, v);
                            }
                        } else {
                            dropped_floor.raise(score, Some(var));
                        }
                    } else {
                        dropped_floor = ShortlistFloor {
                            score: f64::INFINITY,
                            var: None,
                        };
                    }
                    best = Choice::better(best, position, var, (infeasibility, weight));
                }
                return Ok(true);
            }

            // For un-shortlisted lists (including `rows <= 200`), use bounded division-free
            // cross-multiplication within `[1e-75, 1e75]`, falling back to exact `Choice::score`
            // division only on near-ties or out-of-range magnitudes.
            cross_best = Some(match cross_best {
                None => CrossBest::first(position, var, infeasibility, weight, sq),
                Some(current) => current.consider(position, var, infeasibility, weight, sq),
            });
            Ok(true)
        });
        if let Err(err) = retain_res {
            top_k.clear();
            self.shortlist.top_k = top_k;
            return Err(err);
        }
        self.examined = self.examined.saturating_add(examined);
        if !collect_shortlist && best.is_none() {
            best = cross_best.map(CrossBest::into_choice);
        }

        let chosen = match ordered {
            Order::Free => {
                if collect_shortlist
                    && !saw_excluded
                    && dropped_floor.score.is_finite()
                    && !top_k.is_empty()
                {
                    self.shortlist.ensure_allocated(self.candidates.rows());
                    for &(score, var, pos) in &top_k {
                        if self.shortlist.entries.len() >= Shortlist::LIMIT {
                            break;
                        }
                        if dropped_floor.admits(score, var)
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
        };
        top_k.clear();
        self.shortlist.top_k = top_k;
        Ok(chosen)
    }

    // The rows whose δ or weight changed keyed again, then the heap's top.
    fn ranked(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<(Option<pivot::Leaving>, u64), session::InvariantError> {
        let rows = Rows::new(state, weights, allowance, "pricing::ranked");
        let (work, built) = self.candidates.rank(|position| {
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
            return Ok((self.listed(state, weights, allowance, excluded)?, built));
        }

        let (top, chosen) = self.candidates.top(excluded);
        self.examined = self.examined.saturating_add(chosen);
        self.tally
            .chose(top.map_or(pivot::Tie::Alone, |(_, tie)| tie));
        Ok((top.map(|(entry, _)| entry.leaving()), built))
    }

    fn scan(
        &mut self,
        state: &state::State,
        weights: &weight::Weights,
        allowance: domain::Allowance,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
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
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<Choice>, session::InvariantError> {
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
    basics: &'a [slot::Var],
    primal: &'a [f64],
    scaled: &'a [domain::Scaled],
    strict: &'a [f64],
    weights: &'a [f64],
    allowance: domain::Allowance,
    missing: session::InvariantError,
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
            missing: session::InvariantError { at },
        }
    }

    #[inline]
    fn row_infeasibility(
        &self,
        position: slot::Position,
    ) -> Result<(slot::Var, f64), session::InvariantError> {
        let var = *self.basics.get(position.slot()).ok_or(self.missing)?;
        let infeasibility = self.var_infeasibility(var)?;
        Ok((var, infeasibility))
    }

    #[inline]
    fn var_infeasibility(&self, var: slot::Var) -> Result<f64, session::InvariantError> {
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
    fn weight(&self, position: slot::Position) -> Result<f64, session::InvariantError> {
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
        position: slot::Position,
        var: slot::Var,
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

// Running best candidate maintained by division-free cross-multiplication within `[1e-75, 1e75]`,
// lazily evaluating exact `sq / weight` division only when magnitudes exit that safe band or a
// challenger lands within `Shortlist::TIE_REL_EPS`.
#[derive(Clone, Copy, Debug)]
struct CrossBest {
    sq: f64,
    weight: f64,
    score: Option<f64>,
    leaving: pivot::Leaving,
    tie: pivot::Tie,
    in_band: bool,
}

impl CrossBest {
    const MIN_MAG: f64 = 1.0e-75;
    const MAX_MAG: f64 = 1.0e75;

    #[inline]
    fn in_safe_band(sq: f64, weight: f64) -> bool {
        (Self::MIN_MAG..=Self::MAX_MAG).contains(&sq)
            && (Self::MIN_MAG..=Self::MAX_MAG).contains(&weight)
    }

    #[inline]
    fn first(
        position: slot::Position,
        var: slot::Var,
        infeasibility: f64,
        weight: f64,
        sq: f64,
    ) -> CrossBest {
        CrossBest {
            sq,
            weight,
            score: None,
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie: pivot::Tie::Alone,
            in_band: Self::in_safe_band(sq, weight),
        }
    }

    #[inline]
    fn consider(
        mut self,
        position: slot::Position,
        var: slot::Var,
        infeasibility: f64,
        weight: f64,
        sq: f64,
    ) -> CrossBest {
        let cand_in_band = Self::in_safe_band(sq, weight);
        if self.in_band && cand_in_band {
            let lhs = sq * self.weight;
            let rhs = self.sq * weight;
            if lhs < rhs * (1.0 - Shortlist::TIE_REL_EPS) {
                return self;
            }
            if lhs > rhs * (1.0 + Shortlist::TIE_REL_EPS) {
                return CrossBest::first(position, var, infeasibility, weight, sq);
            }
        }

        let top_score = *self
            .score
            .get_or_insert_with(|| Choice::score(self.leaving.infeasibility, self.weight));
        let score = Choice::score(infeasibility, weight);
        let tie = if score == top_score {
            pivot::Tie::Tied
        } else {
            pivot::Tie::Alone
        };
        let replaces = score > top_score || (score == top_score && var < self.leaving.var);
        if !replaces {
            self.tie = self.tie.or(tie);
            return self;
        }

        CrossBest {
            sq,
            weight,
            score: Some(score),
            leaving: pivot::Leaving {
                position,
                var,
                infeasibility,
            },
            tie,
            in_band: cand_in_band,
        }
    }

    fn into_choice(self) -> Choice {
        Choice {
            score: self
                .score
                .unwrap_or_else(|| Choice::score(self.leaving.infeasibility, self.weight)),
            leaving: self.leaving,
            tie: self.tie,
        }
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

    fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        let tally = std::mem::take(self);
        diagnostics.search.chuzr_ties = diagnostics.search.chuzr_ties.saturating_add(tally.ties);
        diagnostics.trace.infeasible.absorb(&tally.listed);
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::iteration::pivot;
    use crate::dual::pricing_selection as selection;
    use crate::index::Key as _;
    use crate::slot;

    fn chosen(candidates: &[(u32, f64)]) -> selection::Choice {
        candidates
            .iter()
            .fold(None, |best, &(slot, infeasibility)| {
                selection::Choice::better(
                    best,
                    slot::Position::from_slot(slot),
                    slot::Var::from_slot(slot),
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
            slot::Var::from_slot(1)
        );
    }

    #[test]
    fn subnormal_score_never_skips_tying_smaller_var() {
        let weight = crate::policy::WEIGHT_CEILING;
        // Choose tiny infeasibility (~2^-18) so score = sq / weight < 2^-1034 (subnormal f64).
        let infeas = f64::from_bits(0x3ED0_0000_0000_0001);
        let sq = infeas * infeas;
        let top = selection::Choice::better(
            None,
            slot::Position::from_slot(1),
            slot::Var::from_slot(10),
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
            slot::Position::from_slot(0),
            slot::Var::from_slot(2),
            (infeas, weight),
        )
        .unwrap();
        assert_eq!(next.leaving().var, slot::Var::from_slot(2));
    }

    #[test]
    fn cross_best_matches_choice_better_across_bands_and_near_ties() {
        let cases = [
            (0_u32, 3.0_f64, 1.0_f64),
            (4, 3.0 * (1.0 - 5e-13), 1.0),
            (2, 3.0, 1.0),
            (5, 1.0e40, 1.0e79),
            (1, 1.0e40, 2.0e79),
            (6, 1.0e-40, 1.0e-79),
            (3, 5.0, 1.0),
        ];
        let expected = cases.iter().fold(None, |best, &(slot, infeas, weight)| {
            selection::Choice::better(
                best,
                slot::Position::from_slot(slot),
                slot::Var::from_slot(slot),
                (infeas, weight),
            )
        });
        let actual = cases
            .iter()
            .fold(
                None,
                |best: Option<selection::CrossBest>, &(slot, infeas, weight)| {
                    let sq = infeas * infeas;
                    let pos = slot::Position::from_slot(slot);
                    let var = slot::Var::from_slot(slot);
                    Some(match best {
                        None => selection::CrossBest::first(pos, var, infeas, weight, sq),
                        Some(cur) => cur.consider(pos, var, infeas, weight, sq),
                    })
                },
            )
            .map(selection::CrossBest::into_choice);
        assert_eq!(actual, expected);
    }
    #[test]
    fn chuzr_crossover_defers_small_lists_and_switches_on_measured_work() {
        let mut gauged = selection::Regime::new(crate::policy::Chuzr::Gauged);
        assert!(!gauged.is_ranked());

        // Small `listed <= 1024` defers probing `CandidateHeap` even past hold expiry.
        for _ in 0..140 {
            assert_eq!(
                gauged.observe(selection::ChuzrArm::LinearScan, 512, 512, 0),
                selection::Transition::Kept
            );
            assert!(!gauged.is_ranked());
        }

        // Large `listed > 1024` with expensive scan lets `Probe(CandidateHeap)` run and win
        // even when the first heap probe pays a one-time restage+heapify `built` cost.
        for step in 0..270 {
            let arm = if gauged.is_ranked() {
                selection::ChuzrArm::CandidateHeap
            } else {
                selection::ChuzrArm::LinearScan
            };
            let (work, built) = if gauged.is_ranked() {
                (100, if step % 64 == 0 { 12_000 } else { 0 })
            } else {
                (4_000, 0)
            };
            let _ = gauged.observe(arm, 4_000, work, built);
        }
        assert!(gauged.is_ranked());

        // When scan work beats heap work cleanly on later probes, transitioning back signals
        // `Transition::LeftHeap`.
        let mut left_heap = false;
        for _ in 0..300 {
            let arm = if gauged.is_ranked() {
                selection::ChuzrArm::CandidateHeap
            } else {
                selection::ChuzrArm::LinearScan
            };
            let work = if gauged.is_ranked() { 5_000 } else { 50 };
            if gauged.observe(arm, 4_000, work, 0) == selection::Transition::LeftHeap {
                left_heap = true;
                break;
            }
        }
        assert!(left_heap);

        // `Chuzr::Ranked` stays unconditionally ranked.
        let mut ranked = selection::Regime::new(crate::policy::Chuzr::Ranked);
        assert!(ranked.is_ranked());
        assert_eq!(
            ranked.observe(selection::ChuzrArm::CandidateHeap, 10, 10_000, 0),
            selection::Transition::Kept
        );
        assert!(ranked.is_ranked());
    }

    #[test]
    fn shortlist_retains_tied_top_candidates_across_limit_and_matches_full_scan() {
        use crate::dual::devex_weight as weight;
        use crate::dual::pricing;
        use crate::model::{builder, fixture, row};
        use crate::scale;
        use crate::sparse::scattered;
        use crate::state::{self, domain};

        let total_rows = 512_u32;
        for tied_count in [1_u32, 2, 16, 64, 128] {
            let mut b = builder::Builder::new();
            let mut obj = Vec::new();
            for idx in 0..total_rows {
                let x = b.column(fixture::bounds(0, 10)).unwrap();
                obj.push((x, 1));
                let rhs = if idx < tied_count { 10 } else { 2 };
                b.row(fixture::terms([(x, 1)]), row::Range::AtLeast(rhs))
                    .unwrap();
            }
            let (b, _) = b.objective(fixture::terms(obj)).unwrap();
            let model = b.build();
            let scaling = scale::Scaling::new(&model);
            let mut st = state::State::slack(&model, &scaling);
            let mut sel = selection::Selection::new(total_rows, crate::policy::Chuzr::Gauged);
            let weights = weight::Weights::new((total_rows, total_rows), pricing::Mode::Dse);
            let allowance = domain::Allowance::Loose(1e-7);

            let first = sel
                .choose(&st, &weights, allowance, |_| false)
                .unwrap()
                .unwrap();
            let expected_first = sel
                .best_choice(&st, &weights, allowance, |_| false)
                .unwrap()
                .map(selection::Choice::leaving)
                .unwrap();
            assert_eq!(first, expected_first);

            // Make the chosen basic row feasible (`x_B -= (-10.0)`) and mark it dirty so the
            // shortlist checks it without a full 512-row scan.
            let mut delta = scattered::Scattered::new(total_rows);
            delta
                .add(first.position, -10.0, scattered::Mode::Sparse)
                .unwrap();
            delta.tidy();
            st.placement().follow(&delta).unwrap();
            sel.mark(first.position).unwrap();

            let _ = sel.take_examined();
            let second = sel
                .choose(&st, &weights, allowance, |_| false)
                .unwrap()
                .unwrap();
            let expected_second = sel
                .best_choice(&st, &weights, allowance, |_| false)
                .unwrap()
                .map(selection::Choice::leaving)
                .unwrap();
            assert_eq!(second, expected_second, "tied_count={tied_count}");
            if tied_count > 1 {
                assert!(
                    sel.take_examined() < u64::from(total_rows),
                    "expected shortlist hit for tied_count={tied_count}"
                );
            }
        }
    }
}
