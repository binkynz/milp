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
