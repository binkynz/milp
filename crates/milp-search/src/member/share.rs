//! Shared level-local layout, opener detection, and completion cache across polish passes.

use std::sync::Arc;

use milp_core::control::work;
use milp_core::lp::structure::opening;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{hold, point};

use crate::heur::{completion, improvement};

/// Lookup key describing a single completion request over a shared [`improvement::Layout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    level: level::Id,
    limited: Vec<(row::Id, i128)>,
    inward: point::Point,
    witness: Option<i128>,
    limit: u64,
}

impl Asked {
    /// Creates a completion lookup key for `level`, held row limits, inward point, witness value,
    /// and entry reading cap.
    pub fn new(
        level: level::Id,
        limited: &[(row::Id, i128)],
        inward: point::Point,
        witness: Option<i128>,
        limit: u64,
    ) -> Asked {
        Asked {
            level,
            limited: limited.to_vec(),
            inward,
            witness,
            limit,
        }
    }

    /// Returns the starting point mapped into the layout's inner column coordinates.
    pub fn inward(&self) -> &point::Point {
        &self.inward
    }
}

/// Level-local cache of layout, openers, completions, and admissibility checks shared across
/// post-member polish passes.
///
/// Invalidated automatically whenever the problem, level, or active hold list changes.
#[derive(Debug, Default)]
pub struct Share {
    key: Option<ShareKey>,
    layout: Option<Arc<improvement::Layout>>,
    openers: Option<opening::Openers>,
    part: Option<Arc<completion::Part>>,
    completions: Vec<CompletionEntry>,
    admitted: Vec<AdmittedEntry>,
}

impl Share {
    // How many completions and whole-point checks are kept at once within a level's polish.
    const KEPT: usize = 16;

    /// Returns the shared [`improvement::Layout`] for `(mip, level, held)` under `rows` and `columns`.
    pub fn layout(
        &mut self,
        mip: &Arc<problem::MipProblem>,
        level: level::Id,
        held: &[hold::Hold],
        rows: &[(row::Id, i128)],
        columns: &[(column::Id, i128)],
    ) -> Arc<improvement::Layout> {
        self.at(mip, level, held);
        let built = self.layout.get_or_insert_with(|| {
            Arc::new(improvement::Layout::new(Arc::clone(mip), rows, columns))
        });

        Arc::clone(built)
    }

    /// Returns detected [`opening::Openers`] for `(mip, level, held)` under column caps `columns`.
    pub fn openers(
        &mut self,
        mip: &Arc<problem::MipProblem>,
        level: level::Id,
        held: &[hold::Hold],
        columns: &[(column::Id, i128)],
    ) -> opening::Openers {
        self.at(mip, level, held);

        self.openers
            .get_or_insert_with(|| crate::heur::coverdrop::CoverDrop::openers(mip, columns))
            .clone()
    }

    /// Returns already-built `(layout, openers)` for `(mip, level, held)` without constructing either.
    pub fn cached(
        &self,
        mip: &Arc<problem::MipProblem>,
        level: level::Id,
        held: &[hold::Hold],
    ) -> Option<(Arc<improvement::Layout>, &opening::Openers)> {
        match (self.same(mip, level, held), &self.layout, &self.openers) {
            (true, Some(layout), Some(openers)) => Some((Arc::clone(layout), openers)),
            (true | false, _, _) => None,
        }
    }

    /// Returns the cached [`completion::Part`] for `layout`, or builds a fresh uncached one for another layout.
    pub fn part(&mut self, layout: &Arc<improvement::Layout>) -> Arc<completion::Part> {
        if !self.over(layout) {
            return Arc::new(completion::Part::new(layout));
        }
        let built = self
            .part
            .get_or_insert_with(|| Arc::new(completion::Part::new(layout)));

        Arc::clone(built)
    }

    /// Looks up a previously cached completion for `asked` over `layout`.
    pub fn completed(
        &self,
        layout: &Arc<improvement::Layout>,
        asked: &Asked,
    ) -> Option<completion::Completed> {
        if !self.over(layout) {
            return None;
        }

        self.completions
            .iter()
            .find(|entry| &entry.asked == asked)
            .map(|entry| entry.completed.clone())
    }

    /// Stores a completion result for `asked` when `layout` matches the active cached layout.
    pub fn complete(
        &mut self,
        layout: &Arc<improvement::Layout>,
        asked: Asked,
        completed: completion::Completed,
    ) {
        if !self.over(layout) {
            return;
        }
        if self.completions.len() >= Share::KEPT {
            self.completions.remove(0);
        }
        self.completions.push(CompletionEntry { asked, completed });
    }

    /// Checks whether `start` is admitted for open-drop over `layout`, caching the result and
    /// returning `(admitted, entries_read, work_source)`.
    pub fn admits(
        &mut self,
        layout: &Arc<improvement::Layout>,
        start: &point::Point,
    ) -> (bool, u64, work::Source) {
        let over = self.over(layout);
        let kept = self
            .admitted
            .iter()
            .find(|entry| over && &entry.start == start)
            .map(|entry| entry.check);
        if let Some(check) = kept {
            return (check.admits, check.read, work::Source::Kept);
        }
        let (admits, read) = crate::heur::opendrop::OpenDrop::admits(layout, start);
        if over {
            if self.admitted.len() >= Share::KEPT {
                self.admitted.remove(0);
            }
            self.admitted.push(AdmittedEntry {
                start: start.clone(),
                check: AdmittedCheck { admits, read },
            });
        }

        (admits, read, work::Source::Ran)
    }

    fn over(&self, layout: &Arc<improvement::Layout>) -> bool {
        self.layout
            .as_ref()
            .is_some_and(|kept| Arc::ptr_eq(kept, layout))
    }

    fn same(&self, mip: &Arc<problem::MipProblem>, level: level::Id, held: &[hold::Hold]) -> bool {
        self.key.as_ref().is_some_and(|key| {
            key.level == level && key.held.as_slice() == held && Arc::ptr_eq(&key.mip, mip)
        })
    }

    fn at(&mut self, mip: &Arc<problem::MipProblem>, level: level::Id, held: &[hold::Hold]) {
        if !self.same(mip, level, held) {
            self.key = Some(ShareKey {
                level,
                held: held.to_vec(),
                mip: Arc::clone(mip),
            });
            self.layout = None;
            self.openers = None;
            self.part = None;
            self.completions.clear();
            self.admitted.clear();
        }
    }
}

#[derive(Debug)]
struct ShareKey {
    level: level::Id,
    held: Vec<hold::Hold>,
    mip: Arc<problem::MipProblem>,
}

#[derive(Clone, Copy, Debug)]
struct AdmittedCheck {
    admits: bool,
    read: u64,
}

#[derive(Debug)]
struct CompletionEntry {
    asked: Asked,
    completed: completion::Completed,
}

#[derive(Debug)]
struct AdmittedEntry {
    start: point::Point,
    check: AdmittedCheck,
}
