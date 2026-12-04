//! Thread-local test recording hooks for cuts, bases, traces, and learned conflict rows.

use std::cell::RefCell;
use std::sync::Arc;

use crate::cut::gomory::trace;
use crate::cut::{self, conflict, pool};
use crate::lp::{boxes, domain};
use crate::model::{column, problem};
use crate::space::{hold, node, validity};

thread_local! {
    static RECORDED: RefCell<Option<Vec<Recorded>>> = const { RefCell::new(None) };
    static APPENDED: RefCell<Vec<cut::Cut>> = const { RefCell::new(Vec::new()) };
    static COMMITTED: RefCell<Vec<CommittedCut>> = const { RefCell::new(Vec::new()) };
    static POOLED: RefCell<Vec<Recorded>> = const { RefCell::new(Vec::new()) };
    static LEARNED: RefCell<Vec<Conflict>> = const { RefCell::new(Vec::new()) };
    static PLACED: RefCell<PlacedState> = const {
        RefCell::new(PlacedState {
            cursor: 0,
            entries: Vec::new(),
        })
    };
    static HELD: RefCell<Vec<Vec<Conflict>>> = const { RefCell::new(Vec::new()) };
    static TRACED: RefCell<Vec<(cut::Cut, trace::MirTrace)>> = const { RefCell::new(Vec::new()) };
    static BASES: RefCell<Option<Vec<(String, String)>>> = const { RefCell::new(None) };
}

/// Thread-local recorder capturing appended cuts, pool commits, traces, and conflict rows.
pub struct Record;

impl Record {
    /// Starts recording on the current thread and clears all previously buffered entries.
    pub fn start() {
        RECORDED.with(|recorded| *recorded.borrow_mut() = Some(Vec::new()));
        APPENDED.with(|appended| appended.borrow_mut().clear());
        COMMITTED.with(|committed| committed.borrow_mut().clear());
        POOLED.with(|pooled| pooled.borrow_mut().clear());
        TRACED.with(|traced| traced.borrow_mut().clear());
        LEARNED.with(|learned| learned.borrow_mut().clear());
        HELD.with(|held| held.borrow_mut().clear());
        PLACED.with(|placed| {
            *placed.borrow_mut() = PlacedState {
                cursor: 0,
                entries: Vec::new(),
            };
        });
    }

    /// Associates newly learned conflict rows with `problem` and active `held` level caps.
    pub fn place(problem: &Arc<problem::MipProblem>, held: &[hold::Hold]) {
        let learned = LEARNED.with(|learned| learned.borrow().clone());
        PLACED.with(|placed| {
            let mut placed = placed.borrow_mut();
            let from = placed.cursor.min(learned.len());
            let fresh: Vec<Recorded> = learned
                .iter()
                .skip(from)
                .filter_map(|conflict| {
                    let terms = conflict
                        .row()
                        .terms()
                        .iter()
                        .map(|(id, a)| Some((*id, a.checked_neg()?)))
                        .collect::<Option<Vec<_>>>()?;
                    let cut = cut::Cut::new(
                        terms,
                        conflict.row().lower().checked_neg()?,
                        crate::cut::Family::Mir,
                        conflict.proof().clone(),
                    );
                    Some(Recorded::new(
                        Arc::clone(problem),
                        held,
                        cut,
                        conflict.proof().clone(),
                        Some(conflict.validity()),
                    ))
                })
                .collect();
            placed.cursor = learned.len();
            placed.entries.extend(fresh);
        });
    }

    /// Drains all placed learned conflict rows recorded since [`Record::start`].
    pub fn placed() -> Vec<Recorded> {
        PLACED.with(|placed| std::mem::take(&mut placed.borrow_mut().entries))
    }

    /// Records the conflict-section snapshot remaining after a level hold.
    pub fn held(kept: Vec<Conflict>) {
        let recording = RECORDED.with(|recorded| recorded.borrow().is_some());
        if recording {
            HELD.with(|held| held.borrow_mut().push(kept));
        }
    }

    /// Drains all recorded post-hold conflict snapshots in chronological order.
    pub fn holds() -> Vec<Vec<Conflict>> {
        HELD.with(|held| std::mem::take(&mut *held.borrow_mut()))
    }

    /// Records a conflict row committed into the pool's conflict section.
    pub fn learned(row: &conflict::Row, proof: &pool::Proof, validity: validity::Validity) {
        let recording = RECORDED.with(|recorded| recorded.borrow().is_some());
        if recording {
            LEARNED.with(|learned| {
                learned
                    .borrow_mut()
                    .push(Conflict::new(row.clone(), proof.clone(), validity));
            });
        }
    }

    /// Drains all committed conflict rows recorded since [`Record::start`] or the prior call.
    pub fn conflicts() -> Vec<Conflict> {
        PLACED.with(|placed| placed.borrow_mut().cursor = 0);
        LEARNED.with(|learned| std::mem::take(&mut *learned.borrow_mut()))
    }

    /// Stops recording and drains all kept engine-appended cuts.
    pub fn take() -> Vec<Recorded> {
        RECORDED.with(|recorded| recorded.borrow_mut().take().unwrap_or_default())
    }

    /// Buffers a cut accepted by the simplex engine.
    pub fn appended(cut: &cut::Cut) {
        let recording = RECORDED.with(|recorded| recorded.borrow().is_some());
        if recording {
            APPENDED.with(|appended| appended.borrow_mut().push(cut.clone()));
        }
    }

    /// Buffers a row committed to the pool or local store with its stored proof and validity.
    pub fn committed(cut: &cut::Cut, proof: &pool::Proof, validity: validity::Validity) {
        let recording = RECORDED.with(|recorded| recorded.borrow().is_some());
        if recording {
            COMMITTED.with(|committed| {
                committed.borrow_mut().push(CommittedCut {
                    cut: cut.clone(),
                    proof: proof.clone(),
                    validity,
                });
            });
        }
    }

    /// Drains all kept pool-committed cut records.
    pub fn pooled() -> Vec<Recorded> {
        POOLED.with(|pooled| std::mem::take(&mut *pooled.borrow_mut()))
    }

    /// Buffers a derived Gomory cut alongside its [`trace::MirTrace`].
    pub fn traced(cut: &cut::Cut, trace: &trace::MirTrace) {
        let recording = RECORDED.with(|recorded| recorded.borrow().is_some());
        if recording {
            TRACED.with(|traced| traced.borrow_mut().push((cut.clone(), trace.clone())));
        }
    }

    /// Drains all recorded Gomory `(cut, trace)` pairs.
    pub fn traces() -> Vec<(cut::Cut, trace::MirTrace)> {
        TRACED.with(|traced| std::mem::take(&mut *traced.borrow_mut()))
    }

    /// Flushes buffered cuts for a node round, attaching node `boxes` to subtree-scoped rows.
    pub fn keep_at(problem: &Arc<problem::MipProblem>, held: &[hold::Hold], boxes: &boxes::Boxes) {
        let validity::Region::Below(node) = boxes.validity().region() else {
            Record::keep(problem, held);
            return;
        };
        Record::kept_with(problem, held, boxes, Some(node), |validity| {
            validity.region() != validity::Region::Global
        });
    }

    /// Flushes buffered cuts for a root round, attaching cutoff `boxes` to level-scoped rows.
    pub fn keep_in(problem: &Arc<problem::MipProblem>, held: &[hold::Hold], boxes: &boxes::Boxes) {
        let reach = boxes.validity().reach();
        Record::kept_with(problem, held, boxes, None, |validity| {
            reach != validity::Reach::AllLevels && validity.reach() == reach
        });
    }

    /// Flushes buffered cuts and pool commits, tagging each with `problem` and `held`.
    pub fn keep(problem: &Arc<problem::MipProblem>, held: &[hold::Hold]) {
        let committed = COMMITTED.with(|committed| std::mem::take(&mut *committed.borrow_mut()));
        POOLED.with(|pooled| {
            pooled.borrow_mut().extend(committed.into_iter().map(|c| {
                Recorded::new(Arc::clone(problem), held, c.cut, c.proof, Some(c.validity))
            }));
        });
        let cuts = APPENDED.with(|appended| std::mem::take(&mut *appended.borrow_mut()));
        if cuts.is_empty() {
            return;
        }

        RECORDED.with(|recorded| {
            if let Some(kept) = recorded.borrow_mut().as_mut() {
                kept.extend(cuts.into_iter().map(|cut| {
                    let proof = cut.proof().clone();
                    Recorded::new(Arc::clone(problem), held, cut, proof, None)
                }));
            }
        });
    }

    fn kept_with(
        problem: &Arc<problem::MipProblem>,
        held: &[hold::Hold],
        boxes: &boxes::Boxes,
        node: Option<node::NodeId>,
        boxed: impl Fn(validity::Validity) -> bool,
    ) {
        let columns: Vec<_> = boxes
            .map()
            .columns()
            .filter_map(|(id, _)| Some((id.problem(), boxes.column(id)?)))
            .collect();
        let at = |kept: Recorded, validity: Option<validity::Validity>| match validity
            .is_some_and(&boxed)
        {
            true => kept.at(node, columns.clone()),
            false => kept,
        };
        let committed = COMMITTED.with(|committed| std::mem::take(&mut *committed.borrow_mut()));
        POOLED.with(|pooled| {
            pooled.borrow_mut().extend(committed.into_iter().map(|c| {
                at(
                    Recorded::new(Arc::clone(problem), held, c.cut, c.proof, Some(c.validity)),
                    Some(c.validity),
                )
            }));
        });
        let cuts = APPENDED.with(|appended| std::mem::take(&mut *appended.borrow_mut()));
        RECORDED.with(|recorded| {
            if let Some(kept) = recorded.borrow_mut().as_mut() {
                kept.extend(cuts.into_iter().map(|cut| {
                    let proof = cut.proof().clone();
                    let validity = proof.validity();
                    at(
                        Recorded::new(Arc::clone(problem), held, cut, proof, None),
                        validity,
                    )
                }));
            }
        });
    }
}

/// Thread-local recorder capturing proposed base inequalities per separator purpose.
pub struct Bases;

impl Bases {
    /// Starts recording proposed bases on the current thread.
    pub fn start() {
        BASES.with(|bases| *bases.borrow_mut() = Some(Vec::new()));
    }

    /// Stops recording and returns all captured `(purpose, line)` pairs.
    pub fn take() -> Vec<(String, String)> {
        BASES.with(|bases| bases.borrow_mut().take().unwrap_or_default())
    }

    /// Returns whether base recording is currently active on this thread.
    pub fn recording() -> bool {
        BASES.with(|bases| bases.borrow().is_some())
    }

    /// Appends one formatted base `line` under `purpose` if recording is active.
    pub fn keep(purpose: &str, line: String) {
        BASES.with(|bases| {
            if let Some(kept) = bases.borrow_mut().as_mut() {
                kept.push((purpose.to_owned(), line));
            }
        });
    }
}

/// Snapshot of a learned conflict row as committed into the pool's conflict section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    row: conflict::Row,
    proof: pool::Proof,
    validity: validity::Validity,
}

impl Conflict {
    /// Returns the learned primitive conflict row.
    pub fn row(&self) -> &conflict::Row {
        &self.row
    }

    /// Returns the proof justifying the row.
    pub fn proof(&self) -> &pool::Proof {
        &self.proof
    }

    /// Returns the validity stored by the pool for the row.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    pub(crate) fn new(
        row: conflict::Row,
        proof: pool::Proof,
        validity: validity::Validity,
    ) -> Conflict {
        Conflict {
            row,
            proof,
            validity,
        }
    }
}

/// Local or cutoff-scoped box context attached to a [`Recorded`] cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    node: Option<node::NodeId>,
    boxes: Vec<(column::Id, domain::Interval)>,
}

impl Region {
    /// Returns the tree node where the cut was derived, or `None` for cutoff-scoped root cuts.
    pub fn node(&self) -> Option<node::NodeId> {
        self.node
    }

    /// Returns the column boxes over which the cut is guaranteed valid.
    pub fn boxes(&self) -> &[(column::Id, domain::Interval)] {
        &self.boxes
    }
}

/// Recorded cut paired with its problem, held level caps, proof, optional pool validity, and box
/// region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    problem: Arc<problem::MipProblem>,
    held: Vec<hold::Hold>,
    cut: cut::Cut,
    proof: pool::Proof,
    validity: Option<validity::Validity>,
    region: Option<Region>,
}

impl Recorded {
    /// Creates a recorded cut entry.
    pub fn new(
        problem: Arc<problem::MipProblem>,
        held: &[hold::Hold],
        cut: cut::Cut,
        proof: pool::Proof,
        validity: Option<validity::Validity>,
    ) -> Recorded {
        Recorded {
            problem,
            held: held.to_vec(),
            cut,
            proof,
            validity,
            region: None,
        }
    }

    /// Attaches a node or cutoff box [`Region`] restricting where the cut must hold.
    pub fn at(
        self,
        node: Option<node::NodeId>,
        boxes: Vec<(column::Id, domain::Interval)>,
    ) -> Recorded {
        Recorded {
            region: Some(Region { node, boxes }),
            ..self
        }
    }

    /// Returns the problem over which the cut was derived.
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    /// Returns the level holds active when the cut was derived.
    pub fn held(&self) -> &[hold::Hold] {
        &self.held
    }

    /// Returns the recorded cut.
    pub fn cut(&self) -> &cut::Cut {
        &self.cut
    }

    /// Returns the cut's derivation proof.
    pub fn proof(&self) -> &pool::Proof {
        &self.proof
    }

    /// Returns the restricted box [`Region`] for node-local or cutoff-scoped cuts.
    pub fn region(&self) -> Option<&Region> {
        self.region.as_ref()
    }

    /// Returns the pool-stored validity, or `None` for raw engine-appended recordings.
    pub fn validity(&self) -> Option<validity::Validity> {
        self.validity
    }
}

struct CommittedCut {
    cut: cut::Cut,
    proof: pool::Proof,
    validity: validity::Validity,
}

struct PlacedState {
    cursor: usize,
    entries: Vec<Recorded>,
}
