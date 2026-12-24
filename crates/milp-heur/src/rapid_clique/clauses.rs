//! Flat clause storage, column incidence, and the branching queue behind
//! [`super::tracker::ClauseTracker`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::util;

/// Branching urgency of a clause packed into one integer; smaller is more urgent.
///
/// From the top bit: class (2 bits), slack (30), loose flag (1), open literals (31).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Priority(u64);

impl Priority {
    const OPEN_BITS: u32 = 31;
    const SLACK_BITS: u32 = 30;

    /// A count of `u64::MAX >> (64 - bits)` or more saturates; no storable model reaches it.
    fn field(count: usize, bits: u32) -> u64 {
        util::sat_u64(count).min((1_u64 << bits) - 1)
    }

    fn pack(class: u64, slack: usize, loose: bool, open: usize) -> Self {
        let slack = (class << Self::SLACK_BITS) | Self::field(slack, Self::SLACK_BITS);
        let loose = (slack << 1) | u64::from(loose);
        Self((loose << Self::OPEN_BITS) | Self::field(open, Self::OPEN_BITS))
    }

    /// Whether the clause is decided apart from literals that its counts already force.
    pub(super) const fn is_forced(self) -> bool {
        self.0 >> (Self::OPEN_BITS + 1 + Self::SLACK_BITS) == 0
    }
}

/// Queue key: [`Priority`] in the high half, [`ClauseOrder`] tag in the low half.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct QueueKey(u128);

impl QueueKey {
    fn new(prio: Priority, tag: u64) -> Self {
        Self((u128::from(prio.0) << 64) | u128::from(tag))
    }

    /// Splits the key into its priority and clause index.
    pub(super) fn parts(self) -> Option<(Priority, usize)> {
        let prio = u64::try_from(self.0 >> 64).ok()?;
        let cid = usize::try_from(self.0 & u128::from(u32::MAX)).ok()?;
        Some((Priority(prio), cid))
    }
}

/// Static tie order of the clauses: descending structural score, then index.
///
/// The tag of a clause is its rank in that order above its index, 32 bits each.
pub(super) struct ClauseOrder {
    tags: Vec<u64>,
}

impl ClauseOrder {
    /// Returns `None` for a clause count that does not fit the 32-bit tag fields.
    pub(super) fn build(scores: &[usize]) -> Option<Self> {
        u32::try_from(scores.len()).ok()?;
        let mut ranked: Vec<(Reverse<usize>, usize)> = scores
            .iter()
            .enumerate()
            .map(|(cid, &score)| (Reverse(score), cid))
            .collect();
        ranked.sort_unstable();
        let mut tags = vec![0_u64; scores.len()];
        for (rank, &(_, cid)) in ranked.iter().enumerate() {
            if let Some(tag) = tags.get_mut(cid) {
                *tag = (util::sat_u64(rank) << 32) | util::sat_u64(cid);
            }
        }
        Some(Self { tags })
    }

    /// Queue key of clause `cid` in its current state.
    pub(super) fn key(&self, cid: usize, clause: &Clause) -> Option<QueueKey> {
        let tag = self.tags.get(cid)?;
        Some(QueueKey::new(clause.priority(), *tag))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClauseLit {
    pub(super) col: usize,
    pub(super) true_val: i64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Clause {
    pub(super) min_true: usize,
    pub(super) max_true: usize,
    pub(super) true_count: usize,
    pub(super) open_count: usize,
    lit_start: usize,
    lit_len: usize,
}

impl Clause {
    /// Number of literals, fixed or open.
    pub(super) const fn len(&self) -> usize {
        self.lit_len
    }

    pub(super) const fn is_conflict(&self) -> bool {
        self.true_count > self.max_true
            || self.true_count.saturating_add(self.open_count) < self.min_true
    }

    pub(super) const fn needs_branch(&self) -> bool {
        self.open_count > 0
            && (self.true_count < self.min_true
                || self.true_count.saturating_add(self.open_count) > self.max_true)
    }

    pub(super) fn priority(&self) -> Priority {
        if self.true_count >= self.max_true
            || self.true_count.saturating_add(self.open_count) <= self.min_true
        {
            Priority::pack(0, 0, false, self.open_count)
        } else if self.true_count < self.min_true {
            let need = self.min_true.saturating_sub(self.true_count);
            let slack = self.open_count.saturating_sub(need);
            Priority::pack(1, slack, self.max_true > self.min_true, self.open_count)
        } else {
            let headroom = self.max_true.saturating_sub(self.true_count);
            let slack = self.open_count.saturating_sub(headroom);
            Priority::pack(2, slack, false, self.open_count)
        }
    }

    /// Returns this clause with every literal open.
    const fn unassigned(mut self) -> Self {
        self.true_count = 0;
        self.open_count = self.lit_len;
        self
    }
}

/// Clauses with their literals in one shared pool, so a model with many short
/// cliques needs no allocation per clause.
#[derive(Default)]
pub(super) struct ClauseSet {
    pub(super) clauses: Vec<Clause>,
    pub(super) lits: Vec<ClauseLit>,
}

impl ClauseSet {
    pub(super) const fn len(&self) -> usize {
        self.clauses.len()
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    pub(super) fn get(&self, cid: usize) -> Option<&Clause> {
        self.clauses.get(cid)
    }

    pub(super) fn lits_of(&self, clause: &Clause) -> &[ClauseLit] {
        lits_in(&self.lits, clause)
    }

    /// Closes the literals pushed to the pool since `lit_start` into one open clause.
    pub(super) fn seal(&mut self, lit_start: usize, min_true: usize, max_true: usize) {
        let lit_len = self.lits.len().saturating_sub(lit_start);
        self.clauses.push(Clause {
            min_true,
            max_true,
            true_count: 0,
            open_count: lit_len,
            lit_start,
            lit_len,
        });
    }

    /// Reopens every literal of every clause.
    pub(super) fn reopen_all(&mut self) {
        for cl in &mut self.clauses {
            *cl = cl.unassigned();
        }
    }
}

/// Literals of `clause` in `pool`, for callers that hold the clause table mutably.
pub(super) fn lits_in<'a>(pool: &'a [ClauseLit], clause: &Clause) -> &'a [ClauseLit] {
    pool.get(clause.lit_start..clause.lit_start.saturating_add(clause.lit_len))
        .unwrap_or(&[])
}

/// Compressed column-to-clause incidence, ascending by clause within a column.
pub(super) struct Incidence {
    starts: Vec<usize>,
    entries: Vec<(usize, i64)>,
}

impl Incidence {
    pub(super) fn build(set: &ClauseSet, ncols: usize) -> Self {
        let mut starts = vec![0_usize; ncols.saturating_add(1)];
        for lit in &set.lits {
            if let Some(slot) = starts.get_mut(lit.col.saturating_add(1)) {
                *slot = slot.saturating_add(1);
            }
        }
        let mut total = 0_usize;
        for slot in &mut starts {
            total = total.saturating_add(*slot);
            *slot = total;
        }
        let mut next = starts.clone();
        let mut entries = vec![(0_usize, 0_i64); total];
        for (cid, cl) in set.clauses.iter().enumerate() {
            for lit in set.lits_of(cl) {
                if let Some(pos) = next.get_mut(lit.col)
                    && let Some(entry) = entries.get_mut(*pos)
                {
                    *entry = (cid, lit.true_val);
                    *pos = pos.saturating_add(1);
                }
            }
        }

        Self { starts, entries }
    }

    /// `(clause, satisfying value)` pairs of `col`.
    pub(super) fn of(&self, col: usize) -> &[(usize, i64)] {
        match (self.starts.get(col), self.starts.get(col.saturating_add(1))) {
            (Some(&lo), Some(&hi)) => self.entries.get(lo..hi).unwrap_or(&[]),
            _ => &[],
        }
    }

    pub(super) fn degree(&self, col: usize) -> usize {
        self.of(col).len()
    }
}

/// Branching queue over open clauses, with stale entries left for the reader to skip.
///
/// Every restart begins from the same all-open clauses, so their entries are sorted
/// once and walked with a cursor; only entries pushed later go through the heap.
/// Pops merge the two in key order, exactly as one heap holding both would.
pub(super) struct OpenQueue {
    initial: Vec<QueueKey>,
    cursor: usize,
    pushed: BinaryHeap<Reverse<QueueKey>>,
}

impl OpenQueue {
    pub(super) fn build(set: &ClauseSet, order: &ClauseOrder) -> Self {
        let mut initial: Vec<QueueKey> = set
            .clauses
            .iter()
            .enumerate()
            .filter_map(|(cid, cl)| {
                let open = cl.unassigned();
                open.needs_branch().then(|| order.key(cid, &open))?
            })
            .collect();
        initial.sort_unstable();

        Self {
            initial,
            cursor: 0,
            pushed: BinaryHeap::new(),
        }
    }

    /// Drops every pushed entry and restarts from the all-open clauses.
    pub(super) fn rewind(&mut self) {
        self.pushed.clear();
        self.cursor = 0;
    }

    pub(super) fn push(&mut self, key: QueueKey) {
        self.pushed.push(Reverse(key));
    }

    pub(super) fn pop(&mut self) -> Option<QueueKey> {
        let head = self.initial.get(self.cursor).copied();
        let top = self.pushed.peek().map(|&Reverse(key)| key);
        match (head, top) {
            (Some(key), Some(other)) if other < key => self.pushed.pop().map(|Reverse(k)| k),
            (Some(key), _) => {
                self.cursor = self.cursor.saturating_add(1);
                Some(key)
            }
            (None, _) => self.pushed.pop().map(|Reverse(k)| k),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(*state >> 33).unwrap_or(0)
    }

    fn random_set(ncols: usize, count: usize, rng: &mut u64) -> ClauseSet {
        let mut set = ClauseSet::default();
        for _ in 0..count {
            let start = set.lits.len();
            let len = 2 + lcg(rng) % 4;
            for k in 0..len {
                set.lits.push(ClauseLit {
                    col: (lcg(rng) + k) % ncols,
                    true_val: i64::from(lcg(rng).is_multiple_of(2)),
                });
            }
            let min_true = lcg(rng) % 3;
            set.seal(start, min_true, min_true.max(1 + lcg(rng) % len));
        }
        set
    }

    #[test]
    fn incidence_matches_per_column_lists() {
        for scale in [1_usize, 4, 16] {
            let mut rng = 0x51ab_u64 + scale as u64;
            let ncols = 7 * scale;
            let set = random_set(ncols, 30 * scale, &mut rng);
            let mut lists = vec![Vec::new(); ncols];
            for (cid, cl) in set.clauses.iter().enumerate() {
                for lit in set.lits_of(cl) {
                    lists
                        .get_mut(lit.col)
                        .expect("col")
                        .push((cid, lit.true_val));
                }
            }
            let inc = Incidence::build(&set, ncols);
            for (col, list) in lists.iter().enumerate() {
                assert_eq!(inc.of(col), list.as_slice(), "scale={scale} col={col}");
            }
            assert!(inc.of(ncols).is_empty());
        }
    }

    /// The unpacked `(class, slack, loose, open)` key the packed priority must order like.
    fn tuple_priority(cl: &Clause) -> (u8, usize, usize, usize) {
        if cl.true_count >= cl.max_true || cl.true_count + cl.open_count <= cl.min_true {
            (0, 0, 0, cl.open_count)
        } else if cl.true_count < cl.min_true {
            let need = cl.min_true - cl.true_count;
            let loose = usize::from(cl.max_true > cl.min_true);
            (1, cl.open_count.saturating_sub(need), loose, cl.open_count)
        } else {
            let headroom = cl.max_true - cl.true_count;
            (2, cl.open_count.saturating_sub(headroom), 0, cl.open_count)
        }
    }

    #[test]
    fn open_queue_pops_like_one_tuple_heap_across_pushes_and_rewinds() {
        for scale in [1_usize, 4, 16] {
            let mut rng = 0x0dd5_u64 + scale as u64;
            let set = random_set(9 * scale, 40 * scale, &mut rng);
            let scores: Vec<usize> = (0..set.len()).map(|_| lcg(&mut rng) % 5).collect();
            let score_of = |cid: usize| scores.get(cid).copied().expect("score");
            let order = ClauseOrder::build(&scores).expect("order");
            let mut queue = OpenQueue::build(&set, &order);
            for round in 0..3 {
                let mut heap: BinaryHeap<_> = set
                    .clauses
                    .iter()
                    .enumerate()
                    .filter(|(_, cl)| cl.needs_branch())
                    .map(|(cid, cl)| Reverse((tuple_priority(cl), Reverse(score_of(cid)), cid)))
                    .collect();
                queue.rewind();
                loop {
                    if lcg(&mut rng).is_multiple_of(3) && heap.len() < 80 * scale {
                        let cid = lcg(&mut rng) % set.len();
                        let mut cl = *set.get(cid).expect("clause");
                        cl.true_count = lcg(&mut rng) % (cl.len() + 1);
                        cl.open_count = lcg(&mut rng) % (cl.len() - cl.true_count + 1);
                        heap.push(Reverse((tuple_priority(&cl), Reverse(score_of(cid)), cid)));
                        queue.push(order.key(cid, &cl).expect("key"));
                    }
                    let want = heap.pop().map(|Reverse((prio, _, cid))| (prio.0 == 0, cid));
                    let got = queue
                        .pop()
                        .and_then(QueueKey::parts)
                        .map(|(prio, cid)| (prio.is_forced(), cid));
                    assert_eq!(got, want, "scale={scale} round={round}");
                    if want.is_none() || (round == 1 && lcg(&mut rng).is_multiple_of(50)) {
                        break;
                    }
                }
            }
        }
    }
}
