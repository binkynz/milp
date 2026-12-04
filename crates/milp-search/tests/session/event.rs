use milp_core::certificate::proof;
use milp_core::space::change;

// What a component's shared state took in, in order, by the level's place: an improved incumbent's
// value, a point the construction seeded once the level's members stopped without one, a point the
// improvement handed back, a raised bound, a fixing, and the level's root LP solved with its dive
// done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Incumbent(usize, i128),
    Seeded(usize, i128),
    Polished(usize, i128),
    Bound(usize, proof::Proven),
    Fixing(usize, change::Change),
    Root(usize),
}

impl Event {
    pub fn level(&self) -> usize {
        match self {
            Event::Incumbent(level, _)
            | Event::Seeded(level, _)
            | Event::Polished(level, _)
            | Event::Bound(level, _)
            | Event::Fixing(level, _)
            | Event::Root(level) => *level,
        }
    }

    // Whether the event comes from the passes after the members: the seed or the improvement.
    pub fn after(&self) -> bool {
        matches!(self, Event::Seeded(..) | Event::Polished(..))
    }
}
