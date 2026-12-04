use milp_core::control::work;

use crate::event;

// What one component's run came to: what its state took in, in order, the share of the first level
// it was given, the dives set aside on an engine fault, and the work its state spent over every
// level.
#[derive(Clone, Debug)]
pub struct Ran {
    pub events: Vec<event::Event>,
    pub share: work::Units,
    pub faulted: u32,
    pub spent: work::Units,
}
