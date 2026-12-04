use milp_core::cut::record;

// A row the conflict section committed while a level ran: the row with its proof and validity,
// the level, by place, the limits held on the levels before it, the incumbent's value at the
// level when it opened, which is the value its cap was put at, and the level's value when it
// ended.
#[derive(Clone, Debug)]
pub struct Learnt {
    pub conflict: record::Conflict,
    pub place: usize,
    pub held: Vec<(usize, i128)>,
    pub cap: Option<i128>,
    pub value: Option<i128>,
}
