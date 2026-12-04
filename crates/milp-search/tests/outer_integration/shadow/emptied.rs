// One line the shadow read where propagation emptied a node, as its event reported it: its
// class, whether the visit's starting boxes violate it, the level's position and its row when
// they do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Emptied {
    pub kind: String,
    pub class: String,
    pub violated: u64,
    pub position: String,
    pub row: String,
}
