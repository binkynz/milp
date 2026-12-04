use milp_core::model::level;
use milp_core::space::{point, solution};

// How a test's oracle ranks a point at a level, for the state's domain.
pub trait Ranking: Clone + std::fmt::Debug {
    fn ranked(&self, point: &point::Point, level: level::Id) -> solution::Rank;
}
