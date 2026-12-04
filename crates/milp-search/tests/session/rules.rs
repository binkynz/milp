use std::sync::Arc;

use milp_core::invariant;
use milp_core::model::{level, problem};
use milp_search::lex;

// The caller's plan: each level held by the rule its program states for it.
#[derive(Clone, Debug)]
pub struct Rules {
    problem: Arc<problem::MipProblem>,
}

impl Rules {
    pub fn new(problem: Arc<problem::MipProblem>) -> Rules {
        Rules { problem }
    }
}

impl lex::Plan<usize> for Rules {
    fn rule(&self, index: usize) -> Result<level::Rule, invariant::Error> {
        let id = level::Id::new(u32::try_from(index).unwrap());

        Ok(self.problem.objectives().level(id).unwrap().rule())
    }
}
