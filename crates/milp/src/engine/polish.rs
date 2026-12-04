//! Post-schedule dominance-safe LNS adapter for lazy-family models.

use std::sync::Arc;

use milp_core::control::job;
use milp_core::model::{level, problem};
use milp_core::space::point;
use milp_search::lex::post;

use crate::engine::oracle;
use crate::options;

pub(crate) struct LazyLnsPolish {
    context: oracle::ActiveContext,
}

impl LazyLnsPolish {
    pub(crate) fn build_optional(
        certified: bool,
        heuristics: options::Heuristics,
        problem: &Arc<problem::MipProblem>,
        context: &oracle::ActiveContext,
    ) -> Option<Box<dyn post::PostPolish>> {
        if certified || heuristics != options::Heuristics::Standard || problem.families().is_empty()
        {
            return None;
        }

        Some(Box::new(Self {
            context: context.clone(),
        }))
    }
}

impl post::PostPolish for LazyLnsPolish {
    fn order(&self) -> level::Order {
        level::Order::FirstOpenOnly
    }

    fn polish(
        &mut self,
        request: post::PolishRequest<'_>,
        limits: post::PolishLimits<'_>,
    ) -> Option<point::Point> {
        let &(first_open, _) = request.open_rules.first()?;
        self.context.set(first_open, request.proven_holds.to_vec());

        if limits.net.fired() || limits.pace.did() != job::Verdict::Go {
            return None;
        }

        post::Lns::new(self.order()).polish(request, limits)
    }
}
