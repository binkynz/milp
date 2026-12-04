#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// The lexicographic session over drawn covering programs, each formed through the pipeline with
// the column stage at its entry and an exact acceptor over its rows, solved under budgets that
// double: under every pair of consecutive budgets, each component's events on the first level
// under the smaller budget begin the larger's wherever the larger gave it no smaller share, and
// the larger's begin the smaller's wherever it gave less, so no member and no pass reads the
// budget left. Under the calibrated settings, through the search's presolve, with the Lagrangian
// method's dual step on, with the tableau family's pass on (under budgets between the doublings
// too), with the last level's tie search cut at its proof, with the variable upper bound rows
// held out, with the steered constructions after the members at every level (uncapped and capped
// by the work spent), with the first-order member seated for its point, with the drop pass on, on
// larger programs, and with programs side by side as several components of one level; the
// calibrated constructions after the members, held to a level with no incumbent, never run on
// these programs (`prefix`). Wherever a budget lets the first root LP finish, the search
// has the incumbents the root solved in one call had by then (`dive`). With the Lagrangian method
// kept for its bound alone, no repair runs and none finds an incumbent, while with its repair the
// same programs run repairs, and a program both prove ends at the same values (`bound`). A program
// of six crossing groupings, which no decomposition suits, runs the method no round (`unsuited`).
// With a member that never closes gap run last, once a level stands tied every later slice goes to
// an exact member (`tied`), and before that the idle member gets the floor's share (`floor`).
// With the construction's rival off and no budget for the members, a first incumbent the steered
// constructions give a level after the move, read as lowered, runs the passes after the members
// again and never repeats the drop from where it started, and with every level held at the move
// the reading changes no run (`first`, through the trace `drops` keeps).
//
// The search's parts, driven by hand on the node LP of small covering programs formed over the
// program itself: a sibling's approach (`approach`), reduced-cost fixing (`fixing`), the rounding
// dive (`rounding`, `backtrack`), an integral point that breaks an indicator record (`steered`) and
// one above its bound (`offered`). The search alone on a level through the pipeline: a node left in
// process, probing resumed, a slice ending in the root's probing and a yield (`process`), and the
// {0,½}-cuts on odd cycles (`cycle`). Chunked roots against single calls (`chunked`), the bounds
// cut-short chunks raise (`raised`), cut loops resumed against one run whole (`resumed`), and the
// weighted scheduler against round robin (`comparison`). An engine error injected in place of a
// dive's solve, set aside as a release build does or as a test forces, leaving the node LP and
// the session as a skipped dive does, and ending the session in a build with debug assertions;
// and one in place of a node LP's solve ending it in every build (`contained`). The job's work
// in flight: none at the end of a run that owes no setup, and a run its limit stops ending within
// the widest stretch between two of its checks (`flight`).

mod accepted;
mod alone;
mod approach;
mod arms;
mod backtrack;
mod bookkept;
mod check;
mod chunked;
mod contained;
mod cycle;
mod dive;
mod draw;
mod drops;
mod event;
mod first;
mod first_point;
mod fixing;
mod fixture;
mod flight;
mod formed;
mod guided_repair;
mod hand;
mod idle;
mod job;
mod lazy;
mod naive;
mod offered;
mod oracle;
mod prefix;
mod process;
mod quiet;
mod raised;
mod ran;
mod recorder;
mod resumed;
mod rounding;
mod rules;
mod slices;
mod steered;
mod tied;
mod tree;
