//! Deterministic progress logs ([`log`], [`mod@line`]), solve summaries ([`Summary`]), and
//! optional `serde`-gated schema-versioned result documents.

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
pub mod document {
    //! Schema-versioned JSON result envelope (`Document<S>`).

    use serde::{Deserialize, Serialize};

    use crate::report;

    /// Schema-versioned machine-readable result document produced by a solve.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
    pub struct Document<S> {
        /// Result document schema version (always [`Document::SCHEMA`]).
        pub schema: u32,
        /// Build revisions for the solver crates.
        pub revisions: Vec<report::Revision>,
        /// Canonical model digest string.
        pub model: String,
        /// Structured solve summary.
        pub summary: report::Summary,
        /// Best solution in caller representation, if one was found.
        pub solution: Option<S>,
    }

    impl<S> Document<S> {
        /// Current result document schema version.
        pub const SCHEMA: u32 = 1;

        /// Constructs a new [`Document`] stamped with [`Document::SCHEMA`].
        pub fn new(
            revisions: Vec<report::Revision>,
            model: String,
            summary: report::Summary,
            solution: Option<S>,
        ) -> Document<S> {
            Document {
                schema: Document::<S>::SCHEMA,
                revisions,
                model,
                summary,
                solution,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::report::{self, document};

        fn summary() -> report::Summary {
            report::Summary {
                status: "feasible".to_string(),
                levels: vec![
                    report::Level {
                        name: "first".to_string(),
                        status: report::Status::Proven,
                        objective: Some(report::Exact::new(-3)),
                        bound: Some(report::Exact::new(-3)),
                        gap: Some(report::Exact::new(0)),
                    },
                    report::Level {
                        name: "second".to_string(),
                        status: report::Status::Open,
                        objective: Some(report::Exact::new(i128::from(i64::MAX) * 4)),
                        bound: None,
                        gap: None,
                    },
                ],
                work: report::Spent::of(milp_core::control::work::Units::new(432_730)),
                nodes: 17,
                cuts: vec![report::Count {
                    name: "knapsack".to_string(),
                    count: 4,
                }],
                heuristics: vec![report::Heuristic {
                    name: "dive".to_string(),
                    calls: 3,
                    successes: 1,
                }],
                methods: vec![
                    report::Method::new("exact".to_string())
                        .given(milp_core::control::work::Units::new(8)),
                ],
            }
        }

        #[test]
        fn a_result_reads_back_as_it_was_written_with_wide_values_as_strings() {
            let written = document::Document::new(
                vec![report::Revision {
                    name: "solver".to_string(),
                    revision: "0123abcd".to_string(),
                }],
                "ff00".to_string(),
                summary(),
                Some(vec![(1_u32, 2_u32)]),
            );

            let json = serde_json::to_string_pretty(&written).unwrap();
            let read: document::Document<Vec<(u32, u32)>> = serde_json::from_str(&json).unwrap();

            assert_eq!(read, written);
            assert_eq!(read.schema, document::Document::<()>::SCHEMA);
            assert!(json.contains("\"36893488147419103228\""), "{json}");
            assert!(json.contains("\"objective\": \"-3\""), "{json}");
            assert!(json.contains("\"status\": \"proven\""), "{json}");
        }

        #[test]
        fn a_value_that_is_not_a_decimal_string_is_refused() {
            let refused = serde_json::from_str::<report::Exact>("12");
            let read = serde_json::from_str::<report::Exact>(
                "\"-170141183460469231731687303715884105728\"",
            );

            assert!(refused.is_err());
            assert_eq!(read.unwrap(), report::Exact::new(i128::MIN));
        }
    }
}
pub mod line {
    //! Single formatted progress log line (`Line`).

    use std::time::Duration;

    use crate::report;

    /// One progress log entry recording why it was emitted, the solve observation, and optional
    /// elapsed wall time.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Line {
        mark: report::Mark,
        observation: report::Observation,
        elapsed: Option<Duration>,
    }

    impl Line {
        /// Column headers printed on the first row of a rendered progress log.
        pub const HEADER: [&'static str; 8] = [
            "",
            "work",
            "nodes",
            "open",
            "level",
            "incumbent",
            "bound",
            "gap",
        ];

        /// Creates a progress log line from its event `mark`, `observation`, and optional `elapsed`
        /// wall time.
        pub fn new(
            mark: report::Mark,
            observation: report::Observation,
            elapsed: Option<Duration>,
        ) -> Line {
            Line {
                mark,
                observation,
                elapsed,
            }
        }

        /// Returns the event marker explaining why this line was emitted.
        pub fn mark(&self) -> report::Mark {
            self.mark
        }

        /// Returns the solve observation snapshot.
        pub fn observation(&self) -> report::Observation {
            self.observation
        }

        /// Returns the recorded elapsed wall duration, if wall timing was enabled.
        pub fn elapsed(&self) -> Option<Duration> {
            self.elapsed
        }

        /// Computes the exact integer relative gap if both incumbent and bound are present.
        pub fn gap(&self) -> Option<report::Gap> {
            Some(report::Gap::between(
                self.observation.incumbent?,
                self.observation.bound?,
            ))
        }

        /// Renders this line into fixed-width columns using `level` as the level display name.
        pub fn render(&self, level: &str, wall: report::Wall) -> String {
            let shown = |value: Option<String>| value.unwrap_or_else(|| "-".to_string());
            let observation = self.observation;
            let columns = [
                self.mark.name().to_string(),
                observation.work.get().to_string(),
                observation.nodes.to_string(),
                shown(observation.open.map(|open| open.to_string())),
                level.to_string(),
                shown(observation.incumbent.map(|value| value.to_string())),
                shown(observation.bound.map(|value| value.to_string())),
                shown(self.gap().map(|gap| gap.to_string())),
            ];
            let elapsed = match wall {
                report::Wall::Shown => self.elapsed,
                report::Wall::Hidden => None,
            };
            let wall = elapsed.map(|elapsed| {
                let hundredths = elapsed.as_millis() / 10;
                format!("{}.{:02}s", hundredths / 100, hundredths % 100)
            });

            Line::layout(&columns, wall.as_deref())
        }

        /// Formats eight column strings and an optional wall-time column into fixed widths.
        pub fn layout(columns: &[String; 8], wall: Option<&str>) -> String {
            let [mark, work, nodes, open, level, incumbent, bound, gap] = columns;
            let line = format!(
                "{mark:<5} {work:>10} {nodes:>8} {open:>7}  {level:<14} {incumbent:>16} {bound:>16} {gap:>9}"
            );

            match wall {
                Some(wall) => format!("{line} {wall:>9}"),
                None => line,
            }
        }
    }
}
pub mod log {
    //! Deterministic progress log collector and table renderer (`Log`).

    use std::time::Instant;

    use milp_core::control::work;

    use crate::report::{self, line};

    /// Progress log emitting lines at level start/end, work-interval crossings, and incumbent or
    /// proven-bound changes.
    #[derive(Clone, Debug)]
    pub struct Log {
        options: report::Options,
        levels: Vec<String>,
        started: Option<Instant>,
        last: Option<report::Observation>,
        lines: Vec<line::Line>,
    }

    impl Log {
        /// Creates an empty progress log with `options` and caller-supplied level display `levels`.
        pub fn new(options: report::Options, levels: Vec<String>) -> Log {
            Log {
                options,
                levels,
                started: match options.wall {
                    report::Wall::Shown => Some(Instant::now()),
                    report::Wall::Hidden => None,
                },
                last: None,
                lines: Vec::new(),
            }
        }

        /// Returns the configured log formatting options.
        pub fn options(&self) -> report::Options {
            self.options
        }

        /// Returns all emitted progress lines in chronological order.
        pub fn lines(&self) -> &[line::Line] {
            &self.lines
        }

        /// Records the start of a level before its first slice.
        pub fn start(&mut self, observation: report::Observation) {
            self.write(report::Mark::Start, observation);
        }

        /// Records the end of a level after all components finish it.
        pub fn end(&mut self, observation: report::Observation) {
            self.write(report::Mark::End, observation);
        }

        /// Records a slice-end observation, emitting a line when the incumbent changed, the bound
        /// changed, or work crossed a multiple of [`report::Options::interval`].
        pub fn slice(&mut self, observation: report::Observation) {
            let before = self.last.unwrap_or(report::Observation {
                incumbent: None,
                bound: None,
                work: work::Units::new(0),
                ..observation
            });
            let interval = self.options.interval.get();
            let step = |units: work::Units| units.get().checked_div(interval);
            let crossed = step(before.work) != step(observation.work);
            let incumbent = before.incumbent != observation.incumbent;
            let bound = before.bound != observation.bound;
            let due = match (incumbent, bound, crossed) {
                (true, true, _) => Some(report::Mark::Both),
                (true, false, _) => Some(report::Mark::Incumbent),
                (false, true, _) => Some(report::Mark::Bound),
                (false, false, true) => Some(report::Mark::Interval),
                (false, false, false) => None,
            };

            match due {
                Some(mark) => self.write(mark, observation),
                None => self.last = Some(observation),
            }
        }

        /// Renders the full progress log table using [`report::Options::wall`].
        pub fn render(&self) -> String {
            self.render_as(self.options.wall)
        }

        /// Renders the full progress log table, overriding wall-time column visibility with `shown`.
        pub fn render_as(&self, shown: report::Wall) -> String {
            let header = line::Line::HEADER.map(str::to_string);
            let wall = match shown {
                report::Wall::Shown => self.started.map(|_| "wall"),
                report::Wall::Hidden => None,
            };
            let lines = self.lines.iter().map(|line| {
                let level = self
                    .levels
                    .get(line.observation().level.slot())
                    .map_or("?", String::as_str);
                line.render(level, shown)
            });

            std::iter::once(line::Line::layout(&header, wall))
                .chain(lines)
                .map(|line| line.trim_end().to_string() + "\n")
                .collect()
        }

        fn write(&mut self, mark: report::Mark, observation: report::Observation) {
            let elapsed = self.started.map(|started| started.elapsed());
            self.lines.push(line::Line::new(mark, observation, elapsed));
            self.last = Some(observation);
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::work;
        use milp_core::model::level;

        use crate::report::{self, log};

        fn at(work: u64, incumbent: Option<i128>, bound: Option<i128>) -> report::Observation {
            report::Observation {
                level: level::Id::new(0),
                work: work::Units::new(work),
                nodes: work / 100,
                open: Some(2),
                incumbent,
                bound,
            }
        }

        fn log() -> log::Log {
            log::Log::new(
                report::Options {
                    interval: work::Units::new(1_000),
                    wall: report::Wall::Hidden,
                },
                vec!["first".to_string()],
            )
        }

        #[test]
        fn a_line_is_written_at_each_crossing_and_change_and_nowhere_else() {
            let mut log = log();

            log.start(at(0, None, None));
            log.slice(at(400, None, None));
            log.slice(at(900, Some(10), None));
            log.slice(at(950, Some(10), None));
            log.slice(at(2_100, Some(10), None));
            log.slice(at(2_500, Some(8), Some(5)));
            log.slice(at(2_600, Some(8), Some(6)));
            log.slice(at(2_700, Some(8), Some(6)));
            log.end(at(2_700, Some(8), Some(6)));

            let marks: Vec<(report::Mark, u64)> = log
                .lines()
                .iter()
                .map(|line| (line.mark(), line.observation().work.get()))
                .collect();
            assert_eq!(
                marks,
                [
                    (report::Mark::Start, 0),
                    (report::Mark::Incumbent, 900),
                    (report::Mark::Interval, 2_100),
                    (report::Mark::Both, 2_500),
                    (report::Mark::Bound, 2_600),
                    (report::Mark::End, 2_700),
                ]
            );
        }

        #[test]
        fn the_log_renders_the_same_from_the_same_readings() {
            let mut log = log();
            log.start(at(0, None, None));
            log.slice(at(1_200, Some(-40), Some(-50)));

            let expected = [
                "            work    nodes    open  level                 incumbent            bound       gap",
                "start          0        0       2  first                         -                -         -",
                "*+          1200       12       2  first                       -40              -50    20.00%",
            ]
            .map(|line| format!("{line}\n"))
            .concat();
            assert_eq!(log.render(), expected);
            assert!(log.lines().iter().all(|line| line.elapsed().is_none()));
        }
    }
}

use std::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use milp_core::control::work;
use milp_core::model::level;

/// Structured solve summary formatted by caller names for status, levels, cuts, heuristics,
/// and methods.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Summary {
    /// Terminal solve status string.
    pub status: String,
    /// Per-level summary records in lexicographic order.
    pub levels: Vec<Level>,
    /// Total deterministic work spent across the solve.
    pub work: Spent,
    /// Total branch-and-bound nodes processed.
    pub nodes: u64,
    /// Appended cuts per cutting-plane family.
    pub cuts: Vec<Count>,
    /// Calls and successes per primal heuristic.
    pub heuristics: Vec<Heuristic>,
    /// Slices and work per portfolio method.
    pub methods: Vec<Method>,
}

impl fmt::Display for Summary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = |value: Option<Exact>| {
            value.map_or_else(|| "-".to_string(), |value| value.get().to_string())
        };

        writeln!(formatter, "status      {}", self.status)?;
        writeln!(formatter, "work        {}", self.work)?;
        writeln!(formatter, "nodes       {}", self.nodes)?;
        writeln!(
            formatter,
            "{:<14} {:<7} {:>16} {:>16} {:>16}",
            "level", "status", "objective", "bound", "gap"
        )?;
        for level in &self.levels {
            writeln!(
                formatter,
                "{:<14} {:<7} {:>16} {:>16} {:>16}",
                level.name,
                level.status.name(),
                shown(level.objective),
                shown(level.bound),
                shown(level.gap),
            )?;
        }
        writeln!(formatter, "{:<22} {:>10}", "cuts", "appended")?;
        for cut in &self.cuts {
            writeln!(formatter, "{:<22} {:>10}", cut.name, cut.count)?;
        }
        writeln!(
            formatter,
            "{:<22} {:>10} {:>10}",
            "heuristic", "calls", "successes"
        )?;
        for heuristic in &self.heuristics {
            writeln!(
                formatter,
                "{:<22} {:>10} {:>10}",
                heuristic.name, heuristic.calls, heuristic.successes
            )?;
        }
        writeln!(
            formatter,
            "{:<22} {:>10} {:>10}",
            "method", "slices", "work"
        )?;
        for method in &self.methods {
            writeln!(
                formatter,
                "{:<22} {:>10} {:>10}",
                method.name, method.slices, method.work
            )?;
        }

        Ok(())
    }
}

/// Named count entry (such as cuts appended by one cutting-plane family).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Count {
    /// Entry label.
    pub name: String,
    /// Non-negative count.
    pub count: u64,
}

/// Exact `i128` quantity serialized as a JSON decimal string so wide objectives, bounds, and
/// gaps round-trip without floating-point or 64-bit integer truncation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Exact(i128);

impl Exact {
    /// Wraps an exact `i128` value.
    pub fn new(value: i128) -> Exact {
        Exact(value)
    }

    /// Returns the underlying `i128` value.
    pub fn get(self) -> i128 {
        self.0
    }
}

#[cfg(feature = "serde")]
impl Serialize for Exact {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&self.0)
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for Exact {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Exact, D::Error> {
        let text = String::deserialize(deserializer)?;

        text.parse::<i128>()
            .map(Exact)
            .map_err(serde::de::Error::custom)
    }
}

/// Deterministic relative optimality gap in hundredths of a percent (basis points), computed
/// using integer arithmetic alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gap {
    relative: u128,
}

impl Gap {
    /// Computes the relative gap `|incumbent - bound| / max(|incumbent|, |bound|)` in basis
    /// points, rounded down.
    pub fn between(incumbent: i128, bound: i128) -> Gap {
        let absolute = incumbent.abs_diff(bound);
        let scale = incumbent.unsigned_abs().max(bound.unsigned_abs());
        let relative = match scale {
            0 => 0,
            _ => absolute.saturating_mul(10_000) / scale,
        };

        Gap { relative }
    }

    /// Returns the relative gap in hundredths of a percent (`10_000` equals `100.00%`).
    pub fn relative(&self) -> u128 {
        self.relative
    }
}

impl fmt::Display for Gap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let percent = format!("{}.{:02}%", self.relative / 100, self.relative % 100);

        formatter.pad(&percent)
    }
}

/// Call and improvement counts for one primal heuristic.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Heuristic {
    /// Heuristic display name.
    pub name: String,
    /// Total invocations.
    pub calls: u64,
    /// Invocations that improved the incumbent.
    pub successes: u64,
}

/// Summary record for one finished lexicographic level.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Level {
    /// Caller-provided level name.
    pub name: String,
    /// Whether the level's optimal value was proven.
    pub status: Status,
    /// Best incumbent objective value, if any.
    pub objective: Option<Exact>,
    /// Best proven dual bound, if any.
    pub bound: Option<Exact>,
    /// Exact gap between objective and bound, if both exist.
    pub gap: Option<Exact>,
}

/// Slices and deterministic work attributed to one portfolio method.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Method {
    /// Method display name.
    pub name: String,
    /// Total slices executed.
    pub slices: u64,
    /// Total deterministic work spent.
    pub work: Spent,
}

impl Method {
    /// Creates an empty method summary entry with zero slices and work.
    pub fn new(name: String) -> Method {
        Method {
            name,
            slices: 0,
            work: Spent::default(),
        }
    }

    /// Returns a copy updated with one additional slice spending `spent` work units.
    pub fn given(self, spent: work::Units) -> Method {
        Method {
            slices: self.slices.saturating_add(1),
            work: self.work.plus(spent),
            ..self
        }
    }
}

/// Progress observation captured at level boundaries or slice ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Observation {
    /// Active objective level identifier.
    pub level: level::Id,
    /// Total deterministic work spent so far.
    pub work: work::Units,
    /// Total branch-and-bound nodes processed so far.
    pub nodes: u64,
    /// Currently open tree nodes, if known.
    pub open: Option<u64>,
    /// Current incumbent value in the caller's sense, if any.
    pub incumbent: Option<i128>,
    /// Current proven dual bound in the caller's sense, if any.
    pub bound: Option<i128>,
}

/// Formatting options for a progress [`log::Log`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    /// Work-unit interval between periodic log lines.
    pub interval: work::Units,
    /// Whether elapsed wall time is appended to log lines.
    pub wall: Wall,
}

impl Options {
    /// Default work interval between periodic progress lines (two default slices).
    pub const INTERVAL: work::Units = work::Units::new(16_384);
}

impl Default for Options {
    fn default() -> Options {
        Options {
            interval: Options::INTERVAL,
            wall: Wall::Hidden,
        }
    }
}

/// Build revision record for one solver crate or component.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Revision {
    /// Component or crate name.
    pub name: String,
    /// VCS commit or version identifier.
    pub revision: String,
}

/// Deterministic work-unit count serialized as a JSON `u64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct Spent(u64);

impl Spent {
    /// Wraps [`work::Units`] as a serializable [`Spent`] count.
    pub fn of(units: work::Units) -> Spent {
        Spent(units.get())
    }

    /// Returns the raw work-unit count.
    pub fn get(self) -> u64 {
        self.0
    }

    /// Returns the saturating sum of `self` and `units`.
    pub fn plus(self, units: work::Units) -> Spent {
        Spent(self.0.saturating_add(units.get()))
    }
}

impl fmt::Display for Spent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// Event tag explaining why a progress log line was emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mark {
    /// Level started.
    Start,
    /// Level finished.
    End,
    /// Work crossed a periodic interval boundary.
    Interval,
    /// Incumbent improved during the slice.
    Incumbent,
    /// Proven dual bound improved during the slice.
    Bound,
    /// Both incumbent and proven bound improved during the slice.
    Both,
}

impl Mark {
    /// Returns the short marker token printed in the log's first column.
    pub fn name(self) -> &'static str {
        match self {
            Mark::Start => "start",
            Mark::End => "end",
            Mark::Interval => "",
            Mark::Incumbent => "*",
            Mark::Bound => "+",
            Mark::Both => "*+",
        }
    }
}

/// Whether a finished level's optimal value was proven.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Status {
    /// Level value was proven optimal or infeasible.
    Proven,
    /// Level ended with an unclosed gap.
    Open,
}

impl Status {
    /// Returns `"proven"` or `"open"`.
    pub fn name(self) -> &'static str {
        match self {
            Status::Proven => "proven",
            Status::Open => "open",
        }
    }
}

/// Controls whether elapsed wall time is included as a trailing column in progress logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Wall {
    /// Omit wall time so log text is byte-identical across runs and machines.
    Hidden,
    /// Append elapsed wall time in hundredths of a second.
    Shown,
}
