------------------------- MODULE ClockStackPrefix -------------------------
(*
 * Formal model of the unified DetClock with 2^20 fixed-point sub-ticks per
 * work unit (SubTickScale), decimal-bucketed QuantizedCap limits, nested
 * ClockFrame stacks, RAII DummyClockGuard isolation for read-only and
 * speculative probe paths, deterministic epoch barriers, and strict prefix
 * invariance across root limits L vs 2*L.
 *
 * Key properties:
 * - SubTickScale = 2^20 (1,048,576) sub-ticks per deterministic work unit.
 * - QuantizedCap rounds integer work caps monotonically in decimal buckets
 *   and scales them to sub-ticks so platform floating-point drift cannot
 *   perturb stopping boundaries.
 * - Nested ClockFrame caps depend strictly on committed worker subTicks[w]
 *   and frame depth (plus inherited parent frame cap), never on (limit - spent).
 * - RAII DummyClockGuard isolates speculative probe reads and telemetry paths:
 *   speculative sub-ticks never advance committed parent subTicks[w] while
 *   active or when dropped/discarded, and affect parent clocks only upon
 *   explicit commit.
 * - Root limits L and 2*L agree identically on every completed decision whose
 *   start and completion occur strictly before total committed sub-ticks >=
 *   QuantizedCap(L).
 *)

EXTENDS Integers, Naturals, Sequences, TLC

CONSTANTS
    WorkerCounts,   \* Set of worker counts to check, e.g. {1, 2, 3}
    BaseLimits,     \* Set of base root limits L to check, e.g. {1, 2, 4}
    MaxDepth        \* Maximum ClockFrame nesting depth, e.g. 3

VARIABLES
    W,              \* Active worker count for this trace (1..3)
    L,              \* Base root work limit (in work units) for this trace
    run1,           \* Execution state under root limit L
    run2            \* Execution state under root limit 2 * L

vars == <<W, L, run1, run2>>

SubTickScale == 1048576     \* 2^20 sub-ticks per deterministic work unit
HalfUnitSubTicks == 524288  \* 2^19 sub-ticks (speculative sub-unit probe increment)
MaxDummyDepth == 2

-----------------------------------------------------------------------------
(* QuantizedCap and helper operators *)

Min(a, b) == IF a <= b THEN a ELSE b

CeilStep(x, step) == ((x + step - 1) \div step) * step

QuantizedCapUnits(units) ==
    IF units < 100 THEN units
    ELSE IF units < 1000 THEN CeilStep(units, 10)
    ELSE IF units < 10000 THEN CeilStep(units, 100)
    ELSE IF units < 100000 THEN CeilStep(units, 1000)
    ELSE CeilStep(units, 10000)

QuantizedCap(units) == QuantizedCapUnits(units) * SubTickScale

QuantizedBucketSamples ==
    {0, 1, 99, 100, 101, 999, 1000, 1001, 9999, 10000, 10001, 99999, 100000, 100001}

ASSUME
    /\ SubTickScale = 2 ^ 20
    /\ HalfUnitSubTicks * 2 = SubTickScale
    /\ \A u \in QuantizedBucketSamples : QuantizedCapUnits(u) >= u
    /\ \A u1, u2 \in QuantizedBucketSamples :
        (u1 <= u2) => (QuantizedCapUnits(u1) <= QuantizedCapUnits(u2))
    /\ QuantizedCapUnits(99) = 99
    /\ QuantizedCapUnits(101) = 110
    /\ QuantizedCapUnits(1001) = 1100
    /\ QuantizedCapUnits(10001) = 11000
    /\ QuantizedCapUnits(100001) = 110000

RECURSIVE SumSubTicks(_, _)
SumSubTicks(subTickFn, n) ==
    IF n = 0 THEN 0 ELSE subTickFn[n] + SumSubTicks(subTickFn, n - 1)

TotalSubTicks(run) == SumSubTicks(run.subTicks, W)

(* Frame budget depends strictly on nesting depth, never on root limit. *)
FrameBudgetUnits(depth) == (MaxDepth + 1) - depth

ComputeCap(run, w, depth) ==
    LET ownCap == run.subTicks[w] + QuantizedCap(FrameBudgetUnits(depth))
    IN IF Len(run.stack[w]) = 0
       THEN ownCap
       ELSE Min(run.stack[w][Len(run.stack[w])].cap, ownCap)

FrameExpired(run, w) ==
    /\ Len(run.stack[w]) > 0
    /\ run.subTicks[w] >= run.stack[w][Len(run.stack[w])].cap

RECURSIVE PopExpiredRec(_, _, _, _)
PopExpiredRec(st, comp, newSubTicks, newTotal) ==
    IF Len(st) = 0
    THEN [stack |-> st, completed |-> comp]
    ELSE LET len == Len(st)
             top == st[len]
         IN IF newSubTicks >= top.cap
            THEN LET dec == [
                        depth      |-> top.depth,
                        start      |-> top.start,
                        cap        |-> top.cap,
                        startTotal |-> top.startTotal,
                        endTotal   |-> newTotal
                     ]
                 IN PopExpiredRec(
                        SubSeq(st, 1, len - 1),
                        Append(comp, dec),
                        newSubTicks,
                        newTotal)
            ELSE [stack |-> st, completed |-> comp]

StrictPrefix(completed, limitUnits) ==
    LET limitSub == QuantizedCap(limitUnits)
    IN SelectSeq(completed,
                 LAMBDA d : d.startTotal < limitSub /\ d.endTotal < limitSub)

-----------------------------------------------------------------------------
(* Type definitions and initial states *)

FrameType ==
    [start : Nat, cap : Nat, depth : 1..MaxDepth, startTotal : Nat]

DecisionType ==
    [depth : 1..MaxDepth, start : Nat, cap : Nat,
     startTotal : Nat, endTotal : Nat]

DummyGuardType ==
    [depth : 0..MaxDummyDepth, savedParent : Nat, specSubTicks : Nat]

RunTypeOK(run) ==
    /\ DOMAIN run.subTicks = 1..W
    /\ \A w \in 1..W : run.subTicks[w] \in Nat
    /\ DOMAIN run.stack = 1..W
    /\ \A w \in 1..W :
        /\ Len(run.stack[w]) <= MaxDepth
        /\ \A i \in 1..Len(run.stack[w]) : run.stack[w][i] \in FrameType
    /\ DOMAIN run.dummy = 1..W
    /\ \A w \in 1..W : run.dummy[w] \in DummyGuardType
    /\ run.turn \in 1..(W + 1)
    /\ run.epochWorked \in BOOLEAN
    /\ run.barrierTotal \in Nat
    /\ run.halted \in BOOLEAN
    /\ DOMAIN run.completed = 1..W
    /\ \A w \in 1..W :
        \A i \in 1..Len(run.completed[w]) : run.completed[w][i] \in DecisionType

TypeOK ==
    /\ W \in WorkerCounts
    /\ L \in BaseLimits
    /\ RunTypeOK(run1)
    /\ RunTypeOK(run2)

EmptyDummy == [depth |-> 0, savedParent |-> 0, specSubTicks |-> 0]

InitRun(numWorkers) ==
    [
        subTicks     |-> [w \in 1..numWorkers |-> 0],
        stack        |-> [w \in 1..numWorkers |-> <<>>],
        dummy        |-> [w \in 1..numWorkers |-> EmptyDummy],
        turn         |-> 1,
        epochWorked  |-> FALSE,
        barrierTotal |-> 0,
        halted       |-> FALSE,
        completed    |-> [w \in 1..numWorkers |-> <<>>]
    ]

Init ==
    /\ W \in WorkerCounts
    /\ L \in BaseLimits
    /\ run1 = InitRun(W)
    /\ run2 = InitRun(W)

-----------------------------------------------------------------------------
(* Single-run transition functions *)

(* Push a nested ClockFrame and execute one work unit inside it. *)
CanPushAndWork(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ Len(run.stack[w]) < MaxDepth
    /\ ~FrameExpired(run, w)

ApplyPushAndWork(run, w) ==
    LET newDepth == Len(run.stack[w]) + 1
        frame == [
            start      |-> run.subTicks[w],
            cap        |-> ComputeCap(run, w, newDepth),
            depth      |-> newDepth,
            startTotal |-> TotalSubTicks(run)
        ]
        pushed      == Append(run.stack[w], frame)
        newSubTicks == run.subTicks[w] + SubTickScale
        newTotal    == TotalSubTicks(run) + SubTickScale
        settled     == PopExpiredRec(pushed, run.completed[w], newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Execute one work unit inside the current innermost ClockFrame. *)
CanWorkInFrame(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ Len(run.stack[w]) > 0
    /\ ~FrameExpired(run, w)

ApplyWorkInFrame(run, w) ==
    LET newSubTicks == run.subTicks[w] + SubTickScale
        newTotal    == TotalSubTicks(run) + SubTickScale
        settled     == PopExpiredRec(run.stack[w], run.completed[w], newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Execute one work unit in the top frame and complete/pop it early. *)
CanWorkAndPop(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ Len(run.stack[w]) > 0
    /\ ~FrameExpired(run, w)

ApplyWorkAndPop(run, w) ==
    LET newSubTicks == run.subTicks[w] + SubTickScale
        newTotal    == TotalSubTicks(run) + SubTickScale
        len         == Len(run.stack[w])
        top         == run.stack[w][len]
        dec         == [
            depth      |-> top.depth,
            start      |-> top.start,
            cap        |-> top.cap,
            startTotal |-> top.startTotal,
            endTotal   |-> newTotal
        ]
        popped      == SubSeq(run.stack[w], 1, len - 1)
        comp1       == Append(run.completed[w], dec)
        settled     == PopExpiredRec(popped, comp1, newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Enter RAII DummyClockGuard (read-only telemetry or speculative probe). *)
CanEnterDummyGuard(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth < MaxDummyDepth

ApplyEnterDummyGuard(run, w) ==
    LET d == run.dummy[w]
        nextDummy ==
            IF d.depth = 0
            THEN [depth |-> 1, savedParent |-> run.subTicks[w], specSubTicks |-> 0]
            ELSE [d EXCEPT !.depth = d.depth + 1]
    IN [run EXCEPT !.dummy[w] = nextDummy]

(* Perform speculative sub-unit probe reads inside DummyClockGuard without touching subTicks[w]. *)
CanDummySpecRead(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth > 0
    /\ run.dummy[w].specSubTicks < SubTickScale

ApplyDummySpecRead(run, w) ==
    [run EXCEPT !.dummy[w].specSubTicks = @ + HalfUnitSubTicks]

(* RAII drop of DummyClockGuard without commit: discards speculative reads cleanly. *)
CanDropDummyDiscard(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth > 0

ApplyDropDummyDiscard(run, w) ==
    LET d == run.dummy[w]
        nextDummy ==
            IF d.depth = 1 THEN EmptyDummy
            ELSE [d EXCEPT !.depth = d.depth - 1]
    IN [run EXCEPT !.dummy[w] = nextDummy]

(* Commit verified speculative probe from outermost DummyClockGuard into parent clock. *)
CanCommitDummyProbe(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 1
    /\ run.dummy[w].specSubTicks = SubTickScale
    /\ Len(run.stack[w]) > 0
    /\ ~FrameExpired(run, w)

ApplyCommitDummyProbe(run, w) ==
    LET delta       == run.dummy[w].specSubTicks
        newSubTicks == run.subTicks[w] + delta
        newTotal    == TotalSubTicks(run) + delta
        settled     == PopExpiredRec(run.stack[w], run.completed[w], newSubTicks, newTotal)
    IN [run EXCEPT
        !.dummy[w]     = EmptyDummy,
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Worker w skips work in this epoch, provided another worker makes progress. *)
CanIdleSlot(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ (w < W \/ run.epochWorked)

ApplyIdleSlot(run, w) ==
    [run EXCEPT !.turn = w + 1]

CanEpochBarrier(run) ==
    /\ ~run.halted
    /\ run.turn = W + 1
    /\ run.epochWorked
    /\ \A w \in 1..W : run.dummy[w].depth = 0

ApplyEpochBarrier(run, limitUnits) ==
    LET total    == TotalSubTicks(run)
        limitSub == QuantizedCap(limitUnits)
    IN IF total >= limitSub
       THEN [run EXCEPT
                !.barrierTotal = total,
                !.turn         = 1,
                !.epochWorked  = FALSE,
                !.halted       = TRUE]
       ELSE [run EXCEPT
                !.barrierTotal = total,
                !.turn         = 1,
                !.epochWorked  = FALSE]

-----------------------------------------------------------------------------
(* Coupled twin-run Next relation *)

StepBothWorker ==
    /\ ~run1.halted
    /\ ~run2.halted
    /\ LET w == run1.turn
       IN /\ w \in 1..W
          /\ \/ (CanPushAndWork(run1, w) /\ CanPushAndWork(run2, w)
                 /\ run1' = ApplyPushAndWork(run1, w)
                 /\ run2' = ApplyPushAndWork(run2, w))
             \/ (CanWorkInFrame(run1, w) /\ CanWorkInFrame(run2, w)
                 /\ run1' = ApplyWorkInFrame(run1, w)
                 /\ run2' = ApplyWorkInFrame(run2, w))
             \/ (CanWorkAndPop(run1, w) /\ CanWorkAndPop(run2, w)
                 /\ run1' = ApplyWorkAndPop(run1, w)
                 /\ run2' = ApplyWorkAndPop(run2, w))
             \/ (CanEnterDummyGuard(run1, w) /\ CanEnterDummyGuard(run2, w)
                 /\ run1' = ApplyEnterDummyGuard(run1, w)
                 /\ run2' = ApplyEnterDummyGuard(run2, w))
             \/ (CanDummySpecRead(run1, w) /\ CanDummySpecRead(run2, w)
                 /\ run1' = ApplyDummySpecRead(run1, w)
                 /\ run2' = ApplyDummySpecRead(run2, w))
             \/ (CanDropDummyDiscard(run1, w) /\ CanDropDummyDiscard(run2, w)
                 /\ run1' = ApplyDropDummyDiscard(run1, w)
                 /\ run2' = ApplyDropDummyDiscard(run2, w))
             \/ (CanCommitDummyProbe(run1, w) /\ CanCommitDummyProbe(run2, w)
                 /\ run1' = ApplyCommitDummyProbe(run1, w)
                 /\ run2' = ApplyCommitDummyProbe(run2, w))
             \/ (CanIdleSlot(run1, w) /\ CanIdleSlot(run2, w)
                 /\ run1' = ApplyIdleSlot(run1, w)
                 /\ run2' = ApplyIdleSlot(run2, w))
    /\ UNCHANGED <<W, L>>

StepBothBarrier ==
    /\ CanEpochBarrier(run1)
    /\ CanEpochBarrier(run2)
    /\ run1' = ApplyEpochBarrier(run1, L)
    /\ run2' = ApplyEpochBarrier(run2, 2 * L)
    /\ UNCHANGED <<W, L>>

TrimPostLimit(run) ==
    [run EXCEPT !.completed = [w \in 1..W |-> StrictPrefix(@[w], L)]]

StepRun2Only ==
    /\ run1.halted
    /\ ~run2.halted
    /\ UNCHANGED <<W, L, run1>>
    /\ ( \/ (LET w == run2.turn
             IN /\ w \in 1..W
                /\ \/ (CanPushAndWork(run2, w)
                       /\ run2' = TrimPostLimit(ApplyPushAndWork(run2, w)))
                   \/ (CanWorkInFrame(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkInFrame(run2, w)))
                   \/ (CanWorkAndPop(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkAndPop(run2, w)))
                   \/ (CanEnterDummyGuard(run2, w)
                       /\ run2' = TrimPostLimit(ApplyEnterDummyGuard(run2, w)))
                   \/ (CanDummySpecRead(run2, w)
                       /\ run2' = TrimPostLimit(ApplyDummySpecRead(run2, w)))
                   \/ (CanDropDummyDiscard(run2, w)
                       /\ run2' = TrimPostLimit(ApplyDropDummyDiscard(run2, w)))
                   \/ (CanCommitDummyProbe(run2, w)
                       /\ run2' = TrimPostLimit(ApplyCommitDummyProbe(run2, w)))
                   \/ (CanIdleSlot(run2, w)
                       /\ run2' = TrimPostLimit(ApplyIdleSlot(run2, w))))
         \/ (CanEpochBarrier(run2)
             /\ run2' = TrimPostLimit(ApplyEpochBarrier(run2, 2 * L))) )

DoneStutter ==
    /\ run1.halted
    /\ run2.halted
    /\ UNCHANGED vars

Next ==
    \/ StepBothWorker
    \/ StepBothBarrier
    \/ StepRun2Only
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants and temporal properties *)

StackDepthBounded ==
    /\ \A w \in 1..W : Len(run1.stack[w]) <= MaxDepth
    /\ \A w \in 1..W : Len(run2.stack[w]) <= MaxDepth

RunFrameMonotone(run) ==
    \A w \in 1..W :
        LET s == run.stack[w]
        IN \A i \in 1..Len(s) :
            /\ s[i].depth = i
            /\ s[i].start <= run.subTicks[w]
            /\ s[i].start < s[i].cap
            /\ run.subTicks[w] < s[i].cap
            /\ (i < Len(s) =>
                /\ s[i].start <= s[i + 1].start
                /\ s[i + 1].cap <= s[i].cap)

FrameMonotone ==
    /\ RunFrameMonotone(run1)
    /\ RunFrameMonotone(run2)

RunDummyGuardIsolation(run) ==
    /\ \A w \in 1..W :
        /\ (run.dummy[w].depth > 0) =>
            /\ run.subTicks[w] = run.dummy[w].savedParent
            /\ run.turn = w
        /\ (run.dummy[w].depth = 0) =>
            /\ run.dummy[w].savedParent = 0
            /\ run.dummy[w].specSubTicks = 0
    /\ (run.turn = W + 1) => \A w \in 1..W : run.dummy[w].depth = 0

DummyGuardIsolation ==
    /\ RunDummyGuardIsolation(run1)
    /\ RunDummyGuardIsolation(run2)

(*
 * Every completed decision whose start and completion occurred strictly
 * before total_subticks >= QuantizedCap(L) must appear identically in both
 * the L run and the 2*L run.
 *)
PrefixInvariance ==
    \A w \in 1..W :
        StrictPrefix(run1.completed[w], L) = StrictPrefix(run2.completed[w], L)

SpentMonotone ==
    [][\A w \in 1..W :
        /\ run1'.subTicks[w] >= run1.subTicks[w]
        /\ run2'.subTicks[w] >= run2.subTicks[w]]_vars

DummyDiscardPreservesParent ==
    [][\A w \in 1..W :
        /\ (run1.dummy[w].depth > 0 /\ run1'.turn = run1.turn) =>
            run1'.subTicks[w] = run1.subTicks[w]
        /\ (run2.dummy[w].depth > 0 /\ run2'.turn = run2.turn) =>
            run2'.subTicks[w] = run2.subTicks[w]]_vars

=============================================================================
