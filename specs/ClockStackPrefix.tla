------------------------- MODULE ClockStackPrefix -------------------------
(*
 * Formal model of the unified DetClock with 2^20 fixed-point sub-ticks per
 * work unit (SubTickScale), decimal-bucketed QuantizedCap limits, nested
 * dual-role ClockStack frames (separate budget_deadline and stop_deadline),
 * typed BudgetFrame / StopFrame pushes, RAII DummyClockGuard isolation,
 * GlobalClock::absorb (advancing epoch even on zero delta), and strict prefix
 * invariance across root limits L vs 2*L.
 *
 * Key properties:
 * - SubTickScale = 2^20 (1,048,576) sub-ticks per deterministic work unit.
 * - QuantizedCap rounds integer work caps monotonically in decimal buckets
 *   and scales them to sub-ticks so platform floating-point drift cannot
 *   perturb stopping boundaries.
 * - Each frame in ClockStack tracks budget_deadline and stop_deadline
 *   independently, each clamped to the enclosing parent deadline of the same
 *   role; the effective deadline is min(budget_deadline, stop_deadline).
 * - PushBudgetFrame(budget_sub) adds a planning budget visible to decisions
 *   and independent of global work limits; PushStopFrame(stop_sub) adds a hard
 *   stop derived from the outer limit (limit - spent), invisible to budget
 *   queries and algorithmic decisions.
 * - RAII DummyClockGuard isolates speculative or read-only probes from the
 *   parent clock lane; finish() and drop() only restore the suspended lane
 *   bit-for-bit and never commit dummy work to the parent clock. (Note: in
 *   this abstraction, nested dummy guards share a single specSubTicks counter
 *   whereas the implementation isolates each nested scope on its own lane.)
 * - GlobalClock::absorb advances the barrier epoch by 1 even when delta == 0.
 * - Root limits L and 2*L agree identically on open budget_deadline sequences
 *   while total_subticks < QuantizedCap(L) and on every completed decision
 *   whose start and completion occur strictly before QuantizedCap(L).
 *)

EXTENDS Integers, Naturals, Sequences, TLC

CONSTANTS
    WorkerCounts,   \* Set of worker counts to check, e.g. {1, 2, 3}
    BaseLimits,     \* Set of base root limits L to check, e.g. {1, 2, 4}
    MaxDepth        \* Maximum ClockStack nesting depth, e.g. 3

VARIABLES
    W,              \* Active worker count for this trace (1..3)
    L,              \* Base root work limit (in work units) for this trace
    run1,           \* Execution state under root limit L
    run2            \* Execution state under root limit 2 * L

vars == <<W, L, run1, run2>>

SubTickScale == 1048576     \* 2^20 sub-ticks per deterministic work unit
HalfUnitSubTicks == 524288  \* 2^19 sub-ticks (speculative sub-unit probe increment)
MaxDummyDepth == 2
MaxZeroAbsorbs == 1         \* Bounds zero-delta GlobalClock::absorb epochs for finiteness
NoDeadline == -1            \* Sentinel representing Rust Option::None

-----------------------------------------------------------------------------
(* QuantizedCap and dual-deadline helper operators *)

Min(a, b) == IF a <= b THEN a ELSE b

MinDeadline(a, b) ==
    IF a = NoDeadline THEN b
    ELSE IF b = NoDeadline THEN a
    ELSE Min(a, b)

EffectiveDeadline(frame) ==
    MinDeadline(frame.budgetDeadline, frame.stopDeadline)

ParentBudgetDeadline(st) ==
    IF Len(st) = 0 THEN NoDeadline ELSE st[Len(st)].budgetDeadline

ParentStopDeadline(st) ==
    IF Len(st) = 0 THEN NoDeadline ELSE st[Len(st)].stopDeadline

BudgetDeadlineSeq(st) ==
    [i \in 1..Len(st) |-> st[i].budgetDeadline]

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

(* Planning budget depends strictly on nesting depth, never on root limit. *)
FrameBudgetUnits(depth) == (MaxDepth + 1) - depth

FrameExpired(run, w) ==
    /\ Len(run.stack[w]) > 0
    /\ LET eff == EffectiveDeadline(run.stack[w][Len(run.stack[w])])
       IN eff /= NoDeadline /\ run.subTicks[w] >= eff

(* Observable decision excludes stopDeadline because stop caps never steer decisions. *)
MakeDecision(frame, newTotal) ==
    [
        depth          |-> frame.depth,
        start          |-> frame.start,
        budgetDeadline |-> frame.budgetDeadline,
        startTotal     |-> frame.startTotal,
        endTotal       |-> newTotal
    ]

RECURSIVE PopExpiredRec(_, _, _, _)
PopExpiredRec(st, comp, newSubTicks, newTotal) ==
    IF Len(st) = 0
    THEN [stack |-> st, completed |-> comp]
    ELSE LET len == Len(st)
             top == st[len]
             eff == EffectiveDeadline(top)
         IN IF eff /= NoDeadline /\ newSubTicks >= eff
            THEN PopExpiredRec(
                    SubSeq(st, 1, len - 1),
                    Append(comp, MakeDecision(top, newTotal)),
                    newSubTicks,
                    newTotal)
            ELSE [stack |-> st, completed |-> comp]

StrictPrefix(completed, limitUnits) ==
    LET limitSub == QuantizedCap(limitUnits)
    IN SelectSeq(completed,
                 LAMBDA d : d.startTotal < limitSub /\ d.endTotal < limitSub)

-----------------------------------------------------------------------------
(* Type definitions and initial states *)

OptDeadline == {NoDeadline} \cup Nat

FrameType ==
    [start          : Nat,
     budgetDeadline : OptDeadline,
     stopDeadline   : OptDeadline,
     depth          : 1..MaxDepth,
     startTotal     : Nat]

DecisionType ==
    [depth          : 1..MaxDepth,
     start          : Nat,
     budgetDeadline : OptDeadline,
     startTotal     : Nat,
     endTotal       : Nat]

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
    /\ run.epoch \in Nat
    /\ run.zeroAbsorbs \in 0..MaxZeroAbsorbs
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
        epoch        |-> 0,
        zeroAbsorbs  |-> 0,
        epochWorked  |-> FALSE,
        barrierTotal |-> 0,
        halted       |-> FALSE,
        completed    |-> [w \in 1..numWorkers |-> <<>>]
    ]

Init ==
    /\ W \in WorkerCounts
    /\ L \in BaseLimits
    /\ (L >= 4 => W = 1)
    /\ run1 = InitRun(W)
    /\ run2 = InitRun(W)

-----------------------------------------------------------------------------
(* Single-run transition functions *)

(* Push a planning budget frame and execute one work unit inside it. *)
CanPushBudgetFrame(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ Len(run.stack[w]) < MaxDepth
    /\ ~FrameExpired(run, w)

ApplyPushBudgetFrame(run, w, budgetSub) ==
    LET st          == run.stack[w]
        newDepth    == Len(st) + 1
        ownB        == run.subTicks[w] + budgetSub
        frame       == [
            start          |-> run.subTicks[w],
            budgetDeadline |-> MinDeadline(ParentBudgetDeadline(st), ownB),
            stopDeadline   |-> ParentStopDeadline(st),
            depth          |-> newDepth,
            startTotal     |-> TotalSubTicks(run)
        ]
        pushed      == Append(st, frame)
        newSubTicks == run.subTicks[w] + SubTickScale
        newTotal    == TotalSubTicks(run) + SubTickScale
        settled     == PopExpiredRec(pushed, run.completed[w], newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Push a hard stop frame and execute one work unit inside it. *)
CanPushStopFrame(run, w, stopSub) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ Len(run.stack[w]) < MaxDepth
    /\ ~FrameExpired(run, w)
    /\ stopSub > 0

ApplyPushStopFrame(run, w, stopSub) ==
    LET st          == run.stack[w]
        newDepth    == Len(st) + 1
        ownS        == run.subTicks[w] + stopSub
        frame       == [
            start          |-> run.subTicks[w],
            budgetDeadline |-> ParentBudgetDeadline(st),
            stopDeadline   |-> MinDeadline(ParentStopDeadline(st), ownS),
            depth          |-> newDepth,
            startTotal     |-> TotalSubTicks(run)
        ]
        pushed      == Append(st, frame)
        newSubTicks == run.subTicks[w] + SubTickScale
        newTotal    == TotalSubTicks(run) + SubTickScale
        settled     == PopExpiredRec(pushed, run.completed[w], newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Execute one work unit inside the current innermost frame. *)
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
        popped      == SubSeq(run.stack[w], 1, len - 1)
        comp1       == Append(run.completed[w], MakeDecision(top, newTotal))
        settled     == PopExpiredRec(popped, comp1, newSubTicks, newTotal)
    IN [run EXCEPT
        !.subTicks[w]  = newSubTicks,
        !.turn         = w + 1,
        !.epochWorked  = TRUE,
        !.stack[w]     = settled.stack,
        !.completed[w] = settled.completed]

(* Enter RAII DummyClockGuard (isolated lane for speculative or read-only probes). *)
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

(* Charge speculative sub-unit probe work inside DummyClockGuard without touching subTicks[w]. *)
CanDummySpecRead(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth > 0
    /\ run.dummy[w].specSubTicks < SubTickScale

ApplyDummySpecRead(run, w) ==
    [run EXCEPT !.dummy[w].specSubTicks = @ + HalfUnitSubTicks]

(* Exit DummyClockGuard via finish() or drop(): restores suspended lane without committing. *)
CanExitDummyGuard(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth > 0

ApplyExitDummyGuard(run, w) ==
    LET d == run.dummy[w]
        nextDummy ==
            IF d.depth = 1 THEN EmptyDummy
            ELSE [d EXCEPT !.depth = d.depth - 1]
    IN [run EXCEPT !.dummy[w] = nextDummy]

(* Worker w skips work in this epoch; allows an all-idle epoch 0 to model zero-delta absorb. *)
CanIdleSlot(run, w) ==
    /\ ~run.halted
    /\ run.turn = w
    /\ run.dummy[w].depth = 0
    /\ (w < W \/ run.epochWorked \/ (run.epoch = 0 /\ run.zeroAbsorbs < MaxZeroAbsorbs))

ApplyIdleSlot(run, w) ==
    [run EXCEPT !.turn = w + 1]

(* GlobalClock::absorb with delta > 0 advances epoch and checks the root work limit. *)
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
                !.epoch        = @ + 1,
                !.epochWorked  = FALSE,
                !.halted       = TRUE]
       ELSE [run EXCEPT
                !.barrierTotal = total,
                !.turn         = 1,
                !.epoch        = @ + 1,
                !.epochWorked  = FALSE]

(* GlobalClock::absorb with delta == 0 still advances epoch by 1 without changing subTicks. *)
CanAbsorbZero(run) ==
    /\ ~run.halted
    /\ run.turn = W + 1
    /\ ~run.epochWorked
    /\ run.epoch = 0
    /\ run.zeroAbsorbs < MaxZeroAbsorbs
    /\ \A w \in 1..W : run.dummy[w].depth = 0

ApplyAbsorbZero(run) ==
    [run EXCEPT
        !.turn        = 1,
        !.epoch       = @ + 1,
        !.zeroAbsorbs = @ + 1,
        !.epochWorked = FALSE]

-----------------------------------------------------------------------------
(* Coupled twin-run Next relation *)

StepBothWorker ==
    /\ ~run1.halted
    /\ ~run2.halted
    /\ LET w == run1.turn
       IN /\ w \in 1..W
          /\ \/ (CanPushBudgetFrame(run1, w) /\ CanPushBudgetFrame(run2, w)
                 /\ LET budgetSub == QuantizedCap(FrameBudgetUnits(Len(run1.stack[w]) + 1))
                    IN /\ run1' = ApplyPushBudgetFrame(run1, w, budgetSub)
                       /\ run2' = ApplyPushBudgetFrame(run2, w, budgetSub))
             \/ (LET stopSub1 == QuantizedCap(L) - TotalSubTicks(run1)
                     stopSub2 == QuantizedCap(2 * L) - TotalSubTicks(run2)
                 IN /\ CanPushStopFrame(run1, w, stopSub1)
                    /\ CanPushStopFrame(run2, w, stopSub2)
                    /\ run1' = ApplyPushStopFrame(run1, w, stopSub1)
                    /\ run2' = ApplyPushStopFrame(run2, w, stopSub2))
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
             \/ (CanExitDummyGuard(run1, w) /\ CanExitDummyGuard(run2, w)
                 /\ run1' = ApplyExitDummyGuard(run1, w)
                 /\ run2' = ApplyExitDummyGuard(run2, w))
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

StepBothAbsorbZero ==
    /\ CanAbsorbZero(run1)
    /\ CanAbsorbZero(run2)
    /\ run1' = ApplyAbsorbZero(run1)
    /\ run2' = ApplyAbsorbZero(run2)
    /\ UNCHANGED <<W, L>>

TrimPostLimit(run) ==
    [run EXCEPT !.completed = [w \in 1..W |-> StrictPrefix(@[w], L)]]

StepRun2Only ==
    /\ run1.halted
    /\ ~run2.halted
    /\ UNCHANGED <<W, L, run1>>
    /\ ( \/ (LET w == run2.turn
             IN /\ w \in 1..W
                /\ \/ (CanPushBudgetFrame(run2, w)
                       /\ LET budgetSub == QuantizedCap(FrameBudgetUnits(Len(run2.stack[w]) + 1))
                          IN run2' = TrimPostLimit(ApplyPushBudgetFrame(run2, w, budgetSub)))
                   \/ (LET stopSub2 == QuantizedCap(2 * L) - TotalSubTicks(run2)
                       IN /\ CanPushStopFrame(run2, w, stopSub2)
                          /\ run2' = TrimPostLimit(ApplyPushStopFrame(run2, w, stopSub2)))
                   \/ (CanWorkInFrame(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkInFrame(run2, w)))
                   \/ (CanWorkAndPop(run2, w)
                       /\ run2' = TrimPostLimit(ApplyWorkAndPop(run2, w)))
                   \/ (CanEnterDummyGuard(run2, w)
                       /\ run2' = TrimPostLimit(ApplyEnterDummyGuard(run2, w)))
                   \/ (CanDummySpecRead(run2, w)
                       /\ run2' = TrimPostLimit(ApplyDummySpecRead(run2, w)))
                   \/ (CanExitDummyGuard(run2, w)
                       /\ run2' = TrimPostLimit(ApplyExitDummyGuard(run2, w)))
                   \/ (CanIdleSlot(run2, w)
                       /\ run2' = TrimPostLimit(ApplyIdleSlot(run2, w))))
         \/ (CanEpochBarrier(run2)
             /\ run2' = TrimPostLimit(ApplyEpochBarrier(run2, 2 * L)))
         \/ (CanAbsorbZero(run2)
             /\ run2' = TrimPostLimit(ApplyAbsorbZero(run2))) )

DoneStutter ==
    /\ run1.halted
    /\ run2.halted
    /\ UNCHANGED vars

Next ==
    \/ StepBothWorker
    \/ StepBothBarrier
    \/ StepBothAbsorbZero
    \/ StepRun2Only
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants and temporal properties *)

StackDepthBounded ==
    /\ \A w \in 1..W : Len(run1.stack[w]) <= MaxDepth
    /\ \A w \in 1..W : Len(run2.stack[w]) <= MaxDepth

(*
 * DualDeadlineMonotone: both budgetDeadline and stopDeadline are independently
 * non-increasing down each worker's stack, and any open frame's deadlines lie
 * strictly above current committed subTicks[w].
 *)
RunDualDeadlineMonotone(run) ==
    \A w \in 1..W :
        LET s == run.stack[w]
        IN \A i \in 1..Len(s) :
            /\ s[i].depth = i
            /\ s[i].start <= run.subTicks[w]
            /\ (s[i].budgetDeadline /= NoDeadline =>
                /\ s[i].start < s[i].budgetDeadline
                /\ run.subTicks[w] < s[i].budgetDeadline)
            /\ (s[i].stopDeadline /= NoDeadline =>
                /\ s[i].start < s[i].stopDeadline
                /\ run.subTicks[w] < s[i].stopDeadline)
            /\ LET eff == EffectiveDeadline(s[i])
               IN eff /= NoDeadline =>
                    /\ s[i].start < eff
                    /\ run.subTicks[w] < eff
            /\ (i < Len(s) =>
                /\ s[i].start <= s[i + 1].start
                /\ (s[i].budgetDeadline /= NoDeadline =>
                    /\ s[i + 1].budgetDeadline /= NoDeadline
                    /\ s[i + 1].budgetDeadline <= s[i].budgetDeadline)
                /\ (s[i].stopDeadline /= NoDeadline =>
                    /\ s[i + 1].stopDeadline /= NoDeadline
                    /\ s[i + 1].stopDeadline <= s[i].stopDeadline))

DualDeadlineMonotone ==
    /\ RunDualDeadlineMonotone(run1)
    /\ RunDualDeadlineMonotone(run2)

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
 * PrefixInvariance: every completed decision whose start and completion occur
 * strictly before total_subticks >= QuantizedCap(L) appears identically in
 * both the L run and the 2*L run.
 *)
PrefixInvariance ==
    \A w \in 1..W :
        StrictPrefix(run1.completed[w], L) = StrictPrefix(run2.completed[w], L)

(*
 * StopInvisibleToBudget: differing stop_deadline caps derived from L vs 2*L
 * never alter the open budgetDeadline sequence on any worker stack before
 * total_subticks reaches QuantizedCap(L), nor any completed decision in the
 * strict prefix.
 *)
StopInvisibleToBudget ==
    /\ (TotalSubTicks(run1) < QuantizedCap(L)) =>
        \A w \in 1..W :
            BudgetDeadlineSeq(run1.stack[w]) = BudgetDeadlineSeq(run2.stack[w])
    /\ \A w \in 1..W :
        StrictPrefix(run1.completed[w], L) = StrictPrefix(run2.completed[w], L)

SpentMonotone ==
    [][\A w \in 1..W :
        /\ run1'.subTicks[w] >= run1.subTicks[w]
        /\ run2'.subTicks[w] >= run2.subTicks[w]]_vars

(* Exiting DummyClockGuard never alters committed parent subTicks[w]. *)
DummyExitPreservesParent ==
    [][\A w \in 1..W :
        /\ (run1.dummy[w].depth > 0) => run1'.subTicks[w] = run1.subTicks[w]
        /\ (run2.dummy[w].depth > 0) => run2'.subTicks[w] = run2.subTicks[w]]_vars

(* GlobalClock::absorb advances epoch monotonically, including delta == 0. *)
EpochAdvancesOnAbsorb ==
    [][
        /\ run1'.epoch >= run1.epoch
        /\ run2'.epoch >= run2.epoch
        /\ ((run1.turn = W + 1 /\ ~run1.halted /\ run1'.turn = 1) =>
                run1'.epoch = run1.epoch + 1)
        /\ ((run2.turn = W + 1 /\ ~run2.halted /\ run2'.turn = 1) =>
                run2'.epoch = run2.epoch + 1)
    ]_vars

=============================================================================
